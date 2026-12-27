"""Fit the 4 KiB student on policy in Blood, then replay an immutable tape.

The supervised route consists of distinct 16-byte cues in each context.
It came from TAS corrections in a Blood fork, following hofB_hold18's
waypoints. It contains neither a per-decision action stream nor game RAM.
The Hall of Fame checkpoint supplies soft targets on the actual screens.
Only training has a return channel to try a different pending readout.
"""

import argparse
import json
import subprocess
from binascii import crc_hqx
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from gbxcule.rl.haunted_spec import gumbel_table, load_checkpoint, sample_action
from tools.haunted_live import harness as h
from tools.haunted_live import kanto_model as km
from tools.haunted_live import kanto_runner as runner
from tools.haunted_live import kanto_sm83 as hw
from tools.haunted_live import kanto_starter as starter
from tools.haunted_live import model, sm83
from tools.haunted_live import tas_load as tas

LESSONS = Path(__file__).with_name("kanto_lessons.npz")
SPANS = (16,) * 4 + (10,) * 8
# The high bit of a four-bit class is a latch transition, never a pad bit.
ADVANCE = 8
Labels = dict[bytes, int]
Scores = NDArray[np.int32]


def parcel() -> km.Section:
    """Frozen Phase 2 retrieval with a learned handoff at the Viridian ledge."""
    t = model.train()
    section = empty(0, (km.Context(0, 0, model.ROWS, t.columns),))
    section.keys[: model.ROWS] = t.keys
    section.logits[: model.ROWS] = (t.scores.astype(float) * 1.95).round().astype("i1")
    section.latches[45] = 1
    return section


def empty(number: int, contexts: tuple[km.Context, ...]) -> km.Section:
    return km.Section(
        number,
        contexts,
        np.zeros((km.ROWS, 16), "u1"),
        np.zeros((km.ROWS, 8), "i1"),
        np.zeros(km.ROWS, "<u2"),
    )


def opening(initial: km.Section) -> bytes:
    return hw.upload(initial) + bytes([4]) * 17 + starter.CLEANUP


def fit(
    labels: Labels, capacity: int, *, cold: bool = False
) -> list[tuple[bytes, int]]:
    """Start at the majority medoid, then mine the farthest misclassification.

    First occurrence breaks ties. Cold starts use one exemplar per class,
    intentionally withholding the hard negatives for live failure replay.
    """
    if not labels:
        raise ValueError("empty context")
    x = np.frombuffer(b"".join(labels), "u1").reshape(-1, 16)
    sim = (x[:, None] == x).sum(2)
    y = np.array(list(labels.values()))
    majority = Counter(labels.values()).most_common(1)[0][0]
    chosen = [int(np.where(y == majority, sim @ (y == majority), -1).argmax())]
    while True:
        scores = sim[:, chosen]
        pred = y[np.array(chosen)[scores.argmax(1)]]
        wrong = ~np.isin(y, y[chosen]) if cold else pred != y
        if not wrong.any():
            break
        if len(chosen) >= capacity:
            raise ValueError("split context at a distinct transition cue")
        chosen.append(int(((16 - scores.max(1)) * wrong).argmax()))
    return [(x[j].tobytes(), int(y[j])) for j in chosen]


def split(samples: Sequence[tuple[bytes, int]], start: int = 1) -> list[Labels]:
    """Partition ordered training cues, assigning exits only to unique cues.

    Train with the same columns on both sides. A new section inserts a
    transfer, so replay that boundary in Blood before extending the route.
    """
    result = []
    offset = 0
    while offset < len(samples):
        capacity = SPANS[(start + len(result) - 1) % len(SPANS)]
        labels: Labels = {}
        stop = offset
        for key, action in samples[offset:]:
            if len(key) != km.WIDTH or action not in range(8):
                raise ValueError("invalid training cue")
            if key in labels and labels[key] != action:
                break
            labels[key] = action
            try:
                fit(labels, capacity)
            except ValueError:
                break
            stop += 1
        if stop == len(samples):
            result.append(labels)
            break
        # Back up across repeats. A recurring exit key would switch early.
        while stop > offset:
            prefix = dict(samples[offset : stop - 1])
            key, action = samples[stop - 1]
            if key not in prefix:
                prefix[key] = action + ADVANCE
                try:
                    fit(prefix, capacity)
                except ValueError:
                    pass
                else:
                    result.append(prefix)
                    break
            stop -= 1
        if stop == offset:
            raise ValueError("no distinct transition cue")
        offset = stop
    return result


@dataclass
class Course:
    labels: dict[int, Labels]
    columns: list[bytes]
    ends: list[int]
    readouts: NDArray[np.int8] | None = None

    @classmethod
    def load(cls, path: Path = LESSONS) -> "Course":
        with np.load(path, allow_pickle=False) as data:
            limits = data["limits"].tolist()
            rows = [
                (key.tobytes(), int(y))
                for key, y in zip(data["keys"], data["labels"], strict=True)
            ]
            groups = {
                i: dict(rows[start:end])
                for i, (start, end) in enumerate(
                    zip(limits[:-1], limits[1:], strict=True), 1
                )
            }
            return cls(
                groups,
                [c.tobytes() for c in data["columns"]],
                data["ends"].tolist(),
                data.get("readouts"),
            )

    def save(self, path: Path, sections: Sequence[km.Section]) -> None:
        groups = list(self.labels.values())
        np.savez_compressed(
            path,
            keys=np.frombuffer(
                b"".join(key for g in groups for key in g), "u1"
            ).reshape(-1, 16),
            labels=np.array([y for g in groups for y in g.values()], "u1"),
            limits=np.cumsum([0] + list(map(len, groups)), dtype="<u4"),
            columns=np.frombuffer(b"".join(self.columns), "u1").reshape(-1, 16),
            ends=np.array(self.ends, "<u4"),
            readouts=np.stack([q.logits for q in sections[1:]]),
        )

    def sections(self, *, cold: bool = False) -> list[km.Section]:
        result = [parcel()]
        for n, cols in enumerate(self.columns, 1):
            contexts = tuple(
                km.Context(1 + (n - 1) * len(SPANS) + i, sum(SPANS[:i]), count, cols)
                for i, count in enumerate(SPANS)
            )
            q = empty(n, contexts)
            for c in contexts:
                if c.code not in self.labels:
                    continue
                memory = fit(self.labels[c.code], c.count, cold=cold)
                for i in range(c.count):
                    key, label = memory[min(i, len(memory) - 1)]
                    j = c.first + i
                    q.keys[j] = np.frombuffer(key, "u1")
                    q.logits[j, label % 8] = 80
                    q.latches[j] = c.code + label // ADVANCE
            if not cold and self.readouts is not None:
                q.logits[:] = self.readouts[n - 1]
            result.append(q)
        return result

    def tape(self, sections: Sequence[km.Section]) -> bytes:
        pad = bytearray()
        for i, (q, end) in enumerate(zip(sections, self.ends, strict=True)):
            if q.number != i:
                raise ValueError("non-sequential transfer")
            pad += km.transfer(q.serialize()) if i else opening(q)
            # Only neutral input between completed transfers, including any
            # waits for an uninterrupted run of eligible VBlanks.
            pad += bytes(end - len(pad))
        return bytes(pad)


class Teacher:
    """The original recurrent Hall of Fame teacher, run once per visited cue."""

    def __init__(self) -> None:
        from tools.haunted_neural_rl import CHECKPOINT
        from tools.haunted_neural_rl.extension import load_memory
        from tools.haunted_wave2 import DEFAULT

        _, self.t = load_checkpoint(DEFAULT)
        self.t["enc"][121] = 0
        with np.load(CHECKPOINT / "gates.npz") as gates:
            self.w = dict(gates)
        self.w.update(load_memory(CHECKPOINT))
        self.old = np.zeros(128, "i1")

    def __call__(self, obs: bytes) -> Scores:
        from tools.haunted_neural_rl.model import forward

        y, _, self.old = forward(self.t, self.w, obs, self.old)
        return y.astype("i4")


def noise(seed: int) -> Scores:
    table = gumbel_table(km.SCALE)
    values = []
    for _ in range(8):
        seed ^= (seed << 7) & 65535
        seed ^= seed >> 9
        seed ^= (seed << 8) & 65535
        values.append(table[seed >> 8])
    return np.array(values, "i4")


@dataclass
class Visit:
    cue: bytes
    target: Scores
    action: int
    seed: int


def project(visits: Sequence[Visit]) -> NDArray[np.int8]:
    """Least squared distance to teacher logits subject to every sampled win.

    For a fixed winner score, each other coordinate independently clips to
    its tightest allowed upper bound. Earlier actions win ties, hence +1.
    """
    a = visits[0].action
    if any(v.action != a for v in visits):
        raise ValueError("split mixed readouts")
    target = np.mean([v.target for v in visits], axis=0)
    draws = np.stack([noise(v.seed) for v in visits])
    gaps = (draws - draws[:, a, None]).max(0) + (np.arange(8) < a)
    winners = np.arange(-128 + gaps.max(), 128)
    candidate = np.minimum(target.round(), winners[:, None] - gaps)
    candidate[:, a] = winners
    candidate = candidate.clip(-128, 127)
    best = ((candidate - target) ** 2).sum(1).argmin()
    return candidate[best].astype("i1")


@dataclass
class Training:
    visits: int = 0
    corrections: int = 0
    teacher_matches: int = 0
    latch_errors: int = 0
    novel: int = 0


def train(
    course: Course, state: bytes, binary: Path
) -> tuple[list[km.Section], Training]:
    """Collect on-policy errors from a sparse student and refit from live cues.

    For an unseen cue the teacher supplies the action. A supervised correction
    wins when the teacher has drifted off route. The training fork edits only
    the pending score vector and latch, before Red's next eligible poll.
    """
    cold = course.sections(cold=True)
    teacher = Teacher()
    visits: dict[int, list[Visit]] = defaultdict(list)
    stats = Training()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state").write_bytes(state)
        (root / "pad").write_bytes(course.tape(cold))
        h.retail()
        with subprocess.Popen(
            [binary, h.ROM, root / "state", root / "pad"],
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
        ) as proc:
            assert proc.stdout and proc.stdin
            while record := proc.stdout.read(2213 + 48):
                if len(record) != 2213 + 48:
                    raise ValueError("short training record")
                s = record[2213:]
                code = int.from_bytes(s[:2], "little")
                seed = int.from_bytes(s[2:4], "little")
                cue = s[16:32]
                logits = s[38:46]
                next_code = int.from_bytes(s[46:48], "little")
                target = teacher(runner.observation(record[:2213], s[15]))
                proposed = sample_action(target, seed, km.SCALE)[0]
                action = sample_action(np.frombuffer(logits, "i1"), seed, km.SCALE)[0]
                stats.visits += 1
                if code:
                    labels = course.labels[code]
                    stats.novel += int(cue not in labels)
                    label = labels.setdefault(cue, proposed)
                    expected = code + label // ADVANCE
                    visits[code].append(Visit(cue, target, label % 8, seed))
                    if action != label % 8 or next_code != expected:
                        stats.corrections += 1
                        stats.latch_errors += int(next_code != expected)
                        logits = project(visits[code][-1:]).tobytes()
                        action = label % 8
                        next_code = expected
                stats.teacher_matches += int(proposed == action)
                proc.stdin.write(logits + next_code.to_bytes(2, "little"))
                proc.stdin.flush()
            if proc.wait():
                raise RuntimeError("Blood training fork failed")
        h.retail()
    # Rebuild retrieval from the visited states, including withheld failures.
    for code, labels in course.labels.items():
        seen = {v.cue: labels[v.cue] for v in visits[code]}
        if seen != labels:
            raise ValueError(f"rollout missed cues in context {code}")
        course.labels[code] = seen
    course.readouts = None  # Never seed a refit with the published readouts.
    fitted = course.sections()
    for code, examples in visits.items():
        q = fitted[1 + (code - 1) // len(SPANS)]
        c = q.lookup(code)
        assert c
        queries = np.frombuffer(b"".join(v.cue for v in examples), "u1").reshape(-1, 16)
        keys = q.keys[c.first : c.first + c.count]
        winners = (queries[:, None] == keys).sum(2).argmax(1) + c.first
        for row in np.unique(winners):
            group = [examples[i] for i in np.flatnonzero(winners == row)]
            q.logits[row] = project(group)
            for v in group:
                if sample_action(q.logits[row], v.seed, km.SCALE)[0] != v.action:
                    raise AssertionError("infeasible sampled action")
    course.readouts = np.stack([q.logits for q in fitted[1:]])
    return fitted, stats


def verify_game(
    mart: bytes,
    state: bytes,
    tape: bytes,
    trace: runner.Replay,
    sections: Sequence[km.Section],
    *,
    examples: list[runner.Example] | None = None,
) -> runner.Report:
    """Require an entire controller-only game, including frames without polls."""
    first = sections[0]
    prefix = opening(first)
    if (
        not tape.startswith(prefix)
        or not trace.timing
        or not h.valid_save(h.battery(state))
    ):
        raise AssertionError("missing retail opening, Blood timing or checksummed save")
    starter.verify(mart, trace.release_wram)
    report = runner.verify(
        state, tape, trace, first, release=len(prefix), examples=examples
    )
    if (
        report.rejections
        or report.released_overrides
        or report.swaps + 1 != len(sections)
        or trace.timing.uploads != 1
        or trace.timing.copied != 39
    ):
        raise AssertionError("unexpected transport or human input")
    # Compare the wire bytes against the observed confirmation frames. This
    # also excludes stray masks on frames where Red never called the hook.
    previous = len(prefix)
    for section, end in zip(sections[1:], report.confirmations, strict=True):
        wire = km.transfer(section.serialize())
        start = end - len(wire)
        if start < previous or any(tape[previous:start]) or tape[start:end] != wire:
            raise AssertionError(f"unexpected pad data before confirmation {end}")
        previous = end
    if any(tape[previous:]):
        raise AssertionError("unexpected pad data after last section")
    events = report.milestones
    events["pc_cleanup_start"] = len(prefix) - len(starter.CLEANUP) + 1
    events["pc_cleanup"] = len(prefix)
    required = (
        "8f",
        "activation",
        "pc_cleanup_start",
        "pc_cleanup",
        "parcel",
        *runner.BADGES,
        "indigo_center",
        *(
            event
            for name in runner.LEAGUE.values()
            for event in (name + "_battle", name)
        ),
        "hall_room",
        "hall_of_fame",
        "hall_record",
    )
    w = trace.wram
    if (
        any(name not in events for name in required)
        or any(
            events[a] >= events[b] for a, b in zip(required, required[1:], strict=False)
        )
        or (w[0x135E], w[0x1356], w[0x15A2]) != (118, 255, 1)
        or not all(flag & 2 for flag in w[0x1863:0x1868])
    ):
        raise AssertionError("incomplete Hall of Fame progression")
    return report


def export(
    directory: Path,
    state: bytes,
    tape: bytes,
    sections: Sequence[km.Section],
    trace: runner.Replay,
    report: runner.Report,
) -> None:
    """Freeze one verified Blood run and a one-based rendering timeline."""
    assert trace.timing
    files = {
        "charmander-hof.pad": tape,
        "charmander-8f.state": state,
        "kanto-hof.sections": b"".join(q.serialize() for q in sections),
    }
    events = report.milestones
    uploads = []
    # The initial CRC covers the complete record stream, including code.
    # Subsequent CRCs cover exactly the 4 KiB section following each chord.
    ends = [events["activation"] - 1, *report.confirmations]
    decisions = report.decision_frames
    for q, end, until in zip(sections, ends, [*ends[1:], len(tape)], strict=True):
        start = (
            end - len(km.transfer(q.serialize())) + 1 if q.number else len(tas.MENU) + 1
        )
        crc_start = start + (8 if q.number else len(hw.LOADER))
        crc_end = end - int(bool(q.number))
        wire_crc = tape[crc_end - 2 : crc_end]
        if crc_hqx(tape[crc_start - 1 : crc_end], 65535):
            raise AssertionError("incorrect manifest transfer boundaries")
        uploads.append(
            dict(
                section=q.number,
                start_frame=start,
                end_frame=end,
                crc16=wire_crc.hex(),
                crc_start_frame=crc_start,
                weights_crc16=f"{crc_hqx(q.serialize(), 65535):04x}",
                latch=q.contexts[0].code,
                decisions=bisect_right(decisions, until) - bisect_right(decisions, end),
            )
        )
    w = trace.wram
    party = []
    for j in range(w[0x1163]):
        at = 0x116B + j * 44
        mon = w[at : at + 44]
        party.append(
            dict(
                species_id=mon[0],
                level=mon[33],
                hp=int.from_bytes(mon[1:3], "big"),
                max_hp=int.from_bytes(mon[34:36], "big"),
                moves=list(mon[8:12]),
                pp=list(mon[29:33]),
            )
        )
    manifest = dict(
        rom_sha256=sha256(h.retail()).hexdigest(),
        files={
            name: dict(sha256=sha256(data).hexdigest(), bytes=len(data))
            for name, data in files.items()
        },
        frame_indexing="One-based, inclusive. Section IDs start at zero.",
        frames=len(tape),
        release_frame=events["pc_cleanup"],
        sections=len(sections),
        weight_bytes=len(sections) * km.SIZE,
        crc="CRC-16/CCITT-FALSE",
        uploads=uploads,
        milestones={
            name: dict(frame=frame, section=bisect_right(report.confirmations, frame))
            for name, frame in sorted(events.items(), key=lambda item: item[1])
        },
        battles=report.battles,
        polls=report.polls,
        swaps=report.swaps,
        failed_transfers=report.rejections,
        post_release_overrides=report.released_overrides,
        captures=report.captures,
        decisions=report.commits,
        numpy_matches=report.commits,
        sampled_non_argmax=report.sampled_non_argmax,
        decision_frames=decisions,
        timing=dict(
            **asdict(trace.timing),
            elapsed_m=trace.elapsed_m,
            reload_peak_m=trace.reload_peak_m,
            complete_irq_m=report.complete_irq_m,
        ),
        occupied_sram_bytes=sum(b - a for bank in sm83.OCCUPIED for a, b in bank),
        main_save_sha256=sha256(trace.sram[h.MAIN]).hexdigest(),
        hall_record=runner.hall_record(w).hex(),
        final=dict(
            map=w[0x135E], badges=w[0x1356], hall_of_fame_count=w[0x15A2], party=party
        ),
    )
    files["hof-manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        with (directory / name).open("xb") as out:
            out.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="repeat live failure collection and compare to the published weights",
    )
    parser.add_argument("--tape", type=Path, help="write the verified raw pad bytes")
    parser.add_argument(
        "--export",
        type=Path,
        help="freeze the verified Hall of Fame run in a fresh directory",
    )
    args = parser.parse_args()
    course = Course.load()
    sections = course.sections()
    expected = course.tape(sections)
    mart = starter.charmander()
    state = starter.prepare(h.with_retail_save(mart))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.refit:
            fork = h.build_blood(root / "fit", "kanto_fork.blood")
            sections, stats = train(course, state, fork)
            print(stats)
            if course.tape(sections) != expected:
                raise AssertionError("live refit changed the published tape")
        binary = h.build_blood(root / "proof", "kanto_replay.blood")
        trace = runner.blood(state, expected, binary, release=len(opening(sections[0])))
        report = verify_game(mart, state, expected, trace, sections)
        if args.export:
            export(args.export, state, expected, sections, trace, report)
        print(report)
        print(trace.timing)
        print(f"Peak callback during reload {trace.reload_peak_m} M-cycles")
        print(f"{len(sections)} sections, {len(sections) * km.SIZE} weight bytes")
        print(f"{sha256(expected).hexdigest()}  pad")
        if args.tape:
            with args.tape.open("xb") as out:
                out.write(expected)


if __name__ == "__main__":
    main()
