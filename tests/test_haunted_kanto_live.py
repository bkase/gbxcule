"""Retail US Red. The only writes in the proof are Game Boy instructions."""

import shutil
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from tests import test_haunted_live as phase2
from tools.haunted_live import harness as h
from tools.haunted_live import kanto_model as km
from tools.haunted_live import kanto_runner as r
from tools.haunted_live import kanto_sm83 as k
from tools.haunted_live import kanto_starter as starter
from tools.haunted_live import kanto_train as train
from tools.haunted_live import model
from tools.haunted_live import sm83 as hw
from tools.haunted_live import tas_load as tas

cpu_type, mart, saved = phase2.cpu_type, phase2.mart, phase2.saved
old_runner = phase2.runner


@pytest.fixture(scope="module")
def charmander(mart):
    return starter.charmander()


@pytest.fixture(scope="module")
def prepared(charmander):
    return starter.prepare(h.with_retail_save(charmander))


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    if not shutil.which("blood"):
        pytest.skip("Needs the Blood compiler")
    return h.build_blood(tmp_path_factory.mktemp("kanto"), "kanto_replay.blood")


@pytest.fixture(params=["blood", "pyboy"])
def replay(request):
    if request.param == "pyboy":
        return r.pyboy
    binary = request.getfixturevalue("runner")
    return lambda state, pad: r.blood(state, pad, binary)


def random_section(number=0x1234):
    rng = np.random.default_rng(61)
    cols = bytes([0, 12, 18, 29, 32, 45, 59, 62, 77, 82, 91, 94, 109, 110, 111, 141])
    return km.Section(
        number,
        (km.Context(0xABCD, 0, 144, cols),),
        rng.integers(0, 256, (144, 16), "u1"),
        rng.integers(-128, 128, (144, 8), "i1"),
        np.full(144, 0xABCD, "<u2"),
    )


def test_layout_and_wire_format():
    q = random_section()
    image = k.build(q)
    data = q.serialize()
    assert len(data) == 32 + 16 * 20 + 144 * (16 + 8 + 2) == 4096
    assert data[:6] == b"HK\1\x34\x12\1"
    assert km.Section.parse(data).serialize() == data
    assert b"".join(seg.data for seg in image.sram[:4]) == data
    assert len(k._kernel().finish()) == 154
    used = set()
    for b, addr, size in k.RESERVED:
        seg = hw.Segment(b, addr, bytes(size))
        new = set(range(seg.offset, seg.offset + size))
        assert used.isdisjoint(new)
        used.update(new)
    occupied = sum(end - start for bank in hw.OCCUPIED for start, end in bank)
    assert occupied == 23434 and len(used) == 8072
    assert 32768 - occupied - len(used) == 1262
    assert k.LOCAL + 256 == 0xC000
    for seg in image.sram:
        if seg.address == k.LOCAL:
            assert seg.data[-1] == seg.bank
            assert (
                seg.data[k.KERNEL - k.LOCAL : k.KERNEL - k.LOCAL + 154]
                == k._kernel().finish()
            )
    assert len(km.transfer(data)) == 4107
    with pytest.raises(ValueError):
        km.Section.parse(data[:-1])
    with pytest.raises(ValueError):
        km.Section.parse(data[:5] + b"\x11" + data[6:])
    with pytest.raises(ValueError):
        km.Context(0, 1, 144, bytes(16))


class KernelBus(phase2.Bus):
    def setitem(self, i, value):
        assert i in (0x4000, k.LOCAL + 16, k.LOCAL + 17)
        self.buf[i] = value


def test_constant_cost_and_first_ties(cpu_type):
    q = random_section()
    bus = KernelBus(k.build(q), cpu_type)
    bus.buf[k.KERNEL : k.KERNEL + 154] = (
        k._kernel().finish()
    )  # Phase 2 Bus uses BFB8 for RET.
    cpu = bus.cpu
    rng = np.random.default_rng(42)
    for bank, addr, count in km.BANKS:
        for rows in (1, 2, 7, 8, count):
            for case in ("miss", "hit", "random", "last", "tie"):
                keys = rng.integers(0, 8, (rows, 16), "u1")
                if case == "miss":
                    keys.fill(1)
                if case == "hit":
                    keys.fill(0)
                if case == "last":
                    keys[-1] = 0
                if case == "tie":
                    keys[0] = keys[-1] = 0
                bus.buf[addr : addr + 16 * rows] = keys.tobytes()
                bus.buf[k.LOCAL : k.LOCAL + 19] = bytes(18) + bytes([rows])
                cpu.PC, cpu.SP = k.KERNEL, k.STACK - 2
                bus.buf[cpu.SP : cpu.SP + 2] = b"\xff\xbf"
                cpu.A, cpu.HL, cpu.C = bank, addr, 0
                start = cpu.cycles
                while cpu.PC != 0xBFFF:
                    cpu.fetch_and_execute()
                    assert cpu.cycles - start < 17556 * 4
                assert (cpu.cycles - start) // 4 == 194 * rows + 19
                scores = (keys == 0).sum(1)
                assert bus.buf[k.LOCAL + 16 : k.LOCAL + 18] == bytes(
                    [scores.max() + 1, scores.argmax()]
                )
                assert bus.buf[0x4000] == 1 and cpu.SP == k.STACK


@pytest.mark.parametrize("enabled", [0, 1])
@pytest.mark.parametrize("bank", range(4))
def test_mapper_and_irq(bank, enabled, saved, runner):
    q = random_section()
    state = bytearray(h.install(saved, k.build(q)))
    expected = bytes([bank, enabled])
    state[h.SRAM - 3 : h.SRAM - 1] = expected
    tape = bytes(128)
    tr = r.blood(bytes(state), tape, runner)
    report = r.verify(bytes(state), tape, tr, q)
    assert tr.mapper == expected and tr.timing
    assert tr.timing.mapper_states == 1 << (bank + 4 * enabled)
    py = r.pyboy(bytes(state), tape)
    assert py.mapper == expected
    assert r.verify(bytes(state), tape, py, q).commits == report.commits == 3
    assert h.valid_save(tr.sram)


def test_full_span_signed_readouts_interrupt_and_disarm(replay, saved):
    q = random_section()
    q.logits[::3, 0] = -128
    q.logits[1::3, 1] = 127
    q.keys[:] = 255
    q.keys[-1, :] = 0
    state = h.install(saved, k.build(q))
    # Abort once before readout and once before sampling. Neither attempt
    # may consume a draw or a slot. Interrupt a SELECT+B disarm with a chord.
    pad = (
        bytes(44) + b"\x04" + bytes(20) + b"\x02" + bytes([6]) * 16 + bytes([km.CHORD])
    )
    pad += bytes(28 * 40) + bytes([6]) * 16 + bytes(40)
    tr = replay(state, pad)
    report = r.verify(state, pad, tr, q)
    assert report.commits == 40 and report.captures == 42
    assert tr.sram[0x2168] == 64
    assert list(tr.frames())[-1][0][11:] == hw.STOCK_DMA


@pytest.mark.parametrize("engine", ["blood", "pyboy"])
def test_bulbasaur_pc_cleanup(engine, mart, request):
    net = model.train()
    pad = tas.build_tas_tape(hw.build(net)) + starter.CLEANUP
    assert len(pad) == 10202
    assert (
        sha256(pad).hexdigest()
        == "61c62ea357bd91f69f3bd075759ee17b6daeb498a136f1394af425e13607779e"
    )
    state = starter.prepare(mart)
    if engine == "blood":
        tr = h.blood(state, pad, request.getfixturevalue("old_runner"))
    else:
        tr = h.pyboy(state, pad)
    (result,) = tas.verify(state, tr, net)
    assert not result.commits and not any(f.battle for f in tr.frames)
    starter.verify(mart, tr.wram)


def test_charmander_pc_cleanup(replay, charmander, prepared):
    assert len(starter.POWER_ON) == 27800
    assert charmander[h.WRAM + 0x1359 : h.WRAM + 0x135B] == bytes.fromhex("a2ee")
    assert h.valid_save(h.battery(prepared))
    q = train.parcel()
    tape = train.opening(q)
    assert len(tape) == 14668
    tr = replay(prepared, tape)
    result = r.verify(prepared, tape, tr, q, release=len(tape))
    assert result.commits == result.battles == 0
    starter.verify(charmander, tr.wram)


def test_live_swap_after_deposit(replay, prepared):
    q = train.parcel()
    release = train.opening(q)
    first = release + bytes(140)
    next_q = replace(
        random_section(1), contexts=(km.Context(1, 0, 144, bytes(range(16))),)
    )
    next_q.logits[:] = 0
    next_q.logits[:, 0] = 80
    next_q.latches[:] = 1
    data = next_q.serialize()
    good = km.transfer(data)
    # CRC, wrong ID, wrong next context, overflowing row span, invalid
    # feature index and non-neutral confirmation. Retry in the same run.
    attempts = [good[:-2] + bytes([good[-2] ^ 1, 0])]
    for address, value in ((3, 2), (32, 2), (34, 255), (36, 142)):
        damaged = bytearray(data)
        damaged[address] = value
        attempts.append(km.transfer(bytes(damaged)))
    attempts.append(good[:-1] + b"\1")
    tape = (
        first
        + bytes([km.CHORD]) * 7
        + b"\0"
        + b"".join(attempts)
        + good
        + bytes(28 * 3)
    )
    tr = replay(prepared, tape)
    result = r.verify(prepared, tape, tr, q, release=len(release))
    assert result.commits == 8 and result.swaps == 1 and result.rejections == 6
    assert result.released_overrides == result.battles == 0
    assert tr.wram[0x1163:0x1166] == bytes.fromhex("01 b0 ff")
    assert tr.wram[0x1A80:0x1A87] == bytes.fromhex("05 24 2e 22 18 02 ff")
    assert tr.wram[0x153A:0x1540] == bytes.fromhex("02 14 01 5d 01 ff")
    corrupt = bytearray(tr.sram)
    corrupt[0x4000] ^= 1
    with pytest.raises(AssertionError, match="unexpected SRAM"):
        r.verify(
            prepared, tape, replace(tr, sram=bytes(corrupt)), q, release=len(release)
        )


def test_continuous_blood(prepared, runner):
    course = train.Course.load()
    sections = course.sections()
    pad = course.tape(sections)
    assert len(sections) == 62 and len(pad) == 841215
    trace = r.blood(prepared, pad, runner)
    examples = []
    summary = r.verify(
        prepared,
        pad,
        trace,
        sections[0],
        examples=examples,
        release=len(train.opening(sections[0])),
    )
    assert summary.milestones == dict(
        parcel=25236,
        brock=174593,
        ticket=402409,
        misty=454397,
        hm01=493213,
        cut=499254,
        surge=536853,
        erika=841208,
    )
    assert summary.commits == len(examples) == 20361
    assert len({sample.state.code for sample in examples}) == 726
    assert len({(sample.number, sample.decision.row) for sample in examples}) == 4583
    assert summary.swaps == 61 and summary.battles == 145
    assert summary.rejections == summary.released_overrides == 0
    assert summary.sampled_non_argmax == 1186
    assert summary.complete_irq_m == 16730
    assert trace.timing and trace.timing.max_callback_m == 3821
    assert trace.timing.max_irq_m == 16725
    assert trace.reload_peak_m == 1750
    assert trace.timing.callbacks == summary.polls == 831511
    assert trace.timing.uploads == 1 and trace.timing.copied == 39
    assert h.valid_save(trace.sram)
    assert trace.wram[0x1356] == 15 and trace.wram[0x118C] == 38
    assert h.battery(prepared)[h.MAIN] == trace.sram[h.MAIN]
    assert sha256(h.retail()).hexdigest() == (
        "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
    )
    assert sha256(pad).hexdigest() == (
        "064d0d71c1761b97d3b5033f134dd36adaf9f893f7b69c5b379ef106d31fd420"
    )


class CaptureBus(phase2.Bus):
    """Reject every access outside private SRAM, display or joypad output."""

    def getitem(self, i):
        assert (
            0x9800 <= i < 0xA000
            or k.BASE <= i < k.STACK
            or k.FRAME <= i < k.NOISE
            or i in (0xFF40, 0xFF41, 0xFF42, 0xFF43, 0xFF4A, 0xFF4B)
        )
        return self.buf[i]

    getitem_io_ports = getitem

    def setitem(self, i, value):
        assert k.STATE <= i < k.RING or k.SCRATCH <= i < k.STACK or i == 0xFFF8
        self.buf[i] = value

    setitem_io_ports = setitem


def test_ppu_and_32_slot_history_are_only_inputs(cpu_type):
    rng = np.random.default_rng(61)
    q = random_section()
    bus = CaptureBus(k.build(q), cpu_type)
    cpu = bus.cpu
    for i in range(64):
        ring = rng.bytes(256)
        state = km.State(q.contexts[0].code, commits=i, ring=ring)
        bus.buf[k.HEAD] = (i * 8) % 256
        bus.buf[k.RING : k.RING + 256] = ring
        columns = bytes((j + 16 * i) % (km.HISTORY + 32) for j in range(16))
        bus.buf[k.DIRECTORY + 4 : k.DIRECTORY + 20] = columns
        regs = bytes(
            [i * 4, 255, 248, (0, 7, 127, 255)[i % 4], (0, 9, 143, 255)[i // 4 % 4]]
        )
        maps = rng.bytes(2048)
        for address, value in zip(
            (0xFF40, 0xFF43, 0xFF42, 0xFF4B, 0xFF4A), regs, strict=True
        ):
            bus.buf[address] = value
        bus.buf[0x9800:0xA000] = maps
        cpu.PC, cpu.SP = bus.image.symbols["capture"], k.STACK - 2
        bus.buf[cpu.SP : cpu.SP + 2] = b"\xff\xbf"
        start = cpu.cycles
        while cpu.PC != 0xBFFF:
            cpu.fetch_and_execute()
            assert cpu.cycles - start < 17556 * 4
        features = km.capture(regs + maps) + state.history()
        assert bus.buf[k.QUERY : k.QUERY + 16] == bytes(features[j] for j in columns)
        assert bus.buf[k.RING : k.RING + 256] == ring


def test_split_conflicting_cues_and_congested_context():
    keys = [bytes([i]) * 16 for i in range(30)]
    samples = [(key, i % 8) for i, key in enumerate(keys)]
    labels = train.split(samples, start=12)
    assert len(labels) > 1
    for i, group in enumerate(labels):
        assert (
            len(train.fit(group, train.SPANS[(11 + i) % 12]))
            <= train.SPANS[(11 + i) % 12]
        )
        assert sum(y >= 8 for y in group.values()) == int(i + 1 < len(labels))
    a, b = keys[:2]
    assert train.split([(a, 0), (b, 1), (a, 2)]) == [{a: 0, b: 9}, {a: 2}]


def test_live_failure_replay(prepared, tmp_path):
    if not shutil.which("blood"):
        pytest.skip("Needs Blood")
    course = train.Course.load()
    # Keep the opening and one complete section. It ends suspended, just
    # before the next chord. No stored readout is available to the refit.
    course.labels = {i: course.labels[i] for i in range(1, 13)}
    course.columns = course.columns[:1]
    course.ends = course.ends[:2]
    expected = course.tape(course.sections())
    # Remove an entire live cue. The Hall of Fame teacher must supply it.
    unseen = bytes.fromhex("2c2c2c2c37502c2c3939392c05050505")
    assert course.labels[1].pop(unseen) == 7
    course.readouts = None
    binary = h.build_blood(tmp_path / "train", "kanto_fork.blood")
    sections, stats = train.train(course, prepared, binary)
    assert stats.novel == 1 and course.labels[1][unseen] == 7
    assert stats.corrections > stats.latch_errors > 0
    assert stats.visits > stats.teacher_matches > 0
    assert course.tape(sections) == expected
    course.save(tmp_path / "refit.npz", sections)
    saved_course = train.Course.load(tmp_path / "refit.npz")
    assert saved_course.tape(saved_course.sections()) == expected


class CommitBus(phase2.Bus):
    def setitem(self, i, value):
        assert k.STATE <= i < k.STACK or i == 0xFFF8
        self.buf[i] = value

    setitem_io_ports = setitem


def test_every_draw_signed_sum_ties_and_counter_wrap(cpu_type):
    from gbxcule.rl.haunted_spec import ACTION_MASKS, sample_action

    q = random_section()
    bus = CommitBus(k.build(q), cpu_type)
    cpu = bus.cpu
    for row in range(km.ROWS):
        seed = (61 + row * 337) & 65535
        logits = q.logits[row]
        if row == 0:
            # All eight noisy scores tie.
            logits = (-train.noise(seed)).astype("i1")
        bus.buf[k.LOGITS : k.LOGITS + 8] = logits.tobytes()
        bus.buf[k.SEED : k.SEED + 2] = seed.to_bytes(2, "little")
        bus.buf[k.COMMITS : k.COMMITS + 2] = b"\xff\xff"
        bus.buf[k.HEAD] = 248
        bus.buf[k.NEW_CODE : k.NEW_CODE + 2] = b"\xcd\xab"
        bus.buf[k.QUERY : k.QUERY + 16] = q.keys[row].tobytes()
        action, end = sample_action(logits, seed, km.SCALE)
        if row == 0:
            assert action == 0
        cpu.PC, cpu.SP = bus.image.symbols["commit"], k.STACK - 2
        bus.buf[cpu.SP : cpu.SP + 2] = b"\xff\xbf"
        count = 0
        start = cpu.cycles
        while cpu.PC != 0xBFFF:
            if bus.image.symbols["next_draw"] == cpu.PC:
                seed ^= (seed << 7) & 65535
                seed ^= seed >> 9
                seed ^= (seed << 8) & 65535
                assert seed == (cpu.B << 8) | cpu.C
                count += 1
            cpu.fetch_and_execute()
            assert cpu.cycles - start < 17556 * 4
        assert count == 8 and seed == end
        assert bus.buf[k.CODE : k.CODE + 6] == b"\xcd\xab" + end.to_bytes(
            2, "little"
        ) + bytes(2)
        assert bus.buf[k.HEAD] == 0 and bus.buf[0xFFF8] == ACTION_MASKS[action]
        assert (
            bus.buf[k.RING + 248 : k.RING + 256]
            == bytes([action]) + q.keys[row, :7].tobytes()
        )
