"""Source-linked measurements from the lab notebooks and incremental JSONL."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

from tools.haunted_viz.hof import LEDGER, W2, WAVE

WAVE2 = Path("tools/haunted_wave2/experiments.jsonl")
NEURAL_ARCH = Path("tools/haunted_neural/experiments.jsonl")
NEURAL_RL = Path("tools/haunted_neural_rl/experiments.jsonl")
SOURCES = {
    "Wave 1": WAVE / "experiments.jsonl",
    "Wave 2": WAVE2,
    "W2": W2,
    "HoF": LEDGER,
    "Neural Arch": NEURAL_ARCH,
    "Neural RL": NEURAL_RL,
}
Row = dict[str, Any]
SERIES = {
    "HAUNTED_CARTRIDGE": "H1",
    "HAUNTED_RL": "H2",
    "HAUNTED_SCALING": "H3",
    "HAUNTED_COLDBOOT": "H4",
    "HAUNTED_EXPERIMENTS": "Wave 1 notes",
    "HAUNTED_WAVE2": "Wave 2 notes",
    "HAUNTED_ARCH_LAB": "W2 notes",
    "HAUNTED_HOF": "HoF notes",
    "NEURAL_HOPFIELD_LAB": "Neural Arch notes",
    "NEURAL_COMPACT_ARCH": "Neural Compact notes",
    "NEURAL_RL_LAB": "Neural RL notes",
    "CUDA_LIVE": "PTX",
    "NO_PYTORCH": "Native PPO",
    "KANTO": "Kanto",
    "PPO": "PPO",
    "README": "Blood",
}
# Omit schemas, personnel, file indexes and the explicitly projected capacity table.
SKIP = (
    "CPU address",
    "Tensor",
    "Worker",
    "Output",
    "Timing",
    "Signal",
    "Local file",
    "d / f",
)
# Narrative results that do not appear in a Markdown table. Keep the source
# sentence alongside the interpretation so changes are auditable.
FINDINGS = {
    "H1": [
        ("denser `s1/hard-0060`", "Dense S1 · driver budget", "Failed"),
        ("The sparse policy delivered", "Sparse Parcel · PyBoy / Blood", "Worked"),
    ],
    "H2": [
        ("The compiled S2 delivered", "S2 · unseen physical overrides", "Mixed"),
        ("There were no battle wins", "S4 · Forest combat", "Failed"),
    ],
    "H3": [
        ("earned Boulder and continued", "Continuous teacher · Route 3", "Mixed"),
        ("Moving the start changes", "Misty · starting conditions", "Measured"),
    ],
    "H4": [
        ("All 12 runs passed", "Two emulators × two profiles × three fills", "Worked"),
        ("28 delivered within", "Shifted takeovers · 32 schedules", "Mixed"),
        (
            "Three runs kept making decisions",
            "Party screen and north Viridian",
            "Failed",
        ),
        ("The teacher finished", "Teacher collection · 96 episodes", "Mixed"),
    ],
    "Kanto": [
        (
            "One frozen recurrent policy earned all eight",
            "One frozen history · Lab start",
            "Worked",
        ),
        ("unbranched training lanes each", "Unbranched training · badges", "Failed"),
    ],
    "Native PPO": [
        ("The timing data alone cannot", "Mixed-map repeatability", "Mixed")
    ],
    "PTX": [("Three changes first tested", "CUDA intrinsics · PPO", "Worked")],
}


def plain(text: str) -> str:
    return re.sub(
        r"\[([^\]]+)\]\([^)]+\)", r"\1", text.replace("**", "").replace("`", "")
    ).strip()


def cells(text: str) -> list[str]:
    return [plain(v) for v in text.strip().strip("|").split("|")]


def verdict(fields: Row) -> str:
    """Use explicit outcomes only. An unlabelled measurement stays neutral."""
    if "Throughput change" in fields:
        values = [
            float(v) for v in re.findall(r"([+-]?[\d.]+)%", fields["Throughput change"])
        ]
        if values:
            if max(values) < 0:
                return "Failed"
            return "Worked" if min(values) > 0 else "Mixed"
    for metric in (
        "Badge 1",
        "Boulder",
        "Cascade Badge",
        "Physical overrides",
        "Sticky plus hijacks",
        "Delivery",
    ):
        value = fields.get(metric)
        if value is None:
            continue
        if metric == "Boulder":
            value = f"{value}/32"
        match = re.match(r"([\d,]+)/([\d,]+)", str(value))
        if match:
            wins, total = (int(s.replace(",", "")) for s in match.groups())
            return "Failed" if not wins else "Worked" if wins == total else "Mixed"
    return "Measured"


def notebook(path: Path) -> list[Row]:
    group = SERIES.get(path.stem, path.stem)
    rows = []
    lines = path.read_text().splitlines()
    section = path.stem
    headers = []
    code = False
    found = set()
    for n, line in enumerate(lines, 1):
        if line.startswith("```"):
            code = not code
        if code:
            continue
        if line.startswith("#"):
            section = plain(line.lstrip("#"))
        for needle, name, outcome in FINDINGS.get(group, []):
            if needle in line and needle not in found:
                found.add(needle)
                sentence = next(
                    s for s in re.split(r"(?<!Mt\.)(?<=\.) +", line) if needle in s
                )
                rows.append(
                    dict(
                        group=group,
                        section=section,
                        name=name,
                        status=outcome,
                        values={"Evidence": plain(sentence)},
                        source=f"{path}:{n}",
                    )
                )
        if not line.startswith("|"):
            headers = []
        elif n < len(lines) and re.match(r"^\|\s*:?-{3,}", lines[n]):
            headers = cells(line)
        elif (
            headers
            and not headers[0].startswith(SKIP)
            and not re.match(r"^\|\s*:?-{3,}", line)
        ):
            values = dict(zip(headers, cells(line), strict=True))
            status = verdict(values)
            if group == "H4" and "Frames" in values:
                status = "Worked"
            rows.append(
                dict(
                    group=group,
                    section=section,
                    name=values[headers[0]],
                    values=values,
                    status=status,
                    source=f"{path}:{n}",
                )
            )
    return rows


def scalar_fields(row: Row, prefix: str = "") -> Row:
    values = {}
    for key, v in row.items():
        if isinstance(v, dict):
            values.update(scalar_fields(v, prefix + key + "."))
        elif (
            v is None
            or isinstance(v, str | bool | int)
            or isinstance(v, float)
            and math.isfinite(v)
        ):
            values[prefix + key] = v
    return values


def logs(root: Path) -> list[Row]:
    """Accept standard run metrics and tools/eval_haunted_rom.py seed records."""
    rows = []
    for path in sorted(root.glob("*.jsonl")):
        content = path.read_text().splitlines(keepends=True)
        for n, line in enumerate(content, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if n == len(content) and not line.endswith("\n"):
                    warnings.warn(f"Skipping incomplete line {path}:{n}", stacklevel=2)
                    continue
                raise ValueError(f"Invalid JSON in {path}:{n}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected object in {path}:{n}")
            data = scalar_fields(record)
            name = data.get("name", data.get("experiment", data.get("run", path.stem)))
            status = str(data.get("status", "")).lower()
            if status in ("worked", "pass", "passed", "success", "solved", "ok"):
                result = "Worked"
            elif status in ("failed", "fail", "error", "timeout"):
                result = "Failed"
            elif status in ("mixed", "partial"):
                result = "Mixed"
            elif isinstance(data.get("success"), bool):
                result = "Worked" if data["success"] else "Failed"
            elif "delivery" in data and data.get("goal", "parcel") == "parcel":
                result = "Worked" if data["delivery"] is not None else "Failed"
            else:
                result = "Measured"
            rows.append(
                dict(
                    group=str(data.get("wave", "Live")),
                    name=str(name),
                    section=path.stem,
                    status=result,
                    source=f"{path}:{n}",
                    values=data,
                    live=True,
                )
            )
    return rows


def measurements() -> list[Row]:
    """Retain entire source objects, including vectors, interventions and nulls."""
    rows = []
    for group, path in SOURCES.items():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            r = json.loads(line)
            kind = r.get("kind")
            result = "Measured"
            summary = r.get("reason") or r.get("note") or r.get("hypothesis")
            if group == "Wave 1":
                name = r["name"]
                if r.get("trace"):
                    kind = "GPU rollout"
                elif r.get("rom"):
                    kind = "Cartridge"
                else:
                    kind = "Fit or diagnostic"
                if r.get("status") in ("failed", "invalid"):
                    result = "Failed"
                elif r.get("status") == "partial":
                    result = "Mixed"
                elif r.get("mode") == "s4":
                    groups = [
                        a for cohort in r["rates"].values() for a in cohort.values()
                    ]
                    wins = sum(arm["wins"] for arms in groups for arm in arms)
                    trials = sum(map(len, groups)) * r["config"]["trials"]
                    summary = (
                        f"{wins}/{trials} battle wins across starts and noise profiles."
                    )
                    if wins == 0:
                        result = "Failed"
                elif (
                    r.get("rates") and isinstance(r.get("native"), list) and r["native"]
                ):
                    # These counters only include milestones reached by at least
                    # one profile. Recount from individual runs before showing 0.
                    rates = Counter(k for run in r["native"] for k in run["marks"])
                    if rates != r["rates"]:
                        raise ValueError(f"Inconsistent rollout counts at {path}:{n}")
                    summary = (
                        f"{len(r['native'])} profiles · "
                        f"{rates['delivery']} deliveries · "
                        f"{rates['brock']} Boulder · "
                        f"{rates['misty']} Cascade"
                    )
            elif group == "Wave 2":
                name = str(r.get("name") or kind or f"wave2-{n}")
                kind = str(kind or "experiment")
                summary = r.get("outcome") or r.get("hypothesis") or summary
                if r.get("status") in ("failed", "invalid"):
                    result = "Failed"
                elif r.get("status") == "partial":
                    result = "Mixed"
            elif group in ("Neural Arch", "Neural RL"):
                name = str(
                    r.get("name")
                    or " · ".join(
                        str(r[k])
                        for k in ("model", "backend", "start", "kind")
                        if k in r
                    )
                    or kind
                    or f"{group.lower().replace(' ', '_')}-{n}"
                )
                kind = str(kind or "experiment")
                summary = r.get("outcome") or r.get("hypothesis") or summary
                if r.get("status") in ("failed", "invalid"):
                    result = "Failed"
                elif r.get("status") == "partial":
                    result = "Mixed"
                elif r.get("hall_of_fame") or r.get("hof_frame"):
                    result = "Worked"
            elif group == "W2":
                cpu = r["backend"]
                if kind == "scale":
                    name = f"{r['variant']} · {r['experts']} experts · {cpu}"
                    summary = (
                        f"{r['banks']} banks · "
                        f"{r['active_m']['mean']:,.2f} mean active M"
                    )
                else:
                    pad = (
                        "repeat"
                        if r.get("repeat")
                        else "fixed"
                        if r["sabotage"]
                        else "clean"
                    )
                    name = f"{r['variant']} · {r['start']} · {cpu} · {pad}"
                    badges = ", ".join(r["badge_frames"]) or "none"
                    summary = f"New badges · {badges}. Final map {r['final_map']}."
                    if kind == "gym_restart":
                        result = (
                            "Worked" if r["start"] in r["badge_frames"] else "Failed"
                        )
            else:
                name = (
                    " · ".join(
                        str(r[k])
                        for k in ("trial", "backend", "mode", "sram")
                        if k in r
                    )
                    or kind
                )
                if kind in ("cold", "candidate_run"):
                    result = "Worked" if r["success"] else "Failed"
                    summary = (
                        f"Hall of Fame · frame {r['hall_frame']:,} · "
                        f"{r['hijacks']} holds resumed"
                        if r["success"]
                        else f"Stopped at map {r['final_map']} without a first team."
                    )
                if kind == "checkpoint":
                    summary = f"{len(r['badges'])} badge frames recorded"
            rows.append(
                dict(
                    group=group,
                    section=kind,
                    name=name,
                    status=result,
                    summary=summary,
                    source=f"{path}:{n}",
                    values=r,
                    tracked=True,
                )
            )
    return rows


def load(root: Path, experiments: Path) -> list[Row]:
    rows = [row for file in sorted(root.glob("*.md")) for row in notebook(file)]
    rows.sort(key=lambda r: ("Evidence" not in r["values"], r["group"]))
    return logs(experiments) + measurements() + rows


def number(value: str) -> int:
    return int(value.replace(",", "").rstrip("†"))


def chart_data(rows: list[Row], readme: Path) -> Row:
    def table(group: str, key: str):
        return [
            row["values"]
            for row in rows
            if row["group"] == group and key in row["values"] and not row.get("live")
        ]

    vision = table("H3", "Screen errors")
    alias = [
        next(
            number(row["Screen errors"])
            for row in vision
            if row["Key available to the actor"].startswith(name)
        )
        for name in ("OBS_V1 as", "V2c, HUD", "V2c plus slow bands or")
    ]
    native = table("Native PPO", "Native SPS")
    speed = {}
    for workload in ("fresh", "diverged"):
        speed[workload] = [
            [
                number(r[k])
                for k in (
                    "Lanes",
                    "PyTorch SPS",
                    "Native SPS",
                    "PyTorch FPS",
                    "Native FPS",
                )
            ]
            for r in native
            if r["Start"] == workload
        ]
    speed["historical"] = [
        [
            number(r[k])
            for k in ("Envs", "Warp SPS", "Blood SPS", "Warp FPS", "Blood FPS")
        ]
        for r in table("PPO", "Warp SPS")
        if r["Warp SPS"] != "—"
    ]
    speed["tetris"] = []
    for line in readme.read_text().splitlines():
        if line.startswith("|") and (
            "CUDA Warp" in line or "PyBoy + PufferLib" in line
        ):
            name, sps, lanes = cells(line)
            speed["tetris"].append([name, number(sps), number(lanes)])
    fresh = next(r for r in table("PTX", "Final FPS") if r["Case"] == "Fresh 32K")
    speed["emulation"] = number(fresh["Final FPS"])
    speed["emulation_sps"] = number(fresh["Final SPS"])
    return dict(alias=alias, speed=speed)
