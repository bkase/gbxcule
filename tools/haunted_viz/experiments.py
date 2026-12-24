"""Source-linked measurements from the lab notebooks and incremental JSONL."""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

Row = dict[str, Any]
SERIES = {
    "HAUNTED_CARTRIDGE": "H1",
    "HAUNTED_RL": "H2",
    "HAUNTED_SCALING": "H3",
    "HAUNTED_COLDBOOT": "H4",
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


def load(root: Path, experiments: Path) -> list[Row]:
    rows = [row for file in sorted(root.glob("*.md")) for row in notebook(file)]
    rows.sort(key=lambda r: ("Evidence" not in r["values"], r["group"]))
    return logs(experiments) + rows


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
    speed["emulation"] = next(
        number(r["Final FPS"])
        for r in table("PTX", "Final FPS")
        if r["Case"] == "Fresh 32K"
    )
    return dict(alias=alias, speed=speed)
