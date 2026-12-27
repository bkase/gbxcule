"""Capture the CPU reference outside flock, then lock each CUDA suite separately."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

if __package__ in (None, "", "alphaglitch"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.reference import capture
from tools.alphaglitch.verify_pyboy import FIELDS, control_script

CUT_HASH = "67f8bd6b57b068941b1e7e4a4bb9cd138a9a3b2c7d08969bb7123f2df4f4a8a6"
FINAL_HASH = "6a88fb5c6ad86ce4fe083dffc6a1ddca6b50507331d5d073ec7c8460e3c48364"


def check_summary(gpu: Engine, env=0):
    """Independent direct-bus oracle for the GPU reductions and field layout."""
    bus = gpu.read_bus(env).tobytes()
    t = gpu.telemetry()[env]
    for field, addr in FIELDS.items():
        assert t[field] == bus[addr], (field, t[field], bus[addr])
    bits = sum(x.bit_count() for x in bus[0xD747:0xD887])
    assert bits == t["event_bits_set"]
    h = 0xCBF29CE484222325
    for b in bus[0xCC00:0xCC40] + bus[0xD000:0xD887]:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    assert h == t["wram_hash"]
    return bus


BRANCHES = [
    [(16, 16), (0, 80)],  # walk right
    [(15, 60), (0, 36)],  # A+B+Select+Start, software reset
    [(8, 5), (0, 12), (128, 5), (0, 74)],  # START, Down
]
REFERENCE = Path("target/alphaglitch/reference/control.npz")


def capture_control():
    capture(REFERENCE, control_script())
    for i, branch in enumerate(BRANCHES):
        script = control_script()
        script["events"].extend(branch)
        capture(REFERENCE.with_name(f"branch-{i}.npz"), script)
    print("PASS independent CPU control and branch replays")


def check_parity() -> bytes:
    """Compare both boots frame by frame, including all shortened LCD ticks."""
    cut = []
    with np.load(REFERENCE) as cpu, Engine(3, pool_size=3) as gpu:
        batteries = cpu["carts"]
        report = json.loads(str(cpu["report"]))
        labels = {(r["boot"], r["frame"]): r["label"] for r in report["milestones"]}
        for row in cpu["registers"]:
            boot, frame, mask = (int(row[k]) for k in ("boot", "frame", "mask"))
            label = labels.get((boot, frame))
            if frame:
                gpu.step_frames(mask)
            elif boot:
                gpu.power_cycle()
                assert np.array_equal(gpu.read_cart(), batteries[boot - 1])
            t = gpu.telemetry()[0]
            assert t["trapped"] == 0
            for key in row.dtype.names:
                if key not in ("boot", "mask"):
                    assert t[key] == row[key], (boot, frame, key, t[key], row[key])
            if boot == 0 and frame in (4264, 4265):
                gpu.snapshot_to_pool([0], [len(cut)])
                cut.append(int(t["cycles"]))
            if label is None:
                continue
            actual = check_summary(gpu)
            reference = cpu[f"bus_{boot}_{frame}"].tobytes()
            if actual != reference:
                bad = next(i for i in range(65536) if actual[i] != reference[i])
                raise AssertionError(
                    f"boot={boot} frame={frame} bus[{bad:#06x}] "
                    f"CUDA={actual[bad]:#04x} PyBoy={reference[bad]:#04x}"
                )
            if label == "bedroom":
                assert (t["cur_map"], t["x"], t["y"], t["party_count"]) == (38, 3, 6, 0)
                assert t["pc_region_mask"] == 3 and t["non_rom_instrs"] == 0
            if label == "save-interrupt":
                assert frame == 4265 and t["cycles"] == 299047300
            if label == "expanded-party":
                assert (t["cur_map"], t["x"], t["y"], t["party_count"]) == (
                    38,
                    3,
                    6,
                    255,
                )
                assert frame == 900 and t["cycles"] == 62984968
            print(
                f"  {boot}:{frame:4d} {label:18} {t['cycles']:9d} T "
                f"PC={t['pc']:04x} map={t['cur_map']:02x} "
                f"({t['x']},{t['y']}) party={t['party_count']}"
            )
            if label in ("save-interrupt", "expanded-party"):
                data = batteries[boot].tobytes()
                assert gpu.read_cart().tobytes() == data, f"boot {boot} SRAM mismatch"
                assert sha256(data).hexdigest() == (CUT_HASH, FINAL_HASH)[boot]
                assert data[0x2F2C] == 255 and data[0x3523] == (
                    ~sum(data[0x2598:0x3523]) & 255
                )

        gpu.snapshot_to_pool([0], [2])
        gpu.fork([1] * gpu.count)
        expected = gpu.read_state()
        gpu.fork([0] * gpu.count)
        for duration in (1, cut[1] - cut[0] - 2, 1):
            gpu.step_cycles(0, duration)
        assert gpu.read_state() == expected
        check_branches(gpu)
    assert report["frames"] == 5165 and len(batteries) == 2
    print(
        f"PASS PyBoy 2.6.1, 5165 frames, two frame-zero states, zero tolerance, "
        f"{len(report['milestones'])} full bus checks and both battery images"
    )
    return batteries[0].tobytes()


def check_branches(gpu: Engine):
    """Compare one divergent batch to three complete, independent replays."""
    masks = [[m for m, n in run for _ in range(n)] for run in BRANCHES]
    gpu.fork([2] * len(BRANCHES))
    gpu.step_frames(np.array(masks, dtype=np.uint8).T)
    t = gpu.telemetry()
    assert len(set(t["wram_hash"])) == len(BRANCHES)
    assert t["x"][0] == 4 and t["cur_map"][1] == 0
    for i in range(len(BRANCHES)):
        with np.load(REFERENCE.with_name(f"branch-{i}.npz")) as cpu:
            row = cpu["registers"][-1]
            assert row["boot"] == 1 and row["frame"] == t["frame"][i] == 996
            for key in row.dtype.names:
                if key not in ("boot", "mask"):
                    assert t[key][i] == row[key], (i, key, t[key][i], row[key])
            assert check_summary(gpu, i) == cpu["bus_1_996"].tobytes()
            assert np.array_equal(gpu.read_cart(i), cpu["carts"][1])
    print("PASS 96-frame forked movement, soft reset and menu branches")


def micro_rom(code: bytes) -> dict:
    """Tiny self-contained MBC3 test cartridge. The first program PC is 0150."""
    rom = bytearray(32768)
    rom[0x100:0x103] = bytes.fromhex("c3 50 01")
    rom[0x147], rom[0x149] = 0x13, 3
    rom[0x150 : 0x150 + len(code)] = code
    rom[0x4000:0x4003] = bytes.fromhex("c3 00 80")
    boot = bytearray(256)
    boot[:6] = bytes.fromhex("31 fe ff c3 fc 00")
    boot[252:] = bytes.fromhex("3e 01 e0 50")
    return {"rom": bytes(rom), "boot": bytes(boot)}


def store(address, value):
    return bytes([0x3E, value, 0xEA, address & 255, address >> 8])


def check_matrix():
    # Select each row, neither, then both. Read JOYP through actual LDH.
    program = (
        b"".join(
            bytes([0x3E, row, 0xE0, 0, 0xF0, 0, 0xEA, i, 0xC0])
            for i, row in enumerate((0x10, 0x20, 0x30, 0))
        )
        + b"\x76"
    )
    with Engine(256, **micro_rom(program)) as gpu:
        gpu.step_cycles(np.arange(256, dtype=np.uint8), 260)
        for mask in range(256):
            keys, pad = mask & 15, mask >> 4
            expected = bytes([0xCF ^ keys, 0xCF ^ pad, 0xCF, 0xCF ^ (pad | keys)])
            assert gpu.read_bus(mask)[0xC000:0xC004].tobytes() == expected, mask
    print("PASS 256 joypad masks, all four row selections")


def check_regions():
    # Generate jumps across every bus region including a fetch in the DMA
    # exclusion. The two echo targets use disjoint underlying WRAM offsets.
    program = store(0, 10) + store(0xD747, 0xA1) + store(0xD886, 0xFF)
    targets = [0x8000, 0xA000, 0xC000, 0xE010, 0xFE00, 0xFF80, 0xFF8B]
    for src, dst in zip(targets[:-1], targets[1:], strict=True):
        program += (
            store(src, 0xC3) + store(src + 1, dst & 255) + store(src + 2, dst >> 8)
        )
    program += store(0xFF8B, 0) + store(0xFF8C, 0xD3) + bytes.fromhex("c3 00 40")
    with Engine(pool_size=1, **micro_rom(program)) as gpu:
        gpu.step_frames()
        t = gpu.telemetry()[0]
        assert t["pc_region_mask"] == 255 and t["first_non_rom_pc"] == 0x8000
        assert t["first_non_rom_frame"] == 0 and t["non_rom_instrs"] == 6
        assert t["trapped"] and t["trap_opcode"] == 0xD3 and t["pc"] == 0xFF8C
        assert t["sp_min"] == t["sp_max"] == 0xFFFE
        assert t["event_bits_set"] == 11
        check_summary(gpu)
        trapped = gpu.read_state()
        gpu.snapshot_to_pool([0], [0])
        gpu.reset_cold()
        assert not gpu.telemetry()[0]["trapped"]
        gpu.fork([0])
        assert gpu.read_state() == trapped
    print("PASS all PC regions, DMA exclusion, trap, stack and WRAM summaries")


def check_pool_and_cycles():
    # Cover both LCD transitions, the boot ROM handoff and HALT to VBlank.
    with Engine(5, 8) as gpu:
        gpu.step_frames(0x46, 200)
        target = gpu.read_state(0)
        total = int(gpu.telemetry()[0]["cycles"])
        assert total == 13925076
        gpu.reset_cold()
        elapsed = 0
        for end in [
            1,
            4,
            11,
            13,
            70223,
            70224,
            297909,
            297912,
            4577555,
            5498192,
            total,
        ]:
            gpu.step_cycles(0x46, end - elapsed)
            assert np.all(gpu.telemetry()["cycles"] == end)
            elapsed = end
        assert gpu.read_state() == target

        data = np.random.default_rng(27).integers(256, size=(5, 32768), dtype=np.uint8)
        gpu.reset_cold(cart=data)
        gpu.step_cycles([1, 2, 4, 8, 0x46], 7)
        parents = [gpu.read_state(i) for i in range(5)]
        gpu.snapshot_to_pool([3, 0, 1], [7, 2, 4])
        gpu.step_frames(0, 2)
        gpu.fork([2, 7, 4, 7, 2])
        assert [gpu.read_state(i) for i in range(5)] == [
            parents[i] for i in [0, 3, 1, 3, 0]
        ]
        gpu.restore_from_pool([7, 2], [0, 3])
        assert gpu.read_state(0) == parents[3] and gpu.read_state(3) == parents[0]
        gpu.power_cycle([True, False, False, True, False])
        assert gpu.read_state(1) == parents[3] and gpu.read_state(4) == parents[0]
        assert np.array_equal(gpu.read_cart(0), data[3])
        assert np.array_equal(gpu.read_cart(3), data[0])
        gpu.reset_cold([1], data[3])
        assert gpu.read_state(1) == gpu.read_state(0)
        gpu.reset_cold([0])
        assert not gpu.read_cart(0).any()
        for bad in (
            lambda: gpu.fork([7, 7, 7, 7, 5]),
            lambda: gpu.restore_from_pool([7, 4], [2, 2]),
        ):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("Invalid pool operation succeeded")

    # Cut a battery store one T-cycle before retirement, then fork the
    # unretired instruction. Only completing it may modify battery RAM.
    code = store(0, 10) + store(0xA000, 0x5A) + b"\x76"
    with Engine(2, 1, **micro_rom(code)) as gpu:
        gpu.step_cycles(0, 64 + 48 - 1)
        assert gpu.read_cart()[0] == 0
        gpu.snapshot_to_pool([0], [0])
        gpu.power_cycle([1])
        gpu.step_cycles(0, 1)
        assert gpu.read_cart(0)[0] == 0x5A and gpu.read_cart(1)[0] == 0
        gpu.restore_from_pool([0], [1])
        gpu.step_frames(0)
        assert gpu.read_state(0) == gpu.read_state(1)
    print("PASS exact T-cycle cuts, in-flight fork, restore and selective reset")


def check_interrupts():
    code = store(0xFFFF, 16) + b"\x76" + store(0xC123, 55) + b"\x76"
    with Engine(2, **micro_rom(code)) as gpu:
        gpu.step_cycles(0, 128)  # mid-HALT with joypad IRQ enabled and IME clear
        gpu.step_cycles([4, 0], 36)
        assert gpu.read_bus(0)[0xC123] == 55 and gpu.read_bus(1)[0xC123] == 0
    code = store(0xFF06, 68) + store(0xFF05, 255) + store(0xFF07, 5) + b"\x76"
    with Engine(**micro_rom(code)) as gpu:
        gpu.step_cycles(0, 143)
        assert gpu.read_bus()[0xFF05] == 255
        gpu.step_cycles(0, 1)
        bus = gpu.read_bus()
        assert bus[0xFF05] == 68 and bus[0xFF0F] == 4
    print("PASS sub-frame HALT wakeup and timer overflow")


def check_journal():
    code = store(0, 10) + store(0xA000, 90) + store(0xC123, 33) + b"\x76"
    with Engine(5, **micro_rom(code)) as gpu:
        (trace,) = gpu.journal(1, 0, 2)
        assert trace[0].tolist() == (112, 0, 0, 0, 90)
        assert trace["address"].tolist() == [0, 65535, 65535]
        gpu.play(0, [0, 111, 112], cycles=True)
        assert [gpu.read_cart(i)[0] for i in range(3)] == [90, 0, 90]
        gpu.play(np.zeros((2, 5), np.uint8), [0, 2, 2, 2, 0])
        assert all(gpu.read_state(i) == gpu.read_state() for i in (1, 2, 3))
        assert gpu.telemetry()["frame"].tolist() == [2, 2, 2, 2, 0]
        assert gpu.peek_wram([0xC123, 0xDFFF]).tolist() == [[33, 0]] * 4 + [[0, 0]]
        assert trace[-1]["cycles"] == gpu.telemetry()[0]["cycles"]
    print("PASS logged stores, per-lane cut times, tick boundaries and WRAM gather")


def benchmark(sram: bytes):
    """Real post-continue gameplay, including host mask upload and CUDA sync."""
    assert sha256(sram).hexdigest() == CUT_HASH
    slots, frames = 4096, 32
    print("envs     device MiB    fork ms      mixed FPS    idle FPS   WRAM hashes")
    for n in (4096, 16384, 32768):
        rng = np.random.default_rng(1234)
        with Engine(n, slots) as gpu:
            gpu.reset_cold(cart=sram)
            # Play the same 900 post-power-cycle frames. Limit scratch to
            # 60 input rows so it fits in the telemetry readback allocation.
            mash = np.array(([1] * 4 + [0] * 6) * 6, dtype=np.uint8)
            startup = np.broadcast_to(mash[:, None], (60, n)).copy()
            for _ in range(15):
                gpu.step_frames(startup)
            t = gpu.telemetry()
            for key, value in dict(
                cycles=62984968, pc=0x4B25, frame=900, party_count=255, cur_map=38
            ).items():
                assert np.all(t[key] == value), key
            archive = np.arange(slots, dtype=np.uint32)
            gpu.snapshot_to_pool(archive, archive)
            parents = rng.integers(slots, size=n, dtype=np.uint32)
            choices = np.array([0, 1, 2, 8, 16, 32, 64, 128], dtype=np.uint8)
            inputs = np.repeat(rng.choice(choices, size=(frames // 8, n)), 8, axis=0)
            forks, idle, mixed = [], [], []
            for _ in range(3):
                start = perf_counter()
                gpu.fork(parents)
                forks.append(perf_counter() - start)
                start = perf_counter()
                gpu.step_frames(0, frames)
                idle.append(perf_counter() - start)
                gpu.fork(parents)
                start = perf_counter()
                gpu.step_frames(inputs)
                mixed.append(perf_counter() - start)
                t = gpu.telemetry()
                assert np.all(t["frame"] == 900 + frames) and not t["trapped"].any()
            distinct = len(np.unique(t["wram_hash"]))
            assert distinct > 1
            print(
                f"{n:5} {gpu.device_bytes / 2**20:13.2f} "
                f"{1000 * median(forks):10.2f} {n * frames / median(mixed):14,.0f} "
                f"{n * frames / median(idle):12,.0f} {distinct:8}"
            )
            if n == 32768:
                print(f"PASS {gpu.state_bytes} bytes per machine, {slots} pool slots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("reference", "all", "parity", "unit", "benchmark"),
        default="all",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run tests with Python assertions enabled")
    if args.suite == "reference":
        capture_control()
        return
    if args.suite != "unit" and not REFERENCE.is_file():
        parser.error(
            "First run --suite reference with CUDA_VISIBLE_DEVICES='' outside flock"
        )
    sram = None
    if args.suite in ("all", "unit"):
        check_matrix()
        check_regions()
        check_pool_and_cycles()
        check_interrupts()
        check_journal()
    if args.suite in ("all", "parity"):
        sram = check_parity()
    if args.suite in ("all", "benchmark"):
        if sram is None:
            with np.load(REFERENCE) as cpu:
                sram = cpu["carts"][0].tobytes()
        benchmark(sram)


if __name__ == "__main__":
    main()
