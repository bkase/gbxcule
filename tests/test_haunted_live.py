"""CPU-only verification of the retail MBC3 parcel policy."""

import hashlib
import importlib.util
import io
import shutil
import sys
import types
from binascii import crc_hqx
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyboy
import pytest

from gbxcule.rl.haunted_spec import extract_obs
from tools.haunted_live import harness as h
from tools.haunted_live import model
from tools.haunted_live import sm83 as hw
from tools.haunted_live import tas_load as tas


@pytest.fixture(scope="module")
def net():
    return model.train()


@pytest.fixture(scope="module")
def image(net):
    return hw.build(net)


@pytest.fixture(scope="module")
def mart():
    if not h.ROM.exists():
        pytest.skip("Needs local US Red")
    h.retail()
    return h.MART.read_bytes()


@pytest.fixture(scope="module")
def saved(mart):
    return h.with_retail_save(mart)


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    if not shutil.which("blood"):
        pytest.skip("Needs the Blood compiler")
    return h.build_blood(tmp_path_factory.mktemp("live"))


@pytest.fixture(params=("pyboy", "blood"))
def play(request):
    if request.param == "pyboy":
        return h.pyboy
    runner = request.getfixturevalue("runner")

    def blood(state, masks):
        return h.blood(state, masks, runner)

    return blood


def test_sparse_image_and_reproduction(net, image, saved):
    rom = h.retail()
    assert hashlib.sha256(rom).hexdigest() == (
        "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
    )
    assert rom[0x147:0x14A] == bytes.fromhex("13 05 03")
    assert image == hw.build(model.train())
    assert len(net.serialize()) == 1936
    assert hashlib.sha256(net.serialize()).hexdigest() == (
        "2691ba153567376f28e698d145d60c3369b3f2acac393ff879ec6587d975d948"
    )
    assert hw.RELAY + len(image.relay) <= 0xDF00
    assert len(image.dma) == 10
    installed = h.install(saved, image)
    assert len(installed) == len(saved)
    before, after = h.battery(saved), h.battery(installed)
    assert h.valid_save(before) and h.valid_save(after)
    mask = bytearray(32768)
    sections = {}
    for seg in image.sram:
        span = slice(seg.offset, seg.offset + len(seg.data))
        assert not any(mask[span])
        mask[span] = bytes([1]) * len(seg.data)
        assert after[span] == seg.data
        sections[seg.bank, seg.address] = seg.data
    # Independent bounds include the three sprite buffers, padding, Hall
    # of Fame, main save, and six PC boxes with all checksums per bank.
    for lo, hi in ((0, 0x1858), (0x2598, 0x3524), (0x4000, 0x5A53), (0x6000, 0x7A53)):
        assert not any(mask[lo:hi])
        assert after[lo:hi] == before[lo:hi]
    assert b"".join(sections[1, i] for i in (0xA000, 0xB524, 0xA500)) == net.serialize()
    kernel = sections[1, 0xB800]
    assert len(kernel) == 277
    assert hashlib.sha256(kernel).hexdigest() == (
        "85106da0bebe553a4a01fa7ca30b563954037a1a31f907707a3ea36bd4309030"
    )
    assert 0xB915 + len(sections[1, 0xB915]) <= 0xBF80
    assert not any(mask[0x3F80:0x3FC0])  # private stack is initially untouched
    for bank in range(4):
        data = sections[bank, 0xBFC0]
        assert len(data) == 64 and data == sections[0, 0xBFC0][:-1] + bytes([bank])
    with pytest.raises(ValueError, match="occupied"):
        hw.Segment(1, 0xA597, b"xx")
    with pytest.raises(ValueError, match="stock DMA"):
        h.install(installed, image)


@pytest.fixture(scope="module")
def cpu_type():
    # The wheel's Cython CPU requires a compiled motherboard. Load the same
    # distribution's Python CPU and opcodes in a private package for a bus
    # which checks every read and write (including instruction fetches).
    root = Path(pyboy.__file__).parent / "core"
    package = types.ModuleType("_live_sm83")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    try:
        for name in ("opcodes", "cpu"):
            spec = importlib.util.spec_from_file_location(
                f"{package.__name__}.{name}", root / f"{name}.py"
            )
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            setattr(package, name, module)
            spec.loader.exec_module(module)
        yield package.cpu.CPU
    finally:
        del sys.modules[package.__name__]


class Bus:
    bootrom_enabled = False

    def __init__(self, image, cpu_type):
        self.buf = bytearray(65536)
        self.image = image
        self.cpu = cpu_type(self)
        for seg in image.sram:
            if seg.bank == 1:
                self.buf[seg.address : seg.address + len(seg.data)] = seg.data
        self.buf[0xBFB8:0xBFBA] = b"\xff\xbf"  # RET sentinel
        self.capture = False

    def getitem(self, i):
        if self.capture and (
            0x9800 <= i < 0xA000
            or i in (0xFF40, 0xFF41, 0xFF42, 0xFF43, 0xFF4A, 0xFF4B)
        ):
            return self.buf[i]
        assert 0xA000 <= i < 0xA598 or 0xB524 <= i < 0xC000
        return self.buf[i]

    getitem_io_ports = getitem

    def setitem(self, i, value):
        if self.capture:
            assert hw.QUERY <= i < hw.BEST or hw.SY <= i <= hw.WIN
        else:
            assert hw.BEST <= i < hw.LOGITS + 8
        self.buf[i] = value

    def call(self, name):
        self.capture = name == "capture"
        c = self.cpu
        c.PC, c.SP = self.image.symbols[name], 0xBFB8
        start = c.cycles
        while c.PC != 0xBFFF:
            c.fetch_and_execute()
            assert c.cycles - start < 17556 * 4
        assert c.SP == 0xBFBA
        return (c.cycles - start) // 4

    def infer(self, net, query):
        self.buf[hw.QUERY : hw.BEST] = query
        similarity = (net.keys == np.frombuffer(query, np.uint8)).sum(axis=1)
        costs = [self.call("init")]
        for n in range(10, 81, 10):
            costs.append(self.call("slice"))
            winner = similarity[:n].argmax()
            assert self.buf[hw.NEXT] == n
            assert self.buf[hw.WINNER] == winner
            assert self.buf[hw.BEST] == 1 + similarity[winner]
        costs.append(self.call("head"))
        want = model.forward(net, query)
        assert self.buf[hw.LOGITS : hw.LOGITS + 8] == want.scores
        assert self.buf[hw.ACTION] == want.action
        return costs


def test_kernel_all_training_screens_and_controls(cpu_type, image, net):
    bus = Bus(image, cpu_type)
    queries, _, _ = model.demonstrations()
    assert queries.shape == (532, 16)
    inputs = np.vstack(
        [
            queries,
            net.keys,
            np.zeros((1, 16), np.uint8),
            np.full((1, 16), 255, np.uint8),
            np.random.default_rng(35).integers(0, 256, (128, 16), dtype=np.uint8),
        ]
    )
    times = np.array([bus.infer(net, row.tobytes()) for row in inputs])
    assert times.shape == (742, 10)
    assert np.all(times[:, 0] == 13)
    for costs, bounds in (
        (times[:, 1:9], (1856, 1901)),
        (times[:, -1], (105, 117)),
        (times.sum(axis=1), (14975, 15050)),
    ):
        assert (costs.min(), costs.max()) == bounds


def test_first_maximum_zero_hits_and_last_row(cpu_type):
    keys = np.zeros((80, 16), dtype=np.uint8)
    keys[-1] = 255
    scores = np.full((80, 8), 64, dtype=np.uint8)
    scores[-1] = np.arange(8)
    net = model.Model(keys, scores)
    bus = Bus(hw.build(net), cpu_type)
    for value, expected in ((1, (0, 0, 0)), (0, (0, 16, 0)), (255, (79, 16, 7))):
        bus.infer(net, bytes([value]) * 16)
        assert (
            bus.buf[hw.WINNER],
            bus.buf[hw.BEST] - 1,
            bus.buf[hw.ACTION],
        ) == expected


def test_ppu_only_window_scroll_and_wrap(cpu_type, image):
    bus = Bus(image, cpu_type)
    vram = np.random.default_rng(7).bytes(8192)
    bus.buf[0x9800:0xA000] = vram[6144:]
    for flags in range(8):
        lcdc = 0x81 | ((flags & 1) << 3) | ((flags & 6) << 4)
        for wx, wy in (
            (0, 0),
            (6, 7),
            (7, 8),
            (8, 9),
            (63, 55),
            (126, 136),
            (167, 144),
            (255, 255),
        ):
            regs = lcdc, 255, 248, wx, wy
            for r, value in zip(
                (0xFF40, 0xFF43, 0xFF42, 0xFF4B, 0xFF4A), regs, strict=True
            ):
                bus.buf[r] = value
            bus.call("capture")
            obs = extract_obs(vram, bytes(160), bus.buf[0xFF00:0xFF4C], compact=True)
            expected = obs[list(model.COLUMNS)].tobytes()
            assert model.decode(vram[6144:], *regs) == expected
            assert bus.buf[hw.QUERY : hw.BEST] == expected


def test_dma_source_and_wait(cpu_type, image, mart):
    # The first four bytes dispatch to the relay. Its CALL returns via
    # HRAM only after the INC A / JR NZ loop wraps from $c3 to zero.
    assert image.dma == bytes.fromhex("F5 C3 E2 DE E0 46 3C 20 FD C9")
    assert image.relay[:5] == bytes.fromhex("3E C3 CD 84 FF")

    class DmaBus:
        bootrom_enabled = False

        def getitem(self, i):
            assert 0xFF80 <= i <= 0xFF8B  # including two bytes of CPU prefetch
            return (image.dma + bytes(2))[i - hw.DMA]

        def setitem_io_ports(self, i, value):
            assert (i, value) == (0xFF46, 0xC3)

    cpu = cpu_type(DmaBus())
    cpu.PC, cpu.A = hw.DMA + 4, 0xC3
    cpu.fetch_and_execute()
    start = cpu.cycles
    while cpu.PC != hw.DMA + 9:
        cpu.fetch_and_execute()
        assert cpu.cycles - start < 4 * 256
    assert (cpu.cycles - start) // 4 == 243
    with h.emulator(h.install(mart, image)) as p:
        old = p.memory[0xFE00:0xFEA0]
        p.memory[0xC300:0xC3A0] = bytes(range(160))
        p.tick(1, False, False)
        # The fixture resumes in PrepareOAMData, which finishes writing
        # shadow OAM before the first DMA.
        assert old != p.memory[0xFE00:0xFEA0] == p.memory[0xC300:0xC3A0]


@pytest.mark.parametrize("bank", range(4))
@pytest.mark.parametrize("enabled", [0, 1])
def test_mapper_and_registers_across_real_vblank(bank, enabled, image, saved, runner):
    # Initialize the v15 mapper bytes, then run through capture, all slices,
    # readout and hold. FF80 executes inside Red's unmodified VBlank routine.
    state = bytearray(h.install(saved, image))
    expected = bytes((bank, enabled))
    state[h.SRAM - 3 : h.SRAM - 1] = expected
    with h.emulator(state) as p:
        for i in range(50):
            p.tick(1, False, False)
            buf = io.BytesIO()
            p.save_state(buf)
            assert buf.getvalue()[h.SRAM - 3 : h.SRAM - 1] == expected
            assert p.memory[1, hw.POLLS] == i
    # Blood traps on any AF/BC/DE/HL/SP/IE/IME/ROM/SRAM mismatch at $2054.
    trace = h.blood(state, bytes(50), runner)
    assert trace.timing is not None and trace.timing.callbacks == 49
    assert trace.timing.mapper_states == 1 << (bank + 4 * enabled)
    assert trace.frames[-1].commits == 1
    h.check_integrity(h.battery(state), trace.sram)


@pytest.mark.parametrize("takeover", [36, 44], ids=["inference", "held"])
def test_every_nonzero_pad_mask_wins_next_poll(play, net, image, saved, takeover):
    state = h.install(saved, image)
    trace = play(state, bytes(takeover) + bytes(range(1, 256)) + bytes(18))
    report = h.verify(net, state, trace)
    assert report.overrides == 255
    frames = trace.frames
    before = frames[takeover - 1]
    if takeover == 36:
        assert 0 < before.read(hw.NEXT) < 80
    else:
        assert before.joy == 128
    for mask, frame in enumerate(frames[takeover : takeover + 255], 1):
        assert frame.joy == mask & ~4
        assert frame.commits == before.commits
        assert frame.read(hw.PHASE) == frame.read(hw.NEXT) == 0
    release = takeover + 255
    assert frames[release].read(hw.PHASE) == 1
    assert all(f.joy == 0 for f in frames[release : release + hw.COMMIT])
    assert frames[release + hw.COMMIT].commits == before.commits + 1


def test_disarm_returns_control_to_retail(play, net, image, saved):
    state = h.install(saved, image)
    begin = 45
    end = begin + hw.DISARM_POLLS
    tape = bytes(begin) + bytes([hw.DISARM]) * hw.DISARM_POLLS
    trace = play(state, tape + bytes(40) + bytes([16]) * 8 + bytes(40))
    report = h.verify(net, state, trace)
    assert report.commits == 1 and report.overrides == hw.DISARM_POLLS
    assert trace.frames[begin - 1].joy == 128
    for frame in trace.frames[begin:end]:
        assert frame.joy == 2 and frame.dma == image.dma
    for frame in trace.frames[end:]:
        assert frame.dma == bytes.fromhex("3E C3 E0 46 3E 28 3D 20 FD C9")
        assert frame.gate == 0
        assert frame.private == trace.frames[end].private
        assert frame.joy == frame.mask


@pytest.mark.parametrize("override", [False, True], ids=["neutral", "route1"])
@pytest.mark.parametrize("backed", [False, True], ids=["mart", "checksummed"])
def test_live_delivery(play, net, image, mart, saved, override, backed, monkeypatch):
    # Run the exact Mart snapshot and repeat with a real nonempty battery
    # save. The deviation is a fixed tape, independent of any game state.
    original = saved if backed else mart
    state = h.install(original, image)
    start = 1337
    diversion = bytes([16]) * 10 + bytes([16 | 4]) * 10 + bytes([4]) * 24
    tape = bytearray(14500)
    if override:
        tape[start : start + len(diversion)] = diversion
    with monkeypatch.context() as m:

        def forbidden(*args):
            pytest.fail("host policy called during emulation")

        m.setattr(model, "step", forbidden)
        m.setattr(model, "forward", forbidden)
        trace = play(state, bytes(tape))
    report = h.verify(net, state, trace)
    print(play.__name__, report, trace.timing)
    assert report.delivered and report.maps == (42, 1, 12, 0, 40)
    assert report.encounters >= 1 and all(f.battle != 255 for f in trace.frames)
    assert report.commits == trace.frames[-1].commits > 256
    assert trace.frames[0].parcel and not trace.frames[-1].parcel
    assert bytes(f.mask for f in trace.frames) == tape[: report.frames]
    if trace.timing:
        assert trace.timing.callbacks == report.polls
        assert 0 < trace.timing.max_callback_m < trace.timing.max_irq_m < 17556
    if override:
        assert report.overrides == len(diversion)
        old = trace.frames[start - 1]
        assert old.area == 12 and old.read(hw.PHASE) == hw.COMMIT
        release = start + len(diversion)
        detour = trace.frames[start:release]
        assert all(f.area == 12 and f.commits == old.commits for f in detour)
        assert [f.joy for f in detour] == [16] * 20 + [0] * 24
        fresh = trace.frames[release]
        assert fresh.x == old.x + 2 and fresh.read(hw.PHASE) == 1
        assert fresh.private[:16] != old.private[:16]
        assert trace.frames[release + hw.COMMIT].commits == old.commits + 1
    else:
        assert report.overrides == 0 and not any(tape)
    if backed:
        assert h.valid_save(trace.sram)
    # Even the volatile sprite buffers are back to their original bytes in
    # these runs. Include them in the equality check alongside HoF/save/boxes.
    for bank, spans in enumerate(hw.OCCUPIED):
        for a, b in spans:
            offset = 8192 * bank - 0xA000
            region = slice(offset + a, offset + b)
            assert h.battery(original)[region] == trace.sram[region]
    h.retail()


def test_verifier_rejects_corruption(net, image, saved):
    state = h.install(saved, image)
    trace = h.pyboy(state, bytes(50))
    assert h.verify(net, state, trace).commits == 1
    for addr in (hw.QUERY, hw.WINNER, hw.BEST, hw.LOGITS + 7, hw.ACTION):
        frame = trace.frames[41]
        private = bytearray(frame.private)
        private[addr - hw.QUERY] ^= 1
        bad = list(trace.frames)
        bad[41] = replace(frame, private=bytes(private))
        with pytest.raises(AssertionError, match="decision"):
            h.verify(net, state, replace(trace, frames=bad))
    for addr in (0x598, 0x2598, 0x3523, 0x4000, 0x7A52, 0x7FFF):
        corrupt = bytearray(trace.sram)
        corrupt[addr] ^= 1
        with pytest.raises(ValueError, match="checksum|SRAM change"):
            h.check_integrity(h.battery(state), corrupt)


def test_8f_preparation_is_only_party_and_bag(mart, saved, image):
    before = hashlib.sha256(h.retail()).hexdigest()
    assert tas.prepare(mart, save=h.battery(saved)) == tas.prepare(saved)
    for source in (mart, saved):
        state = tas.prepare(source)
        assert len(state) == len(source)
        w = state[h.WRAM : h.WRAM + 8192]
        assert w[0x1163:0x116E] == bytes.fromhex("05 24 2e 22 18 02 ff 00 24 00 e9")
        for j, (move, pp) in enumerate(
            ((16, 35), (10, 35), (33, 35), (51, 30), (4, 15))
        ):
            mon = w[0x116B + 44 * j : 0x116B + 44 * (j + 1)]
            assert mon[0] == w[0x1164 + j]
            assert (mon[8], mon[29], mon[33]) == (move, pp, 100)
            assert mon[1:3] == mon[34:36] != b"\0\0"
        assert w[0x131D:0x1322] == bytes.fromhex("14 5d 01 46 01")
        assert w[0x1322:0x1346] == tas.BOOT and w[0x1346] == 255
        assert not {0, 0x46, 255}.intersection(tas.BOOT[::2])
        # Account for *every* edited byte, including CPU, mapper and VRAM.
        original = bytearray(state)
        for lo, hi in ((0x1163, 0x12F7), (0x131D, 0x1347)):
            region = slice(h.WRAM + lo, h.WRAM + hi)
            original[region] = source[region]
        assert original == source
        assert w[0x1EE2:0x1F00] == bytes(30)
        assert state[h.HRAM : h.HRAM + 10] == bytes.fromhex(
            "3E C3 E0 46 3E 28 3D 20 FD C9"
        )
        ram = h.battery(state)
        assert ram == h.battery(source)
        assert not any(ram[0x2000:0x2598]) and not any(ram[0x3524:0x4000])
        for seg in image.sram:
            assert not any(ram[seg.offset : seg.offset + len(seg.data)])
    assert hashlib.sha256(h.retail()).hexdigest() == before
    with pytest.raises(ValueError, match="checksum"):
        tas.prepare(mart, save=bytes(32768))
    stale = bytearray(h.battery(saved))
    stale[0x2000] = 1
    with pytest.raises(ValueError, match="empty upload"):
        tas.prepare(mart, save=bytes(stale))


@pytest.fixture
def controller_only(play, monkeypatch):
    def replay(state, tape):
        def forbidden(*args, **kwargs):
            pytest.fail("state installation or host inference during TAS replay")

        with monkeypatch.context() as m:
            m.setattr(h, "install", forbidden)
            for fn in ("decode", "forward", "step", "train"):
                m.setattr(model, fn, forbidden)
            trace = play(state, tape)
        assert bytes(f.mask for f in trace.frames) == tape[: len(trace.frames)]
        return trace

    return replay


def assert_occupied(state, trace, *, sprites=True):
    before = h.battery(state)
    for bank, spans in enumerate(hw.OCCUPIED):
        for lo, hi in spans:
            if not sprites and bank == 0 and lo == 0xA000:
                continue
            base = bank * 8192 - 0xA000
            assert before[base + lo : base + hi] == trace.sram[base + lo : base + hi]
    if h.valid_save(before):
        assert h.valid_save(trace.sram)


def test_8f_exact_image_at_activation(controller_only, saved, image):
    state = tas.prepare(saved)
    stream = tas.stream(image)
    tape = tas.build_tas_tape(image)
    assert len(stream) == 3173 and len(tape) == 3331
    assert stream[-2:] == b"\x93\xa6"
    # Stop on the neutral commit frame. No callback has modified state yet.
    stop = len(tas.MENU) + len(stream) + 1
    trace = controller_only(state, tape[:stop])
    assert bytes(f.joy for f in trace.frames) == tape[:stop]
    assert all(f.dma == hw.STOCK_DMA and f.gate == 0 for f in trace.frames[:-1])
    assert trace.frames[-1].dma == image.dma
    assert trace.wram[0x1EE2:0x1F00] == image.relay + b"\0"
    assert trace.mapper == b"\0\x01"
    print("8F activation", stop, trace.elapsed_m, trace.timing)
    if trace.timing:
        assert trace.timing.callbacks == 0
        assert (trace.timing.uploads, trace.timing.copied) == (1, 39)
        assert 0 < trace.timing.max_receiver_m < 17556 - trace.timing.max_irq_m
    assert (
        sum(len(seg.data) for seg in image.sram) + len(image.relay) + len(image.dma)
        == 2912
    )
    for seg in image.sram:
        assert trace.sram[seg.offset : seg.offset + len(seg.data)] == seg.data
    assert trace.sram[0x3D80:0x3E45] == tas.LOADER[2:]
    assert trace.sram[0x3E80:0x3EA7] == image.relay + image.dma
    assert_occupied(state, trace)


@pytest.mark.parametrize(
    "field", ["bank", "address", "length", "weight", "dma", "crc", "recomputed"]
)
def test_8f_rejects_corruption_in_bag(controller_only, saved, image, field):
    state = tas.prepare(saved)
    wire = bytearray(tas.stream(image))
    first = len(tas.LOADER)
    # If trusted, these header flips would hit the sprite or main save
    # areas, or consume an extra frame and desynchronize all later records.
    index, bit = {
        "bank": (first, 1),
        "address": (first + 2, 8),
        "length": (first + 3, 1),
        "weight": (first + 5 + 613, 4),
        "dma": (-3, 128),
        "crc": (-1, 1),
        "recomputed": (first + 2, 8),
    }[field]
    wire[index] ^= bit
    if field == "recomputed":
        # A valid CRC never grants permission to write an unexpected address.
        wire[-2:] = crc_hqx(wire[first:-2], 0xFFFF).to_bytes(2, "big")
    tape = tas.MENU + wire + bytes(30)
    trace = controller_only(state, tape)
    assert bytes(f.joy for f in trace.frames) == tape
    assert all(f.dma == hw.STOCK_DMA and not f.gate for f in trace.frames)
    assert trace.wram[0x1EE2:0x1F00] == bytes(30)
    assert trace.mapper == b"\0\x01"
    if trace.timing:
        print("8F rejection", field, trace.timing)
        assert trace.timing.callbacks == 0
        assert (trace.timing.uploads, trace.timing.copied) == (1, 0)
    # Red has redrawn the Bag cursor, 8 and F in wTileMap (row 4, col 5).
    assert trace.wram[0x3F5:0x3F8] == bytes.fromhex("ed fe 85")
    assert trace.wram[0x131D:0x1347] == state[h.WRAM + 0x131D : h.WRAM + 0x1347]
    assert_occupied(state, trace)


@pytest.mark.parametrize("case", ["save", "wild", "override"])
def test_8f_live_delivery(controller_only, play, net, image, mart, saved, case):
    # One extra frame before Start gives wild battles in both emulators.
    state = tas.prepare(mart if case == "wild" else saved)
    upload = bytes(case != "save") + tas.build_tas_tape(image)
    tape = bytearray(upload + bytes(15000))
    start = len(upload) + 1333
    diversion = bytes([16]) * 10 + bytes([20]) * 10 + bytes([4]) * 24
    if case == "override":
        tape[start : start + len(diversion)] = diversion
    trace = controller_only(state, bytes(tape))
    (report,) = tas.verify(state, trace, net)
    frames = trace.frames
    print("8F", case, play.__name__, len(frames), trace.elapsed_m, report, trace.timing)
    assert report.delivered and report.maps == (42, 1, 12, 0, 40)
    assert frames[0].parcel and not frames[-1].parcel
    assert report.commits == frames[-1].commits > 200
    assert report.overrides == 6 + (len(diversion) if case == "override" else 0)
    assert all(f.battle != 255 for f in frames)
    assert bool(report.encounters) == (case != "save")
    assert_occupied(state, trace, sprites=not report.encounters)
    if trace.timing:
        assert 0 < trace.timing.max_callback_m < trace.timing.max_irq_m < 17556
    if case == "override":
        before = frames[start - 1]
        release = start + len(diversion)
        assert before.read(hw.PHASE) == hw.COMMIT
        assert all(
            f.area == 12 and f.commits == before.commits for f in frames[start:release]
        )
        assert [f.joy for f in frames[start:release]] == [16] * 20 + [0] * 24
        fresh = frames[release]
        assert fresh.x == before.x + 2 and fresh.read(hw.PHASE) == 1
        assert fresh.private[:16] != before.private[:16]
        assert frames[release + hw.COMMIT].commits == before.commits + 1
        assert not any(tape[release:])
    else:
        assert not any(tape[len(upload) :])


def test_8f_disarm_live_update_and_delivery(controller_only, play, net, image, saved):
    state = tas.prepare(saved)
    # Every readout byte changes. Break row 6's Up/Down tie in favor of Down.
    scores = net.scores + np.uint8(1)
    scores[6, 5] = 75
    other = model.Model(net.keys, scores)
    first = tas.build_tas_tape(image) + bytes(40)
    disarm = bytes([hw.DISARM]) * hw.DISARM_POLLS
    repeat = tas.build_tas_tape(hw.build(other), repeat=True)
    tape = first + disarm + bytes(25) + repeat + bytes(15000)
    trace = controller_only(state, tape)
    a, b = tas.verify(state, trace, net, other)
    print(
        "8F update",
        play.__name__,
        len(trace.frames),
        trace.elapsed_m,
        a,
        b,
        trace.timing,
    )
    assert a.commits == 2 and a.overrides == 6 + hw.DISARM_POLLS
    assert b.delivered and b.commits == trace.frames[-1].commits > 200
    stop = len(first) + len(disarm)
    reload_at = stop + 25 + len(repeat) - len(tas.CLOSE)
    assert all(
        f.joy == 2 and f.dma == image.dma for f in trace.frames[len(first) : stop]
    )
    assert all(
        f.dma == hw.STOCK_DMA and f.gate == 0 for f in trace.frames[stop:reload_at]
    )
    assert (
        trace.frames[reload_at].dma == image.dma
        and trace.frames[reload_at].commits == 0
    )
    # A phase can span several emulator ticks while Red suspends polling.
    decisions = [
        f.decision()
        for prev, f in pairwise(trace.frames[reload_at:])
        if f.commits != prev.commits
    ]
    assert len(decisions) == b.commits
    assert all(d.scores != model.forward(net, d.query).scores for d in decisions)
    assert any(
        d.action == 5 and model.forward(net, d.query).action == 4 for d in decisions
    )
    assert trace.sram[0x3524:0x37A4] == scores.tobytes()
    assert_occupied(state, trace, sprites=not b.encounters)
