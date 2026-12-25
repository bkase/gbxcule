"""A table-driven SM83 ternary MLP, with the original LY suspension points.

Each ROM stack contains four-trit weight blocks and continuation addresses.
Two dot kernels in SRAM bank 4 are specialized to the retrieved embedding
and thresholded hidden vector. ROM stores only fixed continuation addresses.
Screen bytes and learned parameters cannot supply an arbitrary branch target.
"""

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word

from .model import BASE, slot

UP, HEAD, PARTIAL, INDEX = 0xA800, 0xA840, 0xA880, 0xA881
QUERY, WINNER = 0xA750, 0xA752
STACK = 0xBFF8
RESTORE = b"\x31" + _word(STACK)


def delay(n):
    assert n >= 0
    # DEC A / JR NZ costs 4*n-1. Only used when register A is dead.
    if n >= 17:
        count = min((n - 1) // 4, 255)
        return bytes([0x3E, count, 0x3D, 0x20, 0xFD]) + delay(n - 4 * count - 1)
    return bytes(n)


def kernel(width):
    # POP DE streams two packed columns at a time. The LD H, page
    # immediate and ADD/SUB [HL] are filled in by the embedding loader.
    # RET consumes a fixed continuation following the packed column.
    a = _Asm()
    a.emit(0xAF)
    for i in range(width):
        if i % 2 == 0:
            a.emit(0xD1)
        a.emit(0x6A if i % 2 else 0x6B, 0x26, 0x40, 0x86)
    if width == 6:
        # Rotate each sign into C. The hidden lookup uses inverted bits,
        # including for an exact zero, and oldest bit first.
        a.emit(0x87, 0xCB, 0x11)
    a.emit(0xC9)
    return a.finish()


def install(link):
    # Driver initialization originally cleared 160 bytes in a loop. Unroll
    # it to pay for copying the kernels. Leave the poll phase unchanged.
    signature = bytes([0x21, 0, 0xA0, 6, 160, 0xAF, 0x22, 5, 0x20, 0xFC])
    origin = link.banks[0].index(signature) + hw.BANK
    start = 0x4A00
    a = _Asm(start)
    a.emit(0x21, _word(hw.MAGIC), 0xAF, bytes([0x22]) * 160)
    cost = 4 + 4 + 320 + 4
    for address, width in ((UP, 6), (HEAD, 8)):
        data = kernel(width)
        a.emit(0x21, _word(address))
        for b in data:
            a.emit(0x3E, b, 0x22)
        cost += 3 + 4 * len(data)
    a.emit(delay(3 + 2 + 1 + 160 * 6 - 1 - cost), _jp(origin + len(signature)))
    assert a.here < 0x4C00 and not any(
        link.banks[0][start - hw.BANK : a.here - hw.BANK]
    )
    link.put(hw.DRIVER, origin, _jp(start))
    link.put(hw.DRIVER, start, a.finish())


def trits(x):
    return ((x.astype(int).reshape(-1, 4) + 1) @ [1, 3, 9, 27]).astype("u1")


def activation(v, code):
    # Fold the 81 signed input pages onto 41 using odd symmetry. The
    # second byte selects ADD [HL] vs SUB [HL], never any other opcode.
    x = trits(v)
    return (
        _word(code)
        + np.column_stack((0x40 + np.minimum(x, 80 - x), np.where(x > 40, 0x96, 0x86)))
        .astype("u1")
        .tobytes()
    )


def tables():
    weights = np.arange(81)[:, None] // [1, 3, 9, 27] % 3 - 1
    hidden = 1 - (np.arange(16)[:, None] // [8, 4, 2, 1] % 2)
    for start, x in ((0x40, weights[:41]), (0x70, hidden)):
        for page, row in enumerate(x @ weights.T, start):
            yield page << 8, row.astype("i1").tobytes()


def header(link, e, far):
    a = _Asm()
    a.emit(_set(hw.NEXT_EXPERT, slot(BASE + e)))
    # WINNER points at a little-endian embedding address in this bank.
    a.emit(0x21, _word(WINNER), 0x2A, 0x66, 0x6F, 0xF9, 0xE1, 0xF9)
    a.emit(0xD1, 0x7B, _st(hw.NEXT_STATE), 0x7A, _st(hw.NEXT_STATE + 1))
    for i in range(6):
        dest = UP + 4 + 4 * i + i // 2
        a.emit(0xD1, 0x7B, _st(dest), 0x7A, _st(dest + 1))
    a.emit(RESTORE, far)
    return a.finish()


def budgets(w, e):
    # Recover the original unrolled deadline groups from the exact lengths
    # and arithmetic costs. All branches in a dot were cycle balanced.
    size = 34 if w["confirm"][e].any() else 31
    cycles = 41
    result = []
    for name, width, base in (("up", 11, 13), ("head", 14, 16)):
        for nz in np.count_nonzero(w[name][e], axis=0):
            if size + width + 3 * nz > 720:
                result.append(cycles)
                size = cycles = 0
            size += width + 3 * int(nz)
            cycles += base + 4 * int(nz)
    result.append(cycles)
    # Slot, address, gate, six activation words, reset SP and bank switch.
    result[0] -= 6 + 15 + 13 + 6 * 13 + 3 + 29
    return result


def partial(i):
    return i < 32 and i % 4 != 0


def cost(lo, hi):
    # Load SP, jump to first kernel, restore SP, jump to next group.
    u = min(32, hi) - min(32, lo)
    h = hi - lo - u
    return (
        14
        + 47 * u
        + 13 * (min(hi, 32) // 4 - min(lo, 32) // 4)
        + 74 * h
        + 5 * (partial(lo) + partial(hi))
        - 4 * int(not partial(hi) and lo != hi)
    )


def schedule(budget):
    # Place a sequence of dots into the original time intervals. Only
    # partial hidden nibbles must be spilled across a deadline.
    states = {0: (0, [])}
    for b in budget:
        nxt = {}
        for lo, (score, path) in states.items():
            for hi in range(lo, 41):
                pad = b - cost(lo, hi) if hi > lo else b - 4
                if pad < 0:
                    break
                rank = score + int(partial(hi)) * 1000 + pad * pad // 1000
                if hi not in nxt or rank < nxt[hi][0]:
                    nxt[hi] = (rank, path + [(lo, hi, pad)])
        states = nxt
    return states.get(40, (0, None))[1]


class LayerBank:
    """The 175 unused bytes on each dot-product page hold weights or code."""

    def __init__(self, link):
        link.new_bank()
        self.bank = link.bank
        self.link = link
        self.gaps = []
        pos = hw.BANK
        for addr, data in tables():
            if addr > pos:
                self.gaps.append((pos, addr))
            link.put(self.bank, addr, data)
            pos = addr + len(data)
        self.gaps.append((pos, 0x8000))

    def store(self, data):
        size = len(data)
        choices = [(b - a, i) for i, (a, b) in enumerate(self.gaps) if b - a >= size]
        if not choices:
            raise OverflowError
        _, i = min(choices)
        a, b = self.gaps[i]
        self.gaps[i] = (a + size, b)
        self.link.put(self.bank, a, data)
        return a

    def projection(self, w, e, plan):
        link = self.link
        weights = [
            trits(col).tobytes() for name in ("up", "head") for col in w[name][e].T
        ]
        pc = self.store(link.check() + link.far(hw.DRIVER, 0x4800))
        for lo, hi, pad in reversed(plan):
            end = b"\x79" + _st(PARTIAL) if partial(hi) and hi > lo else b""
            resume = 0 if hi > lo else self.store(delay(pad - 4) + _jp(pc))
            stack = b""
            for j in reversed(range(lo, hi)):
                next_dot = UP if j + 1 < 32 else HEAD
                post = b""
                if j < 32 and j % 4 == 3:
                    post = b"\x79\xe6\x0f\xf6\x70" + _st(
                        HEAD + 4 + (j // 4) * 4 + j // 8
                    )
                if j >= 32:
                    addr = hw.NEXT_LOGITS + 2 * (j - 32)
                    post = b"\x47\x87\x80" + _st(addr) + b"\x87\x9f" + _st(addr + 1)
                if j == hi - 1:
                    ret = self.store(post + end + RESTORE + delay(pad) + _jp(pc))
                else:
                    ret = self.store(post + _jp(next_dot)) if post else next_dot
                stack = weights[j] + _word(ret) + stack
            prefix = link.check() if lo or (lo, hi, pad) != plan[0] else b""
            if stack:
                start = _ld(PARTIAL) + b"\x4f" if partial(lo) else b""
                pc = self.store(
                    prefix
                    + start
                    + b"\x31"
                    + _word(self.store(stack))
                    + _jp(UP if lo < 32 else HEAD)
                )
            else:
                pc = self.store(prefix + _jp(resume))
        return link.far(self.bank, pc)


def gap(cols):
    return int(np.minimum(np.diff(np.r_[-1, np.unique(cols)]) - 1, 2).sum())


def split(keys, cols):
    # Factor out one repeated subvector. Test contiguous blocks and the
    # least varied columns. All 70 coordinates are still compared once,
    # in the same order of rows. The extra stack switch must fit in the
    # original comparison time even with scattered observation columns.
    n = len(keys)
    best = 24
    suffix = np.array([], int)
    ids = np.arange(70)
    if n > 2:
        rare = np.argsort([len(set(x)) for x in keys.T], kind="stable")
        for k in range(6, 62, 4):
            for sub in (ids[:k], ids[-k:], rare[:k]):
                distinct = len(set(map(bytes, keys[:, sub])))
                save = (n - distinct) * k - 2 * n
                if save <= best:
                    continue
                rest = np.ones(70, bool)
                rest[sub] = False
                if gap(cols[sub]) + gap(cols[rest]) <= 32:
                    best, suffix = save, np.sort(sub)
    prefix = np.setdiff1d(ids, suffix)
    return np.r_[prefix, suffix], len(prefix)


def data(w, e):
    order = np.argsort(w["cols"][e], kind="stable")
    keys = np.ascontiguousarray(w["keys"][e][:, order])
    cols = w["cols"][e, order]
    perm, cut = split(
        np.unique(keys.view("V70").ravel()).view("u1").reshape(-1, 70), cols
    )
    values = {}
    rows = {}
    offsets = []
    suffixes = {}
    context = w["context"][e]
    for j, key in enumerate(keys[:, perm]):
        raw = key.tobytes()
        if raw not in rows:
            gate = w["gate"][e, j]
            bits = np.where(gate == 0, context, gate > 0)
            code = int(bits @ (1 << np.arange(16)))
            v = activation(w["value"][e, j], code)
            addr = values.setdefault(v, 14 * len(values))
            suffix = suffixes.setdefault(raw[cut:], (70 - cut) * len(suffixes))
            rows[raw] = ((cut + 2 + 2 * int(cut < 70)) * len(rows), addr, suffix)
        offsets.append(rows[raw][0])
    return cols[perm], rows, offsets, b"".join(values), b"".join(suffixes), cut


def attention(link, e, info, far, addr):
    cols, rows, offsets, values, suffixes, cut = info
    a = _Asm(addr)
    a.emit(values, suffixes)
    start = a.here
    for row, (_offset, ptr, suffix) in rows.items():
        a.emit(row[:cut])
        if cut < 70:
            a.emit(_word(addr + len(values) + suffix))
        a.emit(_word(addr + ptr))
    table = a.here
    for offset in offsets:
        a.emit(_word(start + offset))
    entry = a.here
    # First pass. Initialize INDEX and fall through the same comparison
    # path as on subsequent resumptions. The first score always wins.
    a.emit(link.check(), 0xAF, _st(INDEX), 0x31, _word(start), 0x0E, 0, delay(5))
    a.jump("dot")
    a.label("row")
    a.emit(
        link.check(),
        _ld(INDEX),
        0x4F,
        0x06,
        0,
        0x21,
        _word(table),
        0x09,
        0x2A,
        0x66,
        0x6F,
        0xF9,
    )
    # INDEX is twice the row number. Load SP from the indexed ROM pointer.
    a.label("dot")
    a.emit(0x06, 0, 0x21, _word(hw.OBS))
    col = 0
    gaps = 0
    for i, k in enumerate(cols):
        if i == cut:
            a.emit(0xE1, 0x08, _word(INDEX + 1), 0xF9, 0x21, _word(hw.OBS))
            gaps += 13
            col = 0
        if not i % 2:
            a.emit(0xD1)
        if col != k:
            if col + 1 == k:
                a.emit(0x2C)
                gaps += 1
            else:
                a.emit(0x2E, int(k))
                gaps += 2
        a.emit(
            0x7E if i + 1 < len(cols) and cols[i + 1] == k else 0x2A,
            0xBA if i % 2 else 0xBB,
            0x20,
            1,
            0x04,
        )
        col = int(k) + int(i + 1 == len(cols) or cols[i + 1] != k)
    # Save the value pointer directly from SP. Later duplicates cannot win
    # a tie, but still run at the original instant and have the same cost.
    if cut < 70:
        a.emit(0x21, _word(INDEX + 1), 0x2A, 0x66, 0x6F, 0xF9)
        gaps += 10
    pad = 632 - 19 - 530 - gaps - 4 - 24
    assert pad >= 0, (e, gaps)
    a.emit(delay(pad), 0x79, 0xA7)
    a.jump("win", 0x28)
    a.emit(_ld(hw.BEST), 0xB8)
    a.jump("keep", 0x30)
    a.emit(0)
    a.label("win")
    a.emit(0x78, _st(hw.BEST), 0x08, _word(WINNER))
    a.label("keep")
    a.emit(RESTORE, 0x0C, 0x0C, 0x79, _st(INDEX), 0xFE, 128)
    a.jump("end", 0x28)
    a.emit(0xFE, 50)
    a.jump("gap", 0x28)
    a.emit(0xFE, 100)
    a.jump("row", 0xC2)
    a.emit(delay(30 - 4))
    a.jump("row")
    a.label("gap")
    a.emit(delay(34 - 4))
    a.jump("row")
    a.label("end")
    a.emit(delay(9 + 29), link.check(), header(link, e, far))
    return a.finish(), entry


def pack_experts(link, branches):
    w = link.weights
    fallback = []
    layers = {}
    chosen = {}
    banks = []
    for e in range(len(branches)):
        budget = budgets(w, e)
        signature = (w["up"][e].tobytes(), w["head"][e].tobytes(), tuple(budget))
        if gap(w["cols"][e]) > 55 or w["confirm"][e].any():
            fallback.append(e)
            continue
        if signature not in layers:
            plan = schedule(budget)
            if plan is None:
                if not w["up"][e].any() and not w["head"][e].any():
                    a = _Asm()
                    a.emit(
                        0xAF,
                        0x21,
                        _word(hw.NEXT_LOGITS),
                        bytes([0x22]) * 16,
                        delay(budget[0] - 36),
                        link.check(),
                        link.far(hw.DRIVER, 0x4800),
                    )
                    if not banks:
                        banks.append(LayerBank(link))
                    layers[signature] = link.far(
                        banks[-1].bank, banks[-1].store(a.finish())
                    )
                else:
                    fallback.append(e)
                    continue
            else:
                if not banks:
                    banks.append(LayerBank(link))
                try:
                    layers[signature] = banks[-1].projection(w, e, plan)
                except OverflowError:
                    # A single projection must fit in a fresh bank.
                    banks.append(LayerBank(link))
                    layers[signature] = banks[-1].projection(w, e, plan)
        chosen[e] = layers[signature]
    link.symbols["packed_layers"] = len(banks)
    link.symbols["sparse_readouts"] = len(fallback)
    holes = [
        (bank, 0x4000, 0x8000)
        for (lo, _), (hi, _), _ in link.slots.values()
        for bank in range(lo + 1, hi)
    ]
    # Bank ranges that FixedSlotLink jumps over, plus the unused tails
    # of the four normalization tables and the accumulator bank.
    interior = len(holes)
    holes.extend(
        [
            (0x41, 0x5500, 0x8000),
            *((i, 0x6500, 0x8000) for i in range(66, 70)),
            (110, 0x6240, 0x7D00),
            (113, 0x4500, 0x6CC0),
            (116, 0x4500, 0x7A80),
            (121, 0x5E30, 0x7D00),
            (125, 0x5090, 0x7D00),
        ]
    )
    for bank, lo, end in holes[interior:]:
        assert not any(link.banks[bank - hw.DRIVER][lo - 0x4000 : end - 0x4000])
    if fallback:
        link.sparse(branches, fallback)
    items = []
    for e, far in chosen.items():
        info = data(w, e)
        size = len(attention(link, e, info, far, 0x4000)[0])
        items.append((size, e, info))
    for size, e, info in sorted(items, reverse=True):
        available = [
            (end - lo, i) for i, (_, lo, end) in enumerate(holes) if end - lo >= size
        ]
        if not available:
            link.new_bank()
            holes.append((link.bank, hw.BANK, 0x8000))
            idx = len(holes) - 1
        else:
            _, idx = min(available)
        bank, lo, end = holes[idx]
        blob, entry = attention(link, e, info, chosen[e], lo)
        link.put(bank, lo, blob)
        link.put(*branches[e], link.far(bank, entry))
        holes[idx] = (bank, lo + len(blob), end)
    link.symbols.update(
        attention_banks=len(holes), attention_bytes=sum(x[0] for x in items)
    )


def router(link, lo, hi):
    w = link.weights
    keys = w["coarse"][lo:hi]
    cols = w["coarse_cols"]
    # The state score is the same for every contender within an exact
    # directory. A common categorical column also cancels in the argmax.
    same = np.flatnonzero(np.ptp(keys, axis=0) == 0)
    if len(same):
        keys = np.delete(keys, same[-1], axis=1)
        cols = np.delete(cols, same[-1])
    shared = 38 if len(same) else 20
    if link.loc + 400 + len(keys) * (90 if len(same) else 220) > 0x8000:
        link.new_bank()
    origin = link.loc
    a = _Asm(origin)
    a.emit(0x06, 0)
    for i, k in enumerate(cols[:shared]):
        if i % 2 == 0:
            a.emit(0xD1)
        a.emit(_ld(hw.OBS + int(k)), 0xBA if i % 2 else 0xBB, 0x20, 1, 0x04)
    a.emit(0xC9)
    table = a.here
    for key in keys:
        a.emit(key[:shared].tobytes())
        a.emit(0, 0)
    start = a.here
    for j, key in enumerate(keys):
        if not j % 2:
            a.emit(link.check())
        a.emit(0x31, _word(table + j * (shared + 2)), _jp(origin))
        a.label(f"post{j}")
        a.emit(RESTORE)
        for k, token in zip(cols[shared:], key[shared:], strict=True):
            a.emit(_ld(hw.OBS + int(k)), 0xFE, int(token), 0x20, 1, 0x04)
        if j:
            a.emit(_ld(hw.BEST), 0xB8, 0x30, 9)
        a.emit(0x78, _st(hw.BEST), _set(WINNER, j))
    branches = []
    for j in range(len(keys)):
        a.emit(_ld(WINNER), 0xFE, j, 0x20, 9)
        branches.append((link.bank, a.here))
        a.emit(bytes(9))
    code = bytearray(a.finish())
    # A ROM stack ends in a raw return address, without a jump opcode.
    for j in range(len(keys)):
        ptr = table - origin + j * (shared + 2) + shared
        code[ptr : ptr + 2] = _word(a.labels[f"post{j}"])
    link.write(code)
    return start, branches
