"""Project H3's first-menu machine images into the lab's DMG v15 container.

This preserves the entire archived game WRAM. Clocks use the template
epoch with the recorded raster phase. These are independent restarts, not
a way to transplant progress into the campaign.
"""

import struct
from pathlib import Path

import numpy as np

from .blood import LAB, OUT
from .terrain import CACHE

GYMS = dict(
    Brock=4585,
    Misty=13017,
    Surge=28708,
    Erika=39930,
    Koga=54301,
    Sabrina=70367,
    Blaine=77122,
    Giovanni=80166,
)


def anchor(index: int) -> Path:
    d = bytearray(LAB.read_bytes())
    ram = np.load(CACHE / "ram.npy", mmap_mode="r")[index].tobytes()
    cart = np.load(CACHE / "cart.npy", mmap_mode="r")[index].tobytes()
    s = list(map(int, np.load(CACHE / "planes.npy", mmap_mode="r")[index]))
    if d[0] != 15 or len(s) != 60 or s[23] or s[26] or s[48] or s[51] or s[40]:
        raise ValueError("Expected a post-boot line-zero DMG menu")
    d[5:13] = bytes([*s[14:20], s[21], s[20]])
    struct.pack_into("<HH6B", d, 13, s[13], s[12], s[22], s[24], 0, s[28], 0, s[29])
    lcd = 31 + 8352
    d[31:lcd] = ram[:8192] + ram[16384:16544]
    io = ram[16640:]
    d[lcd : lcd + 11] = bytes(
        [s[39], *io[71:74], s[43], s[40], s[41], io[66], io[67], s[42], io[75]]
    )
    assert s[45] < 80 and s[43] & 3 == 2
    struct.pack_into("<QQB", d, lcd + 744, s[45], 80, 3)
    bank = len(d) - 38 - 32768 - 4
    timer = bank - 24
    d[timer - 8543 : timer] = (
        ram[8192:16384] + ram[16544:16640] + io[:76] + io[128:255] + io[76:128]
    )
    struct.pack_into(
        "<BBHHBB", d, timer, s[34] >> 8, s[36], s[34] & 255, 0, s[37], s[35]
    )
    d[bank : bank + 4] = bytes([s[50], s[52], s[49], s[53]])
    d[bank + 4 : -38] = cart
    d[-36:-34] = io[1:3]
    path = OUT / f"menu-{index}.state"
    path.write_bytes(d)
    return path
