"""CPU variant of the same navigation benchmark, using independent host lanes."""

import ctypes as ct

import numpy as np

from .forks import archive
from .replay import compile_host
from .screen import ppu


class Host:
    def __init__(self, ids):
        self.fn = compile_host().h3_advance
        self.fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int]
        self.fn.restype = ct.c_int
        self.buffers = [np.fromfile("red.gb", np.uint8)]
        for key in ("ram", "cart", "serial", "planes"):
            self.buffers.append(archive(key)[ids])
        if self.buffers[0].size != 1048576 or any(
            x.shape != (len(ids), cols)
            for x, cols in zip(self.buffers[1:], (16896, 32768, 1024, 60), strict=True)
        ):
            raise ValueError("Unexpected ROM or replay dimensions")
        self.pointers = [x.ctypes.data for x in self.buffers]
        self.ram = self.buffers[1]

    def screen(self):
        return ppu(self.ram)

    def step(self, actions):
        if (
            actions.shape != (len(self.ram),)
            or actions.dtype != np.uint8
            or not actions.flags.c_contiguous
        ):
            raise ValueError("Expected one contiguous action byte per machine")
        if self.fn(*self.pointers, actions.ctypes.data, len(actions)):
            raise RuntimeError("emulator trap")

    def score(self, cols):
        return self.ram[:, 8192:16384][:, cols]
