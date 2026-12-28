"""Cold-boot policy training, verification and proof rendering."""

from pathlib import Path

BUTTONS = ("", "a", "b", "start", "up", "down", "left", "right")
A, B, START, UP, DOWN, LEFT, RIGHT = range(1, 8)
ROOT = Path("target/haunted_coldboot")
