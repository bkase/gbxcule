"""Export the film's original props for the patcher's 3D viewer and print art."""

import gzip
from pathlib import Path

import numpy as np
from PIL import Image
from props import cartridge, handheld, label, setup, silicon
from studio import INK, Studio, at, typeset

OUT = Path(__file__).resolve().parents[1] / "haunted_site" / "assets"


class Props(Studio):
    def __init__(self):
        super().__init__(1920, 1080, props_only=True)
        setup(self)

    def screen(self, m, width, frame, palette=0, light=1, hud=False):
        # The film's ghost on an olive LCD, independent of the gameplay capture.
        self.panel(m, width, width * 0.9, "c2dc71")
        self.panel(m @ at(0, 0, 1), width * 0.54, width * 0.37, INK, key="ghost")

    def export(self, name, width, height, final_width):
        self.multi.clear()
        self.draw()
        pixels = self.single.read(
            viewport=(960 - width // 2, 540 - height // 2, width, height),
            components=4,
            alignment=1,
        )
        size = (final_width, round(final_width * height / width))
        im = Image.frombytes("RGBA", (width, height), pixels)
        im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
            size, Image.Resampling.LANCZOS
        ).save(OUT / f"{name}.webp", quality=92, method=6)

    def mesh_file(self):
        """One compressed, indexed mesh. Preserve the film's materials and UVs."""
        batches = []
        for ((fn, args), key), instances in self.jobs.items():
            geom = fn(*args).reshape(-1, 8)
            for instance in instances:
                model = np.array(instance[:16]).reshape(4, 4).T
                pos = geom[:, :3] @ model[:3, :3].T + model[:3, 3]
                norm = geom[:, 3:6] @ model[:3, :3].T
                material = {None: 0, "label": 1, "plate": 3}.get(key, 2)
                params = [*instance[16:19], material, instance[21]]
                batches.append(
                    np.column_stack(
                        (pos, norm, geom[:, 6:8], np.tile(params, (len(pos), 1)))
                    )
                )
        # Vertex stride 13 floats and little-endian 16-bit triangle indices.
        vertices, indices = np.unique(
            np.vstack(batches).astype("<f4"), return_inverse=True, axis=0
        )
        assert len(vertices) < 65536
        data = (
            len(vertices).to_bytes(4, "little")
            + vertices.tobytes()
            + indices.astype("<u2").tobytes()
        )
        (OUT / "cartridge.bin.gz").write_bytes(gzip.compress(data, mtime=0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = Props()
    label().save(OUT / "print.webp", quality=93, method=6)
    typeset("GAME BOY", 1, 250, 0).save(OUT / "mold.webp", lossless=True)
    s.start(120, 0)
    cartridge(s, at())
    s.panel(at(0, -28, -100, ry=180), 500, 350, "ffffff", key="plate", lit=True)
    s.mesh_file()
    s.start(120, 0)
    cartridge(s, at(0, -8, 0, 10, -18, 12, 1.08))
    s.export("cartridge", 1080, 1080, 1080)
    s.start(120, 0)
    silicon(s, at(0, 0, 0, 30, -24, -16, 0.8))
    s.export("chip", 1232, 1008, 528)
    s.start(120, 0)
    cartridge(s, at(0, 0, 0, -9, -48, 8, 0.91), 414)
    s.export("inside", 1372, 1008, 588)
    s.start(120, 0)
    handheld(s, at(0, 0, 0, -9, 23, 12, 0.86), 0)
    s.export("select", 1232, 1008, 528)


if __name__ == "__main__":
    main()
