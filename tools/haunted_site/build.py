"""Build a local-only ROM patcher. The input game is never copied to the site."""

import argparse
import base64
import gzip
import hashlib
import html
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = HERE / "assets"
PATCH = ROOT / "target/haunted_neural_red.ips"
PATCH_SHA = "9ba3a5d1a679c203bfb31bf250cf49d9fdb293f74670ae7d7a38d1936aa4379f"
DEST = ROOT / "target/haunted-site"
CARD = HERE / "ghostcart-card.png"
DESCRIPTION = (
    "A neural network inside a Game Boy cartridge made the Hall of Fame. "
    "Patch your copy of Pokémon Red and hold SELECT to take over."
)
CARD_ALT = (
    "“Pokémon Red plays itself.” A pixel ghost peeks over the headline as "
    "mint-green flames curl out of the Charizard label on a red Game Boy cartridge."
)


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def release_data() -> str:
    if not PATCH.exists():
        raise SystemExit(
            "Build the local IPS first with "
            "uv run --frozen python -m tools.haunted_neural_rl.native release"
        )
    patch = PATCH.read_bytes()
    if hashlib.sha256(patch).hexdigest() != PATCH_SHA:
        raise SystemExit("This IPS does not match the reviewed Neural Red release.")
    return encode(gzip.compress(patch, mtime=0))


def page(film: bool) -> tuple[str, str]:
    text = (HERE / "page.html").read_text()
    text = text.replace("@@DESCRIPTION@@", html.escape(DESCRIPTION))
    text = text.replace("@@CARD_ALT@@", html.escape(CARD_ALT))
    text = text.replace("@@CSS@@", (HERE / "style.css").read_text())
    scripts = ("patch.js", "cartridge.js", "site.js")
    source = "\n".join((HERE / name).read_text() for name in scripts)
    source = source.replace("@@PATCH@@", release_data())
    srt = (HERE.parent / "haunted_film/Haunted-Neural-Red.srt").read_text()
    vtt = "WEBVTT\n\n" + re.sub(r"(\d\d),(\d\d\d)", r"\1.\2", srt)
    text = text.replace("@@VTT@@", encode(vtt.encode()))
    licenses = []
    for path in sorted(ASSETS.rglob("*")):
        if path.suffix == ".txt":
            licenses.append(path.read_text())
        elif path.is_file():
            tag = "@@" + path.name + "@@"
            if tag in text:
                text = text.replace(tag, encode(path.read_bytes()))
            elif tag in source:
                source = source.replace(tag, encode(path.read_bytes()))
            else:
                raise ValueError(f"Unused asset {path.name}")
    text = text.replace("@@LICENSES@@", "\n".join(licenses))
    text = text.replace("@@HIDE_FILM@@", "" if film else "hidden")
    text = text.replace("@@MOVIE@@", "film.mp4" if film else "")
    return text, source


def build(
    dest: Path, film: Path | None, portable: Path | None, *, stream: bool = False
):
    if film and not film.is_file():
        raise SystemExit(f"Missing film {film}")
    site, source = page(stream or film is not None)
    if stream:
        # Keep the hosted HTML small enough for link preview crawlers. Fetch
        # the patch with the application, before the user chooses a game.
        digest = encode(hashlib.sha256(source.encode()).digest())
        script = f'<script src="ghostcart.js" integrity="sha256-{digest}"></script>'
        policy = "'self'"
    else:
        script = f"<script>{source}</script>"
        policy = "'unsafe-inline'"
    site = site.replace("@@SCRIPT@@", script).replace("@@SCRIPT_POLICY@@", policy)
    if "@@" in site or "@@" in source:
        raise ValueError("Unresolved page placeholder")
    dest.mkdir(exist_ok=True, parents=True)
    if stream:
        (dest / "ghostcart.js").write_bytes(source.encode())
        shutil.copyfile(CARD, dest / CARD.name)
    if film and film.resolve() != (dest / "film.mp4").resolve():
        shutil.copyfile(film, dest / "film.mp4")
    (dest / "index.html").write_text(site)
    if portable:
        if film:
            site = site.replace(
                'data-src="film.mp4"',
                'data-src="data:video/mp4;base64,' + encode(film.read_bytes()) + '"',
            )
        portable.parent.mkdir(exist_ok=True, parents=True)
        portable.write_text(site)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    movie = parser.add_mutually_exclusive_group()
    movie.add_argument("--film", type=Path, help="Optional H.264 film for the player")
    movie.add_argument(
        "--stream",
        action="store_true",
        help="Load film.mp4 from the Cloudflare Worker without copying a film",
    )
    parser.add_argument("--portable", type=Path, help="Also bundle the film inline")
    args = parser.parse_args()
    if args.stream and args.portable:
        parser.error("Use --film to embed the video in a portable page.")
    build(args.dest, args.film, args.portable, stream=args.stream)
