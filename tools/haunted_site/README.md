# Haunted Neural Red homepage

The drop area takes a clean US Pokémon Red ROM and returns a new
`haunted_neural_red.gb` file. All processing happens in the visitor's browser.
The page includes the IPS patch, fonts, model and illustrations. It never
includes a playable game. The GitHub links open only when clicked.

## Build

From the repository root with your own `red.gb`, follow the
[release instructions](../../blood/NEURAL_RL_LAB.md#build-and-play) and run

```sh
uv run --frozen python -m tools.haunted_neural_rl.native release
uv run --no-sync python tools/haunted_site/build.py
```

Open `target/haunted-site/index.html` directly in a recent browser or serve it
over HTTPS. The patcher uses Web Crypto and DecompressionStream. The file
picker and drag-and-drop both check the input SHA-256 before patching. The
download appears only when the full 8 MiB result matches the release digest.
The builder checks the IPS digest separately. When updating the cartridge,
review all three digests against the native release before updating
`build.py` and `patch.js`.

To add the [two-minute film](../haunted_film/README.md), pass the second cut
as an H.264 MP4 with AAC audio. The builder includes the English captions.

```sh
uv run --no-sync python tools/haunted_site/build.py \
  --film target/Haunted-Neural-Red.mp4 \
  --portable target/Haunted-Neural-Red.html
```

For static hosting, use only `target/haunted-site/index.html` and the optional
`film.mp4` alongside it. The film loads on demand. The separate portable HTML
file embeds the video for offline use. Keep generated pages, ROMs, patches
and videos out of source control.

## Browser checks

The optional Playwright tests use the local ROM and compare actual downloads
against the native release. They exercise drag-and-drop, keyboard selection,
input errors, a corrupt patch, phone layouts, external requests and, when
present, film playback and captions.

```sh
cd tools/haunted_site
bun install --frozen-lockfile
bunx playwright install chromium firefox webkit
node check.mjs
BROWSER=firefox node check.mjs
BROWSER=webkit node check.mjs
node check.mjs ../../target/Haunted-Neural-Red.html
```

## Art

The WebGL viewer uses the film's mesh and a live label on the reverse.
Where available, [HTML-in-Canvas](https://developer.chrome.com/blog/html-in-canvas)
paints the verification status onto that label. Other browsers use Canvas 2D.
The static rendering stays visible if WebGL is unavailable.

The optimized web assets are included. To regenerate the mesh and WebP
images, prepare the film's fonts, label and OpenGL environment as described
in the film guide. Then run `uv run --no-sync python tools/haunted_film/site_art.py`
from the repository root. This export skips the gameplay recording.
The Barlow, Barlow Condensed and IBM Plex Mono web fonts have their SIL
Open Font Licenses in `assets/fonts/` and in the built page.
