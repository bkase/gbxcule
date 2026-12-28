# Haunted Neural Red homepage

[Open Ghostcart](https://ghostcart.bkase.app/) or build a local copy.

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

## Ghostcart on Cloudflare

The [Alchemy stack](deploy/alchemy.run.ts) attaches `ghostcart.bkase.app` to
the `ghostcart` Worker. Cloudflare serves three static files. The
[media handler](deploy/worker.ts) serves only `/film.mp4` from the private
`ghostcart-media` R2 bucket. Byte ranges let the player seek in the 1080p film.

The hosted page puts X and Open Graph metadata at the start of `index.html`
and links to the [2:1 preview](ghostcart-card.png). To keep the HTML small
for crawlers, the browser loads the patch, geometry and application together
from `ghostcart.js` on page load. The HTML pins the script's SHA-256 digest.
The offline build embeds the same script directly.

Build the release and prepare the public files from the repository root.

```sh
uv run --no-sync python tools/haunted_site/build.py --stream --dest tools/haunted_site/deploy/public
```

The production directory on the MacBook is `~/Documents/ghostcart-deploy`.
Run Alchemy there with the personal Cloudflare profile for `bkase.app`.
Copy the updated deployment sources and the three files in `public/` there,
preserving its local `.alchemy/` state. Keep credentials outside `public/`.
For a page-only update run the checks, inspect the plan and deploy.

```sh
cd ~/Documents/ghostcart-deploy
bun install --frozen-lockfile
bun run check
bun run plan --profile personal
bun run deploy --profile personal
```

### Publishing a film

The page supplies its own English WebVTT captions. An additional embedded
subtitle track in the MP4 can prevent playback in WebKit. Remux the release
without re-encoding the audio or video.

```sh
ffmpeg -i Haunted-Neural-Red-v2.mp4 -map 0:v:0 -map 0:a:0 -movflags +faststart \
  -c copy Haunted-Neural-Red-v2-web.mp4
```

For a new deployment create the bucket first, upload the reviewed web copy
once, then deploy the site.

```sh
bun run deploy --profile personal --include Films
bun run upload /path/to/Haunted-Neural-Red-v2-web.mp4
bun run deploy --profile personal
```

The [uploader](deploy/upload.ts) reads `CLOUDFLARE_ACCOUNT_ID` and
`CLOUDFLARE_API_TOKEN` from the environment and verifies the film against
[its SHA-256](deploy/film.ts) before sending it. To replace the film,
update the digest, upload the new MP4, then deploy. Each release reads its own
object key, so an earlier Worker version can still play its original video.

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
node check.mjs --production
```

The production check compares both the browser and Twitterbot responses to
`deploy/public/index.html` and checks the public PNG against the source art.
It blocks network access before selecting a ROM and tests seeking to 1:45.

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
