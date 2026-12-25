# Haunted Neural Red

A two-minute film in 30 shots. Blood's motion package drives the camera, cuts,
type and object animation. The Python renderer draws the cartridge, handheld,
chip and LCDs with OpenGL. The final MP4 includes a selectable English caption track.

## What the footage shows

- The wall of screens uses different moments from the same PyBoy capture.
  The GPU figures come from the [GB10 training benchmark](../../blood/NO_PYTORCH.md).
  Its fresh-start native PPO run measured 140,403 decisions per second across
  32,768 environments. At 24 frames per decision the reported aggregate is
  3,369,667 frames per second, or about 15.6 hours of game time per second.
  Speed varies with the game states and the training job.
- The [training notes](../../blood/NEURAL_RL_LAB.md) describe the demonstrations,
  reinforcement learning, failure replay, 16 memory bits and cabin experiment.
  The Hopfield shot uses the [release weights](../haunted_neural_rl/checkpoint)
  and a recorded observation to show how an expert chooses a direction.
- The [cartridge code](../../src/gbxcule/rl/haunted_sm83.py) runs inference on
  the Game Boy CPU. The seven-HP finish comes from the `hofP_hold22` run.
  The five [cold-boot traces](../haunted_neural_rl/traces) cover two PyBoy and
  three Blood runs with specific input schedules. All five reached the Hall of
  Fame in emulation. Physical hardware was outside the test.

## Render from the repository root

Use Linux with EGL and OpenGL 4.3, FFmpeg with libx264, uv and Blood 0.0.22.
The timing script builds a separate Blood workspace under `target/film` and
runs the edit tests before generating the animation curves.

```bash
uv sync --frozen
uv pip install moderngl==5.13.0 scipy==1.13.1
bash tools/haunted_film/timing.sh
mkdir -p target/film/{fonts,sound}
for face in anton/Anton-Regular barlow/Barlow-BlackItalic barlow/Barlow-SemiBold \
  barlowcondensed/BarlowCondensed-BlackItalic barlowcondensed/BarlowCondensed-Bold \
  ibmplexmono/IBMPlexMono-SemiBold silkscreen/Silkscreen-Bold; do
  curl -fsSL "https://raw.githubusercontent.com/google/fonts/main/ofl/$face.ttf" \
    -o "target/film/fonts/${face#*/}.ttf"
done
```

The ROM, gameplay and audio stay local. To use an existing capture, link
`target/film/lcd.gray` to the original 160×144 grayscale recording sampled
every sixth frame. To make a new capture from your own `red.gb`, follow the
[release build instructions](../../blood/NEURAL_RL_LAB.md) and allow 13.1 GB.

```bash
uv run --no-sync python -m tools.haunted_neural_rl.native hofP --backend pyboy \
  --profiles hold22 --frames 3410400 --capture
ln -s ../neural/hofP_hold22.gray target/film/lcd.gray
uv run --no-sync python tools/haunted_film/film.py --frame 252
```

For the full render, provide a 120-second stereo mix at 48 kHz in
`target/film/sound/master.wav`. You can extract it from a finished copy with
`ffmpeg -i Haunted-Neural-Red.mp4 -vn -ar 48000 -ac 2 target/film/sound/master.wav`.
The optional `sound.py` remix uses the original six 20-second voice tracks
(`vo0.wav` through `vo5.wav`), `score.wav` and `foley.wav` as 16-bit stereo PCM
in the same directory.

```bash
uv run --no-sync python tools/haunted_film/film.py --output target/Haunted-Neural-Red-master.mp4
ffmpeg -i target/Haunted-Neural-Red-master.mp4 -map 0 -c:v libx264 -preset medium \
  -crf 20 -maxrate 6200k -bufsize 10500k -g 60 -pix_fmt yuv420p -c:a copy -c:s copy \
  -movflags +faststart target/Haunted-Neural-Red.mp4
```
