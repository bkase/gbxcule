// Pinned to the Neural Red build in blood/NEURAL_RL_LAB.md.
const SOURCE_SIZE = 1024 * 1024;
const OUTPUT_SIZE = 8 * SOURCE_SIZE;
const SOURCE_SHA = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b";
const OUTPUT_SHA = "d7e399372f0946396348cecf0ec4c789ce37c5240368f1b6ca5e9e7fb1bd954d";

class InputError extends Error {}

const payloads = { patch: "@@PATCH@@", geometry: "@@cartridge.bin.gz@@" };

async function unpack(id) {
  const bytes = Uint8Array.from(atob(payloads[id]), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function digest(bytes) {
  const result = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(result), (b) => b.toString(16).padStart(2, "0")).join("");
}

function applyIPS(source, patch) {
  const rom = new Uint8Array(OUTPUT_SIZE);
  rom.set(source);
  const view = new DataView(patch.buffer, patch.byteOffset, patch.byteLength);
  if (view.getUint32(0) !== 0x50415443 || patch[4] !== 0x48) throw Error("Missing PATCH");
  let p = 5;
  // The linker emits sorted literals, then explicit zero runs for unused banks.
  let end = 0;
  while (p + 3 <= patch.length) {
    const offset = view.getUint16(p) * 256 + patch[p + 2];
    p += 3;
    if (offset === 0x454f46 && p === patch.length && end === rom.length) return rom;
    const literal = view.getUint16(p);
    p += 2;
    const size = literal || view.getUint16(p);
    if (!size || offset < end || offset + size > rom.length) throw Error("Invalid range");
    end = offset + size;
    if (literal) {
      if (p + size > patch.length) throw Error("Truncated literal");
      rom.set(patch.subarray(p, p + size), offset);
      p += size;
    } else {
      rom.fill(view.getUint8(p + 2), offset, end);
      p += 3;
    }
  }
  throw Error("Incomplete patch");
}

async function patchROM(file) {
  if (!window.crypto?.subtle || !window.DecompressionStream)
    throw new InputError("Use a recent browser over HTTPS, localhost, or open the file offline.");
  if (file.size !== SOURCE_SIZE) {
    if (file.size === OUTPUT_SIZE && (await digest(await file.arrayBuffer())) === OUTPUT_SHA)
      throw new InputError("This ROM is already patched. Open it in your Game Boy emulator.");
    if (/\.(zip|7z|rar|gz)$/i.test(file.name))
      throw new InputError("Unzip the archive first, then choose the .gb file inside.");
    throw new InputError("Choose a clean 1 MiB US copy of Pokémon Red (.gb).");
  }
  const source = new Uint8Array(await file.arrayBuffer());
  if ((await digest(source)) !== SOURCE_SHA)
    throw new InputError(
      "This file doesn't match the original US Pokémon Red ROM. Try an unmodified copy.",
    );
  const rom = applyIPS(source, await unpack("patch"));
  if ((await digest(rom)) !== OUTPUT_SHA) throw Error("Unexpected ROM");
  return new Blob([rom], { type: "application/octet-stream" });
}
