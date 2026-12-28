import { bucketName, filmKey, filmSHA } from "./film.ts";

const account = process.env.CLOUDFLARE_ACCOUNT_ID;
const token = process.env.CLOUDFLARE_API_TOKEN;
if (!account || !/^[a-f0-9]{32}$/i.test(account) || !token) {
  throw new Error("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN for the personal account.");
}
if (!Bun.argv[2]) throw new Error("Pass the release MP4 path to bun run upload.");
const bytes = await Bun.file(Bun.argv[2]).arrayBuffer();
if (new Bun.CryptoHasher("sha256").update(bytes).digest("hex") !== filmSHA) {
  throw new Error("This is not the reviewed 1080p film.");
}

const response = await fetch(
  `https://api.cloudflare.com/client/v4/accounts/${account}/r2/buckets/${bucketName}/objects/${filmKey}`,
  {
    method: "PUT",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "video/mp4" },
    body: bytes,
    redirect: "error",
  },
);
if (!response.ok) throw new Error(`R2 upload failed with HTTP ${response.status}.`);
console.log(`Uploaded ${bytes.byteLength} bytes to ${bucketName}/${filmKey}`);
