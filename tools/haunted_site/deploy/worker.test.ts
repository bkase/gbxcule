import { expect, test } from "bun:test";
import { filmKey } from "./film.ts";
import worker from "./worker.ts";

const etag = '"v2"';
const content = "0123456789";

async function serve(init: RequestInit = {}, path = "/film.mp4") {
  const reads: string[] = [];
  const bucket = {
    async head(key: string) {
      reads.push(key);
      return { size: content.length, httpEtag: etag };
    },
    async get(key: string, options?: { range: { offset: number; length: number } }) {
      reads.push(key);
      const range = options?.range;
      const chunk = range ? content.slice(range.offset, range.offset + range.length) : content;
      return { body: new Response(chunk).body };
    },
  };
  const request = new Request("https://ghostcart.bkase.app" + path, init);
  const response = await worker.fetch(request, { FILMS: bucket as unknown as R2Bucket });
  expect(reads.every((key) => key === filmKey)).toBe(true);
  return { response, reads };
}

test("serves MP4 metadata without opening the body", async () => {
  const { response, reads } = await serve({ method: "HEAD" });
  expect(reads).toHaveLength(1);
  expect(response.status).toBe(200);
  expect(response.headers.get("accept-ranges")).toBe("bytes");
  expect(response.headers.get("content-type")).toBe("video/mp4");
  expect(response.headers.get("content-length")).toBe("10");
  expect(response.headers.get("etag")).toBe(etag);
  expect(await response.text()).toBe("");
});

for (const [value, interval, result] of [
  ["bytes=0-1", "0-1", "01"],
  ["bytes=7-", "7-9", "789"],
  ["bytes=8-200", "8-9", "89"],
  ["bytes=-4", "6-9", "6789"],
  ["bytes=-25", "0-9", content],
  ["bytes=4-4", "4-4", "4"],
]) {
  test(`streams ${value} with the requested inclusive bounds`, async () => {
    const { response } = await serve({ headers: { Range: value, "If-Range": etag } });
    expect(response.status).toBe(206);
    expect(response.headers.get("content-range")).toBe(`bytes ${interval}/10`);
    expect(response.headers.get("content-length")).toBe(String(result.length));
    expect(await response.text()).toBe(result);
  });
}

test("returns 416 for unsatisfiable intervals without fetching the body", async () => {
  for (const value of ["bytes=10-", "bytes=-0", "bytes=7-4"]) {
    const { response, reads } = await serve({ headers: { Range: value } });
    expect(response.status).toBe(416);
    expect(response.headers.get("content-range")).toBe("bytes */10");
    expect(reads).toHaveLength(1);
  }
});

test("full playback, unsupported ranges and stale If-Range return the whole movie", async () => {
  for (const headers of [
    new Headers(),
    new Headers({ Range: "bytes=0-1,4-7" }),
    new Headers({ Range: "items=1-4" }),
    new Headers({ Range: "bytes=1-4", "If-Range": '"old"' }),
  ]) {
    const { response } = await serve({ headers });
    expect(response.status).toBe(200);
    expect(response.headers.has("content-range")).toBe(false);
    expect(await response.text()).toBe(content);
  }
});

test("never serves arbitrary keys or accepts uploads", async () => {
  const post = await serve({ method: "POST" });
  expect(post.response.status).toBe(405);
  expect(post.reads).toHaveLength(0);
  const missing = await serve({}, "/other.mp4");
  expect(missing.response.status).toBe(404);
  expect(missing.reads).toHaveLength(0);
});
