import { filmKey } from "./film.ts";

type Media = Pick<R2Bucket, "head" | "get">;

// Unsupported or multipart ranges fall back to a full GET. A valid range
// wholly outside the object must return 416 so players can recover.
export function parseRange(header: string | null, size: number) {
  const match = /^bytes=(\d*)-(\d*)$/i.exec(header?.trim() ?? "");
  if (!match || (!match[1] && !match[2])) return null;
  const offset = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
  const end = match[1] && match[2] ? Math.min(size - 1, Number(match[2])) : size - 1;
  if (offset >= size || offset > end) return "unsatisfiable";
  return { offset, length: end - offset + 1 };
}

export default {
  async fetch(request: Request, env: { FILMS: Media }) {
    if (new URL(request.url).pathname !== "/film.mp4") return new Response(null, { status: 404 });
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } });
    }

    const film = await env.FILMS.head(filmKey);
    if (!film) return new Response(null, { status: 404 });
    const headers = new Headers({
      "Content-Type": "video/mp4",
      "Accept-Ranges": "bytes",
      "Content-Length": String(film.size),
      ETag: film.httpEtag,
      "Cache-Control": "public, max-age=3600, no-transform",
      "X-Content-Type-Options": "nosniff",
    });
    if (request.method === "HEAD") return new Response(null, { headers });

    const ifRange = request.headers.get("If-Range");
    const range = ifRange && ifRange !== film.httpEtag
      ? null
      : parseRange(request.headers.get("Range"), film.size);
    if (range === "unsatisfiable") {
      return new Response(null, {
        status: 416,
        headers: { "Content-Range": `bytes */${film.size}`, "Accept-Ranges": "bytes" },
      });
    }
    const object = await env.FILMS.get(filmKey, range ? { range } : undefined);
    if (!object) return new Response(null, { status: 404 });
    if (range) {
      const last = range.offset + range.length - 1;
      headers.set("Content-Length", String(range.length));
      headers.set("Content-Range", `bytes ${range.offset}-${last}/${film.size}`);
    }
    return new Response(object.body, { status: range ? 206 : 200, headers });
  },
};
