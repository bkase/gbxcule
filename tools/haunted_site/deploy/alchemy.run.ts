import * as Cloudflare from "@alchemy.run/cloudflare";
import { retain } from "alchemy/RemovalPolicy";
import { make as makeStack } from "alchemy/Stack";
import { localState } from "alchemy/State";
import * as Effect from "effect/Effect";
import { readdirSync } from "node:fs";
import { bucketName } from "./film.ts";

const providers = Cloudflare.providers();
const state = localState();
const stackName = "ghostcart";

const stack = makeStack({ name: stackName, providers, state })(
  Effect.gen(function* () {
    // Fail closed if a ROM or any other unexpected file enters the upload directory.
    const assets = new Set(["index.html", "ghostcart.js", "ghostcart-card.png"]);
    const files = readdirSync("./public", { withFileTypes: true });
    if (files.length !== assets.size || files.some((f) => !f.isFile() || !assets.has(f.name))) {
      throw new Error(`Expected public/ to contain only ${[...assets].join(", ")}`);
    }
    const media = yield* Cloudflare.R2.Bucket("Films", { name: bucketName }).pipe(retain());
    const site = yield* Cloudflare.Worker("Site", {
      name: "ghostcart",
      main: "./worker.ts",
      compatibility: { date: "2026-11-01" },
      workersDev: false,
      domain: "ghostcart.bkase.app",
      assets: { directory: "./public", runWorkerFirst: ["/film.mp4"] },
      env: { FILMS: media },
    });

    return { bucketName: media.bucketName, siteUrl: site.url, workerName: site.workerName };
  }),
);

export default Object.assign(stack, { stackName, providers, state });
