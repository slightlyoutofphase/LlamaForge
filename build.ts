/**
 * @packageDocumentation
 * Bun production build script for the LlamaForge client and server bundles.
 */

import { rm } from "node:fs/promises";
import path from "node:path";
import tailwind from "bun-plugin-tailwind";

/**
 * Builds the static client bundle from `index.html` into `outdir`.
 *
 * Uses root-relative `publicPath: "/"` so assets referenced by `index.html`
 * resolve from `/` even when the browser loads or refreshes a nested SPA route
 * such as `/chat/<id>`.
 *
 * @param outdir - Output directory for the built client assets.
 * @returns The Bun build result.
 */
export async function buildClient(outdir = "./dist/client"): Promise<Bun.BuildOutput> {
  const resolvedOutdir = path.resolve(outdir);
  await rm(resolvedOutdir, { recursive: true, force: true });

  // Static HTML build: bun processes <script src> + <link rel="stylesheet">, hashes assets, etc.
  // Root-relative publicPath ensures nested SPA routes like /chat/<id> resolve chunks from /.
  const result = await Bun.build({
    entrypoints: ["./index.html"],
    outdir: resolvedOutdir,
    publicPath: "/",
    target: "browser", // default, but explicit is nice
    format: "esm", // default

    minify: true,
    splitting: true, // off by default

    // If you use process.env.PUBLIC_* in client code:
    env: "PUBLIC_*", // prefix-style env inlining

    // Needed if your CSS contains @import "tailwindcss"; etc.
    plugins: [tailwind],
  });

  if (!result.success) {
    throw new AggregateError(result.logs, "Client build failed");
  }

  return result;
}

/**
 * Builds the Bun server bundle and worker entrypoint into `outdir`.
 *
 * @param outdir - Output directory for the built server bundles.
 * @returns The Bun build result.
 */
export async function buildServer(outdir = "./dist/server"): Promise<Bun.BuildOutput> {
  const resolvedOutdir = path.resolve(outdir);
  await rm(resolvedOutdir, { recursive: true, force: true });

  const result = await Bun.build({
    entrypoints: ["./src/server/index.ts", "./src/server/builtinTools/calculateWorker.ts"],
    outdir: resolvedOutdir,
    target: "bun", // same as: bun build ... --target bun
    format: "esm", // default

    // optional, but common:
    // sourcemap: "linked", // if you want stack traces mapped
    minify: true,
  });

  if (!result.success) {
    throw new AggregateError(result.logs, "Server build failed");
  }

  return result;
}

if (import.meta.main) {
  try {
    await buildClient();
    await buildServer();
    console.log("Build complete: dist/client + dist/server");
  } catch (e) {
    // Bun.build throws an AggregateError on failure (per docs); printing it is usually enough.
    console.error(e);
    process.exit(1);
  }
}
