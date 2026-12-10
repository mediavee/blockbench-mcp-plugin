/**
 * Live smoke test for the headless server: launches it over stdio exactly as an
 * MCP client would, builds and validates a textured + Molang-animated model, and
 * exercises every render & diagnostic tool on the real built-in WebGPU engine
 * (needs Node 23.6+, npm and a WebGPU-capable GPU; the first run installs the
 * engine's packages into the per-user cache folder).
 *
 * ```sh
 * bun run test:headless:live            # writes to a temporary folder
 * bun run test:headless:live ./out      # keeps the renders in ./out
 * ```
 *
 * @module
 */

import { mkdir, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { encodePng } from "@/lib/png-codec";
import type { ICube } from "./document/schema";
import { creatureModel } from "./test-fixtures";

/** Generates a 64x64 colorful test texture so UV, value, texel-density, and beauty renders show real detail. */
function makeTestTextureDataUrl(): string {
  const w = 64;
  const h = 64;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const checker = (((x >> 3) + (y >> 3)) & 1) === 0;
      rgba[idx] = checker ? 74 + x * 2 : 42 + x;
      rgba[idx + 1] = checker ? 148 + y : 92 + y;
      rgba[idx + 2] = checker ? 110 : 184;
      rgba[idx + 3] = 255;
    }
  }
  return `data:image/png;base64,${encodePng(rgba, w, h).toString("base64")}`;
}

const root = process.argv[2] ? resolve(process.argv[2]) : await mkdtemp(join(tmpdir(), "bb-headless-live-"));
await mkdir(root, { recursive: true });

const doc = creatureModel(true);
// Attach an embedded 64x64 texture and assign it to every cube face so renders exercise textures & UVs.
const texUuid = crypto.randomUUID();
doc.textures = [{ uuid: texUuid, name: "creature_skin", source: makeTestTextureDataUrl(), width: 64, height: 64, uv_width: 64, uv_height: 64 }];
for (const element of doc.elements) {
  if (element.type === "cube") {
    for (const face of Object.values((element as ICube).faces)) {
      face.texture = 0;
    }
  }
}
// Add a Molang animation clip to verify sandboxed evaluateMolang integration inside BBModelLoader.
const headGroup = doc.groups.find((g) => g.name === "head");
if (headGroup !== undefined) {
  doc.animations = [
    ...(doc.animations ?? []),
    {
      uuid: crypto.randomUUID(),
      name: "animation.creature.idle",
      loop: "loop",
      length: 1,
      animators: {
        [headGroup.uuid]: {
          name: "head",
          type: "bone",
          keyframes: [
            {
              uuid: crypto.randomUUID(),
              channel: "rotation",
              time: 0,
              interpolation: "linear",
              data_points: [{ x: "math.sin(q.anim_time * 360) * 15", y: 0, z: 0 }],
            },
            {
              uuid: crypto.randomUUID(),
              channel: "rotation",
              time: 1,
              interpolation: "linear",
              data_points: [{ x: "math.sin(q.anim_time * 360) * 15", y: 0, z: 0 }],
            },
          ],
        },
      },
    },
  ];
}

await Bun.write(join(root, "creature.bbmodel"), JSON.stringify(doc, null, "\t"));

const transport = new StdioClientTransport({
  command: "bun",
  args: ["run", join(import.meta.dir, "index.ts"), "--root", root, "--scratch", join(root, "renders")],
  stderr: "inherit",
});
const client = new Client({ name: "headless-live-smoke", version: "1.0.0" });
await client.connect(transport);

const call = async (name: string, args: Record<string, unknown>): Promise<{ result: CallToolResult; ms: number }> => {
  const t0 = performance.now();
  const result = (await client.callTool({ name, arguments: args })) as CallToolResult;
  const ms = Math.round(performance.now() - t0);
  const texts = result.content.flatMap((part) => (part.type === "text" ? [part.text] : []));
  if (result.isError) throw new Error(`${name} failed: ${texts.join("\n")}`);
  return { result, ms };
};
const images = (result: CallToolResult): number => result.content.filter((part) => part.type === "image").length;

const started = performance.now();
await call("bbmodel_validate", { file: "creature.bbmodel", self_test: true });
await call("bbmodel_validate_animations", { file: "creature.bbmodel" });

const uvMap = await call("bbmodel_uv_map", { file: "creature.bbmodel" });
const sheet = await call("bbmodel_contact_sheet", {
  file: "creature.bbmodel",
  views: ["front", "right", "back", "left", "three-quarter", "top"],
  size: 256,
  icon_scales: true,
  ground: "grid",
});
const filmstrip = await call("bbmodel_filmstrip", {
  file: "creature.bbmodel",
  clip: "animation.creature.walk",
  frames: 6,
  size: 256,
});
const posed = await call("bbmodel_render", {
  file: "creature.bbmodel",
  view: "three-quarter-back",
  clip: "animation.creature.idle",
  time: 0.25,
  width: 384,
  height: 384,
  supersample: 1,
  ground: "grid",
});
const focused = await call("bbmodel_render", {
  file: "creature.bbmodel",
  view: "three-quarter",
  focus: "head",
  isolate: "dim",
  width: 256,
  height: 256,
  supersample: 1,
  lighting: "game",
});

// Exercise all 6 visual diagnostic modes + final beauty check (verifies clean material restore on cached model).
const diagModes = ["silhouette", "value", "wireframe", "uv_checker", "texel_density", "rig", "beauty"] as const;
const diagResults: { mode: string; ms: number; images: number }[] = [];
for (const mode of diagModes) {
  const res = await call("bbmodel_render", {
    file: "creature.bbmodel",
    view: "three-quarter",
    mode,
    width: 256,
    height: 256,
    supersample: 1,
    lighting: "game",
  });
  diagResults.push({ mode, ms: res.ms, images: images(res.result) });
}

await client.close();

const totalMs = Math.round(performance.now() - started);
const expected = 1 + 1 + 1 + 1 + 1 + diagModes.length; // 12 images total
const rendered =
  images(uvMap.result) +
  images(sheet.result) +
  images(filmstrip.result) +
  images(posed.result) +
  images(focused.result) +
  diagResults.reduce((sum, entry) => sum + entry.images, 0);

const diagSummary = diagResults.map((d) => `${d.mode}=${d.ms}ms`).join(", ");
process.stdout.write(
  [
    `Rendered ${rendered}/${expected} images in ${totalMs} ms. Output: ${join(root, "renders")}`,
    `  uv_map: ${uvMap.ms} ms (zero-GPU)`,
    `  contact_sheet (6 views + icon_scales + grid): ${sheet.ms} ms`,
    `  filmstrip (6 frames walk clip): ${filmstrip.ms} ms`,
    `  render (molang idle + 3/4-back + grid): ${posed.ms} ms`,
    `  render (focus:head + isolate:dim): ${focused.ms} ms`,
    `  diagnostics (cached model): ${diagSummary}`,
  ].join("\n") + "\n",
);
if (rendered !== expected) process.exit(1);
