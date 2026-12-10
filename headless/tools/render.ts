/**
 * Render & visual diagnostic tools backed by the built-in WebGPU render engine
 * (`../render/bb-render`) plus a zero-GPU pure-TS UV atlas inspector.
 *
 * Renders happen in pooled Node `--serve` worker processes with a 3-slot LRU
 * model cache and single-load batching, so they never block other tool calls or
 * the Blockbench editor. Images are returned inline as PNG content and kept on
 * disk. The renderer reads the model directly when all textures are embedded
 * (zero-copy) or a sanitized copy when workspace PNGs need inlining.
 *
 * @module
 */

import { mkdir, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";
import { decodePng, encodePng, type IRgbaImage } from "@/lib/png-codec";
import { CUBE_FACES, type IBBModel, type ICube, type IMesh, type ITexture, type UvRect } from "../document/schema";
import { boxUvSize, computeBoxUv } from "../geometry/box-uv";
import {
  GROUND_MODES,
  ISOLATE_MODES,
  RENDER_MODES,
  RENDER_PRESETS,
  RENDER_VIEWS,
  type IBatchRenderRequest,
  type IRenderRequest,
  type RenderView,
} from "../render/bb-render";
import {
  compositeGrid,
  createCanvas,
  drawLine,
  drawText,
  fillRect,
  formatViewLabel,
  measureText,
  strokeRect,
  type ICompositeTile,
  type Rgba,
} from "../render/engine/composite";
import { writeRenderInput } from "../render/input";
import { defineTool, fileParam, type IHeadlessContext, type IRegistrableTool } from "../tool";

const clipParams = {
  clip: z.string().optional().describe("Animation clip name or index; renders the pose at time."),
  time: z.number().min(0).default(0).describe("Clip time in seconds."),
};

/** Side effect of the first render, stated so clients can ask before it happens (see `../render/runtime`). */
const FIRST_RENDER_NOTE =
  "The first render on a machine downloads and installs the render engine's packages with npm (three, three-blockbench and Dawn, about 130 MB) into a per-user cache folder; later renders reuse them.";

async function outputPath(context: IHeadlessContext, file: string, label: string, explicit: string | undefined, overwrite = false): Promise<string> {
  if (explicit !== undefined) {
    const target = context.store.resolvePath(explicit, [".png"]);
    if (!overwrite && (await Bun.file(target).exists())) throw new Error(`${target} already exists; pass overwrite: true to replace it.`);
    return target;
  }
  await mkdir(context.scratchDir, { recursive: true, mode: 0o700 });
  const stem = basename(file).replace(/\.bbmodel$/i, "");
  return join(context.scratchDir, `${stem}-${label}-${Date.now().toString(36)}.png`);
}

async function imageContent(path: string): Promise<CallToolResult["content"][number]> {
  const data = Buffer.from(await Bun.file(path).arrayBuffer()).toString("base64");
  return { type: "image", data, mimeType: "image/png" };
}

function pngBufferContent(png: Buffer): CallToolResult["content"][number] {
  return { type: "image", data: png.toString("base64"), mimeType: "image/png" };
}

/** Finds an animation in a `.bbmodel` document using the same matching rules as the render engine's `findClip`. */
function findDocAnimation(doc: IBBModel, query: string): { name: string; length: number } {
  const animations = doc.animations ?? [];
  const index = /^\d+$/.test(query) ? Number(query) : -1;
  const match = animations[index] ?? animations.find((anim) => anim.name === query || anim.name === `animation.${query}`);
  if (match !== undefined) return { name: match.name, length: match.length ?? 0 };
  const available = animations.map((anim, i) => `  ${i}: ${anim.name} (${(anim.length ?? 0).toFixed(2)}s)`).join("\n");
  throw new Error(`No clip matches "${query}". Available clips:\n${available || "  (none)"}`);
}

// ---------------------------------------------------------------------------
// 1. bbmodel_render
// ---------------------------------------------------------------------------

const renderTool = defineTool({
  name: "bbmodel_render",
  title: "Render Model",
  description: `Renders a .bbmodel file to a PNG with headless three.js WebGPU, without Blockbench. Supports beauty and 6 visual diagnostic modes (silhouette, value, wireframe, uv_checker, texel_density, rig), custom camera angles, ground grid, focus/isolate framing, and animation posing. Views are relative to the model's front (-Z). ${FIRST_RENDER_NOTE}`,
  parameters: {
    file: fileParam,
    view: z.enum(RENDER_VIEWS).default("three-quarter"),
    mode: z.enum(RENDER_MODES).default("beauty").describe("Visual mode: beauty, silhouette, value (Rec.709 grayscale), wireframe, uv_checker, texel_density, or rig."),
    preset: z.enum(RENDER_PRESETS).optional().describe("Built-in render preset; icon is orthographic with a transparent background."),
    width: z.number().int().min(64).max(4096).default(768),
    height: z.number().int().min(64).max(4096).default(768),
    supersample: z.union([z.literal(1), z.literal(2)]).default(2).describe("Internal resolution multiplier (1 = 4x MSAA fast, 2 = 2x SSAA crisp)."),
    azimuth: z.number().min(-3600).max(3600).optional().describe("Explicit camera azimuth in degrees (0 = front -Z, 90 = right +X). Overrides view."),
    elevation: z.number().min(-89.9).max(89.9).optional().describe("Explicit camera elevation in degrees above horizon. Overrides view."),
    fov: z.number().min(5).max(120).optional().describe("Vertical field of view in degrees (perspective camera)."),
    padding: z.number().min(1).max(4).optional().describe("Framing margin multiplier (default 1.08)."),
    background: z.string().optional().describe('Hex color (#rgb/#rrggbb) or "transparent".'),
    transparent: z.boolean().default(false),
    orthographic: z.boolean().default(false),
    lighting: z.enum(["studio", "outdoor", "flat", "game"]).optional().describe("game: the texture's own colours under Minecraft's per-face shade."),
    texture_filter: z.enum(["auto", "nearest", "smooth"]).optional().describe("Texture filtering policy (auto keeps pixel art crisp and smooths HD atlases)."),
    shadows: z.boolean().optional().describe("Enable or disable shadow maps."),
    ground: z.enum(GROUND_MODES).optional().describe("Ground plane: shadow, solid, grid (16-unit Minecraft block grid + red X / blue -Z front axes), or none."),
    focus: z.string().optional().describe("Group or element name/UUID to frame tightly."),
    isolate: z.enum(ISOLATE_MODES).default("none").describe("When focus is set: none, dim (translucent ghost), or hide non-focused parts."),
    output: z.string().optional().describe("PNG path inside the workspace; defaults to a scratch file outside it."),
    overwrite: z.boolean().default(false).describe("Allow output to replace an existing PNG."),
    ...clipParams,
  },
  // Not read-only: an explicit output path writes into the workspace, and may replace a PNG there.
  readOnly: false,
  destructive: true,
  // The first render installs packages from the npm registry.
  openWorld: true,
  async execute(args, context) {
    const snapshot = await context.store.read(args.file);
    const output = await outputPath(context, snapshot.path, args.mode === "beauty" ? args.view : `${args.view}-${args.mode}`, args.output, args.overwrite);
    const input = await writeRenderInput(context.store, snapshot.path, context.scratchDir, {
      doc: snapshot.doc as Record<string, unknown>,
      revision: snapshot.revision,
    });
    const request: IRenderRequest = {
      input: input.path,
      output,
      modelKey: input.modelKey,
      view: args.view,
      mode: args.mode,
      preset: args.preset,
      width: args.width,
      height: args.height,
      supersample: args.supersample,
      azimuth: args.azimuth,
      elevation: args.elevation,
      fov: args.fov,
      padding: args.padding,
      background: args.background,
      transparent: args.transparent,
      orthographic: args.orthographic,
      lighting: args.lighting,
      textureFilter: args.texture_filter,
      shadows: args.shadows,
      ground: args.ground,
      focus: args.focus,
      isolate: args.isolate,
      ...(args.clip === undefined ? {} : { clip: args.clip, time: args.time }),
    };
    const outcome = await context.renderer.render(request).finally(() => input.dispose());
    const warnings = input.warnings.length > 0 ? { warnings: input.warnings } : {};
    return {
      content: [
        { type: "text", text: JSON.stringify({ path: outcome.output, view: args.view, mode: args.mode, milliseconds: outcome.milliseconds, ...warnings }) },
        await imageContent(outcome.output),
      ],
    };
  },
});

// ---------------------------------------------------------------------------
// 2. bbmodel_contact_sheet
// ---------------------------------------------------------------------------

const DEFAULT_SHEET_VIEWS: RenderView[] = ["front", "right", "back", "left", "three-quarter", "top"];

const contactSheetTool = defineTool({
  name: "bbmodel_contact_sheet",
  title: "Render Contact Sheet",
  description: `Renders several named views of a .bbmodel (front, right, back, left, three-quarter, top by default) in a single-load batch and stitches them into ONE labeled composite PNG grid (or individual PNGs when composite: false). Supports icon_scales (16px/32px/64px HUD readability strip), diagnostic modes, ground grid, focus/isolate, and animation posing. ${FIRST_RENDER_NOTE}`,
  parameters: {
    file: fileParam,
    views: z.array(z.enum(RENDER_VIEWS)).min(1).max(9).default(DEFAULT_SHEET_VIEWS),
    size: z.number().int().min(64).max(2048).default(384).describe("Width and height of each view tile."),
    supersample: z.union([z.literal(1), z.literal(2)]).default(1).describe("Internal resolution multiplier (default 1; already 4x MSAA)."),
    orthographic: z.boolean().default(true),
    lighting: z.enum(["studio", "outdoor", "flat", "game"]).default("game"),
    mode: z.enum(RENDER_MODES).default("beauty").describe("Visual mode: beauty, silhouette, value, wireframe, uv_checker, texel_density, or rig."),
    background: z.string().optional().describe('Hex color (#rgb/#rrggbb) or "transparent".'),
    ground: z.enum(GROUND_MODES).optional().describe("Ground plane: shadow, solid, grid, or none."),
    focus: z.string().optional().describe("Group or element name/UUID to frame tightly."),
    isolate: z.enum(ISOLATE_MODES).default("none").describe("When focus is set: none, dim, or hide non-focused parts."),
    composite: z.boolean().optional().describe("Stitch all views into ONE labeled PNG grid (default true on built-in engine; set false for individual PNGs)."),
    icon_scales: z.boolean().default(false).describe("Append a 16px / 32px / 64px icon-scale readability strip of the hero 3/4 view (composite mode)."),
    columns: z.number().int().min(1).max(6).optional().describe("Grid columns for composite mode; auto-selected when omitted."),
    output: z.string().optional().describe("Composite PNG path inside the workspace (composite mode); defaults to a scratch file."),
    overwrite: z.boolean().default(false).describe("Allow output to replace an existing PNG."),
    ...clipParams,
  },
  // Not read-only: images are written to the scratch folder (or workspace output), and the first render installs packages.
  readOnly: false,
  destructive: true,
  openWorld: true,
  async execute(args, context) {
    const snapshot = await context.store.read(args.file);
    const useComposite = args.composite ?? context.renderer.supportsBatch;
    const input = await writeRenderInput(context.store, snapshot.path, context.scratchDir, {
      doc: snapshot.doc as Record<string, unknown>,
      revision: snapshot.revision,
    });

    // Fast path: single-load batch render on the built-in `--serve` engine.
    if (context.renderer.supportsBatch) {
      if (useComposite) {
        const outFile = await outputPath(context, snapshot.path, args.mode === "beauty" ? "sheet" : `sheet-${args.mode}`, args.output, args.overwrite);
        const heroIndex = args.views.indexOf("three-quarter");
        const batchReq: IBatchRenderRequest = {
          input: input.path,
          modelKey: input.modelKey,
          width: args.size,
          height: args.size,
          supersample: args.supersample,
          background: args.background,
          mode: args.mode,
          focus: args.focus,
          isolate: args.isolate,
          camera: { orthographic: args.orthographic },
          lighting: { preset: args.lighting, ...(args.ground === undefined ? {} : { ground: args.ground }) },
          ...(args.clip === undefined ? {} : { clip: args.clip }),
          shots: args.views.map((view) => ({
            label: formatViewLabel(view),
            view,
            ...(args.clip === undefined ? {} : { time: args.time }),
          })),
          composite: {
            output: outFile,
            columns: args.columns,
            iconScales: args.icon_scales,
            heroTileIndex: heroIndex >= 0 ? heroIndex : 0,
          },
        };
        const outcome = await context.renderer.renderBatch(batchReq).finally(() => input.dispose());
        const warnings = input.warnings.length > 0 ? { warnings: input.warnings } : {};
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify({
                path: outFile,
                composite: true,
                views: args.views,
                size: args.size,
                dimensions: [outcome.width, outcome.height],
                model_dimensions: outcome.modelDimensions,
                mode: args.mode,
                lighting: args.lighting,
                icon_scales: args.icon_scales,
                milliseconds: outcome.milliseconds,
                ...warnings,
              }),
            },
            await imageContent(outFile),
          ],
        };
      }

      // Single-load batch returning individual PNGs (`composite: false`).
      const shotOutputs = await Promise.all(args.views.map((view) => outputPath(context, snapshot.path, view, undefined)));
      const batchReq: IBatchRenderRequest = {
        input: input.path,
        modelKey: input.modelKey,
        width: args.size,
        height: args.size,
        supersample: args.supersample,
        background: args.background,
        mode: args.mode,
        focus: args.focus,
        isolate: args.isolate,
        camera: { orthographic: args.orthographic },
        lighting: { preset: args.lighting, ...(args.ground === undefined ? {} : { ground: args.ground }) },
        ...(args.clip === undefined ? {} : { clip: args.clip }),
        shots: args.views.map((view, idx) => ({
          label: formatViewLabel(view),
          view,
          output: shotOutputs[idx]!,
          ...(args.clip === undefined ? {} : { time: args.time }),
        })),
      };
      const outcome = await context.renderer.renderBatch(batchReq).finally(() => input.dispose());
      const content = await Promise.all(
        args.views.map(async (view, idx) => [
          { type: "text" as const, text: `${view}: ${outcome.outputs[idx]!}` },
          await imageContent(outcome.outputs[idx]!),
        ]),
      );
      const warnings = input.warnings.length > 0 ? [{ type: "text" as const, text: JSON.stringify({ warnings: input.warnings }) }] : [];
      return { content: [...content.flat(), ...warnings] };
    }

    // Fallback for external `--bb-render` CLI: render each view via CLI args.
    const renders = await Promise.all(
      args.views.map(async (view) => {
        const output = await outputPath(context, snapshot.path, view, undefined);
        const outcome = await context.renderer.render({
          input: input.path,
          output,
          view,
          width: args.size,
          height: args.size,
          supersample: args.supersample,
          orthographic: args.orthographic,
          lighting: args.lighting,
          mode: args.mode,
          background: args.background,
          ground: args.ground,
          focus: args.focus,
          isolate: args.isolate,
          ...(args.clip === undefined ? {} : { clip: args.clip, time: args.time }),
        });
        return { view, outcome };
      }),
    ).finally(() => input.dispose());

    if (useComposite) {
      const tiles: ICompositeTile[] = await Promise.all(
        renders.map(async ({ view, outcome }) => {
          const decoded = decodePng(new Uint8Array(await Bun.file(outcome.output).arrayBuffer()));
          return { label: formatViewLabel(view), width: decoded.width, height: decoded.height, data: decoded.data };
        }),
      );
      const sheet = compositeGrid(tiles, {
        columns: args.columns,
        iconScales: args.icon_scales,
        footer: `${snapshot.doc.name || basename(snapshot.path, ".bbmodel")} | ${args.lighting} | ${args.mode}`,
      });
      const outFile = await outputPath(context, snapshot.path, "sheet", args.output, args.overwrite);
      const png = encodePng(sheet.data, sheet.width, sheet.height);
      await writeFile(outFile, png);
      const warnings = input.warnings.length > 0 ? { warnings: input.warnings } : {};
      return {
        content: [
          { type: "text", text: JSON.stringify({ path: outFile, composite: true, views: args.views, ...warnings }) },
          pngBufferContent(png),
        ],
      };
    }

    const content = await Promise.all(
      renders.map(async ({ view, outcome }) => [{ type: "text" as const, text: `${view}: ${outcome.output}` }, await imageContent(outcome.output)]),
    );
    const warnings = input.warnings.length > 0 ? [{ type: "text" as const, text: JSON.stringify({ warnings: input.warnings }) }] : [];
    return { content: [...content.flat(), ...warnings] };
  },
});

// ---------------------------------------------------------------------------
// 3. bbmodel_filmstrip
// ---------------------------------------------------------------------------

const filmstripTool = defineTool({
  name: "bbmodel_filmstrip",
  title: "Render Animation Filmstrip",
  description: `Renders multiple evenly spaced timestamps (or explicit times) of an animation clip from a fixed camera (with unified bounds across the whole motion) into ONE labeled composite filmstrip PNG in a single call. ${FIRST_RENDER_NOTE}`,
  parameters: {
    file: fileParam,
    clip: z.string().min(1).describe("Animation clip name (with or without animation. prefix) or zero-based index."),
    frames: z.number().int().min(2).max(12).default(6).describe("Number of evenly spaced frames across the clip (ignored when times is provided)."),
    times: z.array(z.number().min(0)).min(1).max(12).optional().describe("Explicit clip timestamps in seconds (overrides frames)."),
    view: z.enum(RENDER_VIEWS).default("three-quarter"),
    azimuth: z.number().min(-3600).max(3600).optional(),
    elevation: z.number().min(-89.9).max(89.9).optional(),
    size: z.number().int().min(64).max(1024).default(320).describe("Width and height of each filmstrip frame tile."),
    supersample: z.union([z.literal(1), z.literal(2)]).default(1),
    orthographic: z.boolean().default(false),
    lighting: z.enum(["studio", "outdoor", "flat", "game"]).default("game"),
    mode: z.enum(RENDER_MODES).default("beauty"),
    background: z.string().optional(),
    ground: z.enum(GROUND_MODES).default("grid").describe("Defaults to grid so ground contact and foot sliding are immediately visible."),
    focus: z.string().optional(),
    isolate: z.enum(ISOLATE_MODES).default("none"),
    columns: z.number().int().min(1).max(6).optional(),
    output: z.string().optional().describe("PNG path inside the workspace; defaults to a scratch file."),
    overwrite: z.boolean().default(false).describe("Allow output to replace an existing PNG."),
  },
  readOnly: false,
  destructive: true,
  openWorld: true,
  async execute(args, context) {
    const snapshot = await context.store.read(args.file);
    const anim = findDocAnimation(snapshot.doc, args.clip);
    const times = args.times !== undefined
      ? args.times
      : anim.length <= 0
        ? [0]
        : Array.from({ length: args.frames }, (_, i) => Number(((anim.length * i) / (args.frames - 1)).toFixed(4)));

    const outFile = await outputPath(context, snapshot.path, `filmstrip-${anim.name.replace(/[^a-z0-9._-]+/gi, "_")}`, args.output, args.overwrite);
    const input = await writeRenderInput(context.store, snapshot.path, context.scratchDir, {
      doc: snapshot.doc as Record<string, unknown>,
      revision: snapshot.revision,
    });

    if (context.renderer.supportsBatch) {
      const batchReq: IBatchRenderRequest = {
        input: input.path,
        modelKey: input.modelKey,
        width: args.size,
        height: args.size,
        supersample: args.supersample,
        background: args.background,
        mode: args.mode,
        focus: args.focus,
        isolate: args.isolate,
        camera: {
          view: args.view,
          azimuth: args.azimuth,
          elevation: args.elevation,
          orthographic: args.orthographic,
        },
        lighting: { preset: args.lighting, ground: args.ground },
        clip: args.clip,
        unifiedTimeBounds: true,
        shots: times.map((t) => ({
          label: `t=${t.toFixed(2)}s`,
          time: t,
        })),
        composite: {
          output: outFile,
          columns: args.columns,
        },
      };
      const outcome = await context.renderer.renderBatch(batchReq).finally(() => input.dispose());
      const warnings = input.warnings.length > 0 ? { warnings: input.warnings } : {};
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              path: outFile,
              clip: outcome.clip ?? anim.name,
              duration: outcome.clipDuration ?? anim.length,
              times,
              view: args.view,
              mode: args.mode,
              dimensions: [outcome.width, outcome.height],
              model_dimensions: outcome.modelDimensions,
              milliseconds: outcome.milliseconds,
              ...warnings,
            }),
          },
          await imageContent(outFile),
        ],
      };
    }

    // External CLI fallback: render each timestamp individually and stitch into one PNG.
    const started = performance.now();
    const tiles: ICompositeTile[] = [];
    try {
      for (const t of times) {
        const tmp = await outputPath(context, snapshot.path, `f-${t.toFixed(2)}`, undefined);
        await context.renderer.render({
          input: input.path,
          output: tmp,
          view: args.view,
          azimuth: args.azimuth,
          elevation: args.elevation,
          width: args.size,
          height: args.size,
          supersample: args.supersample,
          orthographic: args.orthographic,
          lighting: args.lighting,
          mode: args.mode,
          background: args.background,
          ground: args.ground,
          focus: args.focus,
          isolate: args.isolate,
          clip: args.clip,
          time: t,
        });
        const decoded = decodePng(new Uint8Array(await Bun.file(tmp).arrayBuffer()));
        tiles.push({ label: `t=${t.toFixed(2)}s`, width: decoded.width, height: decoded.height, data: decoded.data });
      }
    } finally {
      await input.dispose();
    }
    const sheet = compositeGrid(tiles, {
      columns: args.columns,
      footer: `${snapshot.doc.name || basename(snapshot.path, ".bbmodel")} | ${anim.name} | ${args.lighting} | ${args.mode}`,
    });
    const png = encodePng(sheet.data, sheet.width, sheet.height);
    await writeFile(outFile, png);
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({
            path: outFile,
            clip: anim.name,
            duration: anim.length,
            times,
            view: args.view,
            mode: args.mode,
            dimensions: [sheet.width, sheet.height],
            milliseconds: Math.round(performance.now() - started),
          }),
        },
        pngBufferContent(png),
      ],
    };
  },
});

// ---------------------------------------------------------------------------
// 4. bbmodel_uv_map (ZERO-GPU pure-TS UV atlas & texture inspector)
// ---------------------------------------------------------------------------

const UV_PALETTE: readonly Rgba[] = [
  [56, 189, 248, 255],  // sky
  [74, 222, 128, 255],  // green
  [250, 204, 21, 255],  // yellow
  [251, 146, 60, 255],  // orange
  [192, 132, 252, 255], // purple
  [45, 212, 191, 255],  // teal
  [248, 113, 113, 255], // coral
  [129, 140, 248, 255], // indigo
  [163, 230, 53, 255],  // lime
  [244, 114, 182, 255], // pink
];

const OVERLAP_MAGENTA: Rgba = [255, 0, 215, 165];
const OVERLAP_EDGE: Rgba = [255, 40, 230, 255];
const OOB_RED: Rgba = [255, 48, 48, 255];

interface IUvIsland {
  elementName: string;
  faceName: string;
  color: Rgba;
  minU: number;
  minV: number;
  maxU: number;
  maxV: number;
  /** Optional polygon points in UV coordinates for mesh faces. */
  polygon?: readonly (readonly [number, number])[];
  outOfBounds: boolean;
}

function selectTexture(doc: IBBModel, query: number | string | undefined): { texture: ITexture | undefined; index: number | undefined } {
  const textures = doc.textures ?? [];
  if (textures.length === 0) return { texture: undefined, index: undefined };
  if (query === undefined) return { texture: textures[0], index: 0 };
  if (typeof query === "number") {
    const tex = textures[query];
    if (tex === undefined) throw new Error(`Texture index ${query} out of range (model has ${textures.length} textures).`);
    return { texture: tex, index: query };
  }
  const byIdx = /^\d+$/.test(query) ? Number(query) : -1;
  if (byIdx >= 0 && byIdx < textures.length) return { texture: textures[byIdx], index: byIdx };
  const idx = textures.findIndex((t) => t.uuid === query || t.name === query || t.name.toLowerCase() === query.toLowerCase());
  if (idx >= 0) return { texture: textures[idx], index: idx };
  throw new Error(`No texture matches "${query}". Available: ${textures.map((t, i) => `${i}:${t.name}`).join(", ")}`);
}

async function decodeTexturePixels(context: IHeadlessContext, modelPath: string, texture: ITexture | undefined): Promise<IRgbaImage | undefined> {
  if (texture === undefined) return undefined;
  const source = texture.source;
  if (typeof source === "string" && source.startsWith("data:")) {
    const comma = source.indexOf(",");
    if (comma > 0) {
      const bytes = Buffer.from(source.slice(comma + 1), "base64");
      return decodePng(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    }
  }
  const rel = typeof texture.relative_path === "string" ? texture.relative_path : undefined;
  const abs = typeof texture.path === "string" ? texture.path : undefined;
  for (const link of [rel, abs]) {
    if (!link) continue;
    try {
      const target = context.store.resolvePath(resolve(dirname(modelPath), link), [".png"]);
      const file = Bun.file(target);
      if (await file.exists()) {
        return decodePng(new Uint8Array(await file.arrayBuffer()));
      }
    } catch {
      // Outside workspace or unreadable; fall through to checkerboard canvas.
    }
  }
  return undefined;
}

function faceMatchesTexture(
  faceTex: number | string | null | undefined,
  targetIdx: number | undefined,
  targetUuid: string | undefined,
  totalTextures: number,
): boolean {
  if (faceTex === null) return false; // Disabled face.
  if (totalTextures <= 1 || targetIdx === undefined) return true;
  if (faceTex === undefined) return targetIdx === 0;
  if (typeof faceTex === "number") return faceTex === targetIdx;
  return faceTex === targetUuid || faceTex === String(targetIdx);
}

/** Ray-casting point-in-polygon check for mesh UV rasterization. */
function pointInPolygon(px: number, py: number, poly: readonly (readonly [number, number])[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i]![0];
    const yi = poly[i]![1];
    const xj = poly[j]![0];
    const yj = poly[j]![1];
    const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

const FACE_SHORT: Record<string, string> = {
  north: "N",
  south: "S",
  east: "E",
  west: "W",
  up: "U",
  down: "D",
};

const uvMapTool = defineTool({
  name: "bbmodel_uv_map",
  title: "Inspect UV Map",
  description:
    "Zero-GPU (< 15 ms) pure-TS UV atlas & texture inspector. Renders a model's texture upscaled with crisp colored wireframe overlays for every cube/mesh face UV island, highlights overlapping UV regions in bright magenta, draws face/element labels, and returns structured UV stats (coverage %, overlap count, out-of-bounds count).",
  parameters: {
    file: fileParam,
    texture: z.union([z.number().int().min(0), z.string()]).optional().describe("Texture index, UUID, or name (defaults to texture 0, or a blank UV canvas if untextured)."),
    scale: z.number().int().min(1).max(32).optional().describe("Integer upscale factor (auto-chosen to target ~512px when omitted)."),
    show_labels: z.boolean().default(true).describe("Draw element/face labels inside UV islands that fit."),
    output: z.string().optional().describe("PNG path inside the workspace; defaults to a scratch file."),
    overwrite: z.boolean().default(false).describe("Allow output to replace an existing PNG."),
  },
  readOnly: false,
  destructive: true,
  openWorld: false,
  async execute(args, context) {
    const started = performance.now();
    const snapshot = await context.store.read(args.file);
    const doc = snapshot.doc;
    const { texture, index: texIndex } = selectTexture(doc, args.texture);
    const totalTextures = doc.textures?.length ?? 0;

    const uvW = Math.max(1, Math.round(texture?.uv_width ?? doc.resolution?.width ?? 64));
    const uvH = Math.max(1, Math.round(texture?.uv_height ?? doc.resolution?.height ?? 64));
    const decodedTex = await decodeTexturePixels(context, snapshot.path, texture);
    const imgW = decodedTex?.width ?? uvW;
    const imgH = decodedTex?.height ?? uvH;

    // Auto-select integer scale targeting ~512px while capping canvas size at 2048px.
    const maxDim = Math.max(imgW, imgH);
    const autoScale = Math.max(1, Math.min(32, Math.round(512 / maxDim)));
    const requestedScale = args.scale ?? autoScale;
    const scale = Math.max(1, Math.min(requestedScale, Math.max(1, Math.floor(2048 / maxDim))));
    const mapW = imgW * scale;
    const mapH = imgH * scale;
    const headerH = 22;
    const canvasW = Math.max(mapW, 320);
    const mapOffsetX = Math.floor((canvasW - mapW) / 2);
    const canvas = createCanvas(canvasW, headerH + mapH, [18, 21, 29, 255]);

    // 1. Paint subtle dark checkerboard background + nearest-neighbor upscaled texture.
    const checkSize = Math.max(4, Math.min(16, scale));
    for (let y = 0; y < mapH; y++) {
      const ty = Math.floor(y / scale);
      const cy = Math.floor(y / checkSize);
      for (let x = 0; x < mapW; x++) {
        const tx = Math.floor(x / scale);
        const cx = Math.floor(x / checkSize);
        const bgShade = ((cx + cy) & 1) === 0 ? 30 : 38;
        let r = bgShade;
        let g = bgShade + 2;
        let b = bgShade + 6;
        if (decodedTex !== undefined) {
          const si = (ty * imgW + tx) * 4;
          const a = decodedTex.data[si + 3]!;
          if (a === 255) {
            r = decodedTex.data[si]!;
            g = decodedTex.data[si + 1]!;
            b = decodedTex.data[si + 2]!;
          } else if (a > 0) {
            const inv = 255 - a;
            r = (decodedTex.data[si]! * a + r * inv + 127) >> 8;
            g = (decodedTex.data[si + 1]! * a + g * inv + 127) >> 8;
            b = (decodedTex.data[si + 2]! * a + b * inv + 127) >> 8;
          }
        }
        const di = ((headerH + y) * canvasW + (mapOffsetX + x)) * 4;
        canvas.data[di] = r;
        canvas.data[di + 1] = g;
        canvas.data[di + 2] = b;
        canvas.data[di + 3] = 255;
      }
    }

    // 2. Collect every cube and mesh face UV island for this texture.
    const islands: IUvIsland[] = [];
    let elemColorIdx = 0;

    for (const element of doc.elements) {
      if (element.export === false || element.visibility === false) continue;
      const color = UV_PALETTE[elemColorIdx % UV_PALETTE.length]!;
      elemColorIdx++;

      if (element.type === "cube") {
        const cube = element as ICube;
        const isBoxUv = cube.box_uv ?? doc.meta.box_uv;
        const boxLayout = isBoxUv ? computeBoxUv(boxUvSize(cube.from, cube.to), cube.uv_offset ?? [0, 0], cube.mirror_uv === true) : undefined;

        for (const faceName of CUBE_FACES) {
          const savedFace = cube.faces?.[faceName];
          if (savedFace?.texture === null) continue;
          if (!faceMatchesTexture(savedFace?.texture, texIndex, texture?.uuid, totalTextures)) continue;
          const rect: UvRect | undefined = isBoxUv ? (boxLayout?.[faceName] ?? savedFace?.uv) : savedFace?.uv;
          if (rect === undefined) continue;
          const minU = Math.min(rect[0], rect[2]);
          const maxU = Math.max(rect[0], rect[2]);
          const minV = Math.min(rect[1], rect[3]);
          const maxV = Math.max(rect[1], rect[3]);
          if (maxU - minU < 1e-6 || maxV - minV < 1e-6) continue;
          const outOfBounds = minU < -1e-4 || minV < -1e-4 || maxU > uvW + 1e-4 || maxV > uvH + 1e-4;
          islands.push({ elementName: cube.name || cube.uuid.slice(0, 6), faceName, color, minU, minV, maxU, maxV, outOfBounds });
        }
      } else if (element.type === "mesh") {
        const mesh = element as IMesh;
        for (const [faceId, face] of Object.entries(mesh.faces ?? {})) {
          if (!faceMatchesTexture(face.texture, texIndex, texture?.uuid, totalTextures)) continue;
          const pts: [number, number][] = [];
          for (const vid of face.vertices) {
            const p = face.uv?.[vid];
            if (p !== undefined) pts.push([p[0], p[1]]);
          }
          if (pts.length < 3) continue;
          let minU = Infinity;
          let minV = Infinity;
          let maxU = -Infinity;
          let maxV = -Infinity;
          for (const [u, v] of pts) {
            if (u < minU) minU = u;
            if (v < minV) minV = v;
            if (u > maxU) maxU = u;
            if (v > maxV) maxV = v;
          }
          if (maxU - minU < 1e-6 || maxV - minV < 1e-6) continue;
          const outOfBounds = minU < -1e-4 || minV < -1e-4 || maxU > uvW + 1e-4 || maxV > uvH + 1e-4;
          islands.push({
            elementName: mesh.name || mesh.uuid.slice(0, 6),
            faceName: faceId,
            color,
            minU,
            minV,
            maxU,
            maxV,
            polygon: pts,
            outOfBounds,
          });
        }
      }
    }

    // 3. Rasterize UV coverage and overlap grid in actual pixel space (avoiding half-UV false positives at 2x+ density).
    const gridW = Math.min(1024, Math.max(uvW, imgW));
    const gridH = Math.min(1024, Math.max(uvH, imgH));
    const toGridX = gridW / uvW;
    const toGridY = gridH / uvH;
    const totalTexels = gridW * gridH;
    const ownerGrid = new Int32Array(totalTexels).fill(-1);
    const overlapGrid = new Uint8Array(totalTexels);
    let coveredTexels = 0;
    let overlapTexels = 0;
    const overlapPairs = new Map<string, { a: string; b: string; texels: number }>();
    const sharedPairs = new Set<string>();
    const outOfBoundsList: { element: string; face: string; uv: [number, number, number, number] }[] = [];

    const sameRect = (a: IUvIsland, b: IUvIsland): boolean =>
      a.polygon === undefined &&
      b.polygon === undefined &&
      Math.abs(a.minU - b.minU) < 1e-3 &&
      Math.abs(a.minV - b.minV) < 1e-3 &&
      Math.abs(a.maxU - b.maxU) < 1e-3 &&
      Math.abs(a.maxV - b.maxV) < 1e-3;

    for (let i = 0; i < islands.length; i++) {
      const island = islands[i]!;
      if (island.outOfBounds && outOfBoundsList.length < 20) {
        outOfBoundsList.push({
          element: island.elementName,
          face: island.faceName,
          uv: [
            Number(island.minU.toFixed(2)),
            Number(island.minV.toFixed(2)),
            Number(island.maxU.toFixed(2)),
            Number(island.maxV.toFixed(2)),
          ],
        });
      }
      const x0 = Math.max(0, Math.floor(island.minU * toGridX + 1e-5));
      const y0 = Math.max(0, Math.floor(island.minV * toGridY + 1e-5));
      const x1 = Math.min(gridW, Math.ceil(island.maxU * toGridX - 1e-5));
      const y1 = Math.min(gridH, Math.ceil(island.maxV * toGridY - 1e-5));

      for (let ty = y0; ty < y1; ty++) {
        for (let tx = x0; tx < x1; tx++) {
          if (island.polygon !== undefined && !pointInPolygon((tx + 0.5) / toGridX, (ty + 0.5) / toGridY, island.polygon)) continue;
          const idx = ty * gridW + tx;
          const prev = ownerGrid[idx]!;
          if (prev === -1) {
            ownerGrid[idx] = i;
            coveredTexels++;
          } else if (prev !== i) {
            const lo = Math.min(prev, i);
            const hi = Math.max(prev, i);
            const pairKey = `${lo}:${hi}`;
            const a = islands[lo]!;
            const b = islands[hi]!;
            // Exact rect match = intentional mirrored/identical UV sharing, not an accidental overlap.
            if (sameRect(a, b)) {
              sharedPairs.add(pairKey);
              continue;
            }
            if (overlapGrid[idx] === 0) {
              overlapGrid[idx] = 1;
              overlapTexels++;
            }
            const entry = overlapPairs.get(pairKey);
            if (entry !== undefined) {
              entry.texels++;
            } else {
              overlapPairs.set(pairKey, {
                a: `${a.elementName}.${a.faceName}`,
                b: `${b.elementName}.${b.faceName}`,
                texels: 1,
              });
            }
          }
        }
      }
    }

    // 4. Draw magenta overlap highlights ONLY for real accidental overlaps so shared mirrored islands remain legible.
    const uvToPxX = mapW / uvW;
    const uvToPxY = mapH / uvH;
    const gridToPxX = mapW / gridW;
    const gridToPxY = mapH / gridH;
    if (overlapTexels > 0) {
      for (let ty = 0; ty < gridH; ty++) {
        for (let tx = 0; tx < gridW; tx++) {
          if (overlapGrid[ty * gridW + tx] === 0) continue;
          const px = mapOffsetX + Math.floor(tx * gridToPxX);
          const py = headerH + Math.floor(ty * gridToPxY);
          const pw = Math.max(1, Math.ceil((tx + 1) * gridToPxX) - Math.floor(tx * gridToPxX));
          const ph = Math.max(1, Math.ceil((ty + 1) * gridToPxY) - Math.floor(ty * gridToPxY));
          fillRect(canvas, px, py, pw, ph, OVERLAP_MAGENTA);
          if (pw >= 4 && ph >= 4) {
            drawLine(canvas, px, py, px + pw - 1, py + ph - 1, OVERLAP_EDGE);
          }
        }
      }
    }

    // 5. Draw colored translucent fills, wireframe borders, and optional face/element labels.
    for (const island of islands) {
      const strokeColor = island.outOfBounds ? OOB_RED : island.color;
      const fillColor: Rgba = [strokeColor[0], strokeColor[1], strokeColor[2], 36];
      const px0 = mapOffsetX + Math.round(island.minU * uvToPxX);
      const py0 = headerH + Math.round(island.minV * uvToPxY);
      const px1 = mapOffsetX + Math.round(island.maxU * uvToPxX);
      const py1 = headerH + Math.round(island.maxV * uvToPxY);
      const pw = Math.max(1, px1 - px0);
      const ph = Math.max(1, py1 - py0);

      if (island.polygon !== undefined) {
        const pts = island.polygon;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[i]!;
          const b = pts[(i + 1) % pts.length]!;
          drawLine(
            canvas,
            mapOffsetX + a[0] * uvToPxX,
            headerH + a[1] * uvToPxY,
            mapOffsetX + b[0] * uvToPxX,
            headerH + b[1] * uvToPxY,
            strokeColor,
          );
        }
      } else {
        fillRect(canvas, px0, py0, pw, ph, fillColor);
        strokeRect(canvas, px0, py0, pw, ph, strokeColor, 1);
      }

      if (args.show_labels && pw >= 12 && ph >= 11) {
        const shortFace = FACE_SHORT[island.faceName] ?? island.faceName.slice(0, 2).toUpperCase();
        const fullLabel = `${island.elementName}:${shortFace}`;
        const label = measureText(fullLabel, 1).width + 4 <= pw ? fullLabel : shortFace;
        const lw = measureText(label, 1).width;
        if (lw + 2 <= pw) {
          const lx = px0 + Math.floor((pw - lw) / 2);
          const ly = py0 + Math.floor((ph - 7) / 2);
          // 1px dark drop shadow keeps labels crisp over bright textures.
          drawText(canvas, label, lx + 1, ly + 1, [10, 12, 18, 220], 1, pw - 2);
          drawText(canvas, label, lx, ly, [245, 248, 255, 255], 1, pw - 2);
        }
      }
    }

    // 6. Header bar with compact UV telemetry.
    const coveragePct = totalTexels > 0 ? Math.round((coveredTexels / totalTexels) * 1000) / 10 : 0;
    const outOfBoundsCount = islands.filter((island) => island.outOfBounds).length;
    fillRect(canvas, 0, 0, canvasW, headerH, [20, 24, 34, 255]);
    fillRect(canvas, 0, headerH - 1, canvasW, 1, [48, 56, 74, 255]);
    const headerText = `UV ${texture?.name ?? "ATLAS"} | ${imgW}X${imgH} | COV ${coveragePct}% | SHRD ${sharedPairs.size} | OVLP ${overlapPairs.size} | OOB ${outOfBoundsCount}`;
    drawText(canvas, headerText, 6, 7, [226, 232, 240, 255], 1, canvasW - 12);

    const outFile = await outputPath(context, snapshot.path, "uv-map", args.output, args.overwrite);
    const png = encodePng(canvas.data, canvas.width, canvas.height);
    await writeFile(outFile, png);

    const elapsedMs = Math.round(performance.now() - started);
    const stats = {
      path: outFile,
      texture: texture === undefined ? null : { index: texIndex, name: texture.name, uuid: texture.uuid },
      uv_resolution: [uvW, uvH],
      image_resolution: [imgW, imgH],
      scale,
      island_count: islands.length,
      coverage_percent: coveragePct,
      covered_texels: coveredTexels,
      total_texels: totalTexels,
      shared_count: sharedPairs.size,
      overlap_count: overlapPairs.size,
      overlap_texels: overlapTexels,
      out_of_bounds_count: outOfBoundsCount,
      ...(overlapPairs.size > 0 ? { overlaps: [...overlapPairs.values()].slice(0, 20) } : {}),
      ...(outOfBoundsList.length > 0 ? { out_of_bounds: outOfBoundsList } : {}),
      milliseconds: elapsedMs,
    };

    return {
      content: [
        { type: "text", text: JSON.stringify(stats) },
        pngBufferContent(png),
      ],
    };
  },
});

/** Render and visual diagnostic tools. */
export const renderTools: readonly IRegistrableTool[] = [renderTool, contactSheetTool, filmstripTool, uvMapTool];
