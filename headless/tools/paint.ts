/**
 * Texture tools: pack a model's UVs into an atlas, and paint procedural
 * pixel art with baked ambient occlusion into an embedded texture.
 *
 * Both tools bridge `.bbmodel` documents to the pure `lib/uv-packer` and
 * `lib/texturing` engines: they build neutral face and occluder descriptors
 * from the document (world transforms from the outliner), run the engine, and
 * write UVs and PNG data URLs back through the same edit operations
 * `bbmodel_edit` uses, inside one locked read-modify-write.
 *
 * @module
 */

import { z } from "zod";
import { encodePng } from "@/lib/png-codec";
import { buildScene, derivePbrMaps, type ICubeGeometry, inferUvTexelDensity, type IPaintScene, type IRgbaBuffer, obbOf, PALETTE_ALIASES, paintLayerSchema, paintTexture, paletteSpecSchema, PATTERN_KINDS, RECIPES } from "@/lib/texturing";
import { webAppField } from "../app/web-link";
import { pngDataUrl } from "../document/png";
import { CUBE_FACES, type IBBModel, isCube, isMesh, type Vec3 } from "../document/schema";
import { ancestorsOf, indexModel, type IModelIndex } from "../document/tree";
import { elementLocalPoints, groupTransforms } from "../geometry/bounds";
import { aboutPivot, compose } from "../geometry/math";
import { enforceFormat } from "../edit/format-guard";
import { applyOperations, operationSchema, refreshBoxUv, stampAiUsage } from "../edit/operations";
import {
  applyLayoutUvOp,
  type IModelLayout,
  layoutModelUv,
  layoutOptions,
  layoutParams,
  layoutSummary,
  layoutUvOp,
  type LayoutUvOp,
  paintLayoutParams,
  pickTexture,
  readTextureImage,
  usesTexture,
  uvSizeOf,
} from "../edit/uv-operations";
import { defineTool, fileParam, type IHeadlessContext, type IRegistrableTool, revisionParam } from "../tool";

export { applyLayoutUvOp, type IModelLayout, layoutModelUv, layoutUvOp, type LayoutUvOp };

const textureRef = z.union([z.string().min(1), z.number().int().min(0)]).describe("Texture UUID, name, or index in textures[].");

const blank = (width: number, height: number): IRgbaBuffer => ({ width, height, data: new Uint8Array(width * height * 4) });

/** World transform of an element: its own rotation, then every ancestor group's. */
function elementTransform(index: IModelIndex, transforms: ReturnType<typeof groupTransforms>, uuid: string, origin: Vec3, rotation: Vec3 | undefined) {
  const [parent = null] = ancestorsOf(index, uuid);
  return { parent, world: compose(transforms(parent), aboutPivot(origin, rotation ?? [0, 0, 0])) };
}

/** Paint scene for one texture: its faces plus every cube and mesh as an occluder. */
export function paintSceneOf(doc: IBBModel, textureIndex: number | undefined, uvSize: { width: number; height: number }): IPaintScene {
  const index = indexModel(doc);
  const transforms = groupTransforms(index);
  const uses = usesTexture(doc, textureIndex);
  const groupPath = (uuid: string): string[] => ancestorsOf(index, uuid).flatMap((id) => [index.groups.get(id)?.name ?? id, id]);
  const cubes = doc.elements.filter(isCube).map((element): ICubeGeometry => {
    const cube = refreshBoxUv(element, doc.meta);
    const { parent, world } = elementTransform(index, transforms, cube.uuid, cube.origin, cube.rotation);
    const faces = Object.fromEntries(
      CUBE_FACES.flatMap((face) => {
        const saved = cube.faces[face];
        return saved && uses(saved.texture) ? [[face, { uv: [...saved.uv] as [number, number, number, number], rotation: saved.rotation }]] : [];
      }),
    );
    return {
      elementId: cube.uuid,
      elementName: cube.name,
      groupName: parent === null ? null : (index.groups.get(parent)?.name ?? null),
      groupPath: groupPath(cube.uuid),
      groupId: parent,
      from: cube.from,
      to: cube.to,
      inflate: cube.inflate ?? 0,
      transform: { m: world.m, t: world.t },
      faces,
    };
  });
  // Meshes are not painted here (their faces have arbitrary UVs) but still shade their neighbors through their bounds.
  const meshOccluders = doc.elements.filter(isMesh).flatMap((mesh) => {
    const points = elementLocalPoints(mesh);
    if (points.length === 0) return [];
    const lo: Vec3 = [0, 1, 2].map((axis) => Math.min(...points.map((p) => p[axis] ?? 0))) as unknown as Vec3;
    const hi: Vec3 = [0, 1, 2].map((axis) => Math.max(...points.map((p) => p[axis] ?? 0))) as unknown as Vec3;
    const { parent, world } = elementTransform(index, transforms, mesh.uuid, mesh.origin, mesh.rotation);
    return [obbOf(lo, hi, 0, { m: world.m, t: world.t }, mesh.uuid, parent)];
  });
  return buildScene(cubes, uvSize, meshOccluders);
}

/** A name not used by any texture or texture group. */
function freeName(doc: IBBModel, wanted: string): string {
  const taken = new Set([...doc.textures.map((texture) => texture.name), ...(doc.texture_groups ?? []).map((group) => group.name)]);
  if (!taken.has(wanted)) return wanted;
  const dot = wanted.lastIndexOf(".");
  const [stem, ext] = dot > 0 ? [wanted.slice(0, dot), wanted.slice(dot)] : [wanted, ""];
  for (let n = 2; ; n++) if (!taken.has(`${stem}_${n}${ext}`)) return `${stem}_${n}${ext}`;
}

const stemOf = (name: string): string => name.replace(/\.png$/i, "");

// ---------------------------------------------------------------------------
// Painting

const paintParams = {
  layers: z.array(paintLayerSchema).min(1).max(200).describe("Paint layers, applied in order."),
  texture: textureRef.optional().describe("Texture to paint. Defaults to the texture most faces use; when the model has none, a new texture is created."),
  texture_name: z.string().min(1).optional().describe("Name of a newly created texture (default: the model name)."),
  auto_layout_uv: z.boolean().optional().describe("Pack UVs into an atlas before painting (as bbmodel_layout_uv). Defaults to true when the model has no texture yet."),
  layout: paintLayoutParams.optional().describe("Layout options used when the UVs are packed."),
  base: z.enum(["keep", "clear"]).default("keep").describe("keep paints over the texture's current pixels; clear starts from transparent."),
  palettes: z.record(z.string().min(1), paletteSpecSchema).optional().describe("Custom named palettes for layers and color tokens."),
  seed: z.number().int().default(1).describe("Changes every motif layout; the same seed repaints the same pixels."),
  generate_pbr: z.boolean().default(false).describe("Also write a normal map and a MER map (R metalness, G emissive, B roughness) in a PBR material with the texture."),
  normal_strength: z.number().min(0).max(10).default(2),
};

/** Parsed arguments of a paint run. */
export type PaintArgs = z.output<z.ZodObject<typeof paintParams>>;

/** What a paint run produced, besides the document. */
export interface IPaintSummary {
  texture: { uuid: string; name: string; width: number; height: number; created: boolean };
  resolution: { width: number; height: number };
  colors_used: number;
  value_range: [number, number];
  coverage_percent: number;
  faces_painted: number;
  layout?: string;
  pbr?: { material: string; normal: string; mer: string; green_up: boolean };
  warnings: string[];
}

/** Writes PBR normal and MER maps next to a color texture, in its material (created when missing). */
function writePbr(doc: IBBModel, colorUuid: string, maps: ReturnType<typeof derivePbrMaps>): { doc: IBBModel; pbr: NonNullable<IPaintSummary["pbr"]> } {
  const color = doc.textures.find((texture) => texture.uuid === colorUuid);
  if (!color) throw new Error("The painted texture disappeared.");
  const stem = stemOf(color.name);
  const group = (doc.texture_groups ?? []).find((entry) => entry.uuid === color.group && entry.is_material === true);
  const materialUuid = group?.uuid ?? crypto.randomUUID();
  const materialName = group?.name ?? freeName(doc, `${stem}_material`);
  const ops: unknown[] = group
    ? []
    : [
        { op: "add_material", name: materialName, uuid: materialUuid },
        { op: "update_texture", target: colorUuid, material: materialUuid, channel: "color" },
      ];
  const names: Record<"normal" | "mer", string> = { normal: "", mer: "" };
  for (const channel of ["normal", "mer"] as const) {
    const image = maps[channel];
    const source = pngDataUrl(encodePng(image.data, image.width, image.height));
    const existing = doc.textures.find((texture) => texture.group === materialUuid && texture.pbr_channel === channel);
    names[channel] = existing?.name ?? freeName(doc, `${stem}_${channel}.png`);
    ops.push(
      existing
        ? { op: "update_texture", target: existing.uuid, source, width: image.width, height: image.height }
        : { op: "add_texture", name: names[channel], source, width: image.width, height: image.height, material: materialUuid, channel },
    );
  }
  const next = applyOperations(doc, operationSchema.array().parse(ops)).doc;
  return { doc: next, pbr: { material: materialName, normal: names.normal, mer: names.mer, green_up: maps.greenUp } };
}

/** Assigns the painted texture to painted faces that had no texture. */
function claimFaces(doc: IBBModel, painted: readonly { elementId: string; face: string }[], textureIndex: number): IBBModel {
  const byElement = new Map<string, Set<string>>();
  for (const { elementId, face } of painted) byElement.set(elementId, (byElement.get(elementId) ?? new Set()).add(face));
  const elements = doc.elements.map((element) => {
    const faces = byElement.get(element.uuid);
    if (!faces || !isCube(element)) return element;
    const updated = Object.fromEntries(Object.entries(element.faces).map(([face, data]) => [face, faces.has(face) && data.texture === undefined ? { ...data, texture: textureIndex } : data]));
    return { ...element, faces: updated };
  });
  return { ...doc, elements };
}

/**
 * Paints a model's texture: optional UV layout, the layers, the PNG and optional PBR maps.
 *
 * @throws Error when a layer is invalid, the texture is not embedded, or the layout does not fit.
 */
export function paintModel(doc: IBBModel, args: PaintArgs): { doc: IBBModel; summary: IPaintSummary } {
  let textureIndex = pickTexture(doc, args.texture);
  const warnings: string[] = [];
  let working = doc;
  let layout: IModelLayout | undefined;
  if (args.auto_layout_uv ?? textureIndex === undefined) {
    const options = paintLayoutParams.parse(args.layout ?? {});
    layout = layoutModelUv(working, { ...layoutOptions(options), ...(textureIndex === undefined ? {} : { texture: textureIndex }) });
    working = layout.doc;
    warnings.push(...layout.warnings);
  }
  const texture = textureIndex === undefined ? undefined : working.textures[textureIndex];
  const uvSize = uvSizeOf(working, texture);
  const existing = texture ? readTextureImage(texture) : undefined;
  if (texture && !existing) throw new Error(`Texture ${texture.name} is not embedded in the model (it links to a file). Embed it with bbmodel_add_texture, or paint a new one.`);
  const scene = paintSceneOf(working, textureIndex, uvSize);
  const density =
    layout?.result.texelDensity ??
    args.layout?.texel_density ??
    (existing ? 1 : inferUvTexelDensity(scene.faces.map((f) => f.uvRect), uvSize));
  const base = existing ? (args.base === "clear" ? blank(existing.width, existing.height) : existing) : blank(Math.round(uvSize.width * density), Math.round(uvSize.height * density));
  const painted = paintTexture(base, scene, args.layers, { seed: args.seed, palettes: args.palettes });
  const { width, height } = painted.image;
  const source = pngDataUrl(encodePng(painted.image.data, width, height));
  const uuid = texture?.uuid ?? crypto.randomUUID();
  const name = texture?.name ?? freeName(working, args.texture_name ?? `${(working.name || "model").replace(/[^\w-]+/g, "_")}.png`);
  const write = texture ? { op: "update_texture", target: uuid, source, width, height } : { op: "add_texture", name, source, width, height, uuid };
  working = applyOperations(working, operationSchema.array().parse([write])).doc;
  textureIndex = working.textures.findIndex((entry) => entry.uuid === uuid);
  working = claimFaces(working, painted.paintedFaces, textureIndex);
  if (!texture) {
    // A new texture takes the layout's UV size so it maps 1:1 onto the packed UVs.
    working = { ...working, textures: working.textures.map((entry) => (entry.uuid === uuid ? { ...entry, uv_width: uvSize.width, uv_height: uvSize.height } : entry)) };
  }

  let pbr: IPaintSummary["pbr"];
  if (args.generate_pbr) {
    const maps = derivePbrMaps(painted.image, painted.maps.height, painted.maps, { format: working.meta.model_format, normalStrength: args.normal_strength });
    const written = writePbr(working, uuid, maps);
    working = written.doc;
    pbr = written.pbr;
  }
  return {
    doc: working,
    summary: {
      texture: { uuid, name, width, height, created: !texture },
      resolution: { width: working.resolution.width, height: working.resolution.height },
      colors_used: painted.colorsUsed,
      value_range: painted.valueRange,
      coverage_percent: painted.coveragePercent,
      faces_painted: painted.paintedFaces.length,
      ...(layout ? { layout: layoutSummary(layout) } : {}),
      ...(pbr ? { pbr } : {}),
      warnings,
    },
  };
}

// ---------------------------------------------------------------------------
// Tools

const stamp = (doc: IBBModel, context: IHeadlessContext): IBBModel => (context.aiDisclosure ? stampAiUsage(doc, context.clientName()) : doc);

const LAYOUT_HELP = [
  "Packs a model's UVs into a texture atlas, deterministically: box-UV cubes get Blockbench's unwrapped cross and a new uv_offset, per-face cubes one island per visible face at a uniform texel density, meshes one island per connected UV group.",
  "Islands are packed largest first (MaxRects, best short side fit) into the smallest power-of-two texture that holds them, and the project and texture UV size follow.",
  "Painted pixels move with their faces (flips and UV rotations included), so re-packing keeps existing art.",
  "share.identical lets same-size cubes reuse one island; share.mirrored lets _l/_r pairs reuse a mirrored one.",
  "Only faces of one texture (and faces with no texture) are moved.",
].join(" ");

const layoutTool = defineTool({
  name: "bbmodel_layout_uv",
  title: "Lay Out UVs",
  description: LAYOUT_HELP,
  parameters: { file: fileParam, expected_revision: revisionParam, ...layoutParams.shape },
  readOnly: false,
  // Replaces every UV of the texture's faces and the texture image.
  destructive: true,
  async execute({ file, expected_revision, ...params }, context) {
    const written = await context.store.update(file, expected_revision, ({ doc }) => {
      const parsed = layoutParams.parse(params);
      const layout = layoutModelUv(doc, { ...layoutOptions(parsed), ...(parsed.texture === undefined ? {} : { texture: parsed.texture }) });
      const formatWarnings = enforceFormat(doc, layout.doc);
      const stamped = stamp(layout.doc, context);
      return { doc: stamped, result: { layout, formatWarnings, doc: stamped } };
    });
    const { layout, formatWarnings, doc } = written.result;
    return {
      path: written.path,
      revision: written.revision,
      width: layout.result.width,
      height: layout.result.height,
      resolution: layout.result.uvSize,
      texel_density: layout.result.texelDensity,
      utilization: layout.result.utilization,
      islands: layout.result.islands.length,
      shared: layout.result.shared.length,
      moved: layout.result.moved,
      remapped: layout.remapped,
      ...(layout.texture ? { texture: layout.texture } : {}),
      ...(layout.warnings.length > 0 ? { warnings: layout.warnings } : {}),
      ...(formatWarnings.length > 0 ? { format_warnings: formatWarnings } : {}),
      ...(await webAppField(doc, written.path, context.webApp)),
    };
  },
});

const PAINT_HELP = [
  "Paints procedural pixel art into a model's texture with studio rules: hue-shifted palette ramps (cool shadows, warm lights), clustered motifs instead of noise, crisp bevels, and ray-traced ambient occlusion baked in ramp steps.",
  "Creates and assigns an embedded texture when the model has none (packing the UVs first), and claims faces that have no texture.",
  "Layers (field op), applied in order:",
  "material {targets, faces?, recipe, tint?, grain?: h|v, scale?, seed?};",
  "fill {targets, faces?, color};",
  "gradient {targets, faces?, palette, direction?: top_down|bottom_up|left_right|radial|world_y, dither?: bayer4|none};",
  `pattern {targets, faces?, kind: ${PATTERN_KINDS.join("|")}, palette?, scale?, seed?, strength?};`,
  "edge {targets, faces?, highlight?, shadow?, sides?: all|top_left, width?, palette?} (lit top/left, shaded bottom/right bevel);",
  'pixels {target, face, at?: [x, y], align?: top_left|center, rows: ["..##..", ...], legend: {"#": "gold:4", ".": null}} (small sprites: eyes, runes, emblems; face pixels as seen upright on the model);',
  "ao {targets?, strength?, radius?, samples?, mode?: palette_step|multiply, contact_boost?} (rays against every other element darken crevices, undersides and contacts);",
  "light {targets?, direction?, strength?, mode?} (soft baked key light);",
  "quantize {targets?, max_colors?}.",
  "targets: element names or UUIDs, group names (every face below), or globs like leg_* and *.",
  `Recipes: ${Object.keys(RECIPES).join(", ")}.`,
  `Colors: "#rrggbb", "transparent", or palette steps like "iron:2" (0 is darkest; a name alone is its base tone). Palette names: recipe IDs, aliases (${Object.keys(PALETTE_ALIASES).join(", ")}), custom palettes, or a #hex base.`,
  "Typical order: material per part, edge, pixels for details, then ao last. generate_pbr adds normal and MER maps in a material.",
].join(" ");

const paintTool = defineTool({
  name: "bbmodel_paint",
  title: "Paint Texture",
  description: PAINT_HELP,
  parameters: { file: fileParam, expected_revision: revisionParam, ...paintParams },
  readOnly: false,
  // Replaces texture pixels, and UVs when the layout runs.
  destructive: true,
  async execute({ file, expected_revision, ...args }, context) {
    const written = await context.store.update(file, expected_revision, ({ doc }) => {
      const { doc: painted, summary } = paintModel(doc, args);
      const formatWarnings = enforceFormat(doc, painted);
      const stamped = stamp(painted, context);
      return { doc: stamped, result: { summary, formatWarnings, doc: stamped } };
    });
    const { summary, formatWarnings, doc } = written.result;
    const { warnings, ...rest } = summary;
    return {
      path: written.path,
      revision: written.revision,
      ...rest,
      ...(warnings.length > 0 ? { warnings } : {}),
      ...(formatWarnings.length > 0 ? { format_warnings: formatWarnings } : {}),
      ...(await webAppField(doc, written.path, context.webApp)),
    };
  },
});

/** Texture tools: UV atlas layout and procedural painting. */
export const paintTools: readonly IRegistrableTool[] = [layoutTool, paintTool];
