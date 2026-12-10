/**
 * Pure `layout_uv` edit operation and UV packing helpers for `.bbmodel` documents.
 *
 * Kept separate from `operations.ts` and `tools/paint.ts` so `operations.ts`
 * can register `layout_uv` without a circular import.
 *
 * @module
 */

import { z } from "zod";
import { decodePng, encodePng } from "@/lib/png-codec";
import type { IRgbaBuffer } from "@/lib/texturing";
import { type ILayoutUvOptions, type ILayoutUvResult, type IPackCube, type IPackMesh, layoutUv } from "@/lib/uv-packer";
import { decodePngDataUrl, pngDataUrl } from "../document/png";
import { CUBE_FACES, type IBBModel, type ICube, type ICubeFace, isCube, isMesh, type ITexture } from "../document/schema";
import { boxUvSize, computeBoxUv } from "../geometry/box-uv";

/** Formats with `box_uv_float_size` (matches `FLOAT_BOX_UV_FORMATS` in `operations.ts`). */
export const FLOAT_BOX_UV_FORMATS: ReadonlySet<string> = new Set(["modded_entity"]);

const textureRef = z.union([z.string().min(1), z.number().int().min(0)]).describe("Texture UUID, name, or index in textures[].");

/** The `layout_uv` edit operation: packs UVs into an atlas (usable inside `bbmodel_edit`). */
export const layoutUvOp = z.object({
  op: z.literal("layout_uv"),
  texture: textureRef.optional().describe("Lay out the faces of this texture (and untextured faces). Defaults to the dominant texture."),
  mode: z.enum(["auto", "box", "per_face"]).default("auto").describe("auto keeps each cube's box UV setting; box and per_face convert every cube."),
  texel_density: z.number().int().min(1).max(64).optional().describe("Image pixels per model unit. Defaults to the texture's current density, or 1."),
  padding: z.number().int().min(0).max(16).optional().describe("Pixel gutter between islands. Defaults to 0 for box UV only, 1 for per-face/mesh."),
  allow_rotate: z.boolean().default(false).describe("Allow per-face islands to turn 90° for tighter packing."),
  share: z
    .object({
      identical: z.boolean().default(false).describe("Same-size cubes share one island."),
      mirrored: z.boolean().default(false).describe("Same-size _l/_r pairs share a mirrored island."),
    })
    .default({}),
  resize: z.enum(["grow_pow2", "fixed"]).default("grow_pow2").describe("grow_pow2 picks the smallest power-of-two atlas; fixed keeps texture size."),
  max_size: z.number().int().min(16).max(8192).default(512).describe("Largest atlas side in pixels."),
  remap_pixels: z.boolean().default(true).describe("Move painted pixels along with their faces."),
});

/** A parsed `layout_uv` operation. */
export type LayoutUvOp = z.output<typeof layoutUvOp>;

/** Standalone parameters for `bbmodel_layout_uv`. */
export const layoutParams = layoutUvOp.omit({ op: true });

/** Nested layout options accepted by `bbmodel_paint`. */
export const paintLayoutParams = layoutUvOp.omit({ op: true, texture: true });

/** Converts snake_case tool params to `ILayoutUvOptions`. */
export const layoutOptions = (p: z.output<typeof paintLayoutParams>): ILayoutUvOptions => ({
  mode: p.mode,
  texelDensity: p.texel_density,
  padding: p.padding,
  allowRotate: p.allow_rotate,
  share: p.share,
  resize: p.resize,
  maxSize: p.max_size,
  remapPixels: p.remap_pixels,
});

function resolveTextureLocal(doc: IBBModel, ref: string | number): number {
  if (typeof ref === "number") {
    if (ref < doc.textures.length) return ref;
    throw new Error(`Texture index ${ref} is out of range (${doc.textures.length} textures).`);
  }
  const index = doc.textures.findIndex((texture) => texture.uuid === ref || texture.name === ref);
  if (index >= 0) return index;
  throw new Error(`No texture named or identified "${ref}".`);
}

function refreshCubeBoxUv(cube: ICube, meta: IBBModel["meta"]): ICube {
  if (!(cube.box_uv ?? meta.box_uv)) return cube;
  const size = boxUvSize(cube.from, cube.to, FLOAT_BOX_UV_FORMATS.has(meta.model_format));
  const layout = computeBoxUv(size, cube.uv_offset ?? [0, 0], cube.mirror_uv === true);
  const faces = Object.fromEntries(
    CUBE_FACES.map((face) => {
      const existing: ICubeFace | undefined = cube.faces[face];
      if (existing?.texture === null) return [face, existing];
      return [face, { ...existing, uv: layout[face] }];
    }),
  );
  return { ...cube, faces };
}

/** Index of a face's texture: `null` disabled, `undefined` none assigned. */
export function faceTextureIndex(doc: IBBModel, texture: unknown): number | null | undefined {
  if (texture === null) return null;
  if (typeof texture === "number") return texture;
  if (typeof texture === "string") {
    const index = doc.textures.findIndex((entry) => entry.uuid === texture);
    return index >= 0 ? index : undefined;
  }
  return undefined;
}

/** The texture to lay out or paint: explicit, else dominant on faces, else first color texture. */
export function pickTexture(doc: IBBModel, ref: string | number | undefined): number | undefined {
  if (ref !== undefined) return resolveTextureLocal(doc, ref);
  if (doc.textures.length === 0) return undefined;
  const counts = new Map<number, number>();
  for (const element of doc.elements) {
    const faces = isCube(element) || isMesh(element) ? Object.values(element.faces) : [];
    for (const face of faces) {
      const index = faceTextureIndex(doc, face.texture);
      if (typeof index === "number" && index < doc.textures.length) counts.set(index, (counts.get(index) ?? 0) + 1);
    }
  }
  const ranked = [...counts.entries()].toSorted((a, b) => b[1] - a[1] || a[0] - b[0]);
  if (ranked[0]) return ranked[0][0];
  const color = doc.textures.findIndex((texture) => (texture.pbr_channel ?? "color") === "color");
  return color >= 0 ? color : 0;
}

/** Whether a face belongs to the texture being edited (faces with no texture are claimed). */
export function usesTexture(doc: IBBModel, textureIndex: number | undefined): (texture: unknown) => boolean {
  return (texture) => {
    const index = faceTextureIndex(doc, texture);
    if (index === null) return false;
    return index === undefined || textureIndex === undefined || index === textureIndex;
  };
}

/** Decodes an embedded PNG texture, or `undefined` when the texture only links to a file. */
export function readTextureImage(texture: ITexture): IRgbaBuffer | undefined {
  if (!texture.source?.startsWith("data:image/png")) return undefined;
  const image = decodePng(decodePngDataUrl(texture.source));
  return { width: image.width, height: image.height, data: image.data };
}

/** UV space size of a texture or the document resolution fallback. */
export const uvSizeOf = (doc: IBBModel, texture: ITexture | undefined): { width: number; height: number } => ({
  width: texture?.uv_width ?? doc.resolution.width,
  height: texture?.uv_height ?? doc.resolution.height,
});

function packInput(doc: IBBModel, textureIndex: number | undefined, mode: ILayoutUvOptions["mode"]): { cubes: IPackCube[]; meshes: IPackMesh[] } {
  const uses = usesTexture(doc, textureIndex);
  const cubes = doc.elements.filter(isCube).flatMap((element): IPackCube[] => {
    const cube = refreshCubeBoxUv(element, doc.meta);
    let hasOtherTexture = false;
    const faces = Object.fromEntries(
      CUBE_FACES.flatMap((face) => {
        const saved = cube.faces[face];
        if (!saved) return [];
        const enabled = uses(saved.texture);
        if (!enabled && saved.texture !== null && saved.texture !== undefined) {
          hasOtherTexture = true;
        }
        return [[face, { uv: [...saved.uv], rotation: saved.rotation, enabled }]];
      }),
    );
    if (!Object.values(faces).some((face) => face.enabled)) return [];
    // Box UV moves all 6 faces via one uv_offset; mixed-texture cubes cannot use box UV for a single texture.
    if (hasOtherTexture && mode === "box") {
      throw new Error(`Cube "${cube.name}" has faces assigned to another texture and cannot be packed in box UV mode for a single texture; use mode "per_face" instead.`);
    }
    const boxUv = hasOtherTexture ? false : (cube.box_uv ?? doc.meta.box_uv);
    return [{ id: cube.uuid, name: cube.name, from: cube.from, to: cube.to, boxUv, uvOffset: cube.uv_offset, mirrorUv: cube.mirror_uv, faces }];
  });
  const meshes = doc.elements.filter(isMesh).flatMap((mesh): IPackMesh[] => {
    const faces = Object.entries(mesh.faces).map(([key, face]) => ({ key, vertices: face.vertices, uv: face.uv, enabled: uses(face.texture) }));
    return faces.some((face) => face.enabled) ? [{ id: mesh.uuid, name: mesh.name, faces }] : [];
  });
  return { cubes, meshes };
}

function stripUndefined<T extends Record<string, Record<string, unknown>>>(faces: T): T {
  return Object.fromEntries(Object.entries(faces).map(([key, face]) => [key, Object.fromEntries(Object.entries(face).filter(([, value]) => value !== undefined))])) as T;
}

function applyLayout(
  doc: IBBModel,
  result: ILayoutUvResult,
  textureIndex: number | undefined,
  siblingIndices: ReadonlySet<number>,
  mode: ILayoutUvOptions["mode"],
): IBBModel {
  const elements = doc.elements.map((element) => {
    if (isCube(element)) {
      const layout = result.cubes[element.uuid];
      if (!layout) return element;
      if (layout.boxUv) {
        const faces = Object.fromEntries(Object.entries(element.faces).map(([face, data]) => [face, { ...data, rotation: undefined }]));
        const updated: ICube = { ...element, box_uv: true, uv_offset: layout.uvOffset ?? [0, 0], mirror_uv: layout.mirrorUv === true, faces: stripUndefined(faces) };
        return refreshCubeBoxUv(updated, doc.meta);
      }
      const base = (element.box_uv ?? doc.meta.box_uv) ? refreshCubeBoxUv(element, doc.meta) : element;
      const faces = { ...base.faces };
      for (const [face, next] of Object.entries(layout.faces)) {
        const { rotation: _old, ...rest } = faces[face] ?? { uv: next.uv };
        faces[face] = { ...rest, uv: next.uv, ...(next.rotation ? { rotation: next.rotation } : {}) };
      }
      return { ...element, box_uv: false, faces };
    }
    if (isMesh(element)) {
      const uvs = result.meshes[element.uuid];
      if (!uvs) return element;
      const faces = Object.fromEntries(Object.entries(element.faces).map(([key, face]) => [key, uvs[key] ? { ...face, uv: { ...face.uv, ...uvs[key] } } : face]));
      return { ...element, faces };
    }
    return element;
  });
  const old = doc.resolution;
  const textures = doc.textures.map((texture, index) => {
    if (index === textureIndex || siblingIndices.has(index)) return { ...texture, uv_width: result.uvSize.width, uv_height: result.uvSize.height };
    return texture.uv_width === undefined ? { ...texture, uv_width: old.width, uv_height: old.height } : texture;
  });
  const meta = mode === "box" || mode === "per_face" ? { ...doc.meta, box_uv: mode === "box" } : doc.meta;
  return { ...doc, meta, elements, textures, resolution: { ...doc.resolution, ...result.uvSize } };
}

/** What a document layout produced. */
export interface IModelLayout {
  doc: IBBModel;
  result: ILayoutUvResult;
  texture?: { uuid: string; name: string };
  remapped: boolean;
  warnings: string[];
}

/** Finds sibling textures in the same PBR material group (normal, MER, height) so repacking keeps all material channels aligned. */
function materialSiblings(doc: IBBModel, textureIndex: number | undefined): number[] {
  if (textureIndex === undefined) return [];
  const texture = doc.textures[textureIndex];
  const groupUuid = texture?.group;
  if (!groupUuid) return [];
  const isMaterial = (doc.texture_groups ?? []).some((g) => g.uuid === groupUuid && g.is_material === true);
  if (!isMaterial) return [];
  const siblings: number[] = [];
  doc.textures.forEach((entry, idx) => {
    if (idx !== textureIndex && entry.group === groupUuid) siblings.push(idx);
  });
  return siblings;
}

/** Packs a model's UVs for one texture and moves that texture's (and its PBR siblings') pixels along. */
export function layoutModelUv(doc: IBBModel, options: ILayoutUvOptions & { texture?: string | number }): IModelLayout {
  const textureIndex = pickTexture(doc, options.texture);
  const texture = textureIndex === undefined ? undefined : doc.textures[textureIndex];
  const warnings: string[] = [];
  const image = texture && options.remapPixels !== false ? readTextureImage(texture) : undefined;
  if (texture && options.remapPixels !== false && !image) warnings.push(`Texture ${texture.name} is not embedded, so its pixels were not moved with the new UVs.`);
  const pixelSize =
    image !== undefined
      ? { width: image.width, height: image.height }
      : texture && typeof texture.width === "number" && texture.width > 0 && typeof texture.height === "number" && texture.height > 0
        ? { width: texture.width, height: texture.height }
        : undefined;
  const siblingIds = materialSiblings(doc, textureIndex);
  const siblingBuffers: { index: number; image: IRgbaBuffer }[] = [];
  if (options.remapPixels !== false) {
    for (const idx of siblingIds) {
      const sib = doc.textures[idx];
      const sibImg = sib ? readTextureImage(sib) : undefined;
      if (sibImg) siblingBuffers.push({ index: idx, image: sibImg });
      else if (sib) warnings.push(`Material texture ${sib.name} is not embedded, so its pixels were not moved with the new UVs.`);
    }
  }
  const result = layoutUv(
    {
      ...packInput(doc, textureIndex, options.mode),
      uvSize: uvSizeOf(doc, texture),
      pixelSize,
      floatBoxSize: FLOAT_BOX_UV_FORMATS.has(doc.meta.model_format),
      image,
      ...(siblingBuffers.length > 0 ? { extraImages: siblingBuffers.map((s) => s.image) } : {}),
    },
    options,
  );
  let next = applyLayout(doc, result, textureIndex, new Set(siblingIds), options.mode);
  const remappedByIndex = new Map<number, IRgbaBuffer>();
  if (textureIndex !== undefined && result.remappedImage) remappedByIndex.set(textureIndex, result.remappedImage);
  if (result.remappedExtras) {
    siblingBuffers.forEach((sib, pos) => {
      const remapped = result.remappedExtras?.[pos];
      if (remapped) remappedByIndex.set(sib.index, remapped);
    });
  }
  if (remappedByIndex.size > 0) {
    next = {
      ...next,
      textures: next.textures.map((entry, idx) => {
        const remapped = remappedByIndex.get(idx);
        if (!remapped) return entry;
        const { width, height, data } = remapped;
        const source = pngDataUrl(encodePng(data, width, height));
        const { layers: _layers, ...rest } = entry;
        return { ...rest, source, width, height, path: "", relative_path: "", internal: true, saved: false, layers_enabled: false };
      }),
    };
  }
  return { doc: next, result, ...(texture ? { texture: { uuid: texture.uuid, name: texture.name } } : {}), remapped: remappedByIndex.size > 0, warnings };
}

/** One-line summary of a layout result. */
export const layoutSummary = (layout: IModelLayout): string =>
  `${layout.result.width}×${layout.result.height} px atlas (UV ${layout.result.uvSize.width}×${layout.result.uvSize.height}), ${layout.result.islands.length} islands, ${layout.result.shared.length} shared, ${layout.result.moved} moved, ${Math.round(layout.result.utilization * 100)}% used${layout.remapped ? ", pixels remapped" : ""}`;

/** Applies a `layout_uv` operation; the result matches the shape of `bbmodel_edit` operation results. */
export function applyLayoutUvOp(doc: IBBModel, op: LayoutUvOp): [IBBModel, { op: "layout_uv"; uuid?: string; name?: string; detail: string }] {
  const layout = layoutModelUv(doc, { ...layoutOptions(op), ...(op.texture === undefined ? {} : { texture: op.texture }) });
  const detail = [layoutSummary(layout), ...layout.warnings].join("; ");
  return [layout.doc, { op: "layout_uv", ...(layout.texture ? { uuid: layout.texture.uuid, name: layout.texture.name } : {}), detail }];
}
