/// <reference types="three" />
/// <reference types="blockbench-types" />
/**
 * Desktop craft tools bringing our shared UV atlas packer (`lib/uv-packer`) and
 * 3D-aware procedural pixel-art + ray-traced AO texture engine (`lib/texturing`)
 * directly into the live Blockbench editor inside native Undo transactions.
 *
 * Zero Node modules, zero Blockbench globals at module scope (safe for docs build).
 *
 * @module
 */

import { z } from "zod";
import { STATUS_STABLE } from "@/lib/constants";
import { createTool, type IToolSpec } from "@/lib/factories";
import {
  buildScene,
  derivePbrMaps,
  type IAffine3,
  type ICubeGeometry,
  inferUvTexelDensity,
  type IRgbaBuffer,
  obbOf,
  paintLayerSchema,
  paintTexture,
  paletteSpecSchema,
  RECIPES,
  type Vec3,
} from "@/lib/texturing";
import { type ILayoutUvOptions, type IPackCube, type IPackMesh, layoutUv } from "@/lib/uv-packer";
import { createJsonResult } from "@/lib/tool-results";
import { runUndoableEdit } from "@/lib/undo";
import { getProjectTexture } from "@/lib/util";
import { decodeTextureImage } from "@/server/tools/texture/image-staging";

const CUBE_FACES = ["north", "east", "south", "west", "up", "down"] as const;
type CubeFaceName = (typeof CUBE_FACES)[number];

const shareSchema = z
  .object({
    identical: z.boolean().default(false).describe("Same-size cubes share one UV island."),
    mirrored: z.boolean().default(false).describe("Same-size _l/_r pairs share a mirrored island."),
  })
  .default({});

/** Parameters for `pack_uv_atlas`. */
export const packUvAtlasParameters = z.object({
  texture: z.string().min(1).optional().describe("Texture UUID, ID or name to pack. Defaults to the dominant texture."),
  mode: z.enum(["auto", "box", "per_face"]).default("auto").describe("auto preserves each cube's box_uv setting; box or per_face converts every cube."),
  texel_density: z.number().int().min(1).max(64).optional().describe("Pixels per model unit. Defaults to the texture's current density or 1."),
  padding: z.number().int().min(0).max(16).optional().describe("Pixel gutter between islands (0 for box UV only, 1 for per-face)."),
  allow_rotate: z.boolean().default(false).describe("Allow per-face islands to rotate 90 degrees for tighter packing."),
  share: shareSchema,
  resize: z.enum(["grow_pow2", "fixed"]).default("grow_pow2").describe("grow_pow2 picks the smallest power-of-two atlas; fixed keeps current dimensions."),
  max_size: z.number().int().min(16).max(8192).default(512).describe("Maximum atlas dimension in pixels."),
  remap_pixels: z.boolean().default(true).describe("Preserve and transfer painted pixels from old UV rects into the newly packed layout."),
});

const nestedLayoutSchema = packUvAtlasParameters.omit({ texture: true });

/** Parameters for `paint_model_procedural`. */
export const paintModelProceduralParameters = z.object({
  layers: z.array(paintLayerSchema).min(1).max(200).describe("Composable pixel-art & 3D shading layers applied in order (material, fill, gradient, pattern, edge, pixels, ao, light, quantize)."),
  texture: z.string().min(1).optional().describe("Target texture UUID, ID or name. Creates a new texture if the project has none."),
  texture_name: z.string().min(1).optional().describe("Name for a newly created texture (defaults to the project name)."),
  auto_layout_uv: z.boolean().optional().describe("Run UV atlas packing before painting. Defaults to true when creating a new texture."),
  layout: nestedLayoutSchema.optional().describe("Options for UV packing when auto_layout_uv runs."),
  base: z.enum(["keep", "clear"]).default("keep").describe("keep paints on top of existing pixels; clear starts transparent."),
  palettes: z.record(z.string().min(1), paletteSpecSchema).optional().describe("Custom named palettes or OKLab hue-shifted ramps."),
  seed: z.number().int().default(1).describe("Deterministic seed for material motifs and patterns."),
  generate_pbr: z.boolean().default(false).describe("Also synthesize matching Sobel normal and MER maps in a PBR material group."),
  normal_strength: z.number().min(0).max(10).default(2).describe("Relief strength of generated normal map."),
});

/** Schema-only specs shared by registration and docs generation. */
export const craftToolDocs: IToolSpec[] = [
  {
    name: "pack_uv_atlas",
    condition: { project: true, features: ["edit_mode"] },
    description:
      "Packs cube and mesh UVs into a clean, non-overlapping power-of-two atlas (Box UV or Per-Face MaxRects) with uniform texel density, optional identical/mirrored island sharing, and automatic pixel remapping — in one reversible Undo step.",
    annotations: { title: "Pack UV Atlas", destructiveHint: true, openWorldHint: false },
    parameters: packUvAtlasParameters,
    status: STATUS_STABLE,
  },
  {
    name: "paint_model_procedural",
    condition: { project: true, features: ["edit_mode"] },
    description: `Paints studio-grade procedural pixel art with OKLab hue-shifted palettes, ${Object.keys(RECIPES).length} built-in material recipes, coherent motifs, 1px bevel highlights, ASCII pixel glyphs, and real 3D ray-traced ambient occlusion baking — addressed semantically by element/group/glob instead of manual atlas pixels, in one reversible Undo step.`,
    annotations: { title: "Paint Model Procedural", destructiveHint: true, openWorldHint: false },
    parameters: paintModelProceduralParameters,
    status: STATUS_STABLE,
  },
];

// ---------------------------------------------------------------------------
// Pure Euler ZYX affine helpers (mirroring Blockbench's scene graph)

const DEG = Math.PI / 180;
const ID_M: IAffine3["m"] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const ID_A: IAffine3 = { m: ID_M, t: [0, 0, 0] };

function mulMat3(a: IAffine3["m"], b: IAffine3["m"]): IAffine3["m"] {
  const at = (r: number, c: number): number => a[r * 3]! * b[c]! + a[r * 3 + 1]! * b[3 + c]! + a[r * 3 + 2]! * b[6 + c]!;
  return [at(0, 0), at(0, 1), at(0, 2), at(1, 0), at(1, 1), at(1, 2), at(2, 0), at(2, 1), at(2, 2)];
}

function mulVec(m: IAffine3["m"], v: Vec3): Vec3 {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
}

function composeAffine(a: IAffine3, b: IAffine3): IAffine3 {
  const mt = mulVec(a.m, b.t);
  return { m: mulMat3(a.m, b.m), t: [mt[0] + a.t[0], mt[1] + a.t[1], mt[2] + a.t[2]] };
}

function aboutPivot(origin: Vec3, rotation: Vec3): IAffine3 {
  const [x, y, z] = [rotation[0] * DEG, rotation[1] * DEG, rotation[2] * DEG];
  const cx = Math.cos(x), sx = Math.sin(x);
  const cy = Math.cos(y), sy = Math.sin(y);
  const cz = Math.cos(z), sz = Math.sin(z);
  const rx: IAffine3["m"] = [1, 0, 0, 0, cx, -sx, 0, sx, cx];
  const ry: IAffine3["m"] = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const rz: IAffine3["m"] = [cz, -sz, 0, sz, cz, 0, 0, 0, 1];
  const m = mulMat3(rz, mulMat3(ry, rx));
  const mo = mulVec(m, origin);
  return { m, t: [origin[0] - mo[0], origin[1] - mo[1], origin[2] - mo[2]] };
}

function vec3Of(raw: readonly number[] | undefined, fallback: Vec3 = [0, 0, 0]): Vec3 {
  return [raw?.[0] ?? fallback[0], raw?.[1] ?? fallback[1], raw?.[2] ?? fallback[2]];
}

function ancestorChain(node: OutlinerElement | Group): Group[] {
  const chain: Group[] = [];
  let cursor: unknown = node.parent;
  while (cursor && cursor !== "root" && typeof cursor === "object" && "origin" in cursor && "uuid" in cursor) {
    chain.push(cursor as Group);
    cursor = (cursor as Group).parent;
  }
  return chain;
}

function worldTransformOf(node: { origin?: readonly number[]; rotation?: readonly number[]; parent?: unknown }): IAffine3 {
  const ancestors = ancestorChain(node as OutlinerElement).reverse();
  let world = ID_A;
  for (const group of ancestors) {
    world = composeAffine(world, aboutPivot(vec3Of(group.origin), vec3Of(group.rotation)));
  }
  return composeAffine(world, aboutPivot(vec3Of(node.origin), vec3Of(node.rotation)));
}

// ---------------------------------------------------------------------------
// Canvas2D RGBA ↔ DataURL bridge (pure browser/Electron, zero Node deps)

function readCanvasRgba(texture: Texture): IRgbaBuffer | undefined {
  const active = texture.getActiveCanvas?.();
  if (!active?.ctx) return undefined;
  const w = active.ctx.canvas.width || texture.width;
  const h = active.ctx.canvas.height || texture.height;
  if (!w || !h) return undefined;
  const imgData = active.ctx.getImageData(0, 0, w, h);
  return { width: w, height: h, data: new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, imgData.data.byteLength) };
}

function rgbaToDataUrl(image: IRgbaBuffer): string {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Failed to acquire 2D canvas context for texture encoding.");
  const clamped = new Uint8ClampedArray(image.data.length);
  clamped.set(image.data);
  const imgData = typeof ImageData === "function"
    ? new ImageData(clamped, image.width, image.height)
    : (() => {
        const created = ctx.createImageData(image.width, image.height);
        created.data.set(clamped);
        return created;
      })();
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/png", 1);
}

// ---------------------------------------------------------------------------
// Live Blockbench project adapter

function pickDesktopTexture(ref: string | undefined): Texture | undefined {
  if (ref !== undefined) {
    const found = getProjectTexture(ref);
    if (!found) throw new Error(`No texture found for "${ref}".`);
    return found;
  }
  const all = Texture.all ?? [];
  if (all.length === 0) return undefined;
  const counts = new Map<string, number>();
  for (const cube of Cube.all ?? []) {
    for (const faceName of CUBE_FACES) {
      const tex = cube.faces[faceName]?.getTexture?.();
      if (tex && typeof tex === "object" && "uuid" in tex) {
        counts.set(tex.uuid, (counts.get(tex.uuid) ?? 0) + 1);
      }
    }
  }
  const colorTextures = all.filter((t) => !t.pbr_channel || t.pbr_channel === "color");
  const candidates = colorTextures.length > 0 ? colorTextures : all;
  let best: Texture | undefined;
  let bestCount = -1;
  for (const tex of candidates) {
    const count = counts.get(tex.uuid) ?? 0;
    if (count > bestCount) {
      bestCount = count;
      best = tex;
    }
  }
  return best ?? candidates[0];
}

function desktopMaterialSiblings(texture: Texture | undefined): Texture[] {
  if (!texture?.group || typeof TextureGroup !== "function") return [];
  const isMaterial = (TextureGroup.all ?? []).some((g) => g.uuid === texture.group && g.is_material);
  if (!isMaterial) return [];
  return (Texture.all ?? []).filter((t) => t.uuid !== texture.uuid && t.group === texture.group);
}

function faceMatchesTexture(face: { texture?: unknown; getTexture?: () => unknown }, target: Texture | undefined): boolean {
  if (face.texture === null) return false;
  if (target === undefined) return true;
  if (face.texture === false || face.texture === undefined || face.texture === "") return true;
  const resolved = face.getTexture?.();
  if (resolved && typeof resolved === "object" && "uuid" in resolved) {
    return (resolved as Texture).uuid === target.uuid;
  }
  return face.texture === target.uuid || face.texture === target.id;
}

function toLayoutOptions(input: z.output<typeof nestedLayoutSchema>): ILayoutUvOptions {
  return {
    mode: input.mode,
    texelDensity: input.texel_density,
    padding: input.padding,
    allowRotate: input.allow_rotate,
    share: input.share,
    resize: input.resize,
    maxSize: input.max_size,
    remapPixels: input.remap_pixels,
  };
}

function buildDesktopPackInput(targetTexture: Texture | undefined, mode: ILayoutUvOptions["mode"]): { cubes: IPackCube[]; meshes: IPackMesh[] } {
  const cubes: IPackCube[] = (Cube.all ?? []).flatMap((cube): IPackCube[] => {
    let hasOtherTexture = false;
    const faces = Object.fromEntries(
      CUBE_FACES.flatMap((faceName) => {
        const face = cube.faces[faceName];
        if (!face) return [];
        const enabled = faceMatchesTexture(face, targetTexture);
        if (!enabled && face.texture !== null && face.texture !== undefined && face.texture !== false && face.texture !== "") {
          hasOtherTexture = true;
        }
        return [[faceName, { uv: [face.uv[0], face.uv[1], face.uv[2], face.uv[3]] as [number, number, number, number], rotation: face.rotation, enabled }]];
      }),
    );
    if (!Object.values(faces).some((f) => f.enabled)) return [];
    if (hasOtherTexture && mode === "box") {
      throw new Error(`Cube "${cube.name}" uses multiple textures and cannot be packed in box UV mode for a single texture; use mode "per_face" instead.`);
    }
    const boxUv = hasOtherTexture ? false : Boolean(cube.box_uv);
    return [
      {
        id: cube.uuid,
        name: cube.name,
        from: vec3Of(cube.from),
        to: vec3Of(cube.to),
        boxUv,
        uvOffset: [cube.uv_offset?.[0] ?? 0, cube.uv_offset?.[1] ?? 0],
        mirrorUv: Boolean(cube.mirror_uv),
        faces,
      },
    ];
  });

  const meshes: IPackMesh[] = (Mesh.all ?? []).flatMap((mesh): IPackMesh[] => {
    const faces = Object.entries(mesh.faces ?? {}).map(([key, face]) => ({
      key,
      vertices: [...face.vertices],
      uv: Object.fromEntries(Object.entries(face.uv ?? {}).map(([vk, uv]) => [vk, [uv[0], uv[1]] as [number, number]])),
      enabled: faceMatchesTexture(face, targetTexture),
    }));
    return faces.some((f) => f.enabled) ? [{ id: mesh.uuid, name: mesh.name, faces }] : [];
  });

  return { cubes, meshes };
}

function applyDesktopLayoutToScene(
  result: ReturnType<typeof layoutUv>,
  mode: ILayoutUvOptions["mode"],
  updateProjectResolution: boolean,
): { cubes: Cube[]; meshes: Mesh[] } {
  const touchedCubes: Cube[] = [];
  const touchedMeshes: Mesh[] = [];

  for (const cube of Cube.all ?? []) {
    const packed = result.cubes[cube.uuid];
    if (!packed) continue;
    touchedCubes.push(cube);
    if (packed.boxUv) {
      if (!cube.box_uv && Format.optional_box_uv) cube.setUVMode?.(true);
      cube.box_uv = true;
      cube.uv_offset = [packed.uvOffset?.[0] ?? 0, packed.uvOffset?.[1] ?? 0];
      cube.mirror_uv = packed.mirrorUv === true;
      cube.autouv = 0;
      // Sync face.uv rectangles immediately so same-transaction painting reads the new box UV positions before Canvas.updateAll().
      for (const [faceName, next] of Object.entries(packed.faces)) {
        const face = cube.faces[faceName as CubeFaceName];
        if (!face) continue;
        face.uv = [next.uv[0], next.uv[1], next.uv[2], next.uv[3]];
        face.rotation = 0;
      }
    } else {
      if (cube.box_uv && Format.optional_box_uv) cube.setUVMode?.(false);
      cube.box_uv = false;
      cube.autouv = 0;
      for (const [faceName, next] of Object.entries(packed.faces)) {
        const face = cube.faces[faceName as CubeFaceName];
        if (!face) continue;
        face.uv = [next.uv[0], next.uv[1], next.uv[2], next.uv[3]];
        face.rotation = (next.rotation ?? 0) as 0 | 90 | 180 | 270;
      }
    }
  }

  for (const mesh of Mesh.all ?? []) {
    const uvs = result.meshes[mesh.uuid];
    if (!uvs) continue;
    touchedMeshes.push(mesh);
    for (const [faceKey, faceUvs] of Object.entries(uvs)) {
      const face = mesh.faces[faceKey];
      if (!face) continue;
      for (const [vk, uv] of Object.entries(faceUvs)) {
        face.uv[vk] = [uv[0], uv[1]];
      }
    }
  }

  if (Project) {
    if (updateProjectResolution) {
      Project.texture_width = result.uvSize.width;
      Project.texture_height = result.uvSize.height;
    }
    if (mode === "box" || mode === "per_face") Project.box_uv = mode === "box";
  }

  return { cubes: touchedCubes, meshes: touchedMeshes };
}

function buildDesktopPaintScene(targetTexture: Texture | undefined, uvSize: { width: number; height: number }) {
  const cubes: ICubeGeometry[] = (Cube.all ?? []).map((cube): ICubeGeometry => {
    const ancestors = ancestorChain(cube);
    const parent = ancestors[0];
    const transform = worldTransformOf(cube);
    const faces = Object.fromEntries(
      CUBE_FACES.flatMap((faceName) => {
        const face = cube.faces[faceName];
        if (!face || !faceMatchesTexture(face, targetTexture)) return [];
        return [[faceName, { uv: [face.uv[0], face.uv[1], face.uv[2], face.uv[3]] as [number, number, number, number], rotation: face.rotation }]];
      }),
    );
    return {
      elementId: cube.uuid,
      elementName: cube.name,
      groupName: parent ? parent.name : null,
      groupPath: ancestors.flatMap((g) => [g.name, g.uuid]),
      groupId: parent ? parent.uuid : null,
      from: vec3Of(cube.from),
      to: vec3Of(cube.to),
      inflate: cube.inflate ?? 0,
      transform,
      faces,
    };
  });

  const meshOccluders = (Mesh.all ?? []).flatMap((mesh) => {
    const pts = Object.values(mesh.vertices ?? {});
    if (pts.length === 0) return [];
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[2] < minZ) minZ = p[2];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
      if (p[2] > maxZ) maxZ = p[2];
    }
    const ancestors = ancestorChain(mesh);
    const parent = ancestors[0];
    const origin = vec3Of(mesh.origin);
    const lo: Vec3 = [origin[0] + minX, origin[1] + minY, origin[2] + minZ];
    const hi: Vec3 = [origin[0] + maxX, origin[1] + maxY, origin[2] + maxZ];
    return [obbOf(lo, hi, 0, worldTransformOf(mesh), mesh.uuid, parent ? parent.uuid : null)];
  });

  return buildScene(cubes, uvSize, meshOccluders);
}

/** Registers desktop UV packing and procedural pixel-art + 3D AO tools. */
export function registerCraftTools(): void {
  createTool(
    craftToolDocs[0].name,
    {
      ...craftToolDocs[0],
      parameters: packUvAtlasParameters,
      async execute(args) {
        if (typeof Project === "undefined" || !Project) throw new Error("Open a project before packing UVs.");
        const texture = pickDesktopTexture(args.texture);
        const uvSize = {
          width: texture?.getUVWidth?.() ?? Project.texture_width ?? 16,
          height: texture?.getUVHeight?.() ?? Project.texture_height ?? 16,
        };
        const currentImage = texture && args.remap_pixels ? readCanvasRgba(texture) : undefined;
        const pixelSize =
          currentImage !== undefined
            ? { width: currentImage.width, height: currentImage.height }
            : texture && texture.width > 0 && texture.height > 0
              ? { width: texture.width, height: texture.height }
              : undefined;
        const siblings = desktopMaterialSiblings(texture);
        const siblingEntries = args.remap_pixels
          ? siblings.flatMap((sib) => {
              const buf = readCanvasRgba(sib);
              return buf ? [{ texture: sib, image: buf }] : [];
            })
          : [];
        const input = buildDesktopPackInput(texture, args.mode);
        const result = layoutUv(
          {
            ...input,
            uvSize,
            pixelSize,
            floatBoxSize: Boolean((Format as { box_uv_float_size?: boolean }).box_uv_float_size),
            image: currentImage,
            ...(siblingEntries.length > 0 ? { extraImages: siblingEntries.map((s) => s.image) } : {}),
          },
          toLayoutOptions(args),
        );
        const remappedUrl = texture && result.remappedImage ? rgbaToDataUrl(result.remappedImage) : undefined;
        const remappedSiblings = siblingEntries.flatMap((entry, idx) => {
          const buf = result.remappedExtras?.[idx];
          return buf ? [{ texture: entry.texture, url: rgbaToDataUrl(buf) }] : [];
        });

        const affectedTextures = [...(texture ? [texture] : []), ...siblings];
        const affectedIds = new Set(affectedTextures.map((t) => t.uuid));
        const otherTextures = (Texture.all ?? []).filter((t) => !affectedIds.has(t.uuid));
        const perTextureUv = Boolean((Format as { per_texture_uv_size?: boolean }).per_texture_uv_size);
        const uvResChanged = result.uvSize.width !== uvSize.width || result.uvSize.height !== uvSize.height;
        if (uvResChanged && otherTextures.length > 0 && !perTextureUv) {
          throw new Error(
            `Format "${Format.id}" shares one UV resolution across all textures; resizing to ${result.uvSize.width}x${result.uvSize.height} would shift ${otherTextures.length} other texture(s). Use resize: "fixed" or lower texel_density.`,
          );
        }
        const updateProjectResolution = otherTextures.length === 0 || !perTextureUv;
        const aspects: UndoAspects = {
          elements: [...(Cube.all ?? []), ...(Mesh.all ?? [])],
          uv_only: true,
          uv_mode: true,
          ...(affectedTextures.length > 0 ? { textures: affectedTextures, bitmap: Boolean(remappedUrl || remappedSiblings.length > 0) } : {}),
        };

        runUndoableEdit(aspects, "Agent packed UV atlas", () => {
          applyDesktopLayoutToScene(result, args.mode, updateProjectResolution);
          for (const tex of affectedTextures) {
            if ("uv_width" in tex) (tex as unknown as { uv_width: number; uv_height: number }).uv_width = result.uvSize.width;
            if ("uv_height" in tex) (tex as unknown as { uv_width: number; uv_height: number }).uv_height = result.uvSize.height;
          }
          if (texture && remappedUrl) texture.fromDataURL(remappedUrl);
          for (const sib of remappedSiblings) sib.texture.fromDataURL(sib.url);
          Canvas.updateAll();
          UVEditor?.loadData?.();
        });

        if (texture && remappedUrl) {
          await decodeTextureImage(texture, "Failed to decode remapped texture image.").catch(() => undefined);
        }
        for (const sib of remappedSiblings) {
          await decodeTextureImage(sib.texture, "Failed to decode remapped material map.").catch(() => undefined);
        }

        return createJsonResult({
          width: result.width,
          height: result.height,
          uv_size: result.uvSize,
          texel_density: result.texelDensity,
          utilization: Number(result.utilization.toFixed(4)),
          islands: result.islands.length,
          shared: result.shared.length,
          moved: result.moved,
          remapped: Boolean(remappedUrl),
          texture: texture ? { uuid: texture.uuid, name: texture.name } : null,
        });
      },
    },
    craftToolDocs[0].status,
  );

  createTool(
    craftToolDocs[1].name,
    {
      ...craftToolDocs[1],
      parameters: paintModelProceduralParameters,
      async execute(args) {
        if (typeof Project === "undefined" || !Project) throw new Error("Open a project before painting.");
        let texture = pickDesktopTexture(args.texture);
        const creatingTexture = texture === undefined;
        const doLayout = args.auto_layout_uv ?? creatingTexture;
        const layoutParams = nestedLayoutSchema.parse(args.layout ?? {});
        const layoutOpts = toLayoutOptions(layoutParams);

        let layoutResult: ReturnType<typeof layoutUv> | undefined;
        let uvSize = {
          width: texture?.getUVWidth?.() ?? Project.texture_width ?? 16,
          height: texture?.getUVHeight?.() ?? Project.texture_height ?? 16,
        };
        const existingCanvas = texture ? readCanvasRgba(texture) : undefined;
        const existingPixelSize =
          existingCanvas !== undefined
            ? { width: existingCanvas.width, height: existingCanvas.height }
            : texture && texture.width > 0 && texture.height > 0
              ? { width: texture.width, height: texture.height }
              : undefined;
        let image: IRgbaBuffer | undefined = args.base === "keep" ? existingCanvas : undefined;
        const siblingsToRemap = doLayout && !args.generate_pbr ? desktopMaterialSiblings(texture) : [];
        const siblingEntries = siblingsToRemap.flatMap((sib) => {
          const buf = readCanvasRgba(sib);
          return buf ? [{ texture: sib, image: buf }] : [];
        });

        const initialUvSize = { ...uvSize };
        if (doLayout) {
          const input = buildDesktopPackInput(texture, layoutOpts.mode);
          layoutResult = layoutUv(
            {
              ...input,
              uvSize,
              pixelSize: existingPixelSize,
              floatBoxSize: Boolean((Format as { box_uv_float_size?: boolean }).box_uv_float_size),
              image: args.base === "keep" ? image : undefined,
              ...(siblingEntries.length > 0 ? { extraImages: siblingEntries.map((s) => s.image) } : {}),
            },
            layoutOpts,
          );
          uvSize = layoutResult.uvSize;
          if (layoutResult.remappedImage) image = layoutResult.remappedImage;
        }
        const remappedSiblings = siblingEntries.flatMap((entry, idx) => {
          const buf = layoutResult?.remappedExtras?.[idx];
          return buf ? [{ texture: entry.texture, url: rgbaToDataUrl(buf) }] : [];
        });

        // Pre-discover existing PBR material group & maps BEFORE Undo.initEdit so Undo snapshots their original state.
        const existingPbrGroup =
          args.generate_pbr && texture && typeof TextureGroup === "function"
            ? (typeof TextureGroup.all !== "undefined" ? TextureGroup.all : []).find((g) => g.uuid === texture!.group && g.is_material)
            : undefined;
        const existingPbrMaps =
          existingPbrGroup
            ? (Texture.all ?? []).filter(
                (t) => t.group === existingPbrGroup.uuid && (t.pbr_channel === "normal" || t.pbr_channel === "mer" || t.pbr_channel === "height"),
              )
            : [];

        const layoutAffectedIds = new Set([...(texture ? [texture.uuid] : []), ...siblingsToRemap.map((s) => s.uuid), ...existingPbrMaps.map((m) => m.uuid)]);
        const otherTextures = (Texture.all ?? []).filter((t) => !layoutAffectedIds.has(t.uuid));
        const perTextureUv = Boolean((Format as { per_texture_uv_size?: boolean }).per_texture_uv_size);
        if (
          layoutResult &&
          (layoutResult.uvSize.width !== initialUvSize.width || layoutResult.uvSize.height !== initialUvSize.height) &&
          otherTextures.length > 0 &&
          !perTextureUv
        ) {
          throw new Error(
            `Format "${Format.id}" shares one UV resolution across all textures; resizing to ${layoutResult.uvSize.width}x${layoutResult.uvSize.height} would shift ${otherTextures.length} other texture(s). Use layout.resize: "fixed" or lower texel_density.`,
          );
        }
        const updateProjectResolution = otherTextures.length === 0 || !perTextureUv;

        const inferredDensity =
          layoutResult?.texelDensity ??
          args.layout?.texel_density ??
          (existingPixelSize ? 1 : inferUvTexelDensity(buildDesktopPaintScene(texture, uvSize).faces.map((f) => f.uvRect), uvSize));
        const width = layoutResult?.width ?? existingPixelSize?.width ?? Math.round(uvSize.width * inferredDensity);
        const height = layoutResult?.height ?? existingPixelSize?.height ?? Math.round(uvSize.height * inferredDensity);
        const baseImage: IRgbaBuffer =
          args.base === "keep" && image && image.width === width && image.height === height
            ? { width, height, data: new Uint8Array(image.data) }
            : { width, height, data: new Uint8Array(width * height * 4) };

        const elementsBefore: OutlinerElement[] = [...(Cube.all ?? []), ...(Mesh.all ?? [])];
        const trackedTextures: Texture[] = [...new Set([...(texture ? [texture] : []), ...siblingsToRemap, ...existingPbrMaps])];
        const trackedGroups: TextureGroup[] = existingPbrGroup ? [existingPbrGroup] : [];
        // `texture_groups` is a native runtime Undo aspect omitted from blockbench-types.
        const aspects = {
          elements: elementsBefore,
          uv_only: true,
          uv_mode: true,
          textures: trackedTextures,
          texture_groups: trackedGroups,
          bitmap: true,
        } as UndoAspects;

        let paintResult!: ReturnType<typeof paintTexture>;
        let pbrUrls: { normal: string; mer: string } | undefined;
        let finalColorUrl = "";

        // Apply layout first inside the undo transaction so world face UVs match painted texels.
        runUndoableEdit(aspects, "Agent painted procedural texture", () => {
          if (layoutResult) applyDesktopLayoutToScene(layoutResult, layoutOpts.mode, updateProjectResolution);
          const scene = buildDesktopPaintScene(texture, uvSize);
          paintResult = paintTexture(baseImage, scene, args.layers, {
            palettes: args.palettes,
            seed: args.seed,
          });
          finalColorUrl = rgbaToDataUrl(paintResult.image);

          if (args.generate_pbr) {
            const pbr = derivePbrMaps(paintResult.image, paintResult.maps.height, paintResult.maps, {
              format: Format.id ?? "free",
              normalStrength: args.normal_strength,
            });
            pbrUrls = {
              normal: rgbaToDataUrl(pbr.normal),
              mer: rgbaToDataUrl(pbr.mer),
            };
          }

          if (!texture) {
            const name = args.texture_name ?? `${Project.name || "model"}.png`;
            texture = new Texture({ name, width, height });
            trackedTextures.push(texture);
            texture.fromDataURL(finalColorUrl);
            texture.add(false);
            for (const cube of Cube.all ?? []) {
              cube.applyTexture(texture, true);
            }
          } else {
            texture.fromDataURL(finalColorUrl);
            if (layoutResult) {
              if ("uv_width" in texture) (texture as unknown as { uv_width: number }).uv_width = uvSize.width;
              if ("uv_height" in texture) (texture as unknown as { uv_height: number }).uv_height = uvSize.height;
              for (const sib of siblingsToRemap) {
                if ("uv_width" in sib) (sib as unknown as { uv_width: number }).uv_width = uvSize.width;
                if ("uv_height" in sib) (sib as unknown as { uv_height: number }).uv_height = uvSize.height;
              }
              for (const sib of remappedSiblings) sib.texture.fromDataURL(sib.url);
            }
          }

          if (pbrUrls && typeof TextureGroup === "function") {
            const stem = (texture.name || "material").replace(/\.png$/i, "");
            const group = existingPbrGroup ?? new TextureGroup({ name: `${stem}_material`, is_material: true }).add();
            if (!existingPbrGroup) trackedGroups.push(group);
            texture.group = group.uuid;
            texture.pbr_channel = "color";
            const upsertPbrChannel = (channel: "normal" | "mer", url: string): void => {
              const existing = existingPbrMaps.find((t) => t.pbr_channel === channel);
              if (existing) {
                existing.fromDataURL(url);
                if (layoutResult) {
                  if ("uv_width" in existing) (existing as unknown as { uv_width: number }).uv_width = uvSize.width;
                  if ("uv_height" in existing) (existing as unknown as { uv_height: number }).uv_height = uvSize.height;
                }
                return;
              }
              const created = new Texture({
                name: `${stem}_${channel}.png`,
                width,
                height,
                group: group.uuid,
                pbr_channel: channel,
              });
              if (layoutResult) {
                if ("uv_width" in created) (created as unknown as { uv_width: number }).uv_width = uvSize.width;
                if ("uv_height" in created) (created as unknown as { uv_height: number }).uv_height = uvSize.height;
              }
              created.fromDataURL(url);
              created.add(false);
              trackedTextures.push(created);
            };
            upsertPbrChannel("normal", pbrUrls.normal);
            upsertPbrChannel("mer", pbrUrls.mer);
          }

          Canvas.updateAll();
          UVEditor?.loadData?.();
        });

        if (texture) {
          await decodeTextureImage(texture, "Failed to decode painted texture.").catch(() => undefined);
        }

        return createJsonResult({
          texture: texture ? { uuid: texture.uuid, name: texture.name, width, height, created: creatingTexture } : null,
          resolution: uvSize,
          colors_used: paintResult.colorsUsed,
          value_range: paintResult.valueRange,
          coverage_percent: paintResult.coveragePercent,
          faces_painted: paintResult.paintedFaces.length,
          pbr_generated: Boolean(pbrUrls),
          ...(layoutResult
            ? {
                layout: {
                  islands: layoutResult.islands.length,
                  shared: layoutResult.shared.length,
                  utilization: Number(layoutResult.utilization.toFixed(4)),
                },
              }
            : {}),
        });
      },
    },
    craftToolDocs[1].status,
  );
}
