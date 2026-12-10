/**
 * Shared types and Zod schemas of the procedural texture engine.
 *
 * Everything here is pure: no Node modules and no Blockbench globals, so the
 * desktop plugin and the headless server describe faces, occluders and paint
 * layers the same way. Faces are neutral descriptors (UV rectangle, UV
 * rotation and four world-space corners), so the engine never needs to know
 * how a model file stores them.
 *
 * @module
 */

import { z } from "zod";
import { fixedArray } from "@/lib/fixed-array";

/** `[x, y, z]` in model units. */
export type Vec3 = [number, number, number];

/** Cube face keys in Blockbench's canonical order. */
export const CUBE_FACE_NAMES = ["north", "east", "south", "west", "up", "down"] as const;

/** One cube face key. */
export type CubeFaceName = (typeof CUBE_FACE_NAMES)[number];

/** Face UV rotation in degrees. */
export type FaceRotation = 0 | 90 | 180 | 270;

/** `[u1, v1, u2, v2]` in UV units; `u2 < u1` or `v2 < v1` flips the image on the face. */
export type UvRect = [number, number, number, number];

/** A tightly packed RGBA8 image, top row first. */
export interface IRgbaBuffer {
  width: number;
  height: number;
  data: Uint8Array;
}

/** `[r, g, b]` 0..255. */
export type Rgb = [number, number, number];

/**
 * One textured cube face.
 *
 * `worldCorners` are the face's top-left, top-right, bottom-left and
 * bottom-right corners as seen from outside the cube, before any UV rotation:
 * the vertex order of three.js `BoxGeometry`, which Blockbench uses for cubes.
 */
export interface IFaceDescriptor {
  elementId: string;
  elementName: string;
  /** Name of the nearest group, or `null` at the root. */
  groupName: string | null;
  /** Names and UUIDs of every ancestor group, nearest first; targets may name any of them. */
  groupPath?: readonly string[];
  face: CubeFaceName;
  uvRect: UvRect;
  rotation: FaceRotation;
  worldCorners: [Vec3, Vec3, Vec3, Vec3];
  /** Outward unit normal in world space. */
  normal: Vec3;
  /** Index of the face's own element in {@link IPaintScene.obbs}, ignored when tracing its occlusion; -1 for none. */
  obbIndex: number;
}

/** Axis-aligned box. */
export interface IAabb3 {
  min: Vec3;
  max: Vec3;
}

/** A world-space oriented box that can occlude light. */
export interface IObb {
  center: Vec3;
  /** Unit axes of the box frame. */
  axes: [Vec3, Vec3, Vec3];
  halfExtents: Vec3;
  aabb: IAabb3;
  elementId: string;
  groupId: string | null;
}

/** What the engine paints on: faces mapped into one image, plus the occluders around them. */
export interface IPaintScene {
  faces: readonly IFaceDescriptor[];
  obbs: readonly IObb[];
  /** UV units the image spans (the texture's UV size); image pixels per UV unit follow from the image size. */
  uvSize: { width: number; height: number };
}

/** Physical surface values used for the MER map, 0..1. */
export interface IPhysical {
  metalness: number;
  roughness: number;
  emissive: number;
}

/** Options of a hue-shifted ramp. */
export interface IRampOptions {
  /** OKLCH hue rotation per step, in degrees: darker steps turn cooler, lighter steps warmer (default 10). */
  hueShift?: number;
  /** Relative chroma change per step: shadows richer, highlights softer (default 0.12). */
  satShift?: number;
  /** OKLab lightness 0..1 of the darkest step (default: base lightness − 0.32). */
  darkLum?: number;
  /** OKLab lightness 0..1 of the lightest step (default: base lightness + 0.24). */
  lightLum?: number;
}

const hexColor = z
  .string()
  .regex(/^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/, "Expected #rgb, #rgba, #rrggbb or #rrggbbaa.");

/** A custom palette: an explicit dark-to-light color list, or a ramp built from a base color. */
export const paletteSpecSchema = z.union([
  z.array(hexColor).min(2).max(16).describe("Colors from darkest to lightest."),
  z
    .object({
      base: hexColor,
      steps: z.number().int().min(2).max(16).default(6),
      hue_shift: z.number().min(0).max(45).optional(),
      sat_shift: z.number().min(0).max(1).optional(),
      dark_lum: z.number().min(0).max(1).optional(),
      light_lum: z.number().min(0).max(1).optional(),
      metalness: z.number().min(0).max(1).optional(),
      roughness: z.number().min(0).max(1).optional(),
      emissive: z.number().min(0).max(1).optional(),
    })
    .describe("A hue-shifted ramp around base; base sits at step floor(steps / 2)."),
]);

/** A custom palette as given by a caller. */
export type PaletteSpec = z.input<typeof paletteSpecSchema>;

/** Pattern kinds of the `pattern` layer. */
export const PATTERN_KINDS = ["planks", "bricks", "stripes", "checker", "rivets", "cracks", "scales", "trim_border", "panel_bevel", "moss_clusters"] as const;

/** One pattern kind. */
export type PatternKind = (typeof PATTERN_KINDS)[number];

const targets = z
  .array(z.string().min(1))
  .min(1)
  .describe('Elements by exact name or UUID, groups by name or UUID (every face below them), or globs on those names such as "leg_*" or "*".');
const optionalTargets = targets.optional().describe("Defaults to every face of the texture.");
const faces = z.array(z.enum(CUBE_FACE_NAMES)).min(1).optional().describe("Only these cube faces; defaults to all six.");
const colorToken = z
  .string()
  .min(1)
  .describe('"#rrggbb" or "#rrggbbaa", "transparent", a palette step such as "iron:2" (0 is the darkest), or a palette name alone for its base tone.');
const paletteRef = z
  .string()
  .min(1)
  .describe("A recipe palette (oak_planks, forged_iron, ...), an alias (oak, iron, brass, gold, stone, moss, ...), a custom palette name, or a #hex base color.");
const scale = z.number().positive().max(8).optional().describe("Motif size multiplier (default 1).");
const seed = z.number().int().optional().describe("Varies the motif layout; the same seed always paints the same pixels.");
const shadeMode = z.enum(["palette_step", "multiply"]).default("palette_step").describe("palette_step moves pixels along their palette ramp (crisp pixel-art bands); multiply scales their color.");

/** Applies a curated material recipe. */
export const materialLayerSchema = z.object({
  op: z.literal("material"),
  targets,
  faces,
  recipe: z.string().min(1).describe("Recipe ID, such as oak_planks, stone_brick, forged_iron or glow_amber."),
  tint: hexColor.optional().describe("Recolors the recipe's main ramp to this hue and saturation, keeping its values."),
  grain: z.enum(["h", "v"]).optional().describe("Direction of planks, grain and courses; defaults to the recipe's."),
  scale,
  seed,
});

/** Fills faces with one color. */
export const fillLayerSchema = z.object({ op: z.literal("fill"), targets, faces, color: colorToken });

/** Paints a palette ramp across faces. */
export const gradientLayerSchema = z.object({
  op: z.literal("gradient"),
  targets,
  faces,
  palette: paletteRef,
  direction: z
    .enum(["top_down", "bottom_up", "left_right", "radial", "world_y"])
    .default("top_down")
    .describe("top_down runs light to dark down each face; radial runs light center to dark rim; world_y spans the targets' world height."),
  dither: z.enum(["bayer4", "none"]).default("bayer4").describe("bayer4 blends ramp steps with a 4×4 ordered dither."),
});

/** Adds a coherent pixel-art motif. */
export const patternLayerSchema = z.object({
  op: z.literal("pattern"),
  targets,
  faces,
  kind: z
    .enum(PATTERN_KINDS)
    .describe(
      "Surface kinds (planks, bricks, stripes, checker, scales, trim_border, panel_bevel) cover the face; with palette they start from its base tone, without it they shade the pixels already there. Overlay kinds (rivets, cracks, moss_clusters) only touch their motif pixels.",
    ),
  palette: paletteRef.optional(),
  scale,
  seed,
  strength: z.number().min(0).max(3).optional().describe("Multiplies the motif's ramp steps (default 1)."),
});

/** Bevels face borders. */
export const edgeLayerSchema = z.object({
  op: z.literal("edge"),
  targets,
  faces,
  highlight: z.number().int().min(0).max(4).default(1).describe("Ramp steps added on the top and left edges."),
  shadow: z.number().int().min(0).max(4).default(1).describe("Ramp steps removed on the bottom and right edges."),
  sides: z.enum(["top_left", "all"]).default("all").describe("top_left only lights the top and left edges."),
  width: z.number().int().min(1).max(4).default(1),
  palette: paletteRef.optional().describe("Paints the edges in this palette instead of shading the face's own."),
});

/** Paints a small sprite from text rows. */
export const pixelsLayerSchema = z.object({
  op: z.literal("pixels"),
  target: z.string().min(1).describe("Element name, UUID or glob."),
  face: z.enum(CUBE_FACE_NAMES),
  at: fixedArray(z.number().int(), 2).optional().describe("[x, y] offset in face pixels, as the face is seen upright on the model."),
  align: z.enum(["top_left", "center"]).default("top_left"),
  rows: z.array(z.string()).min(1).max(128).describe('One string per pixel row; each character is a legend key. "." and " " skip unless the legend defines them.'),
  legend: z.record(z.string().length(1), z.string().min(1).nullable()).describe("Character to color token; null skips the pixel."),
});

/** Bakes ray-traced ambient occlusion and contact shadows. */
export const aoLayerSchema = z.object({
  op: z.literal("ao"),
  targets: optionalTargets,
  faces,
  strength: z.number().min(0).max(1).default(0.65),
  radius: z.number().positive().max(64).default(6).describe("Ray length in model units."),
  samples: z.number().int().min(4).max(64).default(16).describe("Rays per texel."),
  mode: shadeMode,
  contact_boost: z.number().min(0).max(1).default(0.3).describe("Extra darkening where another element nearly touches the surface."),
});

/** Bakes a soft directional light. */
export const lightLayerSchema = z.object({
  op: z.literal("light"),
  targets: optionalTargets,
  faces,
  direction: fixedArray(z.number(), 3).default([-0.5, 1, -0.35]).describe("Direction toward the light, in world space."),
  strength: z.number().min(0).max(1).default(0.5),
  mode: shadeMode,
});

/** Reduces the colors of the targeted pixels. */
export const quantizeLayerSchema = z.object({
  op: z.literal("quantize"),
  targets: optionalTargets,
  faces,
  max_colors: z.number().int().min(2).max(256).default(16),
});

/** Any paint layer. */
export const paintLayerSchema = z.discriminatedUnion("op", [
  materialLayerSchema,
  fillLayerSchema,
  gradientLayerSchema,
  patternLayerSchema,
  edgeLayerSchema,
  pixelsLayerSchema,
  aoLayerSchema,
  lightLayerSchema,
  quantizeLayerSchema,
]);

/** A parsed paint layer (defaults filled). */
export type PaintLayer = z.output<typeof paintLayerSchema>;

/** A paint layer as a caller writes it. */
export type PaintLayerInput = z.input<typeof paintLayerSchema>;

/**
 * A face as the recipes and patterns see it: pixels in face-local coordinates
 * (`lx` right, `ly` down, as the face appears upright on the model), each
 * holding a palette and a ramp step.
 */
export interface IFaceCanvas {
  readonly w: number;
  readonly h: number;
  /** Image pixels per model unit across this face. */
  readonly density: number;
  /** World-space Y of the face normal: 1 faces up, -1 faces down. */
  readonly normalY: number;
  /** Whether the face pixel maps into the image. */
  has(lx: number, ly: number): boolean;
  /** Pattern coordinates shared by neighboring faces and elements, so courses and rows line up across them. */
  gx(lx: number, ly: number): number;
  gy(lx: number, ly: number): number;
  /** World height of the pixel's center. */
  worldY(lx: number, ly: number): number;
  /** Paints a ramp step of a palette (by handle). */
  set(lx: number, ly: number, palette: number, step: number): void;
  /** Moves the pixel along its ramp by `delta` steps (or shades its color when it has no ramp). */
  shift(lx: number, ly: number, delta: number): void;
  /** Current ramp step, or -1 when the pixel has no palette. */
  step(lx: number, ly: number): number;
  /** Adds to the pixel's height (used for normal maps). */
  bump(lx: number, ly: number, dh: number): void;
}
