/**
 * PBR maps derived from a painted texture: a tangent-space normal map and a
 * MER map (red metalness, green emissive, blue roughness), the channel layout
 * Blockbench materials and Bedrock texture sets use.
 *
 * The normal map comes from a Sobel filter over the engine's height field plus
 * a little of the albedo's luma, so mortar, seams and rivets read as relief.
 * The filter never samples across a UV island border: a neighbor on another
 * face or outside every face counts as the center pixel, which keeps islands
 * from tilting each other's edges.
 *
 * @module
 */

import { luma } from "./palettes";
import type { IRgbaBuffer } from "./types";

/** Per-pixel physical values the MER map is built from, in image pixel order. */
export interface IMaterialMeta {
  metalness: Float32Array;
  roughness: Float32Array;
  emissive: Float32Array;
  /** Face (UV island) owning each pixel, or -1; the normal filter stays inside one island. */
  faceOf?: Int32Array;
}

/** Options of {@link derivePbrMaps}. */
export interface IPbrOptions {
  /** Blockbench format ID; Bedrock formats get a green-down (DirectX-style) normal map, others green-up (OpenGL). */
  format: string;
  /** Relief strength (default 2). */
  normalStrength?: number;
  /** Share of albedo luma mixed into the height field, 0..1 (default 0.35). */
  lumaWeight?: number;
}

/** Normal and MER images matching the albedo's size. */
export interface IPbrMaps {
  normal: IRgbaBuffer;
  mer: IRgbaBuffer;
  /** Whether the normal map's green channel points up the image (OpenGL). */
  greenUp: boolean;
}

/** Formats whose normal maps use a flipped green channel. */
const GREEN_DOWN_FORMATS: ReadonlySet<string> = new Set(["bedrock", "bedrock_block", "bedrock_old"]);

/**
 * Derives normal and MER maps.
 *
 * @param albedo - The painted color image; its alpha carries over to both maps.
 * @param heightField - Relief per pixel (any scale; 1 is roughly one bevel step).
 */
export function derivePbrMaps(albedo: IRgbaBuffer, heightField: Float32Array, materialMeta: IMaterialMeta, options: IPbrOptions): IPbrMaps {
  const { width, height, data } = albedo;
  const count = width * height;
  if (heightField.length !== count) throw new Error(`Height field has ${heightField.length} values; the image has ${count} pixels.`);
  const strength = options.normalStrength ?? 2;
  const lumaWeight = options.lumaWeight ?? 0.35;
  const greenUp = !GREEN_DOWN_FORMATS.has(options.format);
  const faceOf = materialMeta.faceOf;

  const relief = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    relief[i] = (heightField[i] ?? 0) + (lumaWeight * luma(data[o] ?? 0, data[o + 1] ?? 0, data[o + 2] ?? 0)) / 255;
  }
  const sample = (x: number, y: number, center: number): number => {
    const cx = Math.min(width - 1, Math.max(0, x));
    const cy = Math.min(height - 1, Math.max(0, y));
    const i = cy * width + cx;
    const sameIsland = faceOf ? faceOf[i] === faceOf[center] && faceOf[center] !== -1 : true;
    return sameIsland && (data[i * 4 + 3] ?? 0) > 0 ? (relief[i] ?? 0) : (relief[center] ?? 0);
  };

  const normal = new Uint8Array(count * 4);
  const mer = new Uint8Array(count * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const o = i * 4;
      const alpha = data[o + 3] ?? 0;
      const h = (dx: number, dy: number): number => sample(x + dx, y + dy, i);
      const gx = (h(1, -1) + 2 * h(1, 0) + h(1, 1) - h(-1, -1) - 2 * h(-1, 0) - h(-1, 1)) / 8;
      // Image rows grow downward: an OpenGL map stores +dh/dy in green, a DirectX one −dh/dy.
      const gy = (h(-1, 1) + 2 * h(0, 1) + h(1, 1) - h(-1, -1) - 2 * h(0, -1) - h(1, -1)) / 8;
      const nx = -gx * strength;
      const ny = (greenUp ? gy : -gy) * strength;
      const length = Math.hypot(nx, ny, 1);
      normal[o] = Math.round(((nx / length) * 0.5 + 0.5) * 255);
      normal[o + 1] = Math.round(((ny / length) * 0.5 + 0.5) * 255);
      normal[o + 2] = Math.round(((1 / length) * 0.5 + 0.5) * 255);
      normal[o + 3] = alpha;
      mer[o] = Math.round(clamp01(materialMeta.metalness[i] ?? 0) * 255);
      mer[o + 1] = Math.round(clamp01(materialMeta.emissive[i] ?? 0) * 255);
      mer[o + 2] = Math.round(clamp01(materialMeta.roughness[i] ?? 1) * 255);
      mer[o + 3] = alpha;
    }
  }
  return { normal: { width, height, data: normal }, mer: { width, height, data: mer }, greenUp };
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));
