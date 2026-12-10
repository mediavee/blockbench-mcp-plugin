/**
 * Face-local paint engine: renders paint layers into an RGBA texture.
 *
 * Each textured face becomes a raster in face-local pixels (right and down as
 * the face appears upright on the model), mapped through its UV rectangle,
 * flips and rotation to image pixels. Layers paint those rasters in order.
 * Every pixel remembers which palette and ramp step it holds, so shading layers
 * (edges, ambient occlusion, light) move pixels along their own hue-shifted
 * ramp instead of multiplying toward muddy grays. The engine also keeps a
 * height field and per-pixel physical values for normal and MER maps.
 *
 * @module
 */

import { z } from "zod";
import { fibonacciHemisphere, normalize, occludersNear, occlusionAt, sub } from "./ao";
import { type IPalette, luma, MATTE, paletteFromSpec, rampColors, shadeRgb, tintBase } from "./palettes";
import { bayer4, hash32, type IAccent, type IRecipe, type IRecipeContext, OVERLAY_PATTERNS, PALETTE_ALIASES, PATTERNS, RECIPES } from "./recipes";
import {
  type CubeFaceName,
  type IFaceCanvas,
  type IFaceDescriptor,
  type IPaintScene,
  type IRgbaBuffer,
  type PaintLayer,
  type PaintLayerInput,
  type PaletteSpec,
  paintLayerSchema,
  type Rgb,
  type Vec3,
} from "./types";

/** Options of {@link paintTexture}. */
export interface IPaintOptions {
  /** Base seed for every motif (default 1). */
  seed?: number;
  /** Named custom palettes that layers can reference. */
  palettes?: Readonly<Record<string, PaletteSpec>>;
}

/** Per-pixel data for PBR maps, in image pixel order. */
export interface IPaintMaps {
  /** Relief from motifs and bevels (0 = flat). */
  height: Float32Array;
  metalness: Float32Array;
  roughness: Float32Array;
  emissive: Float32Array;
  /** Index of the scene face owning each pixel, or -1. */
  faceOf: Int32Array;
}

/** What a paint run produced. */
export interface IPaintResult {
  image: IRgbaBuffer;
  maps: IPaintMaps;
  /** Faces at least one layer painted. */
  paintedFaces: { elementId: string; face: CubeFaceName }[];
  /** Distinct opaque or translucent colors in the image. */
  colorsUsed: number;
  /** Lowest and highest luma (0..255) among visible pixels. */
  valueRange: [number, number];
  /** Share of image pixels that are not fully transparent, 0..100. */
  coveragePercent: number;
}

// ---------------------------------------------------------------------------
// Palettes

/** Palettes used by one paint run, registered on first use. */
class PaletteBook {
  readonly list: IPalette[] = [];
  private readonly byName = new Map<string, number>();

  constructor(private readonly custom: Readonly<Record<string, PaletteSpec>>) {}

  private add(palette: IPalette): number {
    this.list.push(palette);
    this.byName.set(palette.name, this.list.length - 1);
    return this.list.length - 1;
  }

  /**
   * Resolves a palette reference to a handle.
   *
   * @throws Error naming the valid references when nothing matches.
   */
  resolve(name: string): number {
    const key = name.trim();
    const cached = this.byName.get(key);
    if (cached !== undefined) return cached;
    if (key.startsWith("#")) return this.add(paletteFromSpec(key, key));
    const custom = this.custom[key];
    if (custom !== undefined) return this.add(paletteFromSpec(key, custom));
    const [recipeId = "", accent = "main"] = (PALETTE_ALIASES[key] ?? key).split(".");
    const recipe = RECIPES[recipeId];
    if (!recipe?.palettes[accent]) {
      throw new Error(
        `Unknown palette "${name}". Use a recipe (${Object.keys(RECIPES).join(", ")}), an alias (${Object.keys(PALETTE_ALIASES).join(", ")}), a custom palette, or a #hex color.`,
      );
    }
    const handle = this.recipePalette(recipe, accent);
    this.byName.set(key, handle);
    return handle;
  }

  /** A recipe's ramp, optionally recolored to a tint. */
  recipePalette(recipe: IRecipe, key: string, tint?: string): number {
    const name = `${recipe.id}.${key}${tint ? `~${tint.toLowerCase()}` : ""}`;
    const cached = this.byName.get(name);
    if (cached !== undefined) return cached;
    const spec = recipe.palettes[key];
    if (!spec) throw new Error(`Recipe ${recipe.id} has no ${key} palette.`);
    const colors = rampColors(tint ? tintBase(spec.base, tint) : spec.base, spec.steps, spec.ramp);
    return this.add({ name, colors, baseIndex: Math.floor(colors.length / 2), alpha: 255, physical: spec.physical });
  }

  accent(handle: number): IAccent {
    const palette = this.list[handle];
    return { palette: handle, base: palette?.baseIndex ?? 0, steps: palette?.colors.length ?? 1 };
  }

  /**
   * Parses a color token.
   *
   * @returns A palette step, or `null` for transparent.
   */
  token(token: string): { palette: number; step: number } | null {
    const trimmed = token.trim();
    if (trimmed === "transparent") return null;
    const match = /^(.*):(\d+)$/.exec(trimmed);
    const handle = this.resolve(match?.[1] ?? trimmed);
    const palette = this.list[handle];
    if (!palette) throw new Error(`Palette for "${token}" is missing.`);
    if (!match) return { palette: handle, step: palette.baseIndex };
    const step = Number(match[2]);
    if (step >= palette.colors.length) throw new Error(`"${token}": ${match[1]} has steps 0..${palette.colors.length - 1}.`);
    return { palette: handle, step };
  }
}

// ---------------------------------------------------------------------------
// Pixel state

class PaintState {
  readonly data: Uint8Array;
  readonly palette: Int16Array;
  readonly step: Int8Array;
  readonly height: Float32Array;
  readonly faceOf: Int32Array;

  constructor(
    readonly width: number,
    readonly heightPx: number,
    base: Uint8Array,
    readonly book: PaletteBook,
  ) {
    const count = width * heightPx;
    this.data = new Uint8Array(base);
    this.palette = new Int16Array(count).fill(-1);
    this.step = new Int8Array(count);
    this.height = new Float32Array(count);
    this.faceOf = new Int32Array(count).fill(-1);
  }

  setStep(i: number, handle: number, step: number): void {
    const palette = this.book.list[handle];
    if (!palette) return;
    const s = Math.min(palette.colors.length - 1, Math.max(0, Math.round(step)));
    const color = palette.colors[s] ?? [0, 0, 0];
    this.data.set([color[0], color[1], color[2], palette.alpha], i * 4);
    this.palette[i] = handle;
    this.step[i] = s;
  }

  shift(i: number, delta: number): void {
    if (delta === 0) return;
    const handle = this.palette[i] ?? -1;
    if (handle >= 0) return this.setStep(i, handle, (this.step[i] ?? 0) + delta);
    if (this.data[i * 4 + 3] === 0) return;
    const o = i * 4;
    this.data.set(shadeRgb([this.data[o] ?? 0, this.data[o + 1] ?? 0, this.data[o + 2] ?? 0], delta), o);
  }

  /** Scales the color, leaving its ramp (the pixel no longer matches a ramp step). */
  multiply(i: number, factor: number): void {
    const o = i * 4;
    if (this.data[o + 3] === 0) return;
    for (let c = 0; c < 3; c++) this.data[o + c] = Math.min(255, Math.max(0, Math.round((this.data[o + c] ?? 0) * factor)));
    this.palette[i] = -1;
  }

  /** Whether the pixel holds a glowing palette; light and occlusion leave those alone. */
  emits(i: number): boolean {
    return (this.book.list[this.palette[i] ?? -1]?.physical.emissive ?? 0) >= 0.5;
  }

  clear(i: number): void {
    this.data.fill(0, i * 4, i * 4 + 4);
    this.palette[i] = -1;
  }

  paint(i: number, value: { palette: number; step: number } | null): void {
    if (value === null) this.clear(i);
    else this.setStep(i, value.palette, value.step);
  }
}

// ---------------------------------------------------------------------------
// Face rasters

interface IRaster {
  face: IFaceDescriptor;
  index: number;
  w: number;
  h: number;
  /** Image pixel index per face pixel, or -1. */
  map: Int32Array;
  origin: Vec3;
  stepX: Vec3;
  stepY: Vec3;
  right: Vec3;
  down: Vec3;
  densityX: number;
  densityY: number;
}

const EPS = 1e-6;

/** Infers the smallest power-of-two texel density (1, 2, 4, 8) that snaps packed fractional UVs onto whole image pixels. */
export function inferUvTexelDensity(
  uvRects: readonly (readonly [number, number, number, number])[],
  uvSize: { width: number; height: number },
  maxDim = 2048,
): number {
  if (uvRects.length === 0) return 1;
  for (const d of [1, 2, 4, 8]) {
    if (uvSize.width * d > maxDim || uvSize.height * d > maxDim) break;
    let fits = true;
    for (const uv of uvRects) {
      for (const c of uv) {
        if (Math.abs(c * d - Math.round(c * d)) > 1e-4) {
          fits = false;
          break;
        }
      }
      if (!fits) break;
    }
    if (fits) return d;
  }
  return 1;
}

/** Maps a face's UV rectangle to face-local pixels, or `undefined` when it covers no image pixel. */
function buildRaster(face: IFaceDescriptor, index: number, width: number, height: number, uvSize: { width: number; height: number }): IRaster | undefined {
  const sx = width / uvSize.width;
  const sy = height / uvSize.height;
  const [u1, v1, u2, v2] = face.uvRect;
  if (Math.abs(u2 - u1) < EPS || Math.abs(v2 - v1) < EPS) return undefined;
  const x0 = Math.min(u1, u2) * sx;
  const x1 = Math.max(u1, u2) * sx;
  const y0 = Math.min(v1, v2) * sy;
  const y1 = Math.max(v1, v2) * sy;
  const pxMin = Math.max(0, Math.floor(x0 + EPS));
  const pxMax = Math.min(width, Math.ceil(x1 - EPS));
  const pyMin = Math.max(0, Math.floor(y0 + EPS));
  const pyMax = Math.min(height, Math.ceil(y1 - EPS));
  const rectW = pxMax - pxMin;
  const rectH = pyMax - pyMin;
  if (rectW <= 0 || rectH <= 0) return undefined;
  const flipX = u2 < u1;
  const flipY = v2 < v1;
  const quarterTurn = face.rotation === 90 || face.rotation === 270;
  const w = quarterTurn ? rectH : rectW;
  const h = quarterTurn ? rectW : rectH;
  const map = new Int32Array(w * h).fill(-1);
  // Bijective 1:1 mapping of every overlapped texel ensures fractional UV bounds never drop pixels.
  for (let py = pyMin; py < pyMax; py++) {
    const iy = flipY ? rectH - 1 - (py - pyMin) : py - pyMin;
    for (let px = pxMin; px < pxMax; px++) {
      const ix = flipX ? rectW - 1 - (px - pxMin) : px - pxMin;
      let lx: number;
      let ly: number;
      if (face.rotation === 90) {
        lx = rectH - 1 - iy;
        ly = ix;
      } else if (face.rotation === 180) {
        lx = rectW - 1 - ix;
        ly = rectH - 1 - iy;
      } else if (face.rotation === 270) {
        lx = iy;
        ly = rectW - 1 - ix;
      } else {
        lx = ix;
        ly = iy;
      }
      map[ly * w + lx] = py * width + px;
    }
  }
  const [tl, tr, bl] = face.worldCorners;
  const across = sub(tr, tl);
  const downward = sub(bl, tl);
  const lengthX = Math.hypot(...across);
  const lengthY = Math.hypot(...downward);
  return {
    face,
    index,
    w,
    h,
    map,
    origin: tl,
    stepX: [across[0] / w, across[1] / w, across[2] / w],
    stepY: [downward[0] / h, downward[1] / h, downward[2] / h],
    right: normalize(across),
    down: normalize(downward),
    densityX: lengthX > EPS ? w / lengthX : 1,
    densityY: lengthY > EPS ? h / lengthY : 1,
  };
}

/** World position of a face pixel's center. */
function rasterWorld(r: IRaster, x: number, y: number): Vec3 {
  return [
    r.origin[0] + r.stepX[0] * (x + 0.5) + r.stepY[0] * (y + 0.5),
    r.origin[1] + r.stepX[1] * (x + 0.5) + r.stepY[1] * (y + 0.5),
    r.origin[2] + r.stepX[2] * (x + 0.5) + r.stepY[2] * (y + 0.5),
  ];
}

const dot3 = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A raster seen through {@link IFaceCanvas}; `transpose` swaps the axes so motifs run vertically. */
class FaceCanvas implements IFaceCanvas {
  readonly w: number;
  readonly h: number;
  readonly density: number;
  readonly normalY: number;

  constructor(
    private readonly state: PaintState,
    private readonly r: IRaster,
    private readonly transpose = false,
  ) {
    this.w = transpose ? r.h : r.w;
    this.h = transpose ? r.w : r.h;
    this.density = Math.max(r.densityX, r.densityY);
    this.normalY = r.face.normal[1];
  }

  private pixel(lx: number, ly: number): number {
    const x = this.transpose ? ly : lx;
    const y = this.transpose ? lx : ly;
    if (x < 0 || y < 0 || x >= this.r.w || y >= this.r.h) return -1;
    return this.r.map[y * this.r.w + x] ?? -1;
  }

  private rasterGx(x: number, y: number): number {
    return Math.floor(dot3(rasterWorld(this.r, x, y), this.r.right) * this.r.densityX + EPS);
  }

  private rasterGy(x: number, y: number): number {
    return Math.floor(dot3(rasterWorld(this.r, x, y), this.r.down) * this.r.densityY + EPS);
  }

  has(lx: number, ly: number): boolean {
    return this.pixel(lx, ly) >= 0;
  }

  gx(lx: number, ly: number): number {
    return this.transpose ? this.rasterGy(ly, lx) : this.rasterGx(lx, ly);
  }

  gy(lx: number, ly: number): number {
    return this.transpose ? this.rasterGx(ly, lx) : this.rasterGy(lx, ly);
  }

  worldY(lx: number, ly: number): number {
    return this.transpose ? rasterWorld(this.r, ly, lx)[1] : rasterWorld(this.r, lx, ly)[1];
  }

  set(lx: number, ly: number, palette: number, step: number): void {
    const i = this.pixel(lx, ly);
    if (i >= 0) this.state.setStep(i, palette, step);
  }

  shift(lx: number, ly: number, delta: number): void {
    const i = this.pixel(lx, ly);
    if (i >= 0) this.state.shift(i, delta);
  }

  step(lx: number, ly: number): number {
    const i = this.pixel(lx, ly);
    return i >= 0 && (this.state.palette[i] ?? -1) >= 0 ? (this.state.step[i] ?? -1) : -1;
  }

  bump(lx: number, ly: number, dh: number): void {
    const i = this.pixel(lx, ly);
    if (i >= 0) this.state.height[i] = (this.state.height[i] ?? 0) + dh;
  }

  /** Makes a face pixel transparent. */
  clear(lx: number, ly: number): void {
    const i = this.pixel(lx, ly);
    if (i >= 0) this.state.clear(i);
  }

  /** Face pixels with their image index, in row order. */
  *pixels(): Generator<[number, number, number]> {
    for (let ly = 0; ly < this.h; ly++) {
      for (let lx = 0; lx < this.w; lx++) {
        const i = this.pixel(lx, ly);
        if (i >= 0) yield [lx, ly, i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Targets

function globToRegExp(glob: string): RegExp {
  const body = glob.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".");
  return new RegExp(`^${body}$`);
}

function matcher(target: string): (face: IFaceDescriptor) => boolean {
  if (/[*?]/.test(target)) {
    const re = globToRegExp(target);
    return (face) => re.test(face.elementName) || (face.groupName !== null && re.test(face.groupName)) || (face.groupPath ?? []).some((name) => re.test(name));
  }
  return (face) => face.elementId === target || face.elementName === target || face.groupName === target || (face.groupPath ?? []).includes(target);
}

/**
 * Rasters a layer addresses.
 *
 * @throws Error when explicit targets match no textured face.
 */
function select(rasters: readonly IRaster[], targets: readonly string[] | undefined, faces: readonly CubeFaceName[] | undefined): IRaster[] {
  const matchers = targets?.map(matcher);
  const picked = rasters.filter((r) => (!faces || faces.includes(r.face.face)) && (!matchers || matchers.some((match) => match(r.face))));
  if (targets && picked.length === 0) {
    const faceNote = faces ? ` (faces ${faces.join(", ")})` : "";
    throw new Error(`targets ${JSON.stringify(targets)}${faceNote} match no face of this texture.`);
  }
  return picked;
}

/** FNV-1a hash of a string. */
function hashString(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  return h >>> 0;
}

// ---------------------------------------------------------------------------
// Layers

interface IRun {
  state: PaintState;
  book: PaletteBook;
  rasters: IRaster[];
  scene: IPaintScene;
  seed: number;
  painted: Set<number>;
}

const faceSalt = (r: IRaster): number => hash32(hashString(r.face.elementId), hashString(r.face.face));

function runMaterial(run: IRun, layer: Extract<PaintLayer, { op: "material" }>): void {
  const recipeId = (PALETTE_ALIASES[layer.recipe] ?? layer.recipe).split(".")[0] ?? "";
  const recipe = RECIPES[layer.recipe] ?? RECIPES[recipeId];
  if (!recipe) throw new Error(`Unknown recipe "${layer.recipe}". Recipes: ${Object.keys(RECIPES).join(", ")}.`);
  const grain = layer.grain ?? recipe.grain;
  const seed = hash32(run.seed, layer.seed ?? 0);
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    const ctx: IRecipeContext = {
      seed,
      scale: layer.scale ?? 1,
      strength: 1,
      faceSalt: faceSalt(r),
      palette: (key) => run.book.accent(run.book.recipePalette(recipe, key, key === "main" ? layer.tint : undefined)),
    };
    recipe.paint(new FaceCanvas(run.state, r, grain === "v"), ctx);
    run.painted.add(r.index);
  }
}

function runFill(run: IRun, layer: Extract<PaintLayer, { op: "fill" }>): void {
  const value = run.book.token(layer.color);
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    for (const [, , i] of new FaceCanvas(run.state, r).pixels()) run.state.paint(i, value);
    run.painted.add(r.index);
  }
}

function runGradient(run: IRun, layer: Extract<PaintLayer, { op: "gradient" }>): void {
  const handle = run.book.resolve(layer.palette);
  const steps = run.book.list[handle]?.colors.length ?? 1;
  const picked = select(run.rasters, layer.targets, layer.faces);
  const ys = picked.flatMap((r) => r.face.worldCorners.map((corner) => corner[1]));
  const minY = Math.min(...ys);
  const spanY = Math.max(EPS, Math.max(...ys) - minY);
  for (const r of picked) {
    const canvas = new FaceCanvas(run.state, r);
    for (const [lx, ly, i] of canvas.pixels()) {
      const fx = (lx + 0.5) / canvas.w;
      const fy = (ly + 0.5) / canvas.h;
      const t =
        layer.direction === "bottom_up"
          ? fy
          : layer.direction === "left_right"
            ? 1 - fx
            : layer.direction === "radial"
              ? 1 - Math.min(1, Math.hypot(fx - 0.5, fy - 0.5) * 2)
              : layer.direction === "world_y"
                ? (canvas.worldY(lx, ly) - minY) / spanY
                : 1 - fy;
      const f = t * (steps - 1);
      const step = layer.dither === "bayer4" ? Math.floor(f + bayer4(canvas.gx(lx, ly), canvas.gy(lx, ly))) : Math.round(f);
      run.state.setStep(i, handle, step);
    }
    run.painted.add(r.index);
  }
}

function runPattern(run: IRun, layer: Extract<PaintLayer, { op: "pattern" }>): void {
  const overlay = OVERLAY_PATTERNS.has(layer.kind);
  const paletteRef = layer.palette ?? (layer.kind === "moss_clusters" ? "moss" : undefined);
  const accent = paletteRef === undefined ? undefined : run.book.accent(run.book.resolve(paletteRef));
  const seed = hash32(run.seed, layer.seed ?? 0);
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    const canvas = new FaceCanvas(run.state, r);
    if (accent && !overlay) for (const [, , i] of canvas.pixels()) run.state.setStep(i, accent.palette, accent.base);
    PATTERNS[layer.kind](canvas, { seed, scale: layer.scale ?? 1, strength: layer.strength ?? 1, faceSalt: faceSalt(r), ...(overlay && accent ? { accent } : {}) });
    run.painted.add(r.index);
  }
}

function runEdge(run: IRun, layer: Extract<PaintLayer, { op: "edge" }>): void {
  const accent = layer.palette === undefined ? undefined : run.book.accent(run.book.resolve(layer.palette));
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    const canvas = new FaceCanvas(run.state, r);
    for (const [lx, ly, i] of canvas.pixels()) {
      const top = ly < layer.width;
      const bottom = canvas.h - 1 - ly < layer.width;
      const left = lx < layer.width;
      const right = canvas.w - 1 - lx < layer.width;
      const lit = top || (!bottom && left);
      const shaded = !lit && (bottom || right);
      if (!lit && !(shaded && layer.sides === "all")) continue;
      const delta = lit ? layer.highlight : -layer.shadow;
      if (accent) run.state.setStep(i, accent.palette, accent.base + delta);
      else run.state.shift(i, delta);
      run.state.height[i] = (run.state.height[i] ?? 0) + (lit ? 0.5 : -0.5);
    }
    run.painted.add(r.index);
  }
}

function runPixels(run: IRun, layer: Extract<PaintLayer, { op: "pixels" }>): void {
  const legend = new Map(Object.entries(layer.legend).map(([key, token]) => [key, token === null ? undefined : run.book.token(token)] as const));
  const columns = Math.max(...layer.rows.map((row) => row.length));
  for (const r of select(run.rasters, [layer.target], [layer.face])) {
    const canvas = new FaceCanvas(run.state, r);
    const centered = layer.align === "center";
    const ox = (layer.at?.[0] ?? 0) + (centered ? Math.floor((canvas.w - columns) / 2) : 0);
    const oy = (layer.at?.[1] ?? 0) + (centered ? Math.floor((canvas.h - layer.rows.length) / 2) : 0);
    layer.rows.forEach((row, y) => {
      [...row].forEach((glyph, x) => {
        if (!legend.has(glyph)) {
          if (glyph === "." || glyph === " ") return;
          throw new Error(`Glyph "${glyph}" in row ${y + 1} is not in the legend.`);
        }
        const value = legend.get(glyph);
        if (value === undefined) return;
        if (value === null) canvas.clear(ox + x, oy + y);
        else canvas.set(ox + x, oy + y, value.palette, value.step);
      });
    });
    run.painted.add(r.index);
  }
}

function runAo(run: IRun, layer: Extract<PaintLayer, { op: "ao" }>): void {
  const dirs = fibonacciHemisphere(layer.samples);
  const contactRange = layer.radius * 0.3;
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    run.painted.add(r.index);
    const occluders = occludersNear(run.scene, r.face, layer.radius);
    if (occluders.length === 0) continue;
    for (let y = 0; y < r.h; y++) {
      for (let x = 0; x < r.w; x++) {
        const i = r.map[y * r.w + x] ?? -1;
        if (i < 0 || run.state.emits(i)) continue;
        const { occlusion, nearest } = occlusionAt(rasterWorld(r, x, y), r.face.normal, r.right, dirs, occluders, layer.radius);
        const contact = nearest < contactRange ? layer.contact_boost * (1 - nearest / contactRange) : 0;
        const o = Math.min(1, occlusion + contact);
        if (layer.mode === "multiply") run.state.multiply(i, 1 - o * layer.strength);
        else run.state.shift(i, -Math.round(o * layer.strength * 3));
      }
    }
  }
}

function runLight(run: IRun, layer: Extract<PaintLayer, { op: "light" }>): void {
  const light = normalize(layer.direction as Vec3);
  const ys = run.scene.faces.flatMap((face) => face.worldCorners.map((corner) => corner[1]));
  const minY = Math.min(...ys);
  const spanY = Math.max(EPS, Math.max(...ys) - minY);
  for (const r of select(run.rasters, layer.targets, layer.faces)) {
    const lambert = dot3(r.face.normal, light);
    for (let y = 0; y < r.h; y++) {
      for (let x = 0; x < r.w; x++) {
        const i = r.map[y * r.w + x] ?? -1;
        if (i < 0 || run.state.emits(i)) continue;
        const sky = (rasterWorld(r, x, y)[1] - minY) / spanY - 0.5;
        const value = lambert * 0.8 + sky * 0.4;
        if (layer.mode === "multiply") run.state.multiply(i, Math.max(0, 1 + value * layer.strength * 0.35));
        else run.state.shift(i, Math.round(value * layer.strength * 2));
      }
    }
    run.painted.add(r.index);
  }
}

/** Median-cut palette of at most `count` colors, weighted by pixel counts. */
function medianCut(colors: readonly { rgb: Rgb; count: number }[], count: number): Rgb[] {
  const boxes: { rgb: Rgb; count: number }[][] = [colors.slice()];
  const range = (box: readonly { rgb: Rgb }[], channel: number): number => {
    const values = box.map((entry) => entry.rgb[channel] ?? 0);
    return Math.max(...values) - Math.min(...values);
  };
  while (boxes.length < count) {
    let best = -1;
    let bestScore = 0;
    boxes.forEach((box, index) => {
      if (box.length < 2) return;
      const score = Math.max(range(box, 0), range(box, 1), range(box, 2)) * box.reduce((sum, entry) => sum + entry.count, 0);
      if (score > bestScore) {
        bestScore = score;
        best = index;
      }
    });
    const box = boxes[best];
    if (!box) break;
    const channel = [0, 1, 2].reduce((a, b) => (range(box, b) > range(box, a) ? b : a), 0);
    const sorted = box.toSorted((a, b) => (a.rgb[channel] ?? 0) - (b.rgb[channel] ?? 0) || hashRgb(a.rgb) - hashRgb(b.rgb));
    const total = sorted.reduce((sum, entry) => sum + entry.count, 0);
    let acc = 0;
    let cut = 1;
    for (let k = 0; k < sorted.length - 1; k++) {
      acc += sorted[k]?.count ?? 0;
      cut = k + 1;
      if (acc >= total / 2) break;
    }
    boxes.splice(best, 1, sorted.slice(0, cut), sorted.slice(cut));
  }
  return boxes.map((box) => {
    const total = box.reduce((sum, entry) => sum + entry.count, 0);
    return [0, 1, 2].map((c) => Math.round(box.reduce((sum, entry) => sum + (entry.rgb[c] ?? 0) * entry.count, 0) / total)) as Rgb;
  });
}

const hashRgb = (rgb: Rgb): number => (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];

function runQuantize(run: IRun, layer: Extract<PaintLayer, { op: "quantize" }>): void {
  const pixels = select(run.rasters, layer.targets, layer.faces).flatMap((r) => {
    run.painted.add(r.index);
    return [...r.map].filter((i) => i >= 0 && run.state.data[i * 4 + 3] !== 0);
  });
  const counts = new Map<number, { rgb: Rgb; count: number }>();
  for (const i of pixels) {
    const rgb: Rgb = [run.state.data[i * 4] ?? 0, run.state.data[i * 4 + 1] ?? 0, run.state.data[i * 4 + 2] ?? 0];
    const key = hashRgb(rgb);
    const entry = counts.get(key);
    if (entry) entry.count++;
    else counts.set(key, { rgb, count: 1 });
  }
  if (counts.size <= layer.max_colors) return;
  const palette = medianCut([...counts.values()].toSorted((a, b) => hashRgb(a.rgb) - hashRgb(b.rgb)), layer.max_colors);
  const nearest = new Map<number, Rgb>();
  for (const { rgb } of counts.values()) {
    let best = palette[0] ?? rgb;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const candidate of palette) {
      const d = (candidate[0] - rgb[0]) ** 2 + (candidate[1] - rgb[1]) ** 2 + (candidate[2] - rgb[2]) ** 2;
      if (d < bestDistance) {
        bestDistance = d;
        best = candidate;
      }
    }
    nearest.set(hashRgb(rgb), best);
  }
  for (const i of pixels) {
    const key = hashRgb([run.state.data[i * 4] ?? 0, run.state.data[i * 4 + 1] ?? 0, run.state.data[i * 4 + 2] ?? 0]);
    const mapped = nearest.get(key);
    if (!mapped || hashRgb(mapped) === key) continue;
    run.state.data.set(mapped, i * 4);
    run.state.palette[i] = -1;
  }
}

// ---------------------------------------------------------------------------
// Results

/** Distinct colors, luma range and coverage of an image. */
export function imageStats(image: IRgbaBuffer): { colorsUsed: number; valueRange: [number, number]; coveragePercent: number } {
  const colors = new Set<number>();
  let min = 255;
  let max = 0;
  let visible = 0;
  for (let i = 0; i < image.width * image.height; i++) {
    const o = i * 4;
    const alpha = image.data[o + 3] ?? 0;
    if (alpha === 0) continue;
    visible++;
    const r = image.data[o] ?? 0;
    const g = image.data[o + 1] ?? 0;
    const b = image.data[o + 2] ?? 0;
    colors.add(((r << 24) | (g << 16) | (b << 8) | alpha) >>> 0);
    const y = luma(r, g, b);
    min = Math.min(min, y);
    max = Math.max(max, y);
  }
  const total = image.width * image.height;
  return { colorsUsed: colors.size, valueRange: visible === 0 ? [0, 0] : [Math.round(min), Math.round(max)], coveragePercent: total === 0 ? 0 : Math.round((visible / total) * 1000) / 10 };
}

function buildMaps(state: PaintState): IPaintMaps {
  const count = state.width * state.heightPx;
  const metalness = new Float32Array(count);
  const roughness = new Float32Array(count);
  const emissive = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const palette = state.book.list[state.palette[i] ?? -1];
    const physical = palette?.physical ?? MATTE;
    const steps = palette ? palette.colors.length : 1;
    const relative = palette ? ((state.step[i] ?? 0) - palette.baseIndex) / Math.max(1, steps - 1) : 0;
    metalness[i] = physical.metalness;
    // Lit steps read as worn, polished spots; deep steps as grime in crevices.
    roughness[i] = Math.min(1, Math.max(0, physical.roughness - relative * 0.2));
    emissive[i] = physical.emissive * (palette ? 0.35 + 0.65 * ((state.step[i] ?? 0) / Math.max(1, steps - 1)) : 1);
  }
  return { height: state.height, metalness, roughness, emissive, faceOf: state.faceOf };
}

/**
 * Paints layers onto a copy of `base`.
 *
 * @param base - Starting pixels (an existing texture, or a transparent image).
 * @param scene - Faces mapped into the image and the occluders around them.
 * @throws Error naming the failing layer when a layer is invalid or targets nothing.
 */
export function paintTexture(base: IRgbaBuffer, scene: IPaintScene, layers: readonly PaintLayerInput[], options: IPaintOptions = {}): IPaintResult {
  if (base.data.length !== base.width * base.height * 4) throw new Error(`Image data holds ${base.data.length} bytes; ${base.width}×${base.height} RGBA needs ${base.width * base.height * 4}.`);
  if (!(scene.uvSize.width > 0 && scene.uvSize.height > 0)) throw new Error("The scene's UV size must be positive.");
  const parsed = z.array(paintLayerSchema).parse(layers);
  const book = new PaletteBook(options.palettes ?? {});
  const state = new PaintState(base.width, base.height, base.data, book);
  const rasters = scene.faces.flatMap((face, index) => buildRaster(face, index, base.width, base.height, scene.uvSize) ?? []);
  for (const r of rasters) for (const i of r.map) if (i >= 0) state.faceOf[i] = r.index;
  const run: IRun = { state, book, rasters, scene, seed: options.seed ?? 1, painted: new Set() };
  parsed.forEach((layer, position) => {
    try {
      if (layer.op === "material") runMaterial(run, layer);
      else if (layer.op === "fill") runFill(run, layer);
      else if (layer.op === "gradient") runGradient(run, layer);
      else if (layer.op === "pattern") runPattern(run, layer);
      else if (layer.op === "edge") runEdge(run, layer);
      else if (layer.op === "pixels") runPixels(run, layer);
      else if (layer.op === "ao") runAo(run, layer);
      else if (layer.op === "light") runLight(run, layer);
      else runQuantize(run, layer);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(`Layer ${position + 1} (${layer.op}): ${reason}`);
    }
  });
  const image: IRgbaBuffer = { width: base.width, height: base.height, data: state.data };
  const paintedFaces = [...run.painted].toSorted((a, b) => a - b).flatMap((index) => {
    const face = scene.faces[index];
    return face ? [{ elementId: face.elementId, face: face.face }] : [];
  });
  return { image, maps: buildMaps(state), paintedFaces, ...imageStats(image) };
}
