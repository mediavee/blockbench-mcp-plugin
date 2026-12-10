/**
 * Studio material recipes and the pixel-art motifs they are built from.
 *
 * Every motif works in ramp steps, never in raw color: a brick's mortar is
 * "two steps darker", a plank's top edge "one step lighter". That keeps each
 * surface inside a small hue-shifted palette, the way hand-made Minecraft-style
 * textures are drawn. Variation is clustered (a whole plank, brick or stone
 * shifts together; streaks run several pixels; moss grows in blobs), never
 * per-pixel noise. Motifs read global pattern coordinates, so courses and
 * rows continue from one face or element to the next.
 *
 * @module
 */

import type { IFaceCanvas, IPhysical, IRampOptions, PatternKind } from "./types";

/** A palette handle plus its ramp shape, as a motif needs it. */
export interface IAccent {
  palette: number;
  base: number;
  steps: number;
}

/** Inputs every motif receives. */
export interface IPatternParams {
  seed: number;
  /** Motif size multiplier. */
  scale: number;
  /** Multiplies ramp steps. */
  strength: number;
  /** Differs per face, for per-face decisions such as whether a crack appears. */
  faceSalt: number;
  /** Palette for overlay motifs (rivet heads, moss, cracks); absent means shading existing pixels. */
  accent?: IAccent;
}

/** One palette of a recipe. */
export interface IRecipePalette {
  base: string;
  steps: number;
  ramp?: IRampOptions;
  physical: IPhysical;
}

/** What a recipe receives besides the face. */
export interface IRecipeContext extends IPatternParams {
  /** A palette of this recipe by key (`main` or an accent such as `moss`). */
  palette(key: string): IAccent;
}

/** A curated material. */
export interface IRecipe {
  id: string;
  description: string;
  /** Default direction of courses and grain. */
  grain: "h" | "v";
  palettes: { main: IRecipePalette } & Record<string, IRecipePalette>;
  paint(c: IFaceCanvas, ctx: IRecipeContext): void;
}

// ---------------------------------------------------------------------------
// Deterministic noise

/** 32-bit hash of up to four integers. */
export function hash32(a: number, b = 0, c = 0, d = 0): number {
  let h = 0x811c9dc5;
  for (const v of [a, b, c, d]) {
    h = Math.imul(h ^ (v | 0), 0x01000193);
    h ^= h >>> 13;
    h = Math.imul(h, 0x5bd1e995);
    h ^= h >>> 15;
  }
  return h >>> 0;
}

/** Hash of up to four integers in [0, 1). */
export function hash01(a: number, b = 0, c = 0, d = 0): number {
  return hash32(a, b, c, d) / 4294967296;
}

/** Smooth value noise in [0, 1) over cells of `cw`×`ch` pixels. */
export function valueNoise(x: number, y: number, cw: number, ch: number, seed: number): number {
  const gx = (x + 0.5) / cw;
  const gy = (y + 0.5) / ch;
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const fx = gx - x0;
  const fy = gy - y0;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const top = hash01(x0, y0, seed) * (1 - sx) + hash01(x0 + 1, y0, seed) * sx;
  const bottom = hash01(x0, y0 + 1, seed) * (1 - sx) + hash01(x0 + 1, y0 + 1, seed) * sx;
  return top * (1 - sy) + bottom * sy;
}

/** Nearest and second-nearest jittered-grid feature points around a pixel. */
export function voronoi(x: number, y: number, cell: number, seed: number): { id: number; d1: number; d2: number } {
  const px = x + 0.5;
  const py = y + 0.5;
  const cx = Math.floor(px / cell);
  const cy = Math.floor(py / cell);
  let d1 = Number.POSITIVE_INFINITY;
  let d2 = Number.POSITIVE_INFINITY;
  let id = 0;
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const hx = cx + i;
      const hy = cy + j;
      const fx = (hx + 0.15 + 0.7 * hash01(hx, hy, seed, 1)) * cell;
      const fy = (hy + 0.15 + 0.7 * hash01(hx, hy, seed, 2)) * cell;
      const d = Math.hypot(px - fx, py - fy);
      if (d < d1) {
        d2 = d1;
        d1 = d;
        id = hash32(hx, hy, seed, 3);
      } else if (d < d2) d2 = d;
    }
  }
  return { id, d1, d2 };
}

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/** 4×4 ordered-dither threshold in (0, 1). */
export function bayer4(x: number, y: number): number {
  return ((BAYER4[(y & 3) * 4 + (x & 3)] ?? 0) + 0.5) / 16;
}

/** Non-negative modulo. */
export const mod = (a: number, n: number): number => ((a % n) + n) % n;

// ---------------------------------------------------------------------------
// Motif helpers

/** Motif length in pixels: `n` at 1 px per unit, scaled with the motif scale and the face's texel density. */
const size = (c: IFaceCanvas, p: IPatternParams, n: number): number => Math.max(2, Math.round(n * p.scale * Math.max(1, c.density)));

/** Scales a step delta by the motif strength, keeping its sign. */
const amount = (d: number, p: IPatternParams): number => (d === 0 ? 0 : Math.sign(d) * Math.round(Math.abs(d) * p.strength));

/** Visits every face pixel that maps into the image. */
function each(c: IFaceCanvas, visit: (lx: number, ly: number) => void): void {
  for (let ly = 0; ly < c.h; ly++) {
    for (let lx = 0; lx < c.w; lx++) if (c.has(lx, ly)) visit(lx, ly);
  }
}

/** Shades by a scaled delta and raises the height. */
function shade(c: IFaceCanvas, p: IPatternParams, lx: number, ly: number, d: number, dh = 0): void {
  const steps = amount(d, p);
  if (steps !== 0) c.shift(lx, ly, steps);
  if (dh !== 0) c.bump(lx, ly, dh);
}

/** Paints an overlay pixel: in the accent palette when there is one, else as a shade of the pixel. */
function overlay(c: IFaceCanvas, p: IPatternParams, lx: number, ly: number, d: number, dh = 0): void {
  if (!c.has(lx, ly)) return;
  if (p.accent) {
    c.set(lx, ly, p.accent.palette, p.accent.base + amount(d, p));
    if (dh !== 0) c.bump(lx, ly, dh);
    return;
  }
  shade(c, p, lx, ly, d, dh);
}

/** Paints every face pixel with a palette step. */
function fillWith(c: IFaceCanvas, accent: IAccent, rel = 0): void {
  each(c, (lx, ly) => c.set(lx, ly, accent.palette, accent.base + rel));
}

/** Distances from a face pixel to the four face edges. */
function edges(c: IFaceCanvas, lx: number, ly: number): { top: number; left: number; bottom: number; right: number; min: number } {
  const top = ly;
  const left = lx;
  const bottom = c.h - 1 - ly;
  const right = c.w - 1 - lx;
  return { top, left, bottom, right, min: Math.min(top, left, bottom, right) };
}

/** Splits a face length into near-equal panels and finds the panel holding `l`. */
function panelOf(l: number, length: number, panel: number): { start: number; end: number } {
  const count = Math.max(1, Math.round(length / panel));
  const index = Math.min(count - 1, Math.floor((l * count) / length));
  return { start: Math.floor((index * length) / count), end: Math.floor(((index + 1) * length) / count) - 1 };
}

// ---------------------------------------------------------------------------
// Motifs

interface IPlankShape {
  height: number;
  length: number;
  grain: number;
  knots: number;
}

/** Horizontal planks: dark seams, staggered butt joints, a lit top edge, grain dashes, knots and nails. */
function planks(c: IFaceCanvas, p: IPatternParams, shape: IPlankShape = { height: 4, length: 16, grain: 0.16, knots: 0.15 }): void {
  const ph = size(c, p, shape.height);
  const pl = size(c, p, shape.length);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const row = Math.floor(v / ph);
    const y = mod(v, ph);
    const offset = Math.floor(hash01(row, 0, p.seed, 11) * pl);
    const col = Math.floor((u + offset) / pl);
    const x = mod(u + offset, pl);
    const tone = hash01(row, col, p.seed, 12);
    if (y === ph - 1) return shade(c, p, lx, ly, -2, -1);
    if (x === pl - 1) return shade(c, p, lx, ly, -2, -1);
    let d = tone < 0.22 ? -1 : tone > 0.82 ? 1 : 0;
    if (y === 0) d += 1;
    const isNail = ph >= 4 && y === 1 && (x === 1 || x === pl - 2);
    if (isNail) return shade(c, p, lx, ly, -2 + Math.min(0, d), 0.3);
    if (y > 0 && hash01(Math.floor((u + offset + row * 7) / 5), v, p.seed, 13) < shape.grain) d -= 1;
    const knotRoll = hash01(row, col, p.seed, 14);
    if (knotRoll < shape.knots && ph >= 3) {
      const kx = 3 + Math.floor(hash01(row, col, p.seed, 15) * Math.max(1, pl - 6));
      const ky = Math.floor(ph / 2);
      const dx = Math.abs(x - kx);
      const dy = Math.abs(y - ky);
      if (dx <= 1 && dy === 0) d = -2;
      else if (dx <= 2 && dy <= 1) d -= 1;
    }
    shade(c, p, lx, ly, d, y === 0 ? 0.4 : 0);
  });
}

interface IBrickShape {
  width: number;
  height: number;
  mortar: number;
}

/** Staggered bricks: mortar joints, a 1 px upper-left highlight, an underside shadow, per-brick tone and speckle clusters. */
function bricks(c: IFaceCanvas, p: IPatternParams, shape: IBrickShape = { width: 8, height: 4, mortar: -2 }): void {
  const bw = size(c, p, shape.width);
  const bh = size(c, p, shape.height);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const row = Math.floor(v / bh);
    const y = mod(v, bh);
    const offset = row & 1 ? Math.floor(bw / 2) : 0;
    const col = Math.floor((u + offset) / bw);
    const x = mod(u + offset, bw);
    if (y === bh - 1 || x === bw - 1) return shade(c, p, lx, ly, shape.mortar, -1);
    const tone = hash01(row, col, p.seed, 21);
    let d = tone < 0.25 ? -1 : tone > 0.85 ? 1 : 0;
    if (y === 0 || x === 0) d += 1;
    else if (y === bh - 2 && bh >= 4) d -= 1;
    if (valueNoise(u, v, 3, 3, p.seed + 22) > 0.74) d -= 1;
    shade(c, p, lx, ly, d, y === 0 || x === 0 ? 0.5 : 0.2);
  });
}

/** Horizontal bands with a lit top line on the light ones. */
function stripes(c: IFaceCanvas, p: IPatternParams): void {
  const sw = size(c, p, 2);
  each(c, (lx, ly) => {
    const v = c.gy(lx, ly);
    const band = Math.floor(v / sw);
    const dark = (band & 1) === 1;
    shade(c, p, lx, ly, dark ? -1 : mod(v, sw) === 0 ? 1 : 0, dark ? -0.3 : 0);
  });
}

/** Two-tone checkerboard. */
function checker(c: IFaceCanvas, p: IPatternParams): void {
  const cs = size(c, p, 4);
  each(c, (lx, ly) => {
    const dark = ((Math.floor(c.gx(lx, ly) / cs) + Math.floor(c.gy(lx, ly) / cs)) & 1) === 1;
    shade(c, p, lx, ly, dark ? -1 : 0);
  });
}

/** Rivet heads near panel corners: a bright head with a shadow cast down-right. */
function rivets(c: IFaceCanvas, p: IPatternParams): void {
  const panel = size(c, p, 8);
  const heads = new Set<string>();
  const add = (x: number, y: number): void => {
    if (c.has(x, y)) heads.add(`${x},${y}`);
  };
  const xs = new Set<number>();
  const ys = new Set<number>();
  for (let lx = 0; lx < c.w; lx++) xs.add(panelOf(lx, c.w, panel).start);
  for (let ly = 0; ly < c.h; ly++) ys.add(panelOf(ly, c.h, panel).start);
  for (const x0 of xs) {
    const { end: x1 } = panelOf(x0, c.w, panel);
    for (const y0 of ys) {
      const { end: y1 } = panelOf(y0, c.h, panel);
      if (x1 - x0 >= 4 && y1 - y0 >= 4) {
        add(x0 + 1, y0 + 1);
        add(x1 - 1, y0 + 1);
        add(x0 + 1, y1 - 1);
        add(x1 - 1, y1 - 1);
      } else if (x1 - x0 >= 2 && y1 - y0 >= 2) add(Math.floor((x0 + x1) / 2), Math.floor((y0 + y1) / 2));
    }
  }
  for (const key of heads) {
    const [x = 0, y = 0] = key.split(",").map(Number);
    overlay(c, p, x, y, 2, 1);
    if (c.has(x + 1, y + 1) && !heads.has(`${x + 1},${y + 1}`)) shade(c, p, x + 1, y + 1, -2, -0.3);
  }
}

/** Branching hairline cracks running downward, each with a lit lower-right lip. */
function cracks(c: IFaceCanvas, p: IPatternParams): void {
  const count = Math.max(1, Math.round(((c.w * c.h) / 180) * Math.max(0.5, p.strength)));
  const crack = new Set<string>();
  const walk = (x0: number, y0: number, length: number, dir: number, salt: number): void => {
    let x = x0;
    let y = y0;
    for (let step = 0; step < length; step++) {
      crack.add(`${x},${y}`);
      y += 1;
      if (hash01(salt, step, p.seed, 31) < 0.55) x += dir;
      if (step === Math.floor(length / 2) && hash01(salt, p.seed, 32) < 0.45) walk(x, y, Math.ceil(length / 3), -dir, salt + 977);
    }
  };
  for (let i = 0; i < count; i++) {
    const salt = hash32(p.faceSalt, i, p.seed, 33);
    const x = Math.floor(hash01(salt, 1) * c.w);
    const y = Math.floor(hash01(salt, 2) * Math.max(1, c.h - 3));
    const length = Math.max(3, Math.round((4 + hash01(salt, 3) * 6) * p.scale));
    walk(x, y, length, hash01(salt, 4) < 0.5 ? -1 : 1, salt);
  }
  for (const key of crack) {
    const [x = 0, y = 0] = key.split(",").map(Number);
    if (!c.has(x, y)) continue;
    overlay(c, p, x, y, -2, -1);
    if (c.has(x + 1, y) && !crack.has(`${x + 1},${y}`)) shade(c, p, x + 1, y, 1, 0.2);
  }
}

/** Overlapping rows of U-shaped scales: dark rims, a shaded lower band and lit tops peeking from the next row. */
function scales(c: IFaceCanvas, p: IPatternParams): void {
  const sw = size(c, p, 6);
  const sh = size(c, p, 4);
  const half = sw / 2;
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const row = Math.floor(v / sh);
    const y = mod(v, sh);
    const x = mod(u + (row & 1 ? Math.floor(half) : 0), sw);
    const dx = (x + 0.5 - half) / half;
    const rim = sh - 1 - Math.round((sh - 1) * (1 - Math.sqrt(Math.max(0, 1 - dx * dx))));
    if (y === rim) return shade(c, p, lx, ly, -2, -0.6);
    if (y > rim) return shade(c, p, lx, ly, 1, 0.6);
    if (y === rim - 1) return shade(c, p, lx, ly, -1, 0.1);
    shade(c, p, lx, ly, dx < -0.2 && y <= sh / 2 ? 1 : 0, 0.4);
  });
}

/** A raised, beveled border around the face with a groove on its inner edge. */
function trimBorder(c: IFaceCanvas, p: IPatternParams): void {
  const bw = Math.max(1, Math.round(2 * p.scale * Math.max(1, c.density)));
  if (c.w < bw * 2 + 1 || c.h < bw * 2 + 1) return;
  each(c, (lx, ly) => {
    const e = edges(c, lx, ly);
    if (e.min > bw) return;
    if (e.min === bw) return shade(c, p, lx, ly, -1, -0.5);
    const shadowSide = e.bottom === e.min || e.right === e.min;
    if (e.min === 0) return shade(c, p, lx, ly, shadowSide ? -1 : 2, 0.6);
    shade(c, p, lx, ly, shadowSide ? 0 : 1, 1);
  });
}

/** Raised panels with a 1 px lit top-left bevel and a shaded bottom-right bevel. */
function panelBevel(c: IFaceCanvas, p: IPatternParams): void {
  const panel = size(c, p, 8);
  each(c, (lx, ly) => {
    const px = panelOf(lx, c.w, panel);
    const py = panelOf(ly, c.h, panel);
    const lit = lx === px.start || ly === py.start;
    const dark = lx === px.end || ly === py.end;
    if (lit && !dark) return shade(c, p, lx, ly, 1, 0.5);
    if (dark && !lit) return shade(c, p, lx, ly, -1, 0.2);
    c.bump(lx, ly, dark ? 0.35 : 1);
  });
}

/** Moss blobs that favor the tops of faces, upward faces and dark crevices, with a shadow lip below. */
function mossClusters(c: IFaceCanvas, p: IPatternParams): void {
  const accent = p.accent;
  if (!accent) return;
  const cell = size(c, p, 4);
  const moss = new Uint8Array(c.w * c.h);
  const threshold = 1.12 - 0.3 * Math.min(2, p.strength);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const noise = valueNoise(u, v, cell, cell, p.seed + 41) * 0.65 + valueNoise(u, v, 2, 2, p.seed + 42) * 0.35;
    const up = c.normalY > 0.5 ? 1 : c.normalY < -0.5 ? 0.1 : 1 - ly / Math.max(1, c.h - 1);
    const step = c.step(lx, ly);
    const crevice = step >= 0 && step <= 1 ? 1 : 0;
    if (noise + 0.3 * up + 0.2 * crevice > threshold) moss[ly * c.w + lx] = 1;
  });
  const isMoss = (x: number, y: number): boolean => x >= 0 && y >= 0 && x < c.w && y < c.h && moss[y * c.w + x] === 1;
  each(c, (lx, ly) => {
    if (!isMoss(lx, ly)) {
      if (isMoss(lx, ly - 1)) shade(c, { ...p, strength: 1 }, lx, ly, -1);
      return;
    }
    const lit = valueNoise(c.gx(lx, ly), c.gy(lx, ly), 2, 2, p.seed + 43) > 0.68 && isMoss(lx, ly - 1);
    const lip = !isMoss(lx, ly + 1);
    c.set(lx, ly, accent.palette, accent.base + (lip ? -1 : lit ? 1 : 0));
    c.bump(lx, ly, 0.5);
  });
}

/** Motifs available to the `pattern` layer. */
export const PATTERNS: Readonly<Record<PatternKind, (c: IFaceCanvas, p: IPatternParams) => void>> = {
  planks: (c, p) => planks(c, p),
  bricks: (c, p) => bricks(c, p),
  stripes,
  checker,
  rivets,
  cracks,
  scales,
  trim_border: trimBorder,
  panel_bevel: panelBevel,
  moss_clusters: mossClusters,
};

/** Motifs that only touch their own pixels; the others cover the face. */
export const OVERLAY_PATTERNS: ReadonlySet<PatternKind> = new Set(["rivets", "cracks", "moss_clusters"]);

// ---------------------------------------------------------------------------
// Recipe-only motifs

/** Irregular rounded stones: dark gaps, lit upper-left rims, shaded lower-right rims. */
function cobble(c: IFaceCanvas, p: IPatternParams, cellSize = 5): void {
  const cell = size(c, p, cellSize);
  const isGap = (u: number, v: number): boolean => {
    const cellAt = voronoi(u, v, cell, p.seed + 51);
    return cellAt.d2 - cellAt.d1 < 1.1;
  };
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const here = voronoi(u, v, cell, p.seed + 51);
    if (here.d2 - here.d1 < 1.1) return shade(c, p, lx, ly, -2, -1);
    const roll = here.id % 4;
    const tone = roll === 0 ? -1 : roll === 3 ? 1 : 0;
    const rim = isGap(u - 1, v - 1) ? 1 : isGap(u + 1, v + 1) ? -1 : 0;
    shade(c, p, lx, ly, tone + rim, Math.min(1, (here.d2 - here.d1) / cell + 0.3));
  });
}

/** Brushed metal: long clustered streaks along the grain, plus sparse hammer dents. */
function brushed(c: IFaceCanvas, p: IPatternParams): void {
  const streak = size(c, p, 7);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const n = valueNoise(u, v, streak, 1, p.seed + 61);
    if (n > 0.74) shade(c, p, lx, ly, 1);
    else if (n < 0.2) shade(c, p, lx, ly, -1);
    const cx = Math.floor(u / 3);
    const cy = Math.floor(v / 3);
    if (hash01(cx, cy, p.seed, 62) < 0.05 && mod(u, 3) === 1 && mod(v, 3) === 1) {
      shade(c, p, lx, ly, -1, -0.4);
      if (c.has(lx - 1, ly - 1)) shade(c, p, lx - 1, ly - 1, 1, 0.2);
    }
  });
}

/** Accent clusters (patina, exposed copper) that favor face edges and the lower part of the face. */
function accentClusters(c: IFaceCanvas, p: IPatternParams, accent: IAccent, threshold: number, edgeBias: number): void {
  const cell = size(c, p, 3);
  each(c, (lx, ly) => {
    const e = edges(c, lx, ly);
    const near = 1 - Math.min(1, e.min / 3);
    const low = c.normalY > 0.5 ? 0 : ly / Math.max(1, c.h - 1);
    const n = valueNoise(c.gx(lx, ly), c.gy(lx, ly), cell, cell, p.seed + 71) + edgeBias * (near * 0.6 + low * 0.4);
    if (n > threshold) c.set(lx, ly, accent.palette, accent.base + (n > threshold + 0.12 ? 1 : 0));
  });
}

/** Diagonal shine streaks on polished metal. */
function glints(c: IFaceCanvas, p: IPatternParams): void {
  const spacing = size(c, p, 9);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    if (edges(c, lx, ly).min < 2) return;
    if (mod(u + v, spacing) === 0 && hash01(Math.floor((u + v) / spacing), p.seed, 81) < 0.6) shade(c, p, lx, ly, 1);
    if (mod(u + v, spacing) === 1 && hash01(Math.floor((u + v) / spacing), p.seed, 81) < 0.25) shade(c, p, lx, ly, 1);
  });
}

/** Faceted shards: flat tones, thin dark seams and bright glints on some shards' upper-left edges. */
function shards(c: IFaceCanvas, p: IPatternParams, glint: IAccent): void {
  const cell = size(c, p, 4);
  const seam = (u: number, v: number): boolean => {
    const f = voronoi(u, v, cell, p.seed + 91);
    return f.d2 - f.d1 < 0.9;
  };
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const f = voronoi(u, v, cell, p.seed + 91);
    if (f.d2 - f.d1 < 0.9) return shade(c, p, lx, ly, -1, -0.5);
    const roll = (f.id % 1000) / 1000;
    const tone = roll < 0.25 ? -1 : roll > 0.75 ? 1 : 0;
    if (seam(u - 1, v - 1) && roll > 0.7) {
      c.set(lx, ly, glint.palette, glint.base + (roll > 0.85 ? 1 : 0));
      return;
    }
    shade(c, p, lx, ly, tone, 0.5 + tone * 0.2);
  });
}

/** Mottled hide with a worn darker rim and a dashed stitch line. */
function hide(c: IFaceCanvas, p: IPatternParams, thread: IAccent): void {
  const cell = size(c, p, 3);
  const stitched = c.w >= 6 && c.h >= 6;
  each(c, (lx, ly) => {
    const e = edges(c, lx, ly);
    if (e.min === 0) return shade(c, p, lx, ly, -1, -0.3);
    if (stitched && e.min === 1 && ((lx + ly) & 1) === 0) {
      c.set(lx, ly, thread.palette, thread.base);
      c.bump(lx, ly, 0.3);
      return;
    }
    const n = valueNoise(c.gx(lx, ly), c.gy(lx, ly), cell, cell, p.seed + 101);
    shade(c, p, lx, ly, n < 0.24 ? -1 : n > 0.8 ? 1 : 0);
  });
}

/** Basket weave with soft fold bands and a hem. */
function weave(c: IFaceCanvas, p: IPatternParams): void {
  const thread = size(c, p, 2);
  const fold = size(c, p, 8);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const across = ((Math.floor(u / thread) + Math.floor(v / thread)) & 1) === 0;
    let d = across ? (mod(v, thread) === 0 ? 1 : 0) : mod(u, thread) === thread - 1 ? -1 : 0;
    if (valueNoise(u, v, fold, Math.max(2, Math.round(fold / 3)), p.seed + 111) < 0.3) d -= 1;
    const e = edges(c, lx, ly);
    if (e.bottom === 0) d -= 1;
    else if (e.top === 0) d += 1;
    shade(c, p, lx, ly, d, across ? 0.4 : 0);
  });
}

/** Leaf clusters: dark gaps for depth, lit upper-left leaves, a shaded underside. */
function leaves(c: IFaceCanvas, p: IPatternParams): void {
  const cell = size(c, p, 4);
  const gap = (u: number, v: number): boolean => {
    const f = voronoi(u, v, cell, p.seed + 121);
    return f.d2 - f.d1 < 0.8;
  };
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const f = voronoi(u, v, cell, p.seed + 121);
    if (f.d2 - f.d1 < 0.8) return shade(c, p, lx, ly, -2, -1);
    const roll = f.id % 4;
    let d = roll === 0 ? -1 : roll === 3 ? 1 : 0;
    if (gap(u - 1, v - 1)) d += 1;
    if (c.normalY < 0.5 && ly > c.h * 0.7 && hash01(f.id, p.seed, 122) < 0.6) d -= 1;
    shade(c, p, lx, ly, d, 0.6);
  });
}

/** Fibrous streaks and sparse pores, with a lit top and shaded bottom. */
function fibers(c: IFaceCanvas, p: IPatternParams): void {
  const streak = size(c, p, 6);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const e = edges(c, lx, ly);
    let d = valueNoise(u, v, streak, 1, p.seed + 131) > 0.7 ? -1 : 0;
    const pore = hash01(Math.floor(u / 4), Math.floor(v / 4), p.seed, 132) < 0.18 && mod(u, 4) === hash32(Math.floor(u / 4), Math.floor(v / 4), p.seed) % 4 && mod(v, 4) === 1;
    if (pore) d = -1;
    if (e.bottom === 0) d -= 1;
    else if (e.top === 0) d += 1;
    shade(c, p, lx, ly, d);
  });
}

/** Facet planes with bright edges and a few cross-shaped sparkles. */
function facets(c: IFaceCanvas, p: IPatternParams): void {
  const cell = size(c, p, 5);
  each(c, (lx, ly) => {
    const u = c.gx(lx, ly);
    const v = c.gy(lx, ly);
    const f = voronoi(u, v, cell, p.seed + 141);
    if (f.d2 - f.d1 < 0.9) return shade(c, p, lx, ly, 2, 0.8);
    const angle = ((f.id % 360) * Math.PI) / 180;
    const ramp = Math.cos(angle) * mod(u, cell) + Math.sin(angle) * mod(v, cell);
    shade(c, p, lx, ly, ramp > cell * 0.4 ? 1 : ramp < -cell * 0.2 ? -1 : 0, 0.5);
  });
  const sparkles = Math.max(1, Math.round((c.w * c.h) / 256));
  for (let i = 0; i < sparkles; i++) {
    const x = 1 + Math.floor(hash01(p.faceSalt, i, p.seed, 142) * Math.max(1, c.w - 2));
    const y = 1 + Math.floor(hash01(p.faceSalt, i, p.seed, 143) * Math.max(1, c.h - 2));
    if (!c.has(x, y)) continue;
    shade(c, p, x, y, 3, 1);
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) if (c.has(x + dx, y + dy)) shade(c, p, x + dx, y + dy, 1, 0.5);
  }
}

/** A glowing panel: a dark frame and a radial core banded in ramp steps with an ordered dither. */
function glow(c: IFaceCanvas, ctx: IRecipeContext): void {
  const core = ctx.palette("main");
  const frame = ctx.palette("frame");
  const framed = c.w >= 4 && c.h >= 4;
  each(c, (lx, ly) => {
    const e = edges(c, lx, ly);
    if (framed && e.min === 0) {
      c.set(lx, ly, frame.palette, frame.base + (e.top === 0 || e.left === 0 ? 1 : -1));
      c.bump(lx, ly, 1);
      return;
    }
    const nx = ((lx + 0.5) / c.w - 0.5) * 2;
    const ny = ((ly + 0.5) / c.h - 0.5) * 2;
    const t = Math.max(0, 1 - Math.hypot(nx, ny) / 1.15);
    const step = Math.min(core.steps - 1, Math.floor(t * (core.steps - 1) + bayer4(lx, ly)));
    c.set(lx, ly, core.palette, step);
    c.bump(lx, ly, t * 0.5);
  });
}

// ---------------------------------------------------------------------------
// Recipes

const MATTE_WOOD: IPhysical = { metalness: 0, roughness: 0.85, emissive: 0 };
const STONE: IPhysical = { metalness: 0, roughness: 0.92, emissive: 0 };
const GLOW: IPhysical = { metalness: 0, roughness: 0.3, emissive: 1 };
const FRAME: IRecipePalette = { base: "#4a4c52", steps: 5, ramp: { hueShift: 6 }, physical: { metalness: 1, roughness: 0.5, emissive: 0 } };

const planksRecipe = (id: string, description: string, base: string, grain: "h" | "v", shape: IPlankShape, ramp: IRampOptions = { hueShift: 8 }): IRecipe => ({
  id,
  description,
  grain,
  palettes: { main: { base, steps: 6, ramp, physical: MATTE_WOOD } },
  paint(c, ctx) {
    fillWith(c, ctx.palette("main"));
    planks(c, ctx, shape);
  },
});

const glowRecipe = (id: string, description: string, base: string): IRecipe => ({
  id,
  description,
  grain: "h",
  palettes: { main: { base, steps: 6, ramp: { hueShift: 12, darkLum: 0.42, lightLum: 0.98 }, physical: GLOW }, frame: FRAME },
  paint: glow,
});

/** Every built-in recipe, by ID. */
export const RECIPES: Readonly<Record<string, IRecipe>> = Object.fromEntries(
  (<IRecipe[]>[
    planksRecipe("oak_planks", "Warm oak planks: dark seams, staggered joints, grain dashes, knots and nails.", "#b8945f", "h", { height: 4, length: 16, grain: 0.16, knots: 0.15 }),
    planksRecipe("dark_oak", "Deep brown dark-oak planks, wider and calmer.", "#5c3f26", "h", { height: 5, length: 16, grain: 0.12, knots: 0.1 }, { hueShift: 10 }),
    planksRecipe("spruce_wood", "Red-brown spruce boards running vertically with tight grain.", "#7a5434", "v", { height: 4, length: 12, grain: 0.24, knots: 0.08 }),
    {
      id: "stone_brick",
      description: "Staggered beveled stone bricks with dark mortar, lit upper-left edges and the odd crack.",
      grain: "h",
      palettes: { main: { base: "#8b8b8b", steps: 6, ramp: { hueShift: 6 }, physical: STONE } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        bricks(c, ctx);
        if (hash01(ctx.faceSalt, ctx.seed, 7) < 0.3) cracks(c, { ...ctx, strength: 0.6 });
      },
    },
    {
      id: "cobblestone",
      description: "Rounded irregular cobbles with deep gaps.",
      grain: "h",
      palettes: { main: { base: "#7f7f7f", steps: 6, ramp: { hueShift: 6 }, physical: STONE } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        cobble(c, ctx);
      },
    },
    {
      id: "mossy_stone",
      description: "Stone bricks with moss clusters growing on top and in the mortar.",
      grain: "h",
      palettes: {
        main: { base: "#86887f", steps: 6, ramp: { hueShift: 6 }, physical: STONE },
        moss: { base: "#5d8a2e", steps: 5, ramp: { hueShift: 12 }, physical: { metalness: 0, roughness: 0.95, emissive: 0 } },
      },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        bricks(c, ctx);
        mossClusters(c, { ...ctx, accent: ctx.palette("moss") });
      },
    },
    {
      id: "deepslate",
      description: "Dark blue-gray deepslate tiles with tight joints and strata.",
      grain: "h",
      palettes: { main: { base: "#505058", steps: 6, ramp: { hueShift: 8 }, physical: STONE } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        bricks(c, ctx, { width: 6, height: 3, mortar: -2 });
        each(c, (lx, ly) => {
          if (valueNoise(c.gx(lx, ly), c.gy(lx, ly), size(c, ctx, 8), 1, ctx.seed + 151) > 0.72) shade(c, ctx, lx, ly, -1);
        });
      },
    },
    {
      id: "forged_iron",
      description: "Hammered iron plates: beveled panels, brushed streaks, dents and rivets.",
      grain: "h",
      palettes: { main: { base: "#9a9ea6", steps: 6, ramp: { hueShift: 6, satShift: 0.1 }, physical: { metalness: 1, roughness: 0.42, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        panelBevel(c, ctx);
        brushed(c, ctx);
        rivets(c, ctx);
      },
    },
    {
      id: "aged_brass",
      description: "Warm brass panels with verdigris patina creeping in from the edges, and rivets.",
      grain: "h",
      palettes: {
        main: { base: "#b5913f", steps: 6, ramp: { hueShift: 9 }, physical: { metalness: 1, roughness: 0.38, emissive: 0 } },
        patina: { base: "#4f9a7e", steps: 5, ramp: { hueShift: 8 }, physical: { metalness: 0.2, roughness: 0.75, emissive: 0 } },
      },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        panelBevel(c, ctx);
        accentClusters(c, ctx, ctx.palette("patina"), 0.92, 0.45);
        rivets(c, ctx);
      },
    },
    {
      id: "gold_trim",
      description: "Polished gold with a raised beveled border and diagonal shine.",
      grain: "h",
      palettes: { main: { base: "#f2c23a", steps: 6, ramp: { hueShift: 12 }, physical: { metalness: 1, roughness: 0.22, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        trimBorder(c, ctx);
        glints(c, ctx);
      },
    },
    {
      id: "oxidized_copper",
      description: "Teal oxidized copper plates with bright copper showing through.",
      grain: "h",
      palettes: {
        main: { base: "#5a9e8c", steps: 6, ramp: { hueShift: 8 }, physical: { metalness: 0.3, roughness: 0.7, emissive: 0 } },
        copper: { base: "#c26b3e", steps: 5, ramp: { hueShift: 10 }, physical: { metalness: 1, roughness: 0.35, emissive: 0 } },
      },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        panelBevel(c, ctx);
        accentClusters(c, ctx, ctx.palette("copper"), 0.72, 0.1);
      },
    },
    {
      id: "obsidian",
      description: "Near-black volcanic glass in faceted shards with violet glints.",
      grain: "h",
      palettes: {
        main: { base: "#2a1d3f", steps: 6, ramp: { hueShift: 10 }, physical: { metalness: 0, roughness: 0.12, emissive: 0 } },
        glint: { base: "#8f6fd0", steps: 4, ramp: { hueShift: 10 }, physical: { metalness: 0, roughness: 0.08, emissive: 0.05 } },
      },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        shards(c, ctx, ctx.palette("glint"));
      },
    },
    {
      id: "leather",
      description: "Mottled tan leather with a worn rim and pale stitching.",
      grain: "h",
      palettes: {
        main: { base: "#8b5a2b", steps: 6, ramp: { hueShift: 9 }, physical: { metalness: 0, roughness: 0.7, emissive: 0 } },
        thread: { base: "#d9c7a0", steps: 4, ramp: { hueShift: 6 }, physical: { metalness: 0, roughness: 0.9, emissive: 0 } },
      },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        hide(c, ctx, ctx.palette("thread"));
      },
    },
    {
      id: "woven_cloth",
      description: "Red basket-weave cloth with soft folds and a hem.",
      grain: "h",
      palettes: { main: { base: "#a83c3c", steps: 6, ramp: { hueShift: 10 }, physical: { metalness: 0, roughness: 0.95, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        weave(c, ctx);
      },
    },
    {
      id: "foliage",
      description: "Dense leaf clusters with deep gaps and sunlit tops.",
      grain: "h",
      palettes: { main: { base: "#4f8f2f", steps: 6, ramp: { hueShift: 14 }, physical: { metalness: 0, roughness: 0.8, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        leaves(c, ctx);
      },
    },
    {
      id: "bone_ivory",
      description: "Pale ivory bone with fibrous streaks and pores.",
      grain: "h",
      palettes: { main: { base: "#e3d8b8", steps: 6, ramp: { hueShift: 8 }, physical: { metalness: 0, roughness: 0.55, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        fibers(c, ctx);
      },
    },
    {
      id: "dragon_scales",
      description: "Overlapping green scales with dark rims and lit tops.",
      grain: "h",
      palettes: { main: { base: "#3f7d4c", steps: 6, ramp: { hueShift: 14 }, physical: { metalness: 0.1, roughness: 0.5, emissive: 0 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        scales(c, ctx);
      },
    },
    glowRecipe("glow_amber", "Warm lantern glass: a radial amber core in a dark iron frame (emissive).", "#ffb52e"),
    glowRecipe("glow_cyan", "Cold cyan glow panel in a dark iron frame (emissive).", "#3fd6e8"),
    glowRecipe("glow_emerald", "Emerald glow panel in a dark iron frame (emissive).", "#3fe07a"),
    {
      id: "crystal",
      description: "Pale faceted crystal with bright edges and sparkles (slightly emissive).",
      grain: "h",
      palettes: { main: { base: "#8fd3f0", steps: 6, ramp: { hueShift: 14 }, physical: { metalness: 0, roughness: 0.08, emissive: 0.15 } } },
      paint(c, ctx) {
        fillWith(c, ctx.palette("main"));
        facets(c, ctx);
      },
    },
  ]).map((recipe) => [recipe.id, recipe]),
);

/** Short palette names: an alias maps to `recipe` (its main ramp) or `recipe.key` (an accent ramp). */
export const PALETTE_ALIASES: Readonly<Record<string, string>> = {
  oak: "oak_planks",
  wood: "oak_planks",
  planks: "oak_planks",
  spruce: "spruce_wood",
  stone: "stone_brick",
  brick: "stone_brick",
  cobble: "cobblestone",
  moss: "mossy_stone.moss",
  iron: "forged_iron",
  steel: "forged_iron",
  brass: "aged_brass",
  patina: "aged_brass.patina",
  gold: "gold_trim",
  copper: "oxidized_copper.copper",
  verdigris: "oxidized_copper",
  thread: "leather.thread",
  cloth: "woven_cloth",
  fabric: "woven_cloth",
  leaves: "foliage",
  leaf: "foliage",
  bone: "bone_ivory",
  ivory: "bone_ivory",
  scales: "dragon_scales",
  amber: "glow_amber",
  cyan: "glow_cyan",
  emerald: "glow_emerald",
  frame: "glow_amber.frame",
  glint: "obsidian.glint",
};
