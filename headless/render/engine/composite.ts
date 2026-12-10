/**
 * Zero-dependency RGBA image compositor with an embedded crisp 5×7 pixel bitmap font.
 *
 * Used by both the WebGPU render engine (contact sheets, filmstrips, icon-scale strips) and the
 * zero-GPU UV atlas inspector (`bbmodel_uv_map`).
 *
 * @module
 */

import type { IRgbaImage } from "./png";

/** RGBA color tuple with 0..255 channel values. */
export type Rgba = readonly [number, number, number, number];

/** One labeled tile fed to {@link compositeGrid}. */
export interface ICompositeTile {
  label: string;
  width: number;
  height: number;
  data: Uint8Array;
}

/** Options for {@link compositeGrid}. */
export interface ICompositeOptions {
  /** Override auto-selected column count. */
  columns?: number;
  /** Append a 16px / 32px / 64px icon-scale readability strip of the hero tile. */
  iconScales?: boolean;
  /** Hero tile index used for `iconScales`; defaults to a 3/4 view tile or 0. */
  heroTileIndex?: number;
  /** Optional footer bar text (e.g. `model | 8x13x17u | game | beauty`). */
  footer?: string;
  /** Bitmap font scale (`1` = 5×7px, `2` = 10×14px). Auto-chosen from tile size when omitted. */
  fontScale?: 1 | 2;
}

/**
 * Crisp 5×7 pixel bitmap font. Each entry holds 7 row bitmasks where bit 4 is the leftmost column
 * and bit 0 is the rightmost column.
 */
const FONT_5X7: Readonly<Record<string, readonly [number, number, number, number, number, number, number]>> = {
  " ": [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
  A: [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
  B: [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
  C: [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
  D: [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
  E: [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
  F: [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
  G: [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
  H: [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
  I: [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
  J: [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0c],
  K: [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
  L: [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
  M: [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
  N: [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
  O: [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
  P: [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
  Q: [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
  R: [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
  S: [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
  T: [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
  U: [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
  V: [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
  W: [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
  X: [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
  Y: [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
  Z: [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
  "0": [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
  "1": [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
  "2": [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
  "3": [0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e],
  "4": [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
  "5": [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
  "6": [0x0e, 0x10, 0x10, 0x1e, 0x11, 0x11, 0x0e],
  "7": [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
  "8": [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
  "9": [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x01, 0x0e],
  ".": [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
  ",": [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
  ":": [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
  ";": [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
  "/": [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
  "-": [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
  "+": [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
  "=": [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
  "_": [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
  "|": [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
  "(": [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
  ")": [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
  "[": [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
  "]": [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
  "%": [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
  "#": [0x0a, 0x0a, 0x1f, 0x0a, 0x1f, 0x0a, 0x0a],
  "!": [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
  "?": [0x0e, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
  "<": [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
  ">": [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
  "'": [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
  "~": [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
  "*": [0x00, 0x15, 0x0e, 0x1f, 0x0e, 0x15, 0x00],
  "@": [0x0e, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0e],
};

const UNKNOWN_GLYPH: readonly [number, number, number, number, number, number, number] = [0x1f, 0x11, 0x15, 0x15, 0x15, 0x11, 0x1f];

/** Creates an RGBA8 canvas filled with `bg`. */
export function createCanvas(width: number, height: number, bg: Rgba): IRgbaImage {
  const data = new Uint8Array(width * height * 4);
  const [r, g, b, a] = bg;
  if (r === g && g === b && b === a) {
    data.fill(r);
  } else {
    for (let i = 0; i < data.length; i += 4) {
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = a;
    }
  }
  return { width, height, data };
}

/** Sets or alpha-blends a single pixel inside bounds. */
export function setPixel(canvas: IRgbaImage, x: number, y: number, color: Rgba): void {
  if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return;
  const idx = (y * canvas.width + x) * 4;
  const [r, g, b, a] = color;
  if (a >= 255) {
    canvas.data[idx] = r;
    canvas.data[idx + 1] = g;
    canvas.data[idx + 2] = b;
    canvas.data[idx + 3] = 255;
    return;
  }
  if (a <= 0) return;
  const inv = 255 - a;
  canvas.data[idx] = (r * a + canvas.data[idx]! * inv + 127) >> 8;
  canvas.data[idx + 1] = (g * a + canvas.data[idx + 1]! * inv + 127) >> 8;
  canvas.data[idx + 2] = (b * a + canvas.data[idx + 2]! * inv + 127) >> 8;
  canvas.data[idx + 3] = Math.min(255, a + ((canvas.data[idx + 3]! * inv + 127) >> 8));
}

/** Fills a clipped rectangle on `canvas`. */
export function fillRect(canvas: IRgbaImage, x: number, y: number, w: number, h: number, color: Rgba): void {
  const x0 = Math.max(0, Math.floor(x));
  const y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(canvas.width, Math.floor(x + w));
  const y1 = Math.min(canvas.height, Math.floor(y + h));
  if (x1 <= x0 || y1 <= y0) return;
  const [r, g, b, a] = color;
  if (a >= 255) {
    for (let py = y0; py < y1; py++) {
      let idx = (py * canvas.width + x0) * 4;
      for (let px = x0; px < x1; px++) {
        canvas.data[idx] = r;
        canvas.data[idx + 1] = g;
        canvas.data[idx + 2] = b;
        canvas.data[idx + 3] = 255;
        idx += 4;
      }
    }
    return;
  }
  if (a <= 0) return;
  const inv = 255 - a;
  for (let py = y0; py < y1; py++) {
    let idx = (py * canvas.width + x0) * 4;
    for (let px = x0; px < x1; px++) {
      canvas.data[idx] = (r * a + canvas.data[idx]! * inv + 127) >> 8;
      canvas.data[idx + 1] = (g * a + canvas.data[idx + 1]! * inv + 127) >> 8;
      canvas.data[idx + 2] = (b * a + canvas.data[idx + 2]! * inv + 127) >> 8;
      canvas.data[idx + 3] = Math.min(255, a + ((canvas.data[idx + 3]! * inv + 127) >> 8));
      idx += 4;
    }
  }
}

/** Draws a crisp 1px (or thicker) rectangle outline on `canvas`. */
export function strokeRect(canvas: IRgbaImage, x: number, y: number, w: number, h: number, color: Rgba, thickness = 1): void {
  if (w <= 0 || h <= 0) return;
  const t = Math.max(1, Math.min(thickness, Math.floor(Math.min(w, h) / 2) || 1));
  fillRect(canvas, x, y, w, t, color);
  fillRect(canvas, x, y + h - t, w, t, color);
  fillRect(canvas, x, y + t, t, h - t * 2, color);
  fillRect(canvas, x + w - t, y + t, t, h - t * 2, color);
}

/** Draws a 1px Bresenham line between integer coordinates `(x0, y0)` and `(x1, y1)`. */
export function drawLine(canvas: IRgbaImage, x0: number, y0: number, x1: number, y1: number, color: Rgba): void {
  let ix0 = Math.round(x0);
  let iy0 = Math.round(y0);
  const ix1 = Math.round(x1);
  const iy1 = Math.round(y1);
  const dx = Math.abs(ix1 - ix0);
  const dy = -Math.abs(iy1 - iy0);
  const sx = ix0 < ix1 ? 1 : -1;
  const sy = iy0 < iy1 ? 1 : -1;
  let err = dx + dy;

  for (;;) {
    setPixel(canvas, ix0, iy0, color);
    if (ix0 === ix1 && iy0 === iy1) break;
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      ix0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      iy0 += sy;
    }
  }
}

/** Measures the pixel width and height of `text` in the 5×7 bitmap font. */
export function measureText(text: string, scale = 1): { width: number; height: number } {
  const s = Math.max(1, Math.floor(scale));
  if (text.length === 0) return { width: 0, height: 7 * s };
  return { width: (text.length * 6 - 1) * s, height: 7 * s };
}

/** Draws crisp pixel bitmap text onto `canvas` at `(x, y)` (top-left), clipping at `maxWidth` if set. */
export function drawText(
  canvas: IRgbaImage,
  text: string,
  x: number,
  y: number,
  color: Rgba,
  scale = 1,
  maxWidth?: number,
): void {
  const s = Math.max(1, Math.floor(scale));
  const upper = text.toUpperCase();
  const limitX = maxWidth !== undefined ? x + maxWidth : canvas.width;
  let cursorX = Math.floor(x);
  const baseY = Math.floor(y);

  for (let i = 0; i < upper.length; i++) {
    if (cursorX + 5 * s > limitX) break;
    const ch = upper[i]!;
    const glyph = FONT_5X7[ch] ?? UNKNOWN_GLYPH;
    for (let row = 0; row < 7; row++) {
      const bits = glyph[row]!;
      if (bits === 0) continue;
      for (let col = 0; col < 5; col++) {
        if ((bits & (1 << (4 - col))) === 0) continue;
        if (s === 1) {
          setPixel(canvas, cursorX + col, baseY + row, color);
        } else {
          fillRect(canvas, cursorX + col * s, baseY + row * s, s, s, color);
        }
      }
    }
    cursorX += 6 * s;
  }
}

/** Copies an RGBA image onto `dst` at `(dx, dy)` (overwrites alpha-opaque pixels directly, blends translucent ones). */
export function blit(dst: IRgbaImage, src: IRgbaImage, dx: number, dy: number): void {
  const x0 = Math.max(0, -dx);
  const y0 = Math.max(0, -dy);
  const x1 = Math.min(src.width, dst.width - dx);
  const y1 = Math.min(src.height, dst.height - dy);
  if (x1 <= x0 || y1 <= y0) return;

  const copyWidth = x1 - x0;
  for (let sy = y0; sy < y1; sy++) {
    const ty = dy + sy;
    const srcStart = (sy * src.width + x0) * 4;
    const dstStart = (ty * dst.width + (dx + x0)) * 4;
    // Fast check: scan if row is opaque; most tiles are opaque.
    let opaque = true;
    for (let i = 3; i < copyWidth * 4; i += 4) {
      if (src.data[srcStart + i] !== 255) {
        opaque = false;
        break;
      }
    }
    if (opaque) {
      dst.data.set(src.data.subarray(srcStart, srcStart + copyWidth * 4), dstStart);
    } else {
      for (let i = 0; i < copyWidth; i++) {
        const si = srcStart + i * 4;
        const a = src.data[si + 3]!;
        if (a === 0) continue;
        const di = dstStart + i * 4;
        if (a === 255) {
          dst.data[di] = src.data[si]!;
          dst.data[di + 1] = src.data[si + 1]!;
          dst.data[di + 2] = src.data[si + 2]!;
          dst.data[di + 3] = 255;
        } else {
          const inv = 255 - a;
          dst.data[di] = (src.data[si]! * a + dst.data[di]! * inv + 127) >> 8;
          dst.data[di + 1] = (src.data[si + 1]! * a + dst.data[di + 1]! * inv + 127) >> 8;
          dst.data[di + 2] = (src.data[si + 2]! * a + dst.data[di + 2]! * inv + 127) >> 8;
          dst.data[di + 3] = 255;
        }
      }
    }
  }
}

/** Area-average (box filter) downsample to `targetW × targetH` for crisp small icon previews. */
export function downsampleBox(src: IRgbaImage, targetW: number, targetH: number): IRgbaImage {
  const out = new Uint8Array(targetW * targetH * 4);
  const scaleX = src.width / targetW;
  const scaleY = src.height / targetH;

  for (let ty = 0; ty < targetH; ty++) {
    const sy0 = Math.floor(ty * scaleY);
    const sy1 = Math.max(sy0 + 1, Math.min(src.height, Math.ceil((ty + 1) * scaleY)));
    for (let tx = 0; tx < targetW; tx++) {
      const sx0 = Math.floor(tx * scaleX);
      const sx1 = Math.max(sx0 + 1, Math.min(src.width, Math.ceil((tx + 1) * scaleX)));
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        let idx = (sy * src.width + sx0) * 4;
        for (let sx = sx0; sx < sx1; sx++) {
          r += src.data[idx]!;
          g += src.data[idx + 1]!;
          b += src.data[idx + 2]!;
          a += src.data[idx + 3]!;
          idx += 4;
          count++;
        }
      }
      const di = (ty * targetW + tx) * 4;
      out[di] = Math.round(r / count);
      out[di + 1] = Math.round(g / count);
      out[di + 2] = Math.round(b / count);
      out[di + 3] = Math.round(a / count);
    }
  }
  return { width: targetW, height: targetH, data: out };
}

/** Chooses a balanced column count for `count` tiles (e.g. 6 -> 3×2, 8 -> 4×2, 4 -> 2×2). */
export function optimalGridColumns(count: number, explicit?: number): number {
  if (explicit !== undefined && Number.isInteger(explicit) && explicit >= 1) {
    return Math.min(count, explicit);
  }
  if (count <= 1) return 1;
  if (count <= 3) return count;
  if (count === 4) return 2;
  if (count <= 6) return 3;
  if (count <= 8) return 4;
  if (count === 9) return 3;
  if (count <= 12) return 4;
  return Math.ceil(Math.sqrt(count));
}

const COLOR_CANVAS_BG: Rgba = [15, 18, 25, 255];
const COLOR_HEADER_BG: Rgba = [24, 29, 40, 255];
const COLOR_STRIP_BG: Rgba = [20, 24, 34, 255];
const COLOR_FOOTER_BG: Rgba = [17, 21, 30, 255];
const COLOR_BORDER: Rgba = [44, 52, 70, 255];
const COLOR_LABEL: Rgba = [232, 238, 248, 255];
const COLOR_MUTED: Rgba = [158, 172, 196, 255];
const COLOR_EMPTY_CELL: Rgba = [18, 21, 30, 255];

/** Formats a view name into a compact tile header label (e.g. `three-quarter` -> `3/4`). */
export function formatViewLabel(view: string): string {
  switch (view) {
    case "three-quarter":
      return "3/4";
    case "three-quarter-back":
      return "3/4 BACK";
    default:
      return view.replaceAll("-", " ").toUpperCase();
  }
}

/**
 * Stitches `tiles` into one labeled RGBA8 grid image with 1px borders, crisp header bars,
 * an optional `16px / 32px / 64px` icon-scale preview strip, and an optional footer bar.
 */
export function compositeGrid(tiles: readonly ICompositeTile[], options: ICompositeOptions = {}): IRgbaImage {
  if (tiles.length === 0) throw new Error("compositeGrid requires at least one tile.");
  const tileW = tiles[0]!.width;
  const tileH = tiles[0]!.height;
  for (const tile of tiles) {
    if (tile.width !== tileW || tile.height !== tileH) {
      throw new Error(`All composite tiles must share dimensions (expected ${tileW}x${tileH}, got ${tile.width}x${tile.height}).`);
    }
  }

  const cols = optimalGridColumns(tiles.length, options.columns);
  const rows = Math.ceil(tiles.length / cols);
  const fontScale: 1 | 2 = options.fontScale ?? (tileW >= 448 ? 2 : 1);
  const headerH = fontScale === 2 ? 24 : 17;
  const cellBorder = 1;
  const gap = 4;
  const pad = 6;
  const cellW = tileW + cellBorder * 2;
  const cellH = tileH + headerH + cellBorder * 2;

  const gridW = cols * cellW + (cols - 1) * gap;
  const gridH = rows * cellH + (rows - 1) * gap;
  const iconStripH = options.iconScales ? 82 : 0;
  const footerH = options.footer !== undefined && options.footer.trim() !== "" ? 22 : 0;

  const minStripW = options.iconScales ? 310 : 0;
  const totalW = Math.max(gridW + pad * 2, minStripW);
  const totalH = pad * 2 + gridH + (iconStripH > 0 ? gap + iconStripH : 0) + (footerH > 0 ? gap + footerH : 0);

  const canvas = createCanvas(totalW, totalH, COLOR_CANVAS_BG);
  const gridOffsetX = Math.floor((totalW - gridW) / 2);

  // 1. Draw tile grid.
  for (let idx = 0; idx < rows * cols; idx++) {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const cx = gridOffsetX + col * (cellW + gap);
    const cy = pad + row * (cellH + gap);
    const tile = tiles[idx];

    if (tile === undefined) {
      fillRect(canvas, cx, cy, cellW, cellH, COLOR_EMPTY_CELL);
      strokeRect(canvas, cx, cy, cellW, cellH, COLOR_BORDER, 1);
      continue;
    }

    // Header bar
    fillRect(canvas, cx + cellBorder, cy + cellBorder, tileW, headerH, COLOR_HEADER_BG);
    const textH = 7 * fontScale;
    const textY = cy + cellBorder + Math.floor((headerH - textH) / 2);
    drawText(canvas, tile.label, cx + cellBorder + 6, textY, COLOR_LABEL, fontScale, tileW - 12);

    // Tile image
    blit(canvas, tile, cx + cellBorder, cy + cellBorder + headerH);

    // Crisp 1px divider between header and image + outer 1px cell border
    fillRect(canvas, cx + cellBorder, cy + cellBorder + headerH - 1, tileW, 1, COLOR_BORDER);
    strokeRect(canvas, cx, cy, cellW, cellH, COLOR_BORDER, 1);
  }

  let cursorY = pad + gridH;

  // 2. Optional 16px / 32px / 64px icon-scale readability strip.
  if (iconStripH > 0) {
    cursorY += gap;
    fillRect(canvas, pad, cursorY, totalW - pad * 2, iconStripH, COLOR_STRIP_BG);
    strokeRect(canvas, pad, cursorY, totalW - pad * 2, iconStripH, COLOR_BORDER, 1);

    const heroIdx = options.heroTileIndex ?? (() => {
      const i = tiles.findIndex((t) => t.label.includes("3/4") || t.label.toLowerCase().includes("three-quarter"));
      return i >= 0 ? i : 0;
    })();
    const hero = tiles[Math.max(0, Math.min(tiles.length - 1, heroIdx))]!;

    drawText(canvas, "ICON SCALES", pad + 10, cursorY + Math.floor((iconStripH - 7) / 2), COLOR_MUTED, 1);
    let sx = pad + 92;
    for (const px of [16, 32, 64] as const) {
      const scaled = downsampleBox(hero, px, px);
      const boxY = cursorY + Math.floor((iconStripH - px - 12) / 2);
      // Frame each icon preview so its true silhouette stands out cleanly.
      strokeRect(canvas, sx - 1, boxY - 1, px + 2, px + 2, COLOR_BORDER, 1);
      blit(canvas, scaled, sx, boxY);
      const lbl = `${px}PX`;
      const lblW = measureText(lbl, 1).width;
      drawText(canvas, lbl, sx + Math.floor((px - lblW) / 2), boxY + px + 4, COLOR_MUTED, 1);
      sx += Math.max(px, lblW) + 22;
    }
    cursorY += iconStripH;
  }

  // 3. Optional footer bar.
  if (footerH > 0 && options.footer !== undefined) {
    cursorY += gap;
    fillRect(canvas, pad, cursorY, totalW - pad * 2, footerH, COLOR_FOOTER_BG);
    strokeRect(canvas, pad, cursorY, totalW - pad * 2, footerH, COLOR_BORDER, 1);
    drawText(canvas, options.footer, pad + 8, cursorY + Math.floor((footerH - 7) / 2), COLOR_MUTED, 1, totalW - pad * 2 - 16);
  }

  return canvas;
}
