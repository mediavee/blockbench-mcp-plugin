/**
 * Hue-shifted pixel-art color ramps in OKLab/OKLCH.
 *
 * Pixel artists never shade by darkening a color toward black: each darker
 * step turns cooler (toward blue-violet) and a little richer, each lighter step
 * warmer (toward yellow) and a little softer. Working in OKLab keeps the steps
 * evenly spaced in perceived lightness, so a five-step ramp reads as five
 * distinct values at a glance. Grays get the same temperature shift, which is
 * what makes stone and iron look lit instead of flat.
 *
 * @module
 */

import type { IPhysical, IRampOptions, PaletteSpec, Rgb } from "./types";

/** OKLCH hue that shadows drift toward (blue-violet). */
const COOL_HUE = 275;
/** OKLCH hue that highlights drift toward (warm yellow). */
const WARM_HUE = 95;

interface IOklab {
  l: number;
  a: number;
  b: number;
}

/** RGBA 0..255. */
export type Rgba = [number, number, number, number];

/**
 * Parses `#rgb`, `#rgba`, `#rrggbb` or `#rrggbbaa`.
 *
 * @throws Error when the string is not a hex color.
 */
export function parseHex(hex: string): Rgba {
  const match = /^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(hex.trim());
  if (!match?.[1]) throw new Error(`"${hex}" is not a hex color (#rgb, #rrggbb or #rrggbbaa).`);
  const digits = match[1];
  const full = digits.length <= 4 ? [...digits].map((d) => d + d).join("") : digits;
  const channel = (i: number): number => Number.parseInt(full.slice(i * 2, i * 2 + 2), 16);
  return [channel(0), channel(1), channel(2), full.length === 8 ? channel(3) : 255];
}

/** Formats a color as `#rrggbb`. */
export function toHex(rgb: readonly number[]): string {
  return `#${rgb
    .slice(0, 3)
    .map((value) => Math.round(Math.min(255, Math.max(0, value))).toString(16).padStart(2, "0"))
    .join("")}`;
}

const toLinear = (c: number): number => {
  const v = c / 255;
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
};

const fromLinear = (v: number): number => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055) * 255;

/** sRGB (0..255) to OKLab (Björn Ottosson's matrices). */
function rgbToOklab(rgb: readonly number[]): IOklab {
  const r = toLinear(rgb[0] ?? 0);
  const g = toLinear(rgb[1] ?? 0);
  const b = toLinear(rgb[2] ?? 0);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return {
    l: 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    a: 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    b: 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  };
}

/** OKLab to linear sRGB, unclamped. */
function oklabToLinear({ l, a, b }: IOklab): [number, number, number] {
  const l1 = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m1 = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s1 = (l - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l1 - 3.3077115913 * m1 + 0.2309699292 * s1,
    -1.2684380046 * l1 + 2.6097574011 * m1 - 0.3413193965 * s1,
    -0.0041960863 * l1 - 0.7034186147 * m1 + 1.707614701 * s1,
  ];
}

const inGamut = (linear: readonly number[]): boolean => linear.every((v) => v >= -1e-4 && v <= 1 + 1e-4);

/** OKLCH to sRGB, reducing chroma until the color fits the sRGB gamut. */
function oklchToRgb(l: number, c: number, hueDeg: number): Rgb {
  const h = (hueDeg * Math.PI) / 180;
  const lab = (chroma: number): IOklab => ({ l, a: chroma * Math.cos(h), b: chroma * Math.sin(h) });
  let lo = 0;
  let hi = c;
  if (!inGamut(oklabToLinear(lab(c)))) {
    for (let i = 0; i < 24; i++) {
      const mid = (lo + hi) / 2;
      if (inGamut(oklabToLinear(lab(mid)))) lo = mid;
      else hi = mid;
    }
    hi = lo;
  }
  const linear = oklabToLinear(lab(hi));
  return linear.map((v) => Math.round(Math.min(255, Math.max(0, fromLinear(Math.min(1, Math.max(0, v))))))) as Rgb;
}

const hueOf = (lab: IOklab): number => ((Math.atan2(lab.b, lab.a) * 180) / Math.PI + 360) % 360;

/** Rotates `hue` toward `target` by at most `amount` degrees along the shorter arc. */
function rotateToward(hue: number, target: number, amount: number): number {
  const diff = ((target - hue + 540) % 360) - 180;
  const turn = Math.sign(diff) * Math.min(Math.abs(diff), amount);
  return (hue + turn + 360) % 360;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

/**
 * One color of a ramp `k` steps away from its base: negative toward shadow, positive toward light.
 *
 * @param span - Steps between the base and the end of the ramp on that side.
 */
function rampStep(base: IOklab, k: number, span: number, endL: number, options: Required<IRampOptions>): Rgb {
  if (k === 0) return oklchToRgb(base.l, Math.hypot(base.a, base.b), hueOf(base));
  const distance = Math.abs(k);
  const chroma = Math.hypot(base.a, base.b);
  const hue = hueOf(base);
  const target = k < 0 ? COOL_HUE : WARM_HUE;
  const l = base.l + (endL - base.l) * (distance / span);
  const shiftedHue = rotateToward(hue, target, options.hueShift * distance);
  const scaled = k < 0 ? chroma * (1 + options.satShift * distance) : chroma * Math.max(0, 1 - options.satShift * 0.6 * distance);
  // Grays have no hue to rotate; give them a faint temperature so shadows still read cool and lights warm.
  const grayTint = 0.009 * distance * clamp01(1 - chroma / 0.05) * (k < 0 ? 1 : 0.7);
  const h = (shiftedHue * Math.PI) / 180;
  const t = (target * Math.PI) / 180;
  const a = scaled * Math.cos(h) + grayTint * Math.cos(t);
  const b = scaled * Math.sin(h) + grayTint * Math.sin(t);
  return oklchToRgb(l, Math.hypot(a, b), ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360);
}

function resolveOptions(base: IOklab, options: IRampOptions): Required<IRampOptions> {
  return {
    hueShift: options.hueShift ?? 10,
    satShift: options.satShift ?? 0.12,
    darkLum: options.darkLum ?? Math.max(0.1, base.l - 0.32),
    lightLum: options.lightLum ?? Math.min(0.97, base.l + 0.24),
  };
}

/**
 * Ramp colors from darkest to lightest; the base color sits at `floor(steps / 2)` unchanged.
 *
 * @param steps - 2..16 colors.
 */
export function rampColors(baseHex: string, steps = 5, options: IRampOptions = {}): Rgb[] {
  const count = Math.max(2, Math.min(16, Math.round(steps)));
  const [r, g, b] = parseHex(baseHex);
  const base = rgbToOklab([r, g, b]);
  const resolved = resolveOptions(base, options);
  const baseIndex = Math.floor(count / 2);
  return Array.from({ length: count }, (_, i): Rgb => {
    if (i === baseIndex) return [r, g, b];
    const k = i - baseIndex;
    return k < 0 ? rampStep(base, k, baseIndex, resolved.darkLum, resolved) : rampStep(base, k, count - 1 - baseIndex, resolved.lightLum, resolved);
  });
}

/**
 * Builds a hue-shifted pixel-art ramp.
 *
 * @param baseHex - The mid tone; it keeps its exact value at index `floor(steps / 2)`.
 * @param steps - Number of colors, 2..16 (default 5).
 * @returns `#rrggbb` colors from darkest to lightest.
 */
export function buildHueShiftedRamp(baseHex: string, steps = 5, options: IRampOptions = {}): string[] {
  return rampColors(baseHex, steps, options).map(toHex);
}

/**
 * Shades a color that belongs to no ramp by `delta` ramp-like steps, with the
 * same cool-shadow, warm-light hue drift.
 */
export function shadeRgb(rgb: readonly number[], delta: number): Rgb {
  if (delta === 0) return [rgb[0] ?? 0, rgb[1] ?? 0, rgb[2] ?? 0];
  const lab = rgbToOklab(rgb);
  const chroma = Math.hypot(lab.a, lab.b);
  const target = delta < 0 ? COOL_HUE : WARM_HUE;
  const hue = chroma < 1e-4 ? target : rotateToward(hueOf(lab), target, 8 * Math.abs(delta));
  const l = Math.min(0.98, Math.max(0.03, lab.l + 0.075 * delta));
  const c = delta < 0 ? chroma * (1 + 0.08 * -delta) + 0.004 * -delta : chroma * Math.max(0, 1 - 0.06 * delta) + 0.003 * delta;
  return oklchToRgb(l, c, hue);
}

/** Rec. 709 luma of an sRGB color, 0..255. */
export function luma(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** A resolved palette: ramp colors plus the physical values its pixels carry. */
export interface IPalette {
  name: string;
  colors: Rgb[];
  baseIndex: number;
  alpha: number;
  physical: IPhysical;
}

/** Physical defaults for palettes with none: a matte, non-metal surface. */
export const MATTE: IPhysical = { metalness: 0, roughness: 0.85, emissive: 0 };

/**
 * Resolves a caller's palette spec.
 *
 * @param spec - A dark-to-light hex list, a `{ base, steps, ... }` ramp, or a single hex base.
 */
export function paletteFromSpec(name: string, spec: PaletteSpec | string): IPalette {
  if (typeof spec === "string") {
    const alpha = parseHex(spec)[3];
    const colors = rampColors(spec, 6);
    return { name, colors, baseIndex: 3, alpha, physical: MATTE };
  }
  if (Array.isArray(spec)) {
    const colors = spec.map((hex): Rgb => {
      const [r, g, b] = parseHex(hex);
      return [r, g, b];
    });
    return { name, colors, baseIndex: Math.floor(colors.length / 2), alpha: 255, physical: MATTE };
  }
  const ramp = spec as Exclude<PaletteSpec, readonly string[] | string[]>;
  const steps = ramp.steps ?? 6;
  const colors = rampColors(ramp.base, steps, { hueShift: ramp.hue_shift, satShift: ramp.sat_shift, darkLum: ramp.dark_lum, lightLum: ramp.light_lum });
  return {
    name,
    colors,
    baseIndex: Math.floor(colors.length / 2),
    alpha: parseHex(ramp.base)[3],
    physical: { metalness: ramp.metalness ?? MATTE.metalness, roughness: ramp.roughness ?? MATTE.roughness, emissive: ramp.emissive ?? MATTE.emissive },
  };
}

/**
 * Recolors a base to another hue and saturation while keeping its lightness, so a tinted
 * recipe keeps the value structure that makes it readable.
 */
export function tintBase(baseHex: string, tintHex: string): string {
  const base = rgbToOklab(parseHex(baseHex));
  const tint = rgbToOklab(parseHex(tintHex));
  return toHex(oklchToRgb(base.l, Math.hypot(tint.a, tint.b), hueOf(tint)));
}
