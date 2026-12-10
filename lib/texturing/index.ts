/**
 * Procedural pixel-art texture engine, shared by the desktop plugin and the
 * headless server: hue-shifted palettes, studio material recipes, face-local
 * paint layers, ray-traced ambient occlusion and PBR map derivation.
 *
 * @module
 */

export { buildScene, faceRotation, faceSize, faceToRect, fibonacciHemisphere, type IAffine3, type ICubeFaceUv, type ICubeGeometry, obbOf, occlusionAt, rayObb, rectToFace } from "./ao";
export { imageStats, inferUvTexelDensity, type IPaintMaps, type IPaintOptions, type IPaintResult, paintTexture } from "./engine";
export { buildHueShiftedRamp, type IPalette, luma, paletteFromSpec, parseHex, rampColors, shadeRgb, tintBase, toHex } from "./palettes";
export { derivePbrMaps, type IMaterialMeta, type IPbrMaps, type IPbrOptions } from "./pbr";
export { type IRecipe, PALETTE_ALIASES, PATTERNS, RECIPES } from "./recipes";
export * from "./types";
