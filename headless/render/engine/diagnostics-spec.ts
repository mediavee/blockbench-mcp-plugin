import type { RenderMode, RenderOptions } from "./options";

/** Resolved style decisions for a diagnostic or beauty render mode. */
export interface IEffectiveFrameStyle {
  toneMapping: RenderOptions["toneMapping"];
  background: string | undefined;
  useBeautyLighting: boolean;
  useGameShade: boolean;
  suppressShadowGround: boolean;
}

/** High-contrast palette for rig bone pivot spheres (index 0 = root gold). */
export const RIG_BONE_PALETTE: readonly number[] = [
  0xffd166, // root gold
  0x38bdf8, // sky
  0xfb7185, // coral
  0x4ade80, // mint
  0xc084fc, // lavender
  0xfb923c, // amber
  0x2dd4bf, // teal
  0xf472b6, // rose
];

/** Default Minecraft texel density: 16 texels per 1 world unit (1 Blockbench block). */
export const DEFAULT_TEXELS_PER_BLOCK = 16;

/** Default silhouette ink color (dark charcoal). */
export const SILHOUETTE_INK_HEX = 0x14171f;

/** Default silhouette background color (clean bright light gray). */
export const SILHOUETTE_BG_HEX = "#eef1f6";

/** Returns the pivot sphere color hex for bone `index`. */
export function rigBoneColor(index: number, isRoot: boolean): number {
  if (isRoot) return RIG_BONE_PALETTE[0]!;
  return RIG_BONE_PALETTE[1 + (index % (RIG_BONE_PALETTE.length - 1))]!;
}

/** Computes effective frame/lighting style for a render mode. */
export function resolveEffectiveFrameStyle(
  mode: RenderMode,
  lightingPreset: RenderOptions["lighting"]["preset"],
  toneMapping: RenderOptions["toneMapping"],
  background: string,
): IEffectiveFrameStyle {
  const bg = background === "transparent" ? undefined : background;
  if (mode === "beauty" || mode === "wireframe") {
    const useGameShade = lightingPreset === "game";
    return {
      toneMapping: useGameShade ? "none" : toneMapping,
      background: bg,
      useBeautyLighting: true,
      useGameShade,
      suppressShadowGround: false,
    };
  }
  // Diagnostic modes (silhouette, value, uv_checker, texel_density, rig) disable tone mapping so
  // encoded colors/luma/heatmaps read accurately without AgX/ACES hue shifts.
  return {
    toneMapping: "none",
    background: bg,
    useBeautyLighting: false,
    useGameShade: false,
    suppressShadowGround: mode === "silhouette" || mode === "rig",
  };
}

/**
 * Computes the normalized `[0, 1]` heatmap parameter for a texel density measurement.
 * `0.0` = 4x under-dense (blue), `0.5` = target density (green), `1.0` = 4x over-dense or stretched (red).
 */
export function texelDensityHeatT(
  texelsPerBlock: number,
  stretchRatio = 1,
  target = DEFAULT_TEXELS_PER_BLOCK,
): number {
  const safeDensity = Math.max(0.25, texelsPerBlock);
  const safeTarget = Math.max(1, target);
  const logRatio = Math.log2(safeDensity / safeTarget);
  const stretchBias = Math.max(0, Math.min(0.45, (stretchRatio - 1.5) * 0.25));
  return Math.max(0, Math.min(1, logRatio * 0.25 + 0.5 + stretchBias));
}
