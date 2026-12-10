import { describe, expect, test } from "bun:test";

import {
  DEFAULT_TEXELS_PER_BLOCK,
  resolveEffectiveFrameStyle,
  RIG_BONE_PALETTE,
  rigBoneColor,
  SILHOUETTE_BG_HEX,
  texelDensityHeatT,
} from "./diagnostics-spec";
import { CAMERA_VIEWS, GROUND_MODES, ISOLATE_MODES, RENDER_MODES, resolveCameraAngles, resolveOptions } from "./options";

describe("diagnostics spec", () => {
  test("beauty and wireframe keep scene lighting; game preset disables tone mapping", () => {
    expect(resolveEffectiveFrameStyle("beauty", "studio", "agx", "#1f2229")).toEqual({
      toneMapping: "agx",
      background: "#1f2229",
      useBeautyLighting: true,
      useGameShade: false,
      suppressShadowGround: false,
    });
    expect(resolveEffectiveFrameStyle("wireframe", "game", "agx", "#1f2229")).toEqual({
      toneMapping: "none",
      background: "#1f2229",
      useBeautyLighting: true,
      useGameShade: true,
      suppressShadowGround: false,
    });
  });

  test("diagnostic modes disable tone mapping and suppress shadow ground for silhouette/rig", () => {
    expect(resolveEffectiveFrameStyle("silhouette", "studio", "agx", SILHOUETTE_BG_HEX)).toEqual({
      toneMapping: "none",
      background: SILHOUETTE_BG_HEX,
      useBeautyLighting: false,
      useGameShade: false,
      suppressShadowGround: true,
    });
    expect(resolveEffectiveFrameStyle("value", "game", "agx", "transparent")).toEqual({
      toneMapping: "none",
      background: undefined,
      useBeautyLighting: false,
      useGameShade: false,
      suppressShadowGround: false,
    });
    expect(resolveEffectiveFrameStyle("uv_checker", "studio", "agx", "#1f2229").toneMapping).toBe("none");
    expect(resolveEffectiveFrameStyle("texel_density", "studio", "agx", "#1f2229").toneMapping).toBe("none");
    expect(resolveEffectiveFrameStyle("rig", "studio", "agx", "#1f2229").suppressShadowGround).toBe(true);
  });

  test("texelDensityHeatT maps under-dense -> 0 (blue), target -> 0.5 (green), over-dense/stretched -> 1 (red)", () => {
    expect(texelDensityHeatT(DEFAULT_TEXELS_PER_BLOCK, 1)).toBeCloseTo(0.5, 6);
    expect(texelDensityHeatT(DEFAULT_TEXELS_PER_BLOCK / 4, 1)).toBeCloseTo(0, 6);
    expect(texelDensityHeatT(DEFAULT_TEXELS_PER_BLOCK * 4, 1)).toBeCloseTo(1, 6);
    expect(texelDensityHeatT(DEFAULT_TEXELS_PER_BLOCK, 3.5)).toBeGreaterThan(0.8);
  });

  test("rigBoneColor gives root bones gold and cycles non-root palette colors", () => {
    expect(rigBoneColor(0, true)).toBe(RIG_BONE_PALETTE[0]!);
    expect(rigBoneColor(3, true)).toBe(RIG_BONE_PALETTE[0]!);
    expect(rigBoneColor(0, false)).toBe(RIG_BONE_PALETTE[1]!);
    expect(rigBoneColor(1, false)).toBe(RIG_BONE_PALETTE[2]!);
  });

  test("options support all 7 modes, bottom/three-quarter-back views, grid ground, and focus/isolate", () => {
    expect(RENDER_MODES).toEqual(["beauty", "silhouette", "value", "wireframe", "uv_checker", "texel_density", "rig"]);
    expect(GROUND_MODES).toContain("grid");
    expect(ISOLATE_MODES).toEqual(["none", "dim", "hide"]);
    expect(CAMERA_VIEWS.bottom).toEqual({ azimuth: 0, elevation: -89.9 });
    expect(CAMERA_VIEWS["three-quarter-back"]).toEqual({ azimuth: -145, elevation: 20 });

    const sil = resolveOptions({ input: "a.bbmodel", output: "b.png", mode: "silhouette" });
    expect(sil.background).toBe("#eef1f6");

    const focused = resolveOptions({
      input: "a.bbmodel",
      output: "b.png",
      mode: "rig",
      focus: "head",
      isolate: "dim",
      lighting: { ground: "grid" },
      camera: { view: "three-quarter-back" },
    });
    expect(focused.focus).toBe("head");
    expect(focused.isolate).toBe("dim");
    expect(focused.lighting.ground).toBe("grid");
    expect(resolveCameraAngles(focused.camera)).toEqual({ azimuth: -145, elevation: 20 });
  });
});
