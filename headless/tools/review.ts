/**
 * Art-director critique tool (`bbmodel_review`): combines geometry gates,
 * animation gates, silhouette & proportion craft, and embedded PNG texture &
 * palette analysis into an overall quality score (0–100), letter grade (S–F),
 * category breakdown, and Top 10 prioritized actionable fixes.
 *
 * @module
 */

import { z } from "zod";
import type { IRgbaImage } from "@/lib/png-codec";
import { CUBE_FACES, type IBBModel, type ICube, isCube, isMesh } from "../document/schema";
import { indexModel } from "../document/tree";
import { aabbSize, REST_POSE, round } from "../geometry/bounds";
import { elementObbs } from "../geometry/obb";
import { type IAnimationGateOptions, runAnimationGates } from "../gates/animation";
import {
  type BlockLimitMode,
  decodeEmbeddedTexture,
  type IGeometryGateOptions,
  isNodeActive,
  runGeometryGates,
} from "../gates/geometry";
import { type IGateResult, summarizeGates } from "../gates/types";
import { defineTool, fileParam, type IRegistrableTool } from "../tool";

const DEFAULT_BLOCK_LIMITS: Readonly<Record<string, BlockLimitMode>> = {
  java_block: "java_block",
  bedrock_block: "bedrock_block",
};

/** Quality grade from S (production showcase) down to F (broken / placeholder). */
export type ReviewGrade = "S" | "A" | "B" | "C" | "D" | "F";

/** Category of a review score or fix. */
export type ReviewCategory = "geometry" | "proportions" | "uv_texture" | "rig_animation";

/** One prioritized actionable fix for the modeler. */
export interface IReviewFix {
  /** 1 = critical blocker, 2 = high impact, 3 = medium craft, 4 = polish, 5 = minor. */
  priority: 1 | 2 | 3 | 4 | 5;
  category: ReviewCategory;
  issue: string;
  suggestion: string;
  op_hint?: string;
}

/** Silhouette and proportion craftsmanship metrics. */
export interface ISilhouetteCraft {
  element_count: number;
  cube_count: number;
  mesh_count: number;
  bounds: { width: number; height: number; depth: number; min_y: number; max_y: number } | null;
  aspect_ratios: { height_to_width: number; depth_to_width: number } | null;
  grounding: { status: "grounded" | "floating_above_ground" | "sunk_below_ground" | "empty"; min_y: number | null };
  /** Fraction (`0..1`) of cubes sharing near-identical dimensions; high values (>= 0.7) flag monotonous box stacks. */
  cube_stack_index: number;
  unique_dimension_tiers: number;
  scale_hierarchy: { primary: number; secondary: number; tertiary: number };
  rotated_ratio: number;
}

/** Per-texture palette and UV coverage report. */
export interface ITextureCraftEntry {
  name: string;
  width: number;
  height: number;
  unique_colors: number;
  luminance_p05: number;
  luminance_p95: number;
  luminance_range: number;
  value_distribution: { dark_pct: number; mid_pct: number; light_pct: number };
  uv_atlas_utilization: number;
}

/** Aggregate texture and palette craftsmanship metrics. */
export interface ITextureCraft {
  texture_count: number;
  decoded_count: number;
  unique_colors: number;
  luminance_p05: number;
  luminance_p95: number;
  luminance_range: number;
  value_distribution: { dark_pct: number; mid_pct: number; light_pct: number };
  uv_atlas_utilization: number;
  textures: ITextureCraftEntry[];
}

/** Score breakdown across the four craftsmanship pillars (each 0–100). */
export interface IReviewBreakdown {
  geometry: number;
  proportions: number;
  uv_texture: number;
  rig_animation: number;
}

/** Full review report returned by {@link reviewModel} and `bbmodel_review`. */
export interface IModelReview {
  score: number;
  grade: ReviewGrade;
  breakdown: IReviewBreakdown;
  summary: { errors: number; warnings: number; passed: boolean };
  silhouette: ISilhouetteCraft;
  texture_craft: ITextureCraft;
  geometry_gates: IGateResult[];
  animation_gates?: {
    checked: string[];
    results: IGateResult[];
    skipped_channels: string[];
    capped_clips: string[];
  };
  fixes: IReviewFix[];
}

/** Optional overrides for {@link reviewModel}. */
export interface IReviewOptions {
  geometry?: Partial<IGeometryGateOptions>;
  animation?: Partial<IAnimationGateOptions>;
  includeHidden?: boolean;
}

function clampScore(value: number): number {
  return Math.max(0, Math.min(100, Math.round(value)));
}

function gradeFor(score: number, errors: number): ReviewGrade {
  if (errors > 0) {
    if (score >= 60) return "C";
    if (score >= 45) return "D";
    return "F";
  }
  if (score >= 95) return "S";
  if (score >= 85) return "A";
  if (score >= 75) return "B";
  if (score >= 60) return "C";
  if (score >= 45) return "D";
  return "F";
}

/** Analyzes silhouette, scale hierarchy, cube-stack monotony, aspect ratios, and grounding. */
function analyzeSilhouette(doc: IBBModel, includeHidden: boolean): ISilhouetteCraft {
  const index = indexModel(doc);
  const isActive = (el: { uuid: string }) => isNodeActive(index, el.uuid, includeHidden);
  const obbs = elementObbs(doc, index, REST_POSE, isActive);
  const activeElements = doc.elements.filter(isActive);
  const cubes = activeElements.filter(isCube);
  const meshes = activeElements.filter(isMesh);

  let min0 = Infinity;
  let min1 = Infinity;
  let min2 = Infinity;
  let max0 = -Infinity;
  let max1 = -Infinity;
  let max2 = -Infinity;
  for (const obb of obbs.values()) {
    const b = obb.aabb;
    if (b.min[0] < min0) min0 = b.min[0];
    if (b.min[1] < min1) min1 = b.min[1];
    if (b.min[2] < min2) min2 = b.min[2];
    if (b.max[0] > max0) max0 = b.max[0];
    if (b.max[1] > max1) max1 = b.max[1];
    if (b.max[2] > max2) max2 = b.max[2];
  }

  const hasBounds = obbs.size > 0 && Number.isFinite(min0);
  const width = hasBounds ? max0 - min0 : 0;
  const height = hasBounds ? max1 - min1 : 0;
  const depth = hasBounds ? max2 - min2 : 0;

  const bounds = hasBounds
    ? { width: round(width, 2), height: round(height, 2), depth: round(depth, 2), min_y: round(min1, 3), max_y: round(max1, 3) }
    : null;

  const safeW = Math.max(width, 1e-4);
  const aspect_ratios = hasBounds ? { height_to_width: round(height / safeW, 2), depth_to_width: round(depth / safeW, 2) } : null;

  const grounding: ISilhouetteCraft["grounding"] = !hasBounds
    ? { status: "empty", min_y: null }
    : Math.abs(min1) <= 0.1
      ? { status: "grounded", min_y: round(min1, 3) }
      : min1 > 0.1
        ? { status: "floating_above_ground", min_y: round(min1, 3) }
        : { status: "sunk_below_ground", min_y: round(min1, 3) };

  // Group cubes into near-identical sorted dimension buckets (10% relative tolerance).
  const buckets: [number, number, number][] = [];
  const diags: number[] = [];
  for (const cube of cubes) {
    const inflate = cube.inflate ?? 0;
    const dims: [number, number, number] = [
      Math.abs(cube.to[0] - cube.from[0]) + 2 * inflate,
      Math.abs(cube.to[1] - cube.from[1]) + 2 * inflate,
      Math.abs(cube.to[2] - cube.from[2]) + 2 * inflate,
    ].sort((a, b) => a - b) as [number, number, number];
    diags.push(Math.hypot(dims[0], dims[1], dims[2]));

    const matchesExisting = buckets.some((rep) => {
      for (let i = 0; i < 3; i++) {
        const hi = Math.max(rep[i]!, dims[i]!, 1e-4);
        if (Math.abs(rep[i]! - dims[i]!) / hi > 0.1) return false;
      }
      return true;
    });
    if (!matchesExisting) buckets.push(dims);
  }

  // Also include mesh AABB diagonals in scale-tier hierarchy.
  for (const mesh of meshes) {
    const obb = obbs.get(mesh.uuid);
    if (!obb) continue;
    const sz = aabbSize(obb.aabb);
    diags.push(Math.hypot(sz[0], sz[1], sz[2]));
  }

  const maxDiag = diags.reduce((best, d) => (d > best ? d : best), 0);
  let primary = 0;
  let secondary = 0;
  let tertiary = 0;
  if (maxDiag > 1e-6) {
    for (const d of diags) {
      const ratio = d / maxDiag;
      if (ratio >= 0.55) primary++;
      else if (ratio >= 0.25) secondary++;
      else tertiary++;
    }
  }

  const unique_dimension_tiers = buckets.length;
  const cube_stack_index = cubes.length > 0 ? round(1 - unique_dimension_tiers / cubes.length, 3) : 0;

  let rotatedCount = 0;
  for (const el of activeElements) {
    if (!isCube(el) && !isMesh(el)) continue;
    if (el.rotation?.some((r) => Math.abs(r) > 1e-3)) rotatedCount++;
  }
  const geoCount = cubes.length + meshes.length;
  const rotated_ratio = geoCount > 0 ? round(rotatedCount / geoCount, 3) : 0;

  return {
    element_count: activeElements.length,
    cube_count: cubes.length,
    mesh_count: meshes.length,
    bounds,
    aspect_ratios,
    grounding,
    cube_stack_index,
    unique_dimension_tiers,
    scale_hierarchy: { primary, secondary, tertiary },
    rotated_ratio,
  };
}

/** Computes percentile (`0..1`) from a sorted numeric array. */
function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1))));
  return sorted[idx]!;
}

/** Computes pixel coverage (`0..1`) of active cube UVs on texture `texIdx`. */
function computeUvAtlasUtilization(
  cubes: readonly ICube[],
  texIdx: number,
  texUuid: string,
  uvW: number,
  uvH: number,
  imgW: number,
  imgH: number,
  repeat: boolean,
): number {
  if (imgW <= 0 || imgH <= 0 || uvW <= 0 || uvH <= 0) return 0;
  const total = imgW * imgH;
  const covered = new Uint8Array(total);
  let coveredCount = 0;

  for (const cube of cubes) {
    for (const faceName of CUBE_FACES) {
      const face = cube.faces[faceName];
      if (!face || face.texture === null || face.texture === undefined) continue;
      const matches =
        face.texture === texIdx ||
        face.texture === texUuid ||
        (typeof face.texture === "string" && Number(face.texture) === texIdx);
      if (!matches) continue;
      const [u1, v1, u2, v2] = face.uv;
      const minU = Math.min(u1, u2);
      const maxU = Math.max(u1, u2);
      const minV = Math.min(v1, v2);
      const maxV = Math.max(v1, v2);
      if (!Number.isFinite(minU) || !Number.isFinite(maxU) || !Number.isFinite(minV) || !Number.isFinite(maxV)) continue;
      if (maxU - minU < 1e-4 || maxV - minV < 1e-4) continue;

      if (repeat) {
        const spanU = maxU - minU;
        const spanV = maxV - minV;
        const normU = ((minU % uvW) + uvW) % uvW;
        const normV = ((minV % uvH) + uvH) % uvH;
        const baseX = Math.floor((normU / uvW) * imgW);
        const baseY = Math.floor((normV / uvH) * imgH);
        const lenX = spanU >= uvW ? imgW : Math.min(imgW, Math.max(0, Math.ceil(((normU + spanU) / uvW) * imgW) - baseX));
        const lenY = spanV >= uvH ? imgH : Math.min(imgH, Math.max(0, Math.ceil(((normV + spanV) / uvH) * imgH) - baseY));
        for (let dy = 0; dy < lenY; dy++) {
          const row = ((baseY + dy) % imgH) * imgW;
          for (let dx = 0; dx < lenX; dx++) {
            const idx = row + ((baseX + dx) % imgW);
            if (covered[idx] === 0) {
              covered[idx] = 1;
              coveredCount++;
            }
          }
        }
      } else {
        const startX = Math.max(0, Math.floor((minU / uvW) * imgW));
        const endX = Math.min(imgW, Math.ceil((maxU / uvW) * imgW));
        const startY = Math.max(0, Math.floor((minV / uvH) * imgH));
        const endY = Math.min(imgH, Math.ceil((maxV / uvH) * imgH));
        for (let y = startY; y < endY; y++) {
          const row = y * imgW;
          for (let x = startX; x < endX; x++) {
            const idx = row + x;
            if (covered[idx] === 0) {
              covered[idx] = 1;
              coveredCount++;
            }
          }
        }
      }
    }
  }
  return coveredCount / total;
}

/** Analyzes palette richness, luminance dynamic range, value distribution, and UV atlas utilization. */
function analyzeTextures(doc: IBBModel, includeHidden: boolean): ITextureCraft {
  const index = indexModel(doc);
  const activeCubes = doc.elements.filter((el): el is ICube => isCube(el) && isNodeActive(index, el.uuid, includeHidden));
  const docUvW = doc.resolution.width || 16;
  const docUvH = doc.resolution.height || 16;

  const entries: ITextureCraftEntry[] = [];
  const allColors = new Set<number>();
  const allLums: number[] = [];
  let totalDark = 0;
  let totalMid = 0;
  let totalLight = 0;
  let totalOpaque = 0;
  let totalPixels = 0;
  let totalCoveredPixels = 0;

  let colorTextureCount = 0;
  doc.textures.forEach((tex, texIdx) => {
    // Auxiliary PBR maps (normal, mer, height) are sampled via the color texture's UVs;
    // including them would pollute palette luminance and divide UV coverage by 3x.
    if (tex.pbr_channel && tex.pbr_channel !== "color") return;
    colorTextureCount++;
    const decoded = decodeEmbeddedTexture(tex);
    const img: IRgbaImage | undefined = decoded.image;
    if (!img || img.width === 0 || img.height === 0) return;

    const colors = new Set<number>();
    const lums: number[] = [];
    let dark = 0;
    let mid = 0;
    let light = 0;
    const data = img.data;
    const pixelCount = img.width * img.height;

    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      const a = data[o + 3] ?? 0;
      if (a <= 16) continue;
      const r = data[o] ?? 0;
      const g = data[o + 1] ?? 0;
      const b = data[o + 2] ?? 0;
      const rgb = (r << 16) | (g << 8) | b;
      colors.add(rgb);
      allColors.add(rgb);
      const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
      lums.push(lum);
      allLums.push(lum);
      if (lum < 1 / 3) dark++;
      else if (lum <= 2 / 3) mid++;
      else light++;
    }

    lums.sort((a, b) => a - b);
    const p05 = percentile(lums, 0.05);
    const p95 = percentile(lums, 0.95);
    const opaque = lums.length;
    totalDark += dark;
    totalMid += mid;
    totalLight += light;
    totalOpaque += opaque;

    const uvW = tex.uv_width ?? docUvW;
    const uvH = tex.uv_height ?? docUvH;
    const util = computeUvAtlasUtilization(activeCubes, texIdx, tex.uuid, uvW, uvH, img.width, img.height, tex.wrap_mode === "repeat");
    totalPixels += pixelCount;
    totalCoveredPixels += util * pixelCount;

    entries.push({
      name: tex.name,
      width: img.width,
      height: img.height,
      unique_colors: colors.size,
      luminance_p05: round(p05, 3),
      luminance_p95: round(p95, 3),
      luminance_range: round(p95 - p05, 3),
      value_distribution: {
        dark_pct: opaque > 0 ? round(dark / opaque, 3) : 0,
        mid_pct: opaque > 0 ? round(mid / opaque, 3) : 0,
        light_pct: opaque > 0 ? round(light / opaque, 3) : 0,
      },
      uv_atlas_utilization: round(util, 3),
    });
  });

  allLums.sort((a, b) => a - b);
  const aggP05 = percentile(allLums, 0.05);
  const aggP95 = percentile(allLums, 0.95);

  return {
    texture_count: colorTextureCount,
    decoded_count: entries.length,
    unique_colors: allColors.size,
    luminance_p05: round(aggP05, 3),
    luminance_p95: round(aggP95, 3),
    luminance_range: round(aggP95 - aggP05, 3),
    value_distribution: {
      dark_pct: totalOpaque > 0 ? round(totalDark / totalOpaque, 3) : 0,
      mid_pct: totalOpaque > 0 ? round(totalMid / totalOpaque, 3) : 0,
      light_pct: totalOpaque > 0 ? round(totalLight / totalOpaque, 3) : 0,
    },
    uv_atlas_utilization: totalPixels > 0 ? round(totalCoveredPixels / totalPixels, 3) : 0,
    textures: entries,
  };
}

function gateCategory(gateId: string): ReviewCategory {
  if (gateId === "uv_texture") return "uv_texture";
  if (gateId === "rig_sanity") return "rig_animation";
  return "geometry";
}

function suggestionForGate(gateId: string): { suggestion: string; op_hint?: string } {
  switch (gateId) {
    case "outliner":
      return { suggestion: "Repair dangling or duplicate outliner entries and ensure every UUID is unique.", op_hint: "bbmodel_edit remove_node" };
    case "unlisted_nodes":
      return { suggestion: "Attach unlisted groups/elements into the outliner hierarchy.", op_hint: "bbmodel_edit update_node (parent)" };
    case "degenerate":
      return { suggestion: "Fix inverted from/to bounds or thicken sliver cubes to at least 0.2u.", op_hint: "bbmodel_edit update_node (from/to)" };
    case "block_limits":
      return { suggestion: "Scale or reposition elements inside the target format's block bounds.", op_hint: "bbmodel_edit update_node (from/to)" };
    case "floating":
      return { suggestion: "Connect detached parts to the main body or pass them in free_elements if intentional.", op_hint: "bbmodel_edit update_node (from/to)" };
    case "interpenetration":
      return { suggestion: "Reduce deep overlap between groups to <= 0.55u seating or merge elements into the same group.", op_hint: "bbmodel_edit update_node" };
    case "mirror":
      return { suggestion: "Mirror left/right element bounds and group pivots across the symmetry plane, or mark asymmetric parts.", op_hint: "bbmodel_edit update_node" };
    case "z_fighting":
      return { suggestion: "Offset one of the coplanar faces by at least 0.01u or disable the hidden face with texture: null.", op_hint: "bbmodel_edit update_node (faces / inflate)" };
    case "uv_texture":
      return { suggestion: "Fix missing texture links, keep UVs within atlas bounds, align texel density, and separate partially overlapping islands.", op_hint: "bbmodel_edit update_node (faces)" };
    case "rig_sanity":
      return { suggestion: "Remove empty groups and place each limb group's pivot at the joint touching its parent.", op_hint: "bbmodel_edit update_node (origin)" };
    case "animated_bones_exist":
      return { suggestion: "Retarget or remove animators pointing to non-existent groups.", op_hint: "bbmodel_edit remove_animator" };
    case "keyframe_timing":
      return { suggestion: "Clamp keyframes inside [0, length] and remove duplicate timestamps on the same channel.", op_hint: "bbmodel_edit set_keyframe" };
    case "ground_sink":
      return { suggestion: "Raise the body or adjust leg angles at the offending timestamp so feet stay on y >= ground.", op_hint: "bbmodel_edit set_keyframe" };
    case "detachment":
      return { suggestion: "Move the child bone's origin to its parent joint or remove stray position keys causing separation.", op_hint: "bbmodel_edit update_node (origin)" };
    case "loop_continuity":
      return { suggestion: "Match keyframe values at t=length to t=0 so the clip loops without snapping.", op_hint: "bbmodel_edit set_keyframe" };
    case "animated_interpenetration":
      return { suggestion: "Reduce swing angle or add clearance between colliding limbs at the peak penetration timestamp.", op_hint: "bbmodel_edit set_keyframe" };
    default:
      return { suggestion: "Inspect and fix the reported node." };
  }
}

/**
 * Runs a full technical + art-director review of a `.bbmodel` document.
 */
export function reviewModel(doc: IBBModel, options: IReviewOptions = {}): IModelReview {
  const includeHidden = options.includeHidden ?? options.geometry?.includeHidden ?? false;
  const format = doc.meta.model_format;
  const blockLimits = options.geometry?.blockLimits ?? DEFAULT_BLOCK_LIMITS[format] ?? "none";

  const geometryGates = runGeometryGates(doc, { ...options.geometry, blockLimits, includeHidden });
  const hasAnimations = (doc.animations?.length ?? 0) > 0;
  const animReport = hasAnimations ? runAnimationGates(doc, { ...options.animation, includeHidden }) : undefined;

  const silhouette = analyzeSilhouette(doc, includeHidden);
  const textureCraft = analyzeTextures(doc, includeHidden);

  const allGateResults = [...geometryGates, ...(animReport?.results ?? [])];
  const summary = summarizeGates(allGateResults);

  // --- Score breakdown ---
  let geoScore = 100;
  let propScore = 100;
  let uvScore = doc.textures.length === 0 ? 40 : 100;
  let rigScore = 100;

  const fixes: IReviewFix[] = [];

  for (const gate of geometryGates) {
    if (!gate.ran || gate.violations.length === 0) continue;
    const cat = gateCategory(gate.id);
    const { suggestion, op_hint } = suggestionForGate(gate.id);

    if (cat === "geometry") {
      const perHit = gate.severity === "error" ? 20 : 12;
      geoScore -= Math.min(gate.severity === "error" ? 70 : 45, gate.violations.length * perHit);
    } else if (cat === "uv_texture") {
      if (gate.severity === "error") {
        uvScore -= Math.min(70, gate.violations.length * 25);
      } else {
        uvScore -= Math.min(55, gate.violations.length * 6);
      }
    } else if (cat === "rig_animation") {
      rigScore -= Math.min(50, gate.violations.length * 12);
    }

    const priority: IReviewFix["priority"] =
      gate.severity === "error" ? 1 : gate.id === "floating" || gate.id === "interpenetration" || gate.id === "rig_sanity" ? 2 : 3;

    // Emit up to 3 representative fixes per gate so one noisy gate doesn't crowd out other categories.
    for (const violation of gate.violations.slice(0, 3)) {
      fixes.push({ priority, category: cat, issue: `[${gate.id}] ${violation.message}`, suggestion, op_hint });
    }
    if (gate.violations.length > 3) {
      fixes.push({
        priority: Math.min(5, priority + 1) as IReviewFix["priority"],
        category: cat,
        issue: `[${gate.id}] ${gate.violations.length - 3} additional ${gate.id} violation(s).`,
        suggestion,
        op_hint,
      });
    }
  }

  if (animReport) {
    for (const gate of animReport.results) {
      if (!gate.ran || gate.violations.length === 0) continue;
      const perHit = gate.severity === "error" ? 25 : 12;
      rigScore -= Math.min(60, gate.violations.length * perHit);
      const { suggestion, op_hint } = suggestionForGate(gate.id);
      const priority: IReviewFix["priority"] = gate.severity === "error" ? 1 : 2;
      for (const violation of gate.violations.slice(0, 2)) {
        fixes.push({ priority, category: "rig_animation", issue: `[${gate.id}] ${violation.message}`, suggestion, op_hint });
      }
    }
    if (animReport.sampling.skippedChannels.length > 0) {
      rigScore -= Math.min(30, animReport.sampling.skippedChannels.length * 10);
      fixes.push({
        priority: 3,
        category: "rig_animation",
        issue: `${animReport.sampling.skippedChannels.length} animation channel(s) had unparseable/unsupported Molang and could not be sampled.`,
        suggestion: "Replace unsupported Molang functions with standard math.* / q.anim_time expressions or numeric keyframes.",
        op_hint: "bbmodel_edit set_keyframe",
      });
    }
  }

  // --- Silhouette & Proportion Craft ---
  if (silhouette.element_count === 0) {
    propScore = 0;
    geoScore = 0;
    fixes.push({
      priority: 1,
      category: "proportions",
      issue: "Model contains no active geometry.",
      suggestion: "Add primary structural cubes or meshes to define the silhouette.",
      op_hint: "bbmodel_edit add_cube",
    });
  } else {
    if (silhouette.grounding.status === "floating_above_ground" || silhouette.grounding.status === "sunk_below_ground") {
      propScore -= 15;
      fixes.push({
        priority: 3,
        category: "proportions",
        issue: `Model is not grounded: lowest Y is ${silhouette.grounding.min_y} (${silhouette.grounding.status.replaceAll("_", " ")}).`,
        suggestion: `Shift the root geometry vertically by ${round(-(silhouette.grounding.min_y ?? 0), 2)}u so it rests cleanly on y = 0.`,
        op_hint: "bbmodel_edit update_node (from/to/origin)",
      });
    }

    if (silhouette.cube_count >= 4 && silhouette.cube_stack_index >= 0.7) {
      propScore -= 25;
      fixes.push({
        priority: 3,
        category: "proportions",
        issue: `High cube-stack monotony (cube_stack_index=${silhouette.cube_stack_index}, only ${silhouette.unique_dimension_tiers} distinct dimension tier(s) across ${silhouette.cube_count} cubes).`,
        suggestion: "Break up repeated equal-sized boxes with tapered silhouettes, bevel/trim accents, and varied primary/secondary/tertiary part scales.",
        op_hint: "bbmodel_edit add_cube / update_node",
      });
    }

    const tiersPresent =
      (silhouette.scale_hierarchy.primary > 0 ? 1 : 0) +
      (silhouette.scale_hierarchy.secondary > 0 ? 1 : 0) +
      (silhouette.scale_hierarchy.tertiary > 0 ? 1 : 0);
    if (silhouette.cube_count + silhouette.mesh_count >= 4 && tiersPresent === 1) {
      propScore -= 20;
      fixes.push({
        priority: 4,
        category: "proportions",
        issue: "All parts sit in a single scale tier (no primary/secondary/tertiary hierarchy).",
        suggestion: "Establish one dominant primary mass, medium secondary limbs/forms, and smaller tertiary detail elements (straps, claws, trims, rivets).",
        op_hint: "bbmodel_edit add_cube",
      });
    } else if (silhouette.cube_count + silhouette.mesh_count >= 6 && tiersPresent === 2) {
      propScore -= 8;
      fixes.push({
        priority: 4,
        category: "proportions",
        issue: `Scale hierarchy is missing ${silhouette.scale_hierarchy.tertiary === 0 ? "tertiary detail elements" : "secondary mid-sized forms"}.`,
        suggestion: "Add smaller tertiary craft details (eyes, buckles, ridges, joints) to enrich silhouette readability.",
        op_hint: "bbmodel_edit add_cube",
      });
    }

    if (silhouette.element_count < 3) {
      propScore -= 15;
    }
  }

  // Flat ungrouped multi-part model check.
  if (doc.groups.length === 0 && silhouette.element_count >= 4) {
    rigScore -= 10;
    fixes.push({
      priority: 4,
      category: "rig_animation",
      issue: `${silhouette.element_count} elements with 0 groups (flat outliner).`,
      suggestion: "Organize parts into logical parent/child bone groups with joint pivots so the model is ready for posing and animation.",
      op_hint: "bbmodel_edit add_group",
    });
  }

  // --- Texture & Palette Craft ---
  if (doc.textures.length === 0) {
    fixes.push({
      priority: 2,
      category: "uv_texture",
      issue: "Model has no textures (untextured greybox).",
      suggestion: "Create or paint a shaded PNG texture with clear value contrast, ambient occlusion in crevices, and distinct material tones.",
      op_hint: "bbmodel_add_texture",
    });
  } else if (textureCraft.decoded_count > 0) {
    const largestTexPx = textureCraft.textures.reduce((m, t) => Math.max(m, t.width * t.height), 0);
    if (largestTexPx >= 16 && textureCraft.unique_colors <= 2) {
      uvScore -= 25;
      fixes.push({
        priority: 2,
        category: "uv_texture",
        issue: `Single-color / flat programmer-art texture (only ${textureCraft.unique_colors} unique color(s) across ${textureCraft.decoded_count} texture(s)).`,
        suggestion: "Paint hue-shifted shading ramps (cool shadows, warm highlights), subtle surface grain, and edge highlights.",
        op_hint: "bbmodel_add_texture",
      });
    } else if (textureCraft.luminance_range < 0.12) {
      uvScore -= 15;
      fixes.push({
        priority: 3,
        category: "uv_texture",
        issue: `Flat/muddy texture value contrast (luminance p95-p05 = ${textureCraft.luminance_range}, target >= 0.25).`,
        suggestion: "Increase dynamic range by deepening crevice AO shadows and brightening upward-facing highlights.",
        op_hint: "bbmodel_add_texture",
      });
    }

    const largeTextures = textureCraft.textures.filter((t) => t.width >= 32 && t.height >= 32);
    if (largeTextures.length > 0 && textureCraft.uv_atlas_utilization < 0.15) {
      uvScore -= 10;
      fixes.push({
        priority: 4,
        category: "uv_texture",
        issue: `Low UV atlas utilization (${round(textureCraft.uv_atlas_utilization * 100, 1)}% of texture pixels covered).`,
        suggestion: "Pack UV islands more tightly or use a smaller texture resolution to maximize texel density.",
        op_hint: "bbmodel_edit update_node (faces / uv_offset)",
      });
    }
  }

  const breakdown: IReviewBreakdown = {
    geometry: clampScore(geoScore),
    proportions: clampScore(propScore),
    uv_texture: clampScore(uvScore),
    rig_animation: clampScore(rigScore),
  };

  const score = clampScore(
    0.3 * breakdown.geometry + 0.2 * breakdown.proportions + 0.25 * breakdown.uv_texture + 0.25 * breakdown.rig_animation,
  );
  const grade = gradeFor(score, summary.errors);

  const categoryOrder: Readonly<Record<ReviewCategory, number>> = {
    geometry: 0,
    uv_texture: 1,
    rig_animation: 2,
    proportions: 3,
  };
  fixes.sort((a, b) => a.priority - b.priority || categoryOrder[a.category] - categoryOrder[b.category]);

  return {
    score,
    grade,
    breakdown,
    summary,
    silhouette,
    texture_craft: textureCraft,
    geometry_gates: geometryGates,
    ...(animReport
      ? {
          animation_gates: {
            checked: animReport.checked,
            results: animReport.results,
            skipped_channels: animReport.sampling.skippedChannels,
            capped_clips: animReport.sampling.cappedClips,
          },
        }
      : {}),
    fixes: fixes.slice(0, 10),
  };
}

const reviewTool = defineTool({
  name: "bbmodel_review",
  title: "Review Model Quality",
  description: [
    "Runs an art-director and technical quality review on a .bbmodel file.",
    "Combines all geometry gates, animation gates (if animations exist), silhouette/proportion craft (cube-stack index, scale-tier hierarchy, grounding, aspect ratios), and embedded PNG texture & palette analysis (unique colors, luminance p95-p05 dynamic range, value distribution, UV atlas utilization).",
    "Returns a 0–100 quality score, S–F grade, category breakdown ({ geometry, proportions, uv_texture, rig_animation }), and Top 10 prioritized actionable fixes.",
  ].join(" "),
  parameters: {
    file: fileParam,
    block_limits: z.enum(["none", "java_block", "bedrock_block"]).optional().describe("Defaults to java_block/bedrock_block for those formats, otherwise none."),
    free_elements: z.array(z.string()).default([]).describe("Element names allowed to float."),
    asymmetric: z.array(z.string()).default([]).describe("Node names excluded from mirror checks."),
    include_hidden: z.boolean().default(false).describe("Include hidden or non-exported elements."),
    sample_rate: z.number().min(1).max(240).default(20).describe("Animation sampling rate (samples/sec)."),
  },
  readOnly: true,
  async execute(args, { store }) {
    const { doc, revision, notes } = await store.read(args.file);
    const review = reviewModel(doc, {
      includeHidden: args.include_hidden,
      geometry: {
        blockLimits: args.block_limits,
        freeElements: args.free_elements,
        asymmetric: args.asymmetric,
        includeHidden: args.include_hidden,
      },
      animation: {
        sampleRate: args.sample_rate,
        includeHidden: args.include_hidden,
      },
    });
    return {
      revision,
      format: doc.meta.model_format,
      ...review,
      notes,
    };
  },
});

/** Art-director review tools. */
export const reviewTools: readonly IRegistrableTool[] = [reviewTool];
