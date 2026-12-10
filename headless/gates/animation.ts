/**
 * Animation gates: structural checks on keyframes and single-pass OBB geometric
 * checks on compiled, densely sampled poses.
 *
 * Gates:
 * - `animated_bones_exist`: animators target groups that exist.
 * - `keyframe_timing`: keyframes lie inside `[0, length]` and do not collide.
 * - `ground_sink`: no active part sinks below the ground by more than `sinkTolerance`.
 * - `detachment`: groups attached to their parent at rest do not separate by more than `detachGap` (OBB distance).
 * - `loop_continuity`: looping clips (`loop === "loop"`, `length > 0`) match at `t = 0` and `t = length`.
 * - `animated_interpenetration`: playback introduces no new deep inter-group OBB penetration beyond rest seating.
 *
 * @module
 */

import type { IAnimation, IBBModel, IElement } from "../document/schema";
import { ancestorsOf, descendantsOf, directElementsOf, type IModelIndex, indexModel, nodeName } from "../document/tree";
import { groupTransforms, type IAabb, overlapPerAxis, REST_POSE, round, roundVec } from "../geometry/bounds";
import { apply, type IAffine } from "../geometry/math";
import { elementObbs, type IObb, obbDistance, obbPenetrationDepth, pointToObbDistance, sapPairs } from "../geometry/obb";
import {
  compileAnimation,
  emptySamplingNotes,
  type ICompiledAnimation,
  type ISamplingNotes,
  MAX_SAMPLES_PER_CLIP,
  sampleCompiledPose,
  sampleTimes,
} from "../geometry/pose";
import {
  coreMinExtent,
  directParentChildGroup,
  elementInflate,
  isNodeActive,
  JOINT_PIVOT_RADIUS,
  MAX_CLOTHING_INFLATE_ALLOWANCE,
} from "./geometry";
import { gateResult, type IGateResult, type IGateViolation, skippedGate } from "./types";

/** Tunable thresholds for animation gates. */
export interface IAnimationGateOptions {
  /** Samples per second along each clip. */
  sampleRate: number;
  /** Allowed sink below the rest pose's lowest point, in units. */
  sinkTolerance: number;
  /** Ground height; `undefined` uses the lowest point of the rest pose. */
  groundY: number | undefined;
  /** Largest rest-pose gap that counts as "attached". */
  contactTolerance: number;
  /** Separation during a clip that counts as detachment. */
  detachGap: number;
  /** Inter-group OBB penetration depth during playback that counts as collision. */
  interpenetrationDepth: number;
  /** Clip names or UUIDs to check; empty checks all. */
  animations: readonly string[];
  /** Include hidden (`visibility === false`) and non-exported (`export === false`) elements. */
  includeHidden: boolean;
}

/** Default thresholds. */
export const DEFAULT_ANIMATION_OPTIONS: IAnimationGateOptions = {
  sampleRate: 20,
  sinkTolerance: 0.5,
  groundY: undefined,
  contactTolerance: 0.12,
  detachGap: 1,
  interpenetrationDepth: 0.55,
  animations: [],
  includeHidden: false,
};

/** Result of the animation gates, including what could not be sampled. */
export interface IAnimationGateReport {
  results: IGateResult[];
  sampling: ISamplingNotes;
  /** Animations that were checked. */
  checked: string[];
}

/** Euclidean distance between two AABBs (0 when they overlap; retained for compatibility). */
export function boxGap(a: IAabb, b: IAabb): number {
  return Math.hypot(...overlapPerAxis(a, b).map((overlap) => Math.max(0, -overlap)));
}

/** Smallest AABB gap between two sets (retained for compatibility). */
export function setGap(a: readonly IAabb[], b: readonly IAabb[]): number {
  let best = Infinity;
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      const g = boxGap(a[i]!, b[j]!);
      if (g < best) best = g;
    }
  }
  return best;
}

/** Smallest exact OBB Euclidean distance between two OBB sets. */
export function obbSetGap(a: readonly IObb[], b: readonly IObb[]): number {
  let best = Infinity;
  for (let i = 0; i < a.length; i++) {
    const obbA = a[i]!;
    for (let j = 0; j < b.length; j++) {
      const d = obbDistance(obbA, b[j]!);
      if (d === 0) return 0;
      if (d < best) best = d;
    }
  }
  return best;
}

/** Keyframes for missing bones, out-of-range times, and duplicates. */
function gateStructure(animations: readonly IAnimation[], index: IModelIndex): IGateResult[] {
  const missingBones = animations.flatMap((animation) =>
    Object.entries(animation.animators)
      .filter(([id, animator]) => animator.type === "bone" && !index.groups.has(id))
      .map(([id, animator]) => ({
        message: `${animation.name} animates ${animator.name || id}, which is not a group in this model.`,
        targets: [animator.name || id],
      })),
  );
  const keyIssues = animations.flatMap((animation) =>
    Object.entries(animation.animators).flatMap(([id, animator]) => {
      const bone = animator.name || id;
      const outOfRange = animator.keyframes
        .filter((key) => key.time < -1e-6 || (animation.length > 0 && key.time > animation.length + 1e-6))
        .map((key) => ({
          message: `${animation.name} / ${bone}: ${key.channel} keyframe at ${key.time}s is outside 0…${animation.length}s.`,
          targets: [bone],
        }));
      const grouped = Map.groupBy(animator.keyframes, (key) => `${key.channel}@${round(key.time, 4)}`);
      const duplicates = [...grouped]
        .filter(([, keys]) => keys.length > 1)
        .map(([slot, keys]) => ({
          message: `${animation.name} / ${bone}: ${keys.length} keyframes share ${slot.replace("@", " at ")}s.`,
          targets: [bone],
        }));
      return [...outOfRange, ...duplicates];
    }),
  );
  return [
    gateResult("animated_bones_exist", "Animators target groups that exist", "error", missingBones),
    gateResult("keyframe_timing", "Keyframes lie inside the clip and do not collide", "warning", keyIssues),
  ];
}

/** Shortest angular difference in degrees (`[0, 180]`), treating full 360° revolutions as seamless. */
function angleDeltaDeg(a: number, b: number): number {
  const diff = ((((b - a + 180) % 360) + 360) % 360) - 180;
  return Math.abs(diff);
}

/** Checks that looping clips match cleanly between `t = 0` and `t = length`. */
function gateLoopContinuity(compiledClips: readonly ICompiledAnimation[], notes: ISamplingNotes): IGateResult {
  const label = "Looping clips match between start and end";
  const looping = compiledClips.filter((clip) => clip.loop === "loop" && clip.length > 0);
  if (looping.length === 0) {
    return skippedGate("loop_continuity", label, "warning", "No looping animation clips with positive length.");
  }

  const ROT_TOL_DEG = 2;
  const POS_TOL = 0.15;
  const SCALE_TOL = 0.02;
  const violations: IGateViolation[] = [];

  for (const clip of looping) {
    const startPose = sampleCompiledPose(clip, 0, notes);
    const endPose = sampleCompiledPose(clip, clip.length, notes);
    for (const animator of clip.animators) {
      const p0 = startPose.get(animator.boneId);
      const p1 = endPose.get(animator.boneId);
      if (!p0 || !p1) continue;

      const rotErr = Math.max(
        angleDeltaDeg(p0.rotation[0], p1.rotation[0]),
        angleDeltaDeg(p0.rotation[1], p1.rotation[1]),
        angleDeltaDeg(p0.rotation[2], p1.rotation[2]),
      );
      if (rotErr > ROT_TOL_DEG) {
        violations.push({
          message: `${clip.name} / ${animator.boneName}: rotation jumps ${round(rotErr, 2)}° between t=0 (${roundVec(p0.rotation, 1)}) and t=${round(clip.length, 3)}s (${roundVec(p1.rotation, 1)}).`,
          targets: [animator.boneName],
        });
      }

      const posErr = Math.hypot(p1.position[0] - p0.position[0], p1.position[1] - p0.position[1], p1.position[2] - p0.position[2]);
      if (posErr > POS_TOL) {
        violations.push({
          message: `${clip.name} / ${animator.boneName}: position jumps ${round(posErr, 2)}u between t=0 (${roundVec(p0.position, 2)}) and t=${round(clip.length, 3)}s (${roundVec(p1.position, 2)}).`,
          targets: [animator.boneName],
        });
      }

      const scaleErr = Math.max(
        Math.abs(p1.scale[0] - p0.scale[0]),
        Math.abs(p1.scale[1] - p0.scale[1]),
        Math.abs(p1.scale[2] - p0.scale[2]),
      );
      if (scaleErr > SCALE_TOL) {
        violations.push({
          message: `${clip.name} / ${animator.boneName}: scale jumps ${round(scaleErr, 3)} between t=0 (${roundVec(p0.scale, 2)}) and t=${round(clip.length, 3)}s (${roundVec(p1.scale, 2)}).`,
          targets: [animator.boneName],
        });
      }
    }
  }

  return gateResult("loop_continuity", label, "warning", violations);
}

function pairKey(a: string, b: string): string {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

/**
 * Runs animation gates using a unified single-pass compiled sampling loop.
 *
 * @returns Gate results, the clips checked, and channels the sampler could not evaluate.
 */
export function runAnimationGates(doc: IBBModel, options: Partial<IAnimationGateOptions> = {}): IAnimationGateReport {
  const settings: IAnimationGateOptions = { ...DEFAULT_ANIMATION_OPTIONS, ...options };
  const index = indexModel(doc);
  const all = doc.animations ?? [];
  const animations =
    settings.animations.length === 0 ? all : all.filter((a) => settings.animations.includes(a.name) || settings.animations.includes(a.uuid));
  const notes: ISamplingNotes = {
    ...emptySamplingNotes(),
    cappedClips: animations.filter((animation) => animation.length * settings.sampleRate > MAX_SAMPLES_PER_CLIP).map((animation) => animation.name),
  };

  if (animations.length === 0) {
    const reason = all.length === 0 ? "The model has no animations." : `No animation matches ${settings.animations.join(", ")}.`;
    return { results: [skippedGate("animations", "Animation checks", "warning", reason)], sampling: notes, checked: [] };
  }

  const structureResults = gateStructure(animations, index);
  const compiledClips = animations.map(compileAnimation);
  const loopResult = gateLoopContinuity(compiledClips, notes);

  const isActive = (element: IElement): boolean => isNodeActive(index, element.uuid, settings.includeHidden);
  const restObbs = elementObbs(doc, index, REST_POSE, isActive);

  // Rest-pose ground level.
  let restLowestY = Infinity;
  for (const obb of restObbs.values()) {
    if (obb.aabb.min[1] < restLowestY) restLowestY = obb.aabb.min[1];
  }
  const hasGeometry = Number.isFinite(restLowestY);
  const groundY = settings.groundY ?? restLowestY;

  // Parent-child group pairs attached at rest (for OBB detachment check).
  const pickObbs = (map: ReadonlyMap<string, IObb>, ids: readonly string[]): IObb[] => {
    const out: IObb[] = [];
    for (let i = 0; i < ids.length; i++) {
      const obb = map.get(ids[i]!);
      if (obb) out.push(obb);
    }
    return out;
  };

  interface IAttachedPair {
    groupUuid: string;
    parent: string;
    own: string[];
    parentOwn: string[];
  }
  const attachedPairs: IAttachedPair[] = [];
  for (const groupUuid of index.groups.keys()) {
    if (!isNodeActive(index, groupUuid, settings.includeHidden)) continue;
    const parent = index.placement.get(groupUuid)?.parent ?? null;
    if (parent === null) continue;
    const own = [...new Set([...directElementsOf(index, groupUuid), ...descendantsOf(index, groupUuid).filter((id) => index.elements.has(id))])].filter((id) =>
      restObbs.has(id),
    );
    const parentOwn = directElementsOf(index, parent).filter((id) => restObbs.has(id));
    if (own.length === 0 || parentOwn.length === 0) continue;
    const restGap = obbSetGap(pickObbs(restObbs, own), pickObbs(restObbs, parentOwn));
    if (restGap <= settings.contactTolerance) {
      attachedPairs.push({ groupUuid, parent, own, parentOwn });
    }
  }

  // Element direct parent group lookup + rest-pose inter-group penetration baselines.
  const elemGroup = new Map<string, string | null>();
  const elemName = new Map<string, string>();
  const elemInflate = new Map<string, number>();
  const restEntries: { uuid: string; obb: IObb; aabb: IAabb; group: string | null }[] = [];
  for (const [uuid, obb] of restObbs) {
    const group = ancestorsOf(index, uuid)[0] ?? null;
    elemGroup.set(uuid, group);
    elemName.set(uuid, nodeName(index, uuid));
    elemInflate.set(uuid, elementInflate(index.elements.get(uuid)));
    restEntries.push({ uuid, obb, aabb: obb.aabb, group });
  }
  const restInterpen = new Map<string, number>();
  for (const [i, j] of sapPairs(restEntries, 0)) {
    const a = restEntries[i]!;
    const b = restEntries[j]!;
    if (a.group === b.group) continue;
    const depth = obbPenetrationDepth(a.obb, b.obb);
    if (depth > 0) restInterpen.set(pairKey(a.uuid, b.uuid), depth);
  }
  const hasMultipleGroups = new Set(restEntries.map((e) => e.group)).size >= 2;

  const sinkViolations: IGateViolation[] = [];
  const detachViolations: IGateViolation[] = [];
  const interpenViolations: IGateViolation[] = [];

  if (hasGeometry) {
    for (const clip of compiledClips) {
      const times = sampleTimes(clip.length, settings.sampleRate);

      let worstSinkY = Infinity;
      let worstSinkName = "";
      let worstSinkTime = 0;

      const worstDetach = attachedPairs.map(() => ({ gap: 0, time: 0 }));
      const worstInterpen = new Map<string, { aUuid: string; bUuid: string; depth: number; restDepth: number; time: number }>();

      // Unified single-pass sampling loop per clip!
      for (let ti = 0; ti < times.length; ti++) {
        const time = times[ti]!;
        const pose = sampleCompiledPose(clip, time, notes);
        const obbs = elementObbs(doc, index, pose, isActive);

        // 1) Ground sink.
        for (const [uuid, obb] of obbs) {
          const y = obb.aabb.min[1];
          if (y < worstSinkY) {
            worstSinkY = y;
            worstSinkName = elemName.get(uuid) ?? nodeName(index, uuid);
            worstSinkTime = time;
          }
        }

        // 2) OBB detachment.
        for (let pi = 0; pi < attachedPairs.length; pi++) {
          const pair = attachedPairs[pi]!;
          const gap = obbSetGap(pickObbs(obbs, pair.own), pickObbs(obbs, pair.parentOwn));
          const record = worstDetach[pi]!;
          if (gap > record.gap) {
            record.gap = gap;
            record.time = time;
          }
        }

        // 3) Animated inter-group OBB interpenetration.
        if (hasMultipleGroups) {
          const frameEntries: { uuid: string; obb: IObb; aabb: IAabb; group: string | null; inflate: number }[] = [];
          for (const [uuid, obb] of obbs) {
            frameEntries.push({
              uuid,
              obb,
              aabb: obb.aabb,
              group: elemGroup.get(uuid) ?? null,
              inflate: elemInflate.get(uuid) ?? 0,
            });
          }
          let frameTransforms: ((uuid: string | null) => IAffine) | undefined;
          for (const [i, j] of sapPairs(frameEntries, 0)) {
            const a = frameEntries[i]!;
            const b = frameEntries[j]!;
            if (a.group === b.group) continue;
            const depth = obbPenetrationDepth(a.obb, b.obb);
            const coreDepth = depth - Math.min(a.inflate + b.inflate, MAX_CLOTHING_INFLATE_ALLOWANCE);
            if (coreDepth <= settings.interpenetrationDepth) continue;
            const key = pairKey(a.uuid, b.uuid);
            const restDepth = restInterpen.get(key) ?? 0;
            if (depth <= restDepth + 0.15) continue;

            // Allow natural rotational joint overlap at direct parent-child hinges (elbows, knees, hips, shoulders)
            // when the child bone rotates around its joint pivot rather than translating into the parent.
            const joint = directParentChildGroup(index, a.group, b.group);
            if (joint) {
              const pos = pose.get(joint.childGroup)?.position;
              const posMag = pos ? Math.hypot(pos[0], pos[1], pos[2]) : 0;
              if (posMag <= 0.5) {
                frameTransforms ??= groupTransforms(index, pose);
                const childOrigin = index.groups.get(joint.childGroup)?.origin ?? [0, 0, 0];
                const pivotWorld = apply(frameTransforms(joint.parentGroup), childOrigin);
                if (pointToObbDistance(pivotWorld, a.obb) <= JOINT_PIVOT_RADIUS && pointToObbDistance(pivotWorld, b.obb) <= JOINT_PIVOT_RADIUS) {
                  const minCore = Math.min(coreMinExtent(a.obb, a.inflate), coreMinExtent(b.obb, b.inflate));
                  const maxJointBend = Math.max(settings.interpenetrationDepth, Math.min(2.2, 0.55 * minCore));
                  if (coreDepth <= maxJointBend) continue;
                }
              }
            }

            const prev = worstInterpen.get(key);
            if (!prev || depth > prev.depth) {
              worstInterpen.set(key, { aUuid: a.uuid, bUuid: b.uuid, depth, restDepth, time });
            }
          }
        }
      }

      const sink = groundY - worstSinkY;
      if (sink > settings.sinkTolerance) {
        sinkViolations.push({
          message: `${clip.name}: ${worstSinkName} sinks ${round(sink, 2)} units below ground y=${round(groundY, 2)} at ${round(worstSinkTime, 3)}s.`,
          targets: [worstSinkName],
        });
      }

      for (let pi = 0; pi < attachedPairs.length; pi++) {
        const record = worstDetach[pi]!;
        if (record.gap <= settings.detachGap) continue;
        const pair = attachedPairs[pi]!;
        const child = nodeName(index, pair.groupUuid);
        const parent = nodeName(index, pair.parent);
        detachViolations.push({
          message: `${clip.name}: ${child} separates ${round(record.gap, 2)} units from ${parent} at ${round(record.time, 3)}s.`,
          targets: [child, parent],
        });
      }

      for (const hit of worstInterpen.values()) {
        const nameA = elemName.get(hit.aUuid) ?? nodeName(index, hit.aUuid);
        const nameB = elemName.get(hit.bUuid) ?? nodeName(index, hit.bUuid);
        interpenViolations.push({
          message: `${clip.name}: ${nameA} and ${nameB} (different groups) interpenetrate by ${round(hit.depth, 2)} units at ${round(hit.time, 3)}s (rest: ${round(hit.restDepth, 2)}u).`,
          targets: [nameA, nameB],
        });
      }
    }
  }

  const sinkResult = hasGeometry
    ? gateResult("ground_sink", "No part sinks below the ground during a clip", "warning", sinkViolations)
    : skippedGate("ground_sink", "No part sinks below the ground during a clip", "warning", "The model has no geometry.");

  const detachResult =
    attachedPairs.length > 0
      ? gateResult("detachment", "Attached groups stay attached to their parent during a clip", "warning", detachViolations)
      : skippedGate("detachment", "Attached groups stay attached to their parent during a clip", "warning", "No group touches geometry of its parent group at rest.");

  const interpenResult =
    hasGeometry && hasMultipleGroups
      ? gateResult("animated_interpenetration", "Playback introduces no new deep inter-group penetration", "warning", interpenViolations)
      : skippedGate("animated_interpenetration", "Playback introduces no new deep inter-group penetration", "warning", "Needs geometry in at least two groups.");

  const results = [...structureResults, sinkResult, detachResult, loopResult, interpenResult];
  return { results, sampling: notes, checked: animations.map((a) => a.name) };
}
