/**
 * Samples bone animations into poses without Blockbench.
 *
 * Mirrors `BoneAnimator.interpolate` and `Keyframe.getLerp` / `getBezierLerp`:
 * step, linear, Catmull-Rom, and exact cubic Bezier interpolation (solving
 * `B_x(u) = alpha` via Newton-Raphson with bisection fallback), with
 * Blockbench's pre/post keyframe split and sandboxed Molang AST evaluation.
 *
 * Call {@link compileAnimation} once per clip and {@link sampleCompiledPose}
 * across sample times to avoid re-sorting keyframes or re-parsing Molang ASTs.
 *
 * @module
 */

import { compileMolang, evaluateCompiledMolang, type ICompiledMolang } from "../document/molang-eval";
import type { DataPoint, IAnimation, IKeyframe, Vec3 } from "../document/schema";
import type { IBonePose, Pose } from "./bounds";

/** Animated transform channels. */
export type Channel = "rotation" | "position" | "scale";

/** Channels sampled for posing. */
export const CHANNELS: readonly Channel[] = ["rotation", "position", "scale"];

const DEFAULTS: Readonly<Record<Channel, Vec3>> = { rotation: [0, 0, 0], position: [0, 0, 0], scale: [1, 1, 1] };
const DEFAULT_BEZIER_RIGHT_TIME = 0.1;
const DEFAULT_BEZIER_LEFT_TIME = -0.1;
const BEZIER_TOL = 1e-9;
const BEZIER_MAX_NEWTON = 8;

/** What could not be sampled exactly. */
export interface ISamplingNotes {
  /** `animation / bone / channel` labels skipped because Molang parsing or evaluation failed. */
  skippedChannels: string[];
  /** Kept for compatibility; cubic Bezier keyframes are now evaluated accurately. */
  approximatedBezier: string[];
  /** Clips too long for the requested rate; they were sampled at {@link MAX_SAMPLES_PER_CLIP} evenly spaced times. */
  cappedClips: string[];
}

/** Upper bound on samples per clip, so a very long clip cannot stall the server. */
export const MAX_SAMPLES_PER_CLIP = 2000;

/** Fresh, empty sampling notes. */
export function emptySamplingNotes(): ISamplingNotes {
  return { skippedChannels: [], approximatedBezier: [], cappedClips: [] };
}

type CompiledAxis =
  | { readonly kind: "const"; readonly value: number }
  | { readonly kind: "molang"; readonly program: ICompiledMolang }
  | { readonly kind: "invalid" };

type CompiledVec3 = readonly [CompiledAxis, CompiledAxis, CompiledAxis];

/** Pre-compiled keyframe inside an {@link ICompiledChannel}. */
export interface ICompiledKey {
  readonly time: number;
  readonly interpolation: string;
  readonly pre: CompiledVec3;
  readonly post: CompiledVec3;
  readonly bezierLeftTime?: Vec3;
  readonly bezierLeftValue?: Vec3;
  readonly bezierRightTime?: Vec3;
  readonly bezierRightValue?: Vec3;
}

/** Pre-compiled single channel of one bone animator. */
export interface ICompiledChannel {
  readonly channel: Channel;
  readonly label: string;
  readonly keys: readonly ICompiledKey[];
  readonly hasInvalid: boolean;
}

/** Pre-compiled bone animator with its three transform channels. */
export interface ICompiledAnimator {
  readonly boneId: string;
  readonly boneName: string;
  readonly channels: readonly [ICompiledChannel, ICompiledChannel, ICompiledChannel];
}

/** Pre-compiled animation clip with sorted keyframes and pre-parsed Molang ASTs. */
export interface ICompiledAnimation {
  readonly animation: IAnimation;
  readonly name: string;
  readonly length: number;
  readonly loop: string;
  readonly animators: readonly ICompiledAnimator[];
}

const COMPILED_CACHE = new WeakMap<IAnimation, ICompiledAnimation>();

/** Parses one axis value; plain numbers and numeric strings only. */
export function numericValue(value: string | number | undefined, fallback: number): number | undefined {
  if (value === undefined || value === "") return fallback;
  if (typeof value === "number") return Number.isFinite(value) ? value : undefined;
  const trimmed = value.trim();
  if (trimmed === "") return fallback;
  const parsed = Number(trimmed.replace(/f$/i, ""));
  return Number.isFinite(parsed) ? parsed : undefined;
}

/** Converts a data point to a vector, or `undefined` if any axis is a non-numeric expression. */
export function dataPointVector(point: DataPoint | undefined, fallback: Vec3): Vec3 | undefined {
  const x = numericValue(point?.x, fallback[0]);
  const y = numericValue(point?.y, fallback[1]);
  const z = numericValue(point?.z, fallback[2]);
  if (x === undefined || y === undefined || z === undefined) return undefined;
  return [x, y, z];
}

function compileAxis(value: string | number | undefined, fallback: number): CompiledAxis {
  if (value === undefined || value === "") return { kind: "const", value: fallback };
  if (typeof value === "number") return Number.isFinite(value) ? { kind: "const", value } : { kind: "invalid" };
  const trimmed = value.trim();
  if (trimmed === "") return { kind: "const", value: fallback };
  const plain = Number(trimmed.replace(/f$/i, ""));
  if (Number.isFinite(plain)) return { kind: "const", value: plain };
  try {
    return { kind: "molang", program: compileMolang(trimmed) };
  } catch {
    return { kind: "invalid" };
  }
}

function compileDataPoint(point: DataPoint | undefined, fallback: Vec3): CompiledVec3 {
  return [
    compileAxis(point?.x, fallback[0]),
    compileAxis(point?.y, fallback[1]),
    compileAxis(point?.z, fallback[2]),
  ];
}

function evalAxis(axis: CompiledAxis, time: number): number | undefined {
  if (axis.kind === "const") return axis.value;
  if (axis.kind === "invalid") return undefined;
  return evaluateCompiledMolang(axis.program, { animTime: time });
}

function evalVec(vec: CompiledVec3, time: number): Vec3 | undefined {
  const x = evalAxis(vec[0], time);
  if (x === undefined) return undefined;
  const y = evalAxis(vec[1], time);
  if (y === undefined) return undefined;
  const z = evalAxis(vec[2], time);
  if (z === undefined) return undefined;
  return [x, y, z];
}

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Uniform Catmull-Rom between `p1` and `p2`. */
function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

/**
 * Exact 1D cubic Bezier segment evaluation matching Blockbench's `getBezierLerp`.
 *
 * Solves `B_x(u) = alpha` on `[0, 1]` via Newton-Raphson with bracketed
 * bisection fallback (`<= 8` Newton steps, `1e-9` tolerance) and returns `B_y(u)`.
 */
export function evaluateCubicBezier(
  v0: number,
  v1: number,
  dt: number,
  alpha: number,
  rightTime: number,
  rightValue: number,
  leftTime: number,
  leftValue: number,
): number {
  if (alpha <= 0) return v0;
  if (alpha >= 1) return v1;

  // Clamp handles inside the segment gap so B_x(u) is guaranteed monotonic on [0, 1].
  const clampedRight = Math.max(0, Math.min(dt, rightTime));
  const clampedLeft = Math.min(0, Math.max(-dt, leftTime));
  const x1 = clampedRight / dt;
  const x2 = 1 + clampedLeft / dt;

  // Power-basis coefficients for B_x(u) = ((ax*u + bx)*u + cx)*u.
  const cx = 3 * x1;
  const bx = 3 * (x2 - x1) - cx;
  const ax = 1 - cx - bx;

  let lo = 0;
  let hi = 1;
  let u = alpha;
  let err = 1;

  for (let i = 0; i < BEZIER_MAX_NEWTON; i++) {
    const x = ((ax * u + bx) * u + cx) * u;
    err = x - alpha;
    if (Math.abs(err) < BEZIER_TOL) break;
    if (err < 0) lo = u;
    else hi = u;
    const dx = (3 * ax * u + 2 * bx) * u + cx;
    if (Math.abs(dx) > 1e-12) {
      const next = u - err / dx;
      u = next > lo && next < hi ? next : 0.5 * (lo + hi);
    } else {
      u = 0.5 * (lo + hi);
    }
  }

  // Bisection fallback for extreme inflection cases (e.g. x1=1, x2=0, alpha=0.5).
  for (let i = 0; Math.abs(err) >= BEZIER_TOL && hi - lo > 1e-12 && i < 32; i++) {
    const x = ((ax * u + bx) * u + cx) * u;
    err = x - alpha;
    if (Math.abs(err) < BEZIER_TOL) break;
    if (err < 0) lo = u;
    else hi = u;
    u = 0.5 * (lo + hi);
  }

  const y1 = v0 + rightValue;
  const y2 = v1 + leftValue;
  const omt = 1 - u;
  const omt2 = omt * omt;
  const u2 = u * u;
  return omt2 * omt * v0 + 3 * omt2 * u * y1 + 3 * omt * u2 * y2 + u2 * u * v1;
}

function compileChannelKeys(keys: readonly IKeyframe[], channel: Channel, label: string): ICompiledChannel {
  const fallback = DEFAULTS[channel];
  const sorted = keys.length <= 1 ? keys : keys.toSorted((a, b) => a.time - b.time);
  let hasInvalid = false;
  const compiledKeys: ICompiledKey[] = sorted.map((key) => {
    const pre = compileDataPoint(key.data_points[0], fallback);
    const post = key.data_points.length <= 1 ? pre : compileDataPoint(key.data_points[key.data_points.length - 1], fallback);
    if (
      pre[0].kind === "invalid" ||
      pre[1].kind === "invalid" ||
      pre[2].kind === "invalid" ||
      post[0].kind === "invalid" ||
      post[1].kind === "invalid" ||
      post[2].kind === "invalid"
    ) {
      hasInvalid = true;
    }
    return {
      time: key.time,
      interpolation: key.interpolation,
      pre,
      post,
      bezierLeftTime: key.bezier_left_time,
      bezierLeftValue: key.bezier_left_value,
      bezierRightTime: key.bezier_right_time,
      bezierRightValue: key.bezier_right_value,
    };
  });
  return { channel, label, keys: compiledKeys, hasInvalid };
}

/** Finds index of first keyframe with `key.time > time` (keys sorted ascending). */
function upperBound(keys: readonly ICompiledKey[], time: number): number {
  let lo = 0;
  let hi = keys.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keys[mid]!.time <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Samples a pre-compiled channel at `time`. */
export function sampleCompiledChannel(compiled: ICompiledChannel, time: number): Vec3 | undefined {
  if (compiled.hasInvalid) return undefined;
  const keys = compiled.keys;
  const count = keys.length;
  if (count === 0) return DEFAULTS[compiled.channel];

  const first = keys[0]!;
  if (time <= first.time + 1e-9) return evalVec(first.pre, time);

  const last = keys[count - 1]!;
  if (Math.abs(last.time - time) < 1e-9) return evalVec(last.pre, time);
  if (time > last.time) return evalVec(last.post, time);

  const nextIndex = upperBound(keys, time);
  const before = keys[nextIndex - 1];
  const after = keys[nextIndex];
  if (!before) return evalVec(first.pre, time);
  // At a keyframe's exact time Blockbench shows its first data point (the "pre" value).
  if (Math.abs(before.time - time) < 1e-9) return evalVec(before.pre, time);
  if (!after) return evalVec(last.post, time);
  if (Math.abs(after.time - time) < 1e-9) return evalVec(after.pre, time);

  const beforePost = evalVec(before.post, time);
  if (!beforePost) return undefined;
  if (before.interpolation === "step") return beforePost;

  const afterPre = evalVec(after.pre, time);
  if (!afterPre) return undefined;

  const dt = after.time - before.time;
  const t = (time - before.time) / dt;

  if (before.interpolation === "bezier" || after.interpolation === "bezier") {
    const useBefore = before.interpolation === "bezier";
    const useAfter = after.interpolation === "bezier";
    const out: Vec3 = [0, 0, 0];
    for (let axis = 0; axis < 3; axis++) {
      const rt = useBefore ? (before.bezierRightTime?.[axis] ?? DEFAULT_BEZIER_RIGHT_TIME) : 0;
      const rv = useBefore ? (before.bezierRightValue?.[axis] ?? 0) : 0;
      const lt = useAfter ? (after.bezierLeftTime?.[axis] ?? DEFAULT_BEZIER_LEFT_TIME) : 0;
      const lv = useAfter ? (after.bezierLeftValue?.[axis] ?? 0) : 0;
      out[axis] = evaluateCubicBezier(beforePost[axis]!, afterPre[axis]!, dt, t, rt, rv, lt, lv);
    }
    return out;
  }

  if (before.interpolation === "catmullrom" || after.interpolation === "catmullrom") {
    const prevKey = keys[nextIndex - 2];
    const nextKey = keys[nextIndex + 1];
    const p0 = prevKey ? evalVec(prevKey.post, time) : beforePost;
    const p3 = nextKey ? evalVec(nextKey.pre, time) : afterPre;
    if (!p0 || !p3) return undefined;
    return [
      catmullRom(p0[0], beforePost[0], afterPre[0], p3[0], t),
      catmullRom(p0[1], beforePost[1], afterPre[1], p3[1], t),
      catmullRom(p0[2], beforePost[2], afterPre[2], p3[2], t),
    ];
  }

  return [
    lerp(beforePost[0], afterPre[0], t),
    lerp(beforePost[1], afterPre[1], t),
    lerp(beforePost[2], afterPre[2], t),
  ];
}

/**
 * Pre-compiles an animation clip: sorts every channel's keyframes and parses
 * Molang ASTs once so dense sampling runs without per-sample allocation overhead.
 */
export function compileAnimation(animation: IAnimation): ICompiledAnimation {
  const animators: ICompiledAnimator[] = [];
  for (const [boneId, animator] of Object.entries(animation.animators)) {
    if (animator.type !== "bone") continue;
    const boneName = animator.name || boneId;
    const rotKeys: IKeyframe[] = [];
    const posKeys: IKeyframe[] = [];
    const scaleKeys: IKeyframe[] = [];
    for (const key of animator.keyframes) {
      if (key.channel === "rotation") rotKeys.push(key);
      else if (key.channel === "position") posKeys.push(key);
      else if (key.channel === "scale") scaleKeys.push(key);
    }
    animators.push({
      boneId,
      boneName,
      channels: [
        compileChannelKeys(rotKeys, "rotation", `${animation.name} / ${boneName} / rotation`),
        compileChannelKeys(posKeys, "position", `${animation.name} / ${boneName} / position`),
        compileChannelKeys(scaleKeys, "scale", `${animation.name} / ${boneName} / scale`),
      ],
    });
  }
  return {
    animation,
    name: animation.name,
    length: animation.length,
    loop: animation.loop,
    animators,
  };
}

/**
 * Samples a pre-compiled animation clip at `time`.
 *
 * @param notes - Collects channels whose Molang parsing or evaluation failed.
 */
export function sampleCompiledPose(compiled: ICompiledAnimation, time: number, notes?: ISamplingNotes): Pose {
  const pose = new Map<string, IBonePose>();
  for (let i = 0; i < compiled.animators.length; i++) {
    const animator = compiled.animators[i]!;
    const [rotCh, posCh, scaleCh] = animator.channels;

    const rot = sampleCompiledChannel(rotCh, time);
    if (rot === undefined && notes && !notes.skippedChannels.includes(rotCh.label)) notes.skippedChannels.push(rotCh.label);

    const pos = sampleCompiledChannel(posCh, time);
    if (pos === undefined && notes && !notes.skippedChannels.includes(posCh.label)) notes.skippedChannels.push(posCh.label);

    const scale = sampleCompiledChannel(scaleCh, time);
    if (scale === undefined && notes && !notes.skippedChannels.includes(scaleCh.label)) notes.skippedChannels.push(scaleCh.label);

    pose.set(animator.boneId, {
      rotation: rot ?? DEFAULTS.rotation,
      position: pos ?? DEFAULTS.position,
      scale: scale ?? DEFAULTS.scale,
    });
  }
  return pose;
}

/**
 * Samples one channel's keyframes at `time`.
 *
 * @param keys - Keyframes of a single channel, any order.
 * @returns The channel value, or `undefined` when a keyframe expression fails to parse or evaluate.
 */
export function sampleChannel(keys: readonly IKeyframe[], channel: Channel, time: number): Vec3 | undefined {
  return sampleCompiledChannel(compileChannelKeys(keys, channel, channel), time);
}

/**
 * Samples every bone animator of a clip at `time` (caching compilation via WeakMap).
 *
 * @param notes - Collects channels that could not be evaluated.
 * @returns Pose offsets keyed by bone (group) UUID.
 */
export function samplePose(animation: IAnimation, time: number, notes?: ISamplingNotes): Pose {
  let compiled = COMPILED_CACHE.get(animation);
  if (!compiled) {
    compiled = compileAnimation(animation);
    COMPILED_CACHE.set(animation, compiled);
  }
  return sampleCompiledPose(compiled, time, notes);
}

/**
 * Evenly spaced sample times covering a clip, including both ends.
 *
 * @param rate - Samples per second.
 * @param maxSamples - Cap on the number of intervals; see {@link MAX_SAMPLES_PER_CLIP}.
 */
export function sampleTimes(length: number, rate: number, maxSamples = MAX_SAMPLES_PER_CLIP): number[] {
  const count = Math.min(maxSamples, Math.max(1, Math.ceil(length * rate)));
  return Array.from({ length: count + 1 }, (_, i) => (length * i) / count);
}
