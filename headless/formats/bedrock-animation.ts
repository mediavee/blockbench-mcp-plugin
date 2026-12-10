/**
 * Bedrock animation (`.animation.json`) compiler for `.bbmodel` documents,
 * ported from Blockbench's `bedrock_animation` codec.
 *
 * @module
 */

import { invertMolang } from "../document/molang";
import { evaluateMolang } from "../document/molang-eval";
import type { DataPoint, IAnimation, IBBModel, IKeyframe } from "../document/schema";

/** Compile options. */
export interface IBedrockAnimationCompileOptions {
  /** Animation names or UUIDs; defaults to all animations. */
  animations?: readonly string[];
}

type Json = Record<string, unknown>;
type TransformChannel = "rotation" | "position" | "scale";

const CHANNELS: readonly TransformChannel[] = ["rotation", "position", "scale"];
const AXES = ["x", "y", "z"] as const;

const EFFECT_CHANNELS = { particle: "particle_effects", sound: "sound_effects", timeline: "timeline" } as const;
const MAX_BAKED_KEYS = 100_000;

function roundTime(time: number): number {
  return Number(time.toFixed(4));
}

const timecode = (time: number): string => Number.isInteger(time) ? `${time}.0` : String(time);
const frameRate = (snapping: number): number => Math.min(120, Math.max(1, snapping));

function collisions(keys: readonly IKeyframe[], codes: readonly string[]): Set<string> {
  const times = new Map<string, number>();
  const repeated = new Set<string>();
  keys.forEach(({ time }, i) => {
    const code = codes[i];
    if (times.has(code) && times.get(code) !== time) repeated.add(code);
    times.set(code, time);
  });
  return repeated;
}

function timecodes(keys: readonly IKeyframe[], snapping: number | undefined): string[] {
  const exact = keys.map(({ time }) => timecode(roundTime(time)));
  const snapped = snapping === undefined ? exact : keys.map(({ time }) =>
    timecode(roundTime(Math.max(0, Math.round(time * snapping) / snapping))),
  );
  const snappedCollisions = collisions(keys, snapped);
  const codes = snapped.map((code, index) => snappedCollisions.has(code) ? exact[index] : code);
  const roundedCollisions = collisions(keys, codes);
  return codes.map((code, index) => roundedCollisions.has(code) ? timecode(keys[index].time) : code);
}

function valueAt(keyframe: IKeyframe, index: number, channel: TransformChannel): [string | number, string | number, string | number] {
  const point = keyframe.data_points[index] ?? keyframe.data_points[0];
  return AXES.map((axis) => {
    const value = point?.[axis];
    return value === undefined ? (channel === "scale" ? 1 : 0) : value;
  }) as [string | number, string | number, string | number];
}

function bedrockVector(value: [string | number, string | number, string | number], channel: TransformChannel): [string | number, string | number, string | number] {
  return value.map((axis, index) => {
    const mirrored = channel === "position" ? index === 0 : channel === "rotation" && index < 2;
    return mirrored ? invertMolang(axis) : axis;
  }) as [string | number, string | number, string | number];
}

function compileKeyframe(
  keyframe: IKeyframe,
  channel: TransformChannel,
  previous: IKeyframe | undefined,
): unknown {
  const points = keyframe.data_points;
  if (keyframe.interpolation === "catmullrom") {
    const includePre = (!previous && keyframe.time > 0) || (previous !== undefined && previous.interpolation !== "catmullrom");
    return {
      ...(includePre ? { pre: bedrockVector(valueAt(keyframe, 0, channel), channel) } : {}),
      post: bedrockVector(valueAt(keyframe, includePre ? 1 : 0, channel), channel),
      lerp_mode: "catmullrom",
    };
  }
  if (points.length === 1) {
    if (previous?.interpolation === "step") {
      return {
        pre: bedrockVector(valueAt(previous, 1, channel), channel),
        post: bedrockVector(valueAt(keyframe, 0, channel), channel),
      };
    }
    return bedrockVector(valueAt(keyframe, 0, channel), channel);
  }
  return {
    pre: bedrockVector(valueAt(keyframe, 0, channel), channel),
    post: bedrockVector(valueAt(keyframe, 1, channel), channel),
  };
}

function cubic(a: number, b: number, c: number, d: number, t: number): number {
  const s = 1 - t;
  return s ** 3 * a + 3 * s ** 2 * t * b + 3 * s * t ** 2 * c + t ** 3 * d;
}

function parameterAtTime(elapsed: number, gap: number, outgoing: number, incoming: number): number {
  // The time handles control the horizontal curve, so solve for t before sampling Y.
  let low = 0;
  let high = 1;
  for (let iteration = 0; iteration < 36; iteration++) {
    const mid = (low + high) / 2;
    if (cubic(0, outgoing, incoming, gap, mid) < elapsed) low = mid;
    else high = mid;
  }
  return (low + high) / 2;
}

function bakeBezier(
  values: Json,
  before: IKeyframe,
  after: IKeyframe,
  channel: TransformChannel,
  fps: number,
  budget: number,
): number {
  const outgoingBezier = before.interpolation === "bezier";
  const incomingBezier = after.interpolation === "bezier";
  const gap = after.time - before.time;
  if ((!outgoingBezier && !incomingBezier) || gap <= 0) return 0;
  if (before.interpolation === "step" || before.interpolation === "catmullrom" || after.interpolation === "catmullrom") return 0;
  const start = Math.floor(before.time * fps) + 1;
  const end = Math.ceil(after.time * fps);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end - start > budget) {
    throw new Error(`The ${channel} channel exceeds ${MAX_BAKED_KEYS} Bezier samples at ${fps} fps.`);
  }
  const left = valueAt(before, 1, channel);
  const right = valueAt(after, 0, channel);
  const handles = AXES.map((_, axis) => ({
    outgoingTime: outgoingBezier ? Math.min(gap, Math.max(0, before.bezier_right_time?.[axis] ?? 0.1)) : 0,
    incomingTime: incomingBezier ? Math.max(0, gap + Math.min(0, after.bezier_left_time?.[axis] ?? -0.1)) : gap,
    outgoingValue: outgoingBezier ? before.bezier_right_value?.[axis] ?? 0 : 0,
    incomingValue: incomingBezier ? after.bezier_left_value?.[axis] ?? 0 : 0,
  }));
  for (let frame = start; frame < end; frame++) {
    const time = frame / fps;
    const code = timecode(roundTime(time));
    if (Object.hasOwn(values, code)) continue;
    const sample = handles.map(({ outgoingTime, incomingTime, outgoingValue, incomingValue }, axis) => {
      const a = evaluateMolang(left[axis], { animTime: time }, channel === "scale" ? 1 : 0);
      const d = evaluateMolang(right[axis], { animTime: time }, channel === "scale" ? 1 : 0);
      if (a === undefined || d === undefined) return undefined;
      const t = parameterAtTime(time - before.time, gap, outgoingTime, incomingTime);
      return cubic(a, a + outgoingValue, d + incomingValue, d, t);
    });
    const [x, y, z] = sample;
    if (x !== undefined && y !== undefined && z !== undefined) values[code] = bedrockVector([x, y, z], channel);
  }
  return Math.max(0, end - start);
}

function effectPoint(point: DataPoint): Json[] {
  if (typeof point.effect !== "string" || !point.effect) return [];
  let script = typeof point.script === "string" && point.script.replace(/[\s;.]+/g, "") ? point.script : undefined;
  if (script && !script.endsWith(";")) script += ";";
  return [{
    effect: point.effect,
    ...(typeof point.locator === "string" && point.locator ? { locator: point.locator } : {}),
    ...(point.bind_to_actor === false ? { bind_to_actor: false } : {}),
    ...(script ? { pre_effect_script: script } : {}),
  }];
}

function timelineLines(point: DataPoint): string[] {
  if (typeof point.script !== "string") return [];
  return point.script.split("\n")
    .filter((line) => line.replace(/[\s;.]+/g, ""))
    .map((line) => /;\s*$/.test(line) || line.startsWith("/") ? line : `${line};`);
}

function compileEffects(result: Json, keyframes: readonly IKeyframe[], snapping: number | undefined): void {
  for (const [channel, tag] of Object.entries(EFFECT_CHANNELS)) {
    const keys = keyframes.filter((key) => key.channel === channel).toSorted((left, right) => left.time - right.time);
    const codes = timecodes(keys, snapping);
    const byTime = new Map<string, unknown[]>();
    keys.forEach((key, index) => {
      const points: unknown[] = channel === "timeline" ? key.data_points.flatMap(timelineLines) : key.data_points.flatMap(effectPoint);
      if (points.length === 0) return;
      const existing = byTime.get(codes[index]);
      if (existing) for (const point of points) existing.push(point);
      else byTime.set(codes[index], points);
    });
    if (byTime.size > 0) result[tag] = Object.fromEntries([...byTime].map(([time, points]) => [time, points.length === 1 ? points[0] : points]));
  }
}

function compileAnimation(animation: IAnimation, groups: ReadonlyMap<string, string>): Json {
  const result: Json = {};
  const snapping = animation.snapping === undefined ? undefined : frameRate(animation.snapping);
  const animators = Object.entries(animation.animators);
  let maxLength = Math.max(0, animation.length);
  for (const [, animator] of animators) {
    for (const keyframe of animator.keyframes) maxLength = Math.max(maxLength, keyframe.time);
  }
  if (animation.loop === "hold") {
    result.loop = "hold_on_last_frame";
  } else if (animation.loop === "loop" || maxLength === 0) {
    result.loop = true;
  }
  if (animation.length) result.animation_length = roundTime(animation.length);

  const bones: Json = Object.create(null) as Json;
  for (const [uuid, animator] of animators) {
    if (uuid === "effects" || animator.type === "effect") {
      compileEffects(result, animator.keyframes, snapping);
      continue;
    }
    if (animator.type !== "bone" || animator.keyframes.length === 0) continue;
    const boneName = groups.get(uuid) ?? animator.name;
    const bone: Json = {};
    for (const channel of CHANNELS) {
      const keys = animator.keyframes
        .filter((keyframe) => keyframe.channel === channel)
        .toSorted((left, right) => left.time - right.time);
      if (keys.length === 0) continue;
      const bake = keys.length > 1 && keys.some((key) => key.interpolation === "bezier");
      // Keep curve endpoints on their authored times so frame-grid samples line up.
      const codes = timecodes(keys, bake ? undefined : snapping);
      const values: Json = {};
      keys.forEach((keyframe, index) => {
        values[codes[index]] = compileKeyframe(keyframe, channel, keys[index - 1]);
      });
      if (bake) {
        let budget = MAX_BAKED_KEYS;
        for (let index = 1; index < keys.length; index++) {
          budget -= bakeBezier(values, keys[index - 1], keys[index], channel, snapping ?? 24, budget);
        }
      }
      bone[channel] = values;
    }
    if (Object.keys(bone).length > 0) bones[boneName] = bone;
  }
  if (Object.keys(bones).length > 0) result.bones = bones;
  return result;
}

/**
 * Compiles selected `.bbmodel` animation clips to Bedrock animation JSON.
 *
 * @throws Error when a requested animation name or UUID does not exist.
 */
export function compileBedrockAnimations(
  doc: IBBModel,
  options: IBedrockAnimationCompileOptions = {},
): { animation: Json; names: string[] } {
  const all = doc.animations ?? [];
  const requested = new Set(options.animations ?? []);
  const selected = requested.size === 0 ? all : all.filter((animation) => requested.has(animation.name) || requested.has(animation.uuid));
  const found = new Set(selected.flatMap((animation) => [animation.name, animation.uuid]));
  const missing = [...requested].filter((reference) => !found.has(reference));
  if (missing.length > 0) throw new Error(`No animation named or identified ${missing.map((name) => `"${name}"`).join(", ")}.`);

  const groupNames = new Map(doc.groups.map((group) => [group.uuid, group.name]));
  const animations: Json = Object.create(null) as Json;
  selected.forEach((animation) => {
    animations[animation.name] = compileAnimation(animation, groupNames);
  });
  return { animation: { format_version: "1.8.0", animations }, names: selected.map((animation) => animation.name) };
}
