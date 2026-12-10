import { describe, expect, test } from "bun:test";
import { z } from "zod";
import { evaluateMolang } from "../document/molang-eval";
import { bbmodelSchema, type IBBModel, type ICube, type IGroup, type IKeyframe, type IMesh, isCube, isMesh, type Vec3 } from "../document/schema";
import { indexModel } from "../document/tree";
import { type IAabb, aabbOf, elementWorldPoints, groupTransforms } from "../geometry/bounds";
import { boxUvSize, computeBoxUv } from "../geometry/box-uv";
import { aboutPivot, apply, eulerZYX, mulMat3 } from "../geometry/math";
import { faceCenter, faceEdges, faceNormal, lookupIn, sortedVertices } from "../mesh/face";
import { cross, dot, sub } from "../mesh/vector";
import { creatureModel } from "../test-fixtures";
import { emptyModel } from "../tools/edit";
import { bishopFrames, CRAFT_HANDLERS, CRAFT_OPERATION_SCHEMAS, EASING_CURVES, eulerFromMatrix, flipName, type ICraftOpResult } from "./craft-operations";
import { enforceFormat } from "./format-guard";
import { applyOperations, operationSchema } from "./operations";

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const craftUnion = z.discriminatedUnion("op", [...CRAFT_OPERATION_SCHEMAS]);

/** Parses craft ops through a discriminated union (as operations.ts will) and applies them in order. */
function run(doc: IBBModel, ...ops: unknown[]): { doc: IBBModel; results: ICraftOpResult[] } {
  return ops.reduce<{ doc: IBBModel; results: ICraftOpResult[] }>((state, raw) => {
    const op = craftUnion.parse(raw);
    const handler = CRAFT_HANDLERS[op.op] as (d: IBBModel, o: unknown) => [IBBModel, ICraftOpResult];
    const before = JSON.stringify(state.doc);
    const [next, result] = handler(state.doc, op);
    expect(JSON.stringify(state.doc)).toBe(before);
    expect(() => bbmodelSchema.parse(JSON.parse(JSON.stringify(next)))).not.toThrow();
    return { doc: next, results: [...state.results, result] };
  }, { doc, results: [] });
}

const detail = (doc: IBBModel, op: unknown): string => run(doc, op).results[0]?.detail ?? "";

/** Builds a model with the primitive operations. */
function model(ops: unknown[] = [], format = "free", boxUv = false): IBBModel {
  return applyOperations(emptyModel(format, "test", boxUv, { width: 32, height: 32 }), operationSchema.array().parse(ops)).doc;
}

function cubeNamed(doc: IBBModel, name: string): ICube {
  const found = doc.elements.find((element) => element.name === name);
  if (!found || !isCube(found)) throw new Error(`no cube ${name}`);
  return found;
}

function meshNamed(doc: IBBModel, name: string): IMesh {
  const found = doc.elements.find((element) => element.name === name);
  if (!found || !isMesh(found)) throw new Error(`no mesh ${name}`);
  return found;
}

function groupNamed(doc: IBBModel, name: string): IGroup {
  const found = doc.groups.find((group) => group.name === name);
  if (!found) throw new Error(`no group ${name}`);
  return found;
}

function worldPoints(doc: IBBModel, uuid: string): Vec3[] {
  const index = indexModel(doc);
  const element = index.elements.get(uuid);
  if (!element) throw new Error(`no element ${uuid}`);
  return elementWorldPoints(index, element, groupTransforms(index));
}

function worldBox(doc: IBBModel, uuid: string): IAabb {
  const box = aabbOf(worldPoints(doc, uuid));
  if (!box) throw new Error("no geometry");
  return box;
}

function expectClose(actual: readonly number[], expected: readonly number[], digits = 5): void {
  expect(actual.length).toBe(expected.length);
  actual.forEach((value, i) => expect(value).toBeCloseTo(expected[i] ?? Number.NaN, digits));
}

/** Points compared as an unordered set. */
function expectSamePoints(actual: readonly Vec3[], expected: readonly Vec3[]): void {
  const key = (p: Vec3): string => p.map((v) => (Math.round(v * 1e4) / 1e4 || 0).toFixed(4)).join(",");
  expect(actual.map(key).toSorted()).toEqual(expected.map(key).toSorted());
}

function keysOf(doc: IBBModel, animation: string, bone: string, channel: string): IKeyframe[] {
  const clip = doc.animations?.find((entry) => entry.name === animation);
  const uuid = groupNamed(doc, bone).uuid;
  return (clip?.animators[uuid]?.keyframes ?? []).filter((key) => key.channel === channel).toSorted((a, b) => a.time - b.time);
}

const valuesOf = (key: IKeyframe | undefined): number[] => (["x", "y", "z"] as const).map((axis) => Number(key?.data_points[0]?.[axis]));

/** Mesh topology: watertight (every edge on two faces) and consistently wound (each directed edge once). */
function expectClosedManifold(mesh: IMesh): void {
  const lookup = lookupIn({ vertices: mesh.vertices, faces: mesh.faces });
  const directed = Object.values(mesh.faces).flatMap((face) => faceEdges(lookup, face).map(([a, b]) => `${a}>${b}`));
  expect(new Set(directed).size).toBe(directed.length);
  directed.forEach((edge) => {
    const [a, b] = edge.split(">");
    expect(directed).toContain(`${b}>${a}`);
  });
}

/** Signed volume from Blockbench's sorted face order; positive means normals face outward. */
function signedVolume(mesh: IMesh): number {
  const lookup = lookupIn({ vertices: mesh.vertices, faces: mesh.faces });
  return Object.values(mesh.faces).reduce((sum, face) => {
    const sorted = sortedVertices(lookup, face).map(lookup);
    const [p0] = sorted;
    if (!p0) return sum;
    return sorted.slice(1, -1).reduce((acc, p1, i) => acc + dot(p0, cross(p1, sorted[i + 2] as Vec3)) / 6, sum);
  }, 0);
}

/** `Keyframe.getBezierLerp` with an exact solve for the time parameter. */
function bezierValue(before: IKeyframe, after: IKeyframe, axis: 0 | 1 | 2, alpha: number): number {
  const letter = (["x", "y", "z"] as const)[axis];
  const handle = (key: IKeyframe, field: "bezier_left_time" | "bezier_left_value" | "bezier_right_time" | "bezier_right_value"): number => (key.interpolation === "bezier" ? (key[field]?.[axis] ?? 0) : 0);
  const gap = after.time - before.time;
  const v0 = Number(before.data_points[0]?.[letter]);
  const v3 = Number(after.data_points[0]?.[letter]);
  const xs = [before.time, before.time + Math.min(gap, Math.max(0, handle(before, "bezier_right_time"))), after.time + Math.min(0, Math.max(-gap, handle(after, "bezier_left_time"))), after.time];
  const ys = [v0, v0 + handle(before, "bezier_right_value"), v3 + handle(after, "bezier_left_value"), v3];
  const cubic = (p: number[], t: number): number => (1 - t) ** 3 * (p[0] ?? 0) + 3 * (1 - t) ** 2 * t * (p[1] ?? 0) + 3 * (1 - t) * t ** 2 * (p[2] ?? 0) + t ** 3 * (p[3] ?? 0);
  const time = before.time + gap * alpha;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (cubic(xs, mid) < time) lo = mid;
    else hi = mid;
  }
  return cubic(ys, lo);
}

const PNG = "data:image/png;base64,iVBORw0KGgo=";

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

describe("registration", () => {
  test("12 schemas form a discriminated union and every op has a handler", () => {
    const names = CRAFT_OPERATION_SCHEMAS.map((schema) => schema.shape.op.value);
    expect(names).toEqual(["mirror", "duplicate", "attach", "auto_pivot", "add_stack", "add_profile", "add_sweep", "set_keyframes", "mirror_animation", "cycle_wave", "follow_through", "close_loop"]);
    expect(Object.keys(CRAFT_HANDLERS).toSorted()).toEqual([...names].toSorted());
  });
});

// ---------------------------------------------------------------------------
// mirror
// ---------------------------------------------------------------------------

describe("mirror", () => {
  test("ports flipNameOnAxis", () => {
    expect(flipName("arm_left", 0)).toBe("arm_right");
    expect(flipName("RightWing", 0)).toBe("LeftWing");
    expect(flipName("leg_l", 0)).toBe("leg_r");
    expect(flipName("L.arm", 0)).toBe("R.arm");
    expect(flipName("leg R", 0)).toBe("leg L");
    expect(flipName("armL", 0)).toBeUndefined();
    expect(flipName("top_cap", 1)).toBe("bottom_cap");
    expect(flipName("rear_leg", 2)).toBe("front_leg");
    expect(flipName("front_leg", 2)).toBe("back_leg");
    expect(flipName("tail", 0)).toBeUndefined();
  });

  test("a rotated cube is mirrored like Cube.flip: from/to/origin about the plane, other axes' rotation negated", () => {
    const doc = model([{ op: "add_cube", name: "arm_left", from: [2, 0, -1], to: [4, 3, 1], origin: [3, 0, 0], rotation: [10, 20, 30] }]);
    const { doc: out, results } = run(doc, { op: "mirror", targets: ["arm_left"] });
    const copy = cubeNamed(out, "arm_right");
    expect(copy.from).toEqual([-4, 0, -1]);
    expect(copy.to).toEqual([-2, 3, 1]);
    expect(copy.origin).toEqual([-3, 0, 0]);
    expect(copy.rotation).toEqual([10, -20, -30]);
    expect(copy.uuid).not.toBe(cubeNamed(out, "arm_left").uuid);
    expect(results[0]?.uuid).toBe(copy.uuid);
    // World geometry is the exact reflection of the source.
    const reflected = worldPoints(out, cubeNamed(out, "arm_left").uuid).map((p): Vec3 => [-p[0], p[1], p[2]]);
    expectSamePoints(worldPoints(out, copy.uuid), reflected);
  });

  test("per-face UVs swap east/west and flip U, and a 90° face flips V instead", () => {
    const doc = model([
      { op: "add_texture", name: "a", source: PNG, width: 16, height: 16 },
      { op: "add_texture", name: "b", source: PNG, width: 16, height: 16 },
      {
        op: "add_cube",
        name: "block",
        from: [0, 0, 0],
        to: [2, 3, 4],
        faces: { east: { uv: [0, 0, 4, 3], texture: "a" }, west: { uv: [4, 0, 8, 3], texture: "b" }, north: { uv: [1, 2, 3, 5], rotation: 90 }, up: { uv: [0, 8, 2, 12] } },
      },
    ]);
    const copy = cubeNamed(run(doc, { op: "mirror", targets: ["block"] }).doc, "block_mirror");
    expect(copy.faces.east).toMatchObject({ uv: [8, 0, 4, 3], texture: 1 });
    expect(copy.faces.west).toMatchObject({ uv: [4, 0, 0, 3], texture: 0 });
    expect(copy.faces.north?.uv).toEqual([1, 5, 3, 2]);
    expect(copy.faces.up?.uv).toEqual([2, 8, 0, 12]);
    const kept = cubeNamed(run(doc, { op: "mirror", targets: ["block"], uv: "copy" }).doc, "block_mirror");
    expect(kept.faces).toEqual(cubeNamed(doc, "block").faces);
  });

  test("y and z mirrors swap up/down and south/north", () => {
    const doc = model([{ op: "add_cube", name: "c", from: [0, 1, 2], to: [1, 3, 5], faces: { up: { uv: [0, 0, 1, 3] }, down: { uv: [2, 0, 3, 3] }, south: { uv: [0, 4, 1, 6] } } }]);
    const y = cubeNamed(run(doc, { op: "mirror", targets: ["c"], axis: "y" }).doc, "c_mirror");
    expect([y.from, y.to]).toEqual([[0, -3, 2], [1, -1, 5]]);
    expect(y.faces.up?.uv).toEqual([2, 3, 3, 0]);
    expect(y.faces.south?.uv).toEqual([0, 6, 1, 4]);
    const z = cubeNamed(run(doc, { op: "mirror", targets: ["c"], axis: "z", plane: 1 }).doc, "c_mirror");
    expect([z.from, z.to]).toEqual([[0, 1, -3], [1, 3, 0]]);
    expect(z.faces.north?.uv).toEqual([1, 4, 0, 6]);
  });

  test("box UV on x toggles mirror_uv and recomputes the layout", () => {
    const doc = model([{ op: "add_cube", name: "leg_l", from: [1, 0, -1], to: [3, 6, 1], uv_offset: [0, 16] }], "bedrock", true);
    const copy = cubeNamed(run(doc, { op: "mirror", targets: ["leg_l"] }).doc, "leg_r");
    expect(copy.mirror_uv).toBe(true);
    const layout = computeBoxUv(boxUvSize(copy.from, copy.to), [0, 16], true);
    expect(copy.faces.east?.uv).toEqual(layout.east);
    expect(copy.faces.up?.uv).toEqual(layout.up);
  });

  test("a group subtree is mirrored recursively with fresh UUIDs, beside its source", () => {
    const doc = model([
      { op: "add_group", name: "body", origin: [0, 0, 0] },
      { op: "add_group", name: "leg_left", origin: [3, 6, 0], rotation: [0, 15, 10], parent: "body" },
      { op: "add_cube", name: "thigh_left", from: [2, 2, -1], to: [4, 6, 1], parent: "leg_left" },
      { op: "add_group", name: "foot_left", origin: [3, 2, 0], rotation: [20, 0, 0], parent: "leg_left" },
      { op: "add_cube", name: "toe_left", from: [2, 0, -2], to: [4, 2, 1], parent: "foot_left" },
    ]);
    const { doc: out, results } = run(doc, { op: "mirror", targets: ["leg_left"] });
    const leg = groupNamed(out, "leg_right");
    expect(leg.origin).toEqual([-3, 6, 0]);
    expect(leg.rotation).toEqual([0, -15, -10]);
    expect(groupNamed(out, "foot_right").rotation).toEqual([20, 0, 0]);
    const body = out.outliner[0];
    expect(typeof body === "object" && body.children.map((child) => (typeof child === "string" ? child : child.uuid))).toEqual([groupNamed(out, "leg_left").uuid, leg.uuid]);
    expect(new Set([...out.groups, ...out.elements].map((node) => node.uuid)).size).toBe(out.groups.length + out.elements.length);
    for (const [source, copy] of [["thigh_left", "thigh_right"], ["toe_left", "toe_right"]] as const) {
      const reflected = worldPoints(out, cubeNamed(out, source).uuid).map((p): Vec3 => [-p[0], p[1], p[2]]);
      expectSamePoints(worldPoints(out, cubeNamed(out, copy).uuid), reflected);
    }
    expect(results[0]?.detail).toContain("leg_left -> leg_right (4 nodes)");
  });

  test("meshes negate vertices and invert faces so normals stay outward", () => {
    const doc = model([{ op: "add_mesh_primitive", shape: "cone", name: "horn_l", origin: [5, 2, 1], rotation: [0, 0, 25], sides: 6 }]);
    const out = run(doc, { op: "mirror", targets: ["horn_l"] }).doc;
    const source = meshNamed(out, "horn_l");
    const copy = meshNamed(out, "horn_r");
    expect(copy.origin).toEqual([-5, 2, 1]);
    expect(copy.rotation).toEqual([0, 0, -25]);
    Object.entries(source.vertices).forEach(([key, v]) => expect(copy.vertices[key]).toEqual([-v[0] || 0, v[1], v[2]]));
    const sourceLookup = lookupIn({ vertices: source.vertices, faces: source.faces });
    const copyLookup = lookupIn({ vertices: copy.vertices, faces: copy.faces });
    Object.entries(source.faces).forEach(([key, face]) => {
      const n = faceNormal(sourceLookup, face);
      const mirrored = copy.faces[key];
      if (!mirrored) throw new Error("missing face");
      expectClose(faceNormal(copyLookup, mirrored), [-n[0], n[1], n[2]]);
    });
    expect(signedVolume(copy)).toBeCloseTo(signedVolume(source), 4);
    expect(signedVolume(copy)).toBeGreaterThan(0);
  });

  test("java_block mirrors about the block center by default and keeps the format valid", () => {
    const doc = model([{ op: "add_cube", name: "post", from: [1, 0, 0], to: [3, 2, 2], rotation: [0, 22.5, 0] }], "java_block");
    const out = run(doc, { op: "mirror", targets: ["post"] }).doc;
    const copy = cubeNamed(out, "post_mirror");
    expect([copy.from, copy.to, copy.rotation]).toEqual([[13, 0, 0], [15, 2, 2], [0, -22.5, 0]]);
    expect(() => enforceFormat(doc, out)).not.toThrow();
  });

  test("locators mirror position and rotation", () => {
    const doc = model([{ op: "add_locator", name: "hand_left", position: [6, 10, 2], rotation: [5, 10, 15] }]);
    const copy = run(doc, { op: "mirror", targets: ["hand_left"] }).doc.elements.find((element) => element.name === "hand_right");
    expect(copy).toMatchObject({ type: "locator", position: [-6, 10, 2], rotation: [5, -10, -15] });
  });

  test("rename templates, parent override, collisions and refusals", () => {
    const doc = model([
      { op: "add_group", name: "rig" },
      { op: "add_group", name: "wing", origin: [4, 0, 0] },
      { op: "add_cube", name: "feather", from: [4, 0, 0], to: [8, 1, 1], parent: "wing" },
      { op: "add_group", name: "wing_mirror" },
    ]);
    const templated = run(doc, { op: "mirror", targets: ["wing"], rename: "{name}_copy", parent: "rig" }).doc;
    expect(groupNamed(templated, "wing_copy")).toBeDefined();
    expect(cubeNamed(templated, "feather_copy")).toBeDefined();
    const rig = templated.outliner.find((node) => typeof node === "object" && node.uuid === groupNamed(templated, "rig").uuid);
    expect(typeof rig === "object" && rig.children.length).toBe(1);
    const literal = run(doc, { op: "mirror", targets: ["wing"], rename: "wing_b", parent: null }).doc;
    expect(groupNamed(literal, "wing_b")).toBeDefined();
    expect(cubeNamed(literal, "feather_mirror")).toBeDefined();
    const collided = run(doc, { op: "mirror", targets: ["wing"] }).doc;
    expect(groupNamed(collided, "wing_mirror_2").origin).toEqual([-4, 0, 0]);
    expect(() => run(doc, { op: "mirror", targets: ["wing", "rig"], rename: "solo" })).toThrow("names one copy");
    expect(() => run(doc, { op: "mirror", targets: ["wing", "feather"] })).toThrow("is inside wing");
    expect(() => run(doc, { op: "mirror", targets: ["nope"] })).toThrow("No group or element");
  });
});

// ---------------------------------------------------------------------------
// duplicate
// ---------------------------------------------------------------------------

describe("duplicate", () => {
  test("a linear array offsets each copy by offset × i", () => {
    const doc = model([{ op: "add_cube", name: "slat", from: [0, 0, 0], to: [2, 1, 8] }]);
    const out = run(doc, { op: "duplicate", target: "slat", count: 3, offset: [4, 0, 0] }).doc;
    expect([1, 2, 3].map((i) => cubeNamed(out, `slat_${i}`).from)).toEqual([[4, 0, 0], [8, 0, 0], [12, 0, 0]]);
    expect(out.elements).toHaveLength(4);
  });

  test("full_circle makes an exact 8-fold ring with single-axis rotations", () => {
    const doc = model([{ op: "add_cube", name: "rib", from: [4, 0, -1], to: [6, 8, 1], origin: [5, 0, 0] }]);
    const { doc: out, results } = run(doc, { op: "duplicate", target: "rib", count: 7, rotate: { axis: "y", full_circle: true } });
    const source = worldPoints(out, cubeNamed(out, "rib").uuid);
    const angles = [1, 2, 3, 4, 5, 6, 7].map((i) => {
      const copy = cubeNamed(out, `rib_${i}`);
      expect(copy.rotation?.[0]).toBe(0);
      expect(copy.rotation?.[2]).toBe(0);
      const rotated = source.map((p) => apply(aboutPivot([0, 0, 0], [0, 45 * i, 0]), p));
      expectSamePoints(worldPoints(out, copy.uuid), rotated);
      return copy.rotation?.[1];
    });
    expect(angles).toEqual([45, 90, 135, 180, -135, -90, -45]);
    expect(results[0]?.detail).toContain("45° steps about y");
  });

  test("group copies turn as a whole in bone formats (exact under nested rotations)", () => {
    const doc = model([
      { op: "add_group", name: "petal", origin: [2, 0, 0], rotation: [0, 0, 20] },
      { op: "add_cube", name: "blade", from: [2, 0, -1], to: [7, 1, 1], parent: "petal" },
      { op: "add_group", name: "tip", origin: [7, 0, 0], rotation: [0, 30, 0], parent: "petal" },
      { op: "add_cube", name: "point", from: [7, 0, -0.5], to: [9, 1, 0.5], parent: "tip" },
    ]);
    const out = run(doc, { op: "duplicate", target: "petal", count: 3, rotate: { axis: "y", step_deg: 90, pivot: [0, 0, 0] }, name: "petal{i}" }).doc;
    [1, 2, 3].forEach((i) => {
      const turn = aboutPivot([0, 0, 0], [0, 90 * i, 0]);
      expectClose([...eulerZYX(groupNamed(out, `petal${i}`).rotation)], [...mulMat3(eulerZYX([0, 90 * i, 0]), eulerZYX([0, 0, 20]))]);
      for (const name of ["blade", "point"]) {
        const expected = worldPoints(out, cubeNamed(out, name).uuid).map((p) => apply(turn, p));
        expectSamePoints(worldPoints(out, cubeNamed(out, `${name}_${i}`).uuid), expected);
      }
      expect(groupNamed(out, `tip_${i}`).rotation).toEqual([0, 30, 0]);
    });
  });

  test("java_block groups do not rotate: each element turns about its own pivot", () => {
    const doc = model([
      { op: "add_group", name: "arm", origin: [8, 8, 8] },
      { op: "add_cube", name: "bar", from: [8, 7, 7], to: [14, 9, 9], origin: [8, 8, 8], parent: "arm" },
    ], "java_block");
    const out = run(doc, { op: "duplicate", target: "arm", count: 1, rotate: { axis: "y", step_deg: 22.5 } }).doc;
    expect(groupNamed(out, "arm_1").rotation).toEqual([0, 0, 0]);
    const bar = cubeNamed(out, "bar_1");
    expect(bar.rotation).toEqual([0, 22.5, 0]);
    expectSamePoints(worldPoints(out, bar.uuid), worldPoints(out, cubeNamed(out, "bar").uuid).map((p) => apply(aboutPivot([8, 8, 8], [0, 22.5, 0]), p)));
    expect(() => enforceFormat(doc, out)).not.toThrow();
  });

  test("scale_step compounds about the target's pivot; meshes scale vertices", () => {
    const doc = model([
      { op: "add_cube", name: "ring", from: [-4, 0, -4], to: [4, 2, 4], origin: [0, 0, 0] },
      { op: "add_mesh_primitive", shape: "cuboid", name: "box", origin: [0, 0, 0] },
    ]);
    const out = run(doc, { op: "duplicate", target: "ring", count: 2, offset: [0, 2, 0], scale_step: [0.5, 1, 0.5] }, { op: "duplicate", target: "box", count: 1, scale_step: [2, 2, 2] }).doc;
    expect([cubeNamed(out, "ring_1").from, cubeNamed(out, "ring_1").to]).toEqual([[-2, 2, -2], [2, 4, 2]]);
    expect([cubeNamed(out, "ring_2").from, cubeNamed(out, "ring_2").to]).toEqual([[-1, 4, -1], [1, 6, 1]]);
    const big = meshNamed(out, "box_1");
    Object.entries(meshNamed(out, "box").vertices).forEach(([key, v]) => expect(big.vertices[key]).toEqual([v[0] * 2, v[1] * 2, v[2] * 2]));
  });

  test("a rotation that is not a single-axis sum is decomposed exactly", () => {
    expectClose(eulerFromMatrix(eulerZYX([10, 20, 30])), [10, 20, 30]);
    const doc = model([{ op: "add_cube", name: "fin", from: [2, 0, 0], to: [4, 1, 1], rotation: [0, 0, 30] }]);
    const copy = cubeNamed(run(doc, { op: "duplicate", target: "fin", count: 1, rotate: { axis: "y", step_deg: 60 } }).doc, "fin_1");
    const expected = mulMat3(eulerZYX([0, 60, 0]), eulerZYX([0, 0, 30]));
    expectClose([...eulerZYX(copy.rotation ?? [0, 0, 0])], [...expected]);
  });

  test("names, nested renames and refusals", () => {
    const doc = model([
      { op: "add_group", name: "leg", origin: [0, 0, 0] },
      { op: "add_cube", name: "shin", from: [0, 0, 0], to: [1, 4, 1], parent: "leg" },
      { op: "add_group", name: "spike_1" },
    ]);
    const { doc: out, results } = run(doc, { op: "duplicate", target: "leg", count: 2, name: "spike" });
    expect(groupNamed(out, "spike_1_2")).toBeDefined();
    expect(groupNamed(out, "spike_2")).toBeDefined();
    expect(cubeNamed(out, "shin_2")).toBeDefined();
    expect(results[0]?.detail).toContain("copies overlap the source");
    expect(() => run(doc, { op: "duplicate", target: "leg", count: 2, rotate: { axis: "y", step_deg: 10, full_circle: true } })).toThrow("not both");
    expect(() => run(doc, { op: "duplicate", target: "leg", count: 2, rotate: { axis: "y" } })).toThrow("step_deg");
    expect(() => run(doc, { op: "duplicate", target: "leg", count: 2, scale_step: [1, 0, 1] })).toThrow("greater than 0");
    expect(() => run(doc, { op: "duplicate", target: "leg", count: 65 })).toThrow();
  });
});

// ---------------------------------------------------------------------------
// attach
// ---------------------------------------------------------------------------

describe("attach", () => {
  const scene = (): IBBModel => model([
    { op: "add_cube", name: "body", from: [-4, 0, -4], to: [4, 8, 4] },
    { op: "add_cube", name: "hat", from: [10, 10, 10], to: [12, 12, 12] },
  ]);

  test.each([
    ["top", [-1, 8, -1], [1, 10, 1]],
    ["bottom", [-1, -2, -1], [1, 0, 1]],
    ["north", [-1, 3, -6], [1, 5, -4]],
    ["south", [-1, 3, 4], [1, 5, 6]],
    ["east", [4, 3, -1], [6, 5, 1]],
    ["west", [-6, 3, -1], [-4, 5, 1]],
  ] as const)("lands flush and centered on %s", (side, from, to) => {
    const hat = cubeNamed(run(scene(), { op: "attach", target: "hat", to: "body", side }).doc, "hat");
    expect([hat.from, hat.to]).toEqual([[...from], [...to]]);
  });

  test("align, gap and seat", () => {
    const aligned = cubeNamed(run(scene(), { op: "attach", target: "hat", to: "body", side: "top", align: [1, -1] }).doc, "hat");
    expect([aligned.from, aligned.to]).toEqual([[2, 8, -4], [4, 10, -2]]);
    const gapped = cubeNamed(run(scene(), { op: "attach", target: "hat", to: "body", side: "east", gap: 1 }).doc, "hat");
    expect(gapped.from[0]).toBe(5);
    const seated = cubeNamed(run(scene(), { op: "attach", target: "hat", to: "body", side: "top", seat: 0.5 }).doc, "hat");
    expect(seated.from[1]).toBe(7.5);
  });

  test("a group target moves rigidly, and auto_pivot puts its pivot at the contact center without moving geometry", () => {
    const doc = model([
      { op: "add_cube", name: "torso", from: [-4, 6, -2], to: [4, 14, 2] },
      { op: "add_group", name: "arm", origin: [20, 20, 20], rotation: [0, 0, 30] },
      { op: "add_cube", name: "upper", from: [20, 14, 19], to: [22, 20, 21], parent: "arm" },
    ]);
    const moved = run(doc, { op: "attach", target: "arm", to: "torso", side: "east" }).doc;
    const box = worldBox(moved, cubeNamed(moved, "upper").uuid);
    expect(box.min[0]).toBeCloseTo(4, 5);
    expect((box.min[1] + box.max[1]) / 2).toBeCloseTo(10, 5);
    const pivoted = run(doc, { op: "attach", target: "arm", to: "torso", side: "east", seat: 1, auto_pivot: true }).doc;
    const arm = groupNamed(pivoted, "arm");
    expect(arm.origin[0]).toBeCloseTo(3.5, 5);
    expect(arm.origin[1]).toBeCloseTo(10, 5);
    const after = worldBox(pivoted, cubeNamed(pivoted, "upper").uuid);
    expect(after.min[0]).toBeCloseTo(3, 5);
    expect((after.min[1] + after.max[1]) / 2).toBeCloseTo(10, 5);
  });

  test("under a rotated parent the move is converted into the parent's frame", () => {
    const doc = model([
      { op: "add_cube", name: "base", from: [-8, 0, -8], to: [8, 4, 8] },
      { op: "add_group", name: "tilted", origin: [0, 0, 0], rotation: [0, 0, 90] },
      { op: "add_cube", name: "lamp", from: [10, 10, 0], to: [12, 13, 2], parent: "tilted" },
    ]);
    const out = run(doc, { op: "attach", target: "lamp", to: "base", side: "top", align: [-1, 1] }).doc;
    const box = worldBox(out, cubeNamed(out, "lamp").uuid);
    expectClose([box.min[0], box.min[1], box.max[2]], [-8, 4, 8]);
  });

  test("a host that contains the target ignores the target's own geometry; refusals", () => {
    const doc = model([
      { op: "add_group", name: "body" },
      { op: "add_cube", name: "trunk", from: [-2, 0, -2], to: [2, 10, 2], parent: "body" },
      { op: "add_cube", name: "cap", from: [-1, 30, -1], to: [1, 31, 1], parent: "body" },
      { op: "add_group", name: "empty" },
    ]);
    expect(cubeNamed(run(doc, { op: "attach", target: "cap", to: "body", side: "top" }).doc, "cap").from[1]).toBe(10);
    expect(() => run(doc, { op: "attach", target: "cap", to: "cap", side: "top" })).toThrow("same node");
    expect(() => run(doc, { op: "attach", target: "body", to: "trunk", side: "top" })).toThrow("inside body");
    expect(() => run(doc, { op: "attach", target: "cap", to: "empty", side: "top" })).toThrow("no cube or mesh");
  });
});

// ---------------------------------------------------------------------------
// auto_pivot
// ---------------------------------------------------------------------------

describe("auto_pivot", () => {
  test("joint finds the hip where each leg meets the body", () => {
    const creature = creatureModel();
    const scrambled = applyOperations(creature, operationSchema.array().parse(["leg_front_l", "leg_back_r"].map((name) => ({ op: "update_node", target: name, origin: [0, 0, 0] })))).doc;
    const { doc: out, results } = run(scrambled, { op: "auto_pivot", targets: ["leg_front_l", "leg_back_r"], rule: "joint" });
    expect(groupNamed(out, "leg_front_l").origin).toEqual([3, 6, -4]);
    expect(groupNamed(out, "leg_back_r").origin).toEqual([-3, 6, 4]);
    expect(results[0]?.detail).toContain("(joint)");
  });

  test("bounds rules, parent rule and fallbacks", () => {
    const doc = model([
      { op: "add_group", name: "root" },
      { op: "add_cube", name: "block", from: [0, 2, 0], to: [4, 6, 2], parent: "root" },
      { op: "add_group", name: "free_bone", origin: [1, 1, 1] },
      { op: "add_cube", name: "lone", from: [0, 0, 0], to: [2, 2, 2], parent: "free_bone" },
    ]);
    expect(cubeNamed(run(doc, { op: "auto_pivot", targets: ["block"], rule: "center" }).doc, "block").origin).toEqual([2, 4, 1]);
    expect(cubeNamed(run(doc, { op: "auto_pivot", targets: ["block"], rule: "bottom_center" }).doc, "block").origin).toEqual([2, 2, 1]);
    expect(cubeNamed(run(doc, { op: "auto_pivot", targets: ["block"], rule: "top_center" }).doc, "block").origin).toEqual([2, 6, 1]);
    expect(cubeNamed(run(doc, { op: "auto_pivot", targets: ["lone"], rule: "parent" }).doc, "lone").origin).toEqual([1, 1, 1]);
    expect(detail(doc, { op: "auto_pivot", targets: ["root"], rule: "joint" })).toContain("center (no parent group)");
    const nested = model([{ op: "add_group", name: "hub" }, { op: "add_group", name: "spoke", parent: "hub" }, { op: "add_cube", name: "s", from: [0, 0, 0], to: [2, 4, 2], parent: "spoke" }]);
    const fallback = run(nested, { op: "auto_pivot", targets: ["spoke"], rule: "joint" });
    expect(groupNamed(fallback.doc, "spoke").origin).toEqual([1, 4, 1]);
    expect(fallback.results[0]?.detail).toContain("top_center (parent has no geometry)");
    expect(() => run(doc, { op: "auto_pivot", targets: ["root"], rule: "parent" })).toThrow("at the root");
  });

  test("re-pivoting rotated groups, cubes and meshes keeps their world geometry", () => {
    const doc = model([
      { op: "add_group", name: "g", origin: [1, 2, 3], rotation: [10, 30, -20] },
      { op: "add_cube", name: "c", from: [0, 0, 0], to: [3, 2, 1], origin: [0.5, 0.5, 0.5], rotation: [0, 45, 15], parent: "g" },
      { op: "add_mesh_primitive", shape: "pyramid", name: "m", origin: [2, 0, 0], rotation: [25, 0, 40], parent: "g" },
    ]);
    const before = [cubeNamed(doc, "c").uuid, meshNamed(doc, "m").uuid].map((uuid) => worldPoints(doc, uuid));
    const out = run(doc, { op: "auto_pivot", targets: ["g", "c", "m"], rule: "bottom_center" }).doc;
    [cubeNamed(out, "c").uuid, meshNamed(out, "m").uuid].forEach((uuid, i) => worldPoints(out, uuid).forEach((p, j) => expectClose(p, before[i]?.[j] ?? [], 4)));
    expect(groupNamed(out, "g").origin).not.toEqual([1, 2, 3]);
  });
});

// ---------------------------------------------------------------------------
// add_stack
// ---------------------------------------------------------------------------

describe("add_stack", () => {
  test("tiers stack without gaps; inset steps in from the previous tier", () => {
    const { doc, results } = run(model(), {
      op: "add_stack",
      name: "spire",
      base: [0, 0, 0],
      segments: [{ size: [8, 8], height: 2 }, { inset: 1, height: 2 }, { inset: 1, height: 3 }, { size: [1, 1], height: 6, name: "needle" }],
    });
    const tiers = ["spire_1", "spire_2", "spire_3", "needle"].map((name) => cubeNamed(doc, name));
    expect(tiers.map((cube) => [cube.from, cube.to])).toEqual([
      [[-4, 0, -4], [4, 2, 4]],
      [[-3, 2, -3], [3, 4, 3]],
      [[-2, 4, -2], [2, 7, 2]],
      [[-0.5, 7, -0.5], [0.5, 13, 0.5]],
    ]);
    const group = groupNamed(doc, "spire");
    expect(group.origin).toEqual([0, 0, 0]);
    expect(doc.outliner).toEqual([{ uuid: group.uuid, isOpen: false, children: tiers.map((cube) => cube.uuid) }]);
    expect(results[0]?.detail).toBe("4 tiers, y 0 to 13");
  });

  test("other axes, offsets, rotation and texture; no group", () => {
    const base = model([{ op: "add_texture", name: "stone", source: PNG, width: 16, height: 16 }, { op: "add_group", name: "wall" }]);
    const doc = run(base, {
      op: "add_stack",
      name: "beam",
      parent: "wall",
      axis: "x",
      base: [2, 5, 0],
      segments: [{ size: [4, 2], height: 3, offset: [1, 0] }, { size: [2, 2], height: 1, rotation: 45 }],
      texture: "stone",
      group: false,
    }).doc;
    const [a, b] = [cubeNamed(doc, "beam_1"), cubeNamed(doc, "beam_2")];
    expect([a.from, a.to]).toEqual([[2, 4, -1], [5, 8, 1]]);
    expect([b.from, b.to, b.rotation, b.origin]).toEqual([[5, 4, -1], [6, 6, 1], [45, 0, 0], [5, 5, 0]]);
    expect(Object.values(a.faces).every((face) => face.texture === 0)).toBe(true);
    expect(doc.groups.map((group) => group.name)).toEqual(["wall"]);
  });

  test("box UV formats get box layouts; refusals", () => {
    const doc = run(model([], "bedrock", true), { op: "add_stack", name: "s", base: [0, 0, 0], segments: [{ size: [4, 2], height: 3 }] }).doc;
    const cube = cubeNamed(doc, "s_1");
    expect(cube.faces.north?.uv).toEqual(computeBoxUv(boxUvSize(cube.from, cube.to), [0, 0], false).north);
    expect(() => run(model(), { op: "add_stack", name: "s", base: [0, 0, 0], segments: [{ height: 3 }] })).toThrow("first segment needs a size");
    expect(() => run(model(), { op: "add_stack", name: "s", base: [0, 0, 0], segments: [{ size: [2, 2], height: 1, inset: 1 }] })).toThrow("leaves no footprint");
  });
});

// ---------------------------------------------------------------------------
// add_profile
// ---------------------------------------------------------------------------

describe("add_profile", () => {
  test("mesh lathe is a closed, outward-facing manifold with flat sides at the radius", () => {
    const { doc, results } = run(model(), { op: "add_profile", name: "vase", profile: [[4, 0], [6, 4], [3, 10], [4, 12]], sides: 8 });
    const vase = meshNamed(doc, "vase");
    expect(results[0]?.detail).toBe("mesh: 34 vertices, 40 faces");
    expectClosedManifold(vase);
    expect(signedVolume(vase)).toBeGreaterThan(0);
    const lookup = lookupIn({ vertices: vase.vertices, faces: vase.faces });
    Object.values(vase.faces).forEach((face) => {
      const center = faceCenter(lookup, face);
      const normal = faceNormal(lookup, face);
      const radial: Vec3 = [center[0], 0, center[2]];
      const isCap = Math.abs(normal[1]) > 0.999;
      if (!isCap) expect(dot(normal, radial)).toBeGreaterThan(0);
      if (isCap) expect(Math.sign(normal[1])).toBe(center[1] > 6 ? 1 : -1);
    });
    const firstRing = Object.values(vase.vertices).filter((v) => v[1] === 0 && (v[0] !== 0 || v[2] !== 0));
    expect(Math.max(...firstRing.map((v) => v[0]))).toBeCloseTo(4, 5);
    expect(Math.max(...firstRing.map((v) => Math.hypot(v[0], v[2])))).toBeCloseTo(4 / Math.cos(Math.PI / 8), 5);
    expect(Object.values(vase.faces).every((face) => face.vertices.every((key) => face.uv[key] !== undefined))).toBe(true);
  });

  test("radius 0 closes to a pole; sides 4 gives flat sides exactly at the radius", () => {
    const capsule = meshNamed(run(model(), { op: "add_profile", name: "p", profile: [[0, 0], [3, 1], [3, 5], [0, 6]], sides: 6 }).doc, "p");
    expectClosedManifold(capsule);
    expect(signedVolume(capsule)).toBeGreaterThan(0);
    expect(Object.values(capsule.faces).filter((face) => face.vertices.length === 3)).toHaveLength(12);
    const box = meshNamed(run(model(), { op: "add_profile", name: "b", profile: [[2, 0], [2, 4]], sides: 4 }).doc, "b");
    expect(new Set(Object.values(box.vertices).map((v) => Math.abs(v[0])))).toEqual(new Set([2]));
    expectClosedManifold(box);
  });

  test("an inner wall faces the cavity (a cup)", () => {
    const cup = meshNamed(run(model(), { op: "add_profile", name: "cup", profile: [[0, 0], [4, 0], [4, 6], [3, 6], [3, 1], [0, 1]], sides: 12 }).doc, "cup");
    expectClosedManifold(cup);
    expect(signedVolume(cup)).toBeGreaterThan(0);
    const lookup = lookupIn({ vertices: cup.vertices, faces: cup.faces });
    const inner = Object.values(cup.faces).filter((face) => face.vertices.every((key) => {
      const v = cup.vertices[key] ?? [0, 0, 0];
      return Math.hypot(v[0], v[2]) < 3.5 && v[1] >= 1;
    }) && Math.abs(faceNormal(lookup, face)[1]) < 0.5);
    expect(inner.length).toBe(12);
    inner.forEach((face) => {
      const center = faceCenter(lookup, face);
      expect(dot(faceNormal(lookup, face), [center[0], 0, center[2]])).toBeLessThan(0);
    });
  });

  test("cubes mode (default outside free) builds non-overlapping stepped slabs per tier", () => {
    const { doc, results } = run(model([], "bedrock", true), { op: "add_profile", name: "pillar", profile: [[4, 0], [4, 4], [2, 4], [2, 10]], sides: 8 });
    expect(results[0]?.detail).toBe("cubes: 2 tier(s), 6 cube(s)");
    const cubes = doc.elements.filter(isCube);
    const central = cubeNamed(doc, "pillar_1_1");
    expect(central.from[0]).toBeCloseTo(-4, 5);
    expect(central.to[1]).toBe(4);
    const volume = (a: ICube, b: ICube): number => [0, 1, 2].reduce((v, axis) => v * Math.max(0, Math.min(a.to[axis] ?? 0, b.to[axis] ?? 0) - Math.max(a.from[axis] ?? 0, b.from[axis] ?? 0)), 1);
    cubes.forEach((a, i) => cubes.slice(i + 1).forEach((b) => expect(volume(a, b)).toBeCloseTo(0, 6)));
    expect(groupNamed(doc, "pillar").origin).toEqual([0, 0, 0]);
  });

  test("java_block centers on the block; format limits and bad profiles are refused", () => {
    const doc = run(model([], "java_block"), { op: "add_profile", name: "post", profile: [[2, 0], [2, 16]], sides: 4 }).doc;
    expect([cubeNamed(doc, "post_1").from, cubeNamed(doc, "post_1").to]).toEqual([[6, 0, 6], [10, 16, 10]]);
    expect(() => enforceFormat(model([], "java_block"), doc)).not.toThrow();
    expect(() => run(model([], "bedrock"), { op: "add_profile", name: "v", profile: [[1, 0], [1, 2]], mode: "mesh" })).toThrow("cannot hold meshes");
    expect(() => run(model([], "bedrock"), { op: "add_profile", name: "v", profile: [[1, 2], [1, 0]] })).toThrow("goes down");
    expect(() => run(model(), { op: "add_profile", name: "v", profile: [[1, 0], [1, 0]] })).toThrow("are the same");
    expect(() => run(model(), { op: "add_profile", name: "v", profile: [[-1, 0], [1, 2]] })).toThrow("0 or more");
    expect(() => run(model(), { op: "add_profile", name: "v", profile: [[0, 0], [0, 2]] })).toThrow("give the shape some width");
  });
});

// ---------------------------------------------------------------------------
// add_sweep
// ---------------------------------------------------------------------------

describe("add_sweep", () => {
  test("parallel transport keeps the cross-section from twisting on a planar bend", () => {
    const frames = bishopFrames([[0, 0, 0], [0, 4, 0], [2, 8, 0], [6, 10, 0], [10, 10, 0]]);
    frames.forEach((frame) => {
      expectClose(frame.binormal, [0, 0, -1]);
      expect(Math.abs(dot(frame.normal, frame.tangent))).toBeLessThan(1e-9);
    });
  });

  test("a tapered horn is a closed outward manifold ending in a tip", () => {
    const path: Vec3[] = [[0, 0, 0], [0, 4, 0], [2, 8, 1], [5, 10, 2]];
    const { doc } = run(model(), { op: "add_sweep", name: "horn", path, radius: [2, 1.5, 1, 0], sides: 6, parent: undefined });
    const horn = meshNamed(doc, "horn");
    expect(horn.origin).toEqual([0, 0, 0]);
    expectClosedManifold(horn);
    expect(signedVolume(horn)).toBeGreaterThan(0);
    const tip = Object.values(horn.vertices).filter((v) => v[0] === 5 && v[1] === 10 && v[2] === 2);
    expect(tip).toHaveLength(1);
  });

  test("a straight square tube with 4 sides uses single-face caps", () => {
    const tube = meshNamed(run(model(), { op: "add_sweep", name: "pipe", path: [[1, 1, 0], [1, 1, 10]], radius: 2, sides: 4 }).doc, "pipe");
    expect(Object.keys(tube.vertices)).toHaveLength(8);
    expect(Object.keys(tube.faces)).toHaveLength(6);
    expectClosedManifold(tube);
    expect(signedVolume(tube)).toBeCloseTo(4 * 4 * 10, 4);
    const open = meshNamed(run(model(), { op: "add_sweep", name: "sleeve", path: [[0, 0, 0], [0, 0, 5]], radius: 1, cap_ends: false }).doc, "sleeve");
    expect(Object.keys(open.faces)).toHaveLength(6);
  });

  test("cube_chain (default outside free) closes bend gaps; axis-aligned links need no rotation", () => {
    const doc = run(model([], "bedrock", true), { op: "add_sweep", name: "arm", path: [[0, 0, 0], [0, 6, 0], [0, 6, 6]], radius: 1 }).doc;
    const [first, second] = [cubeNamed(doc, "arm_1"), cubeNamed(doc, "arm_2")];
    expect([first.from, first.to, first.rotation]).toEqual([[-1, 0, -1], [1, 7, 1], undefined]);
    expect([second.from, second.to]).toEqual([[-1, 5, -1], [1, 7, 6]]);
    expect(groupNamed(doc, "arm").origin).toEqual([0, 0, 0]);
  });

  test("rig nests one bone per segment, pivoted at its joint, with links reaching the next joint", () => {
    const path: Vec3[] = [[0, 8, 0], [0, 6, 4], [3, 5, 8], [3, 5, 12]];
    const { doc, results } = run(model([], "geckolib_model", true), { op: "add_sweep", name: "tail", path, radius: [1.5, 1.2, 1, 0.6], rig: true });
    expect(results[0]?.detail).toBe("rigged cube_chain: tail_1 > tail_2 > tail_3");
    const [root] = doc.outliner;
    if (typeof root !== "object") throw new Error("expected a bone");
    expect(root.uuid).toBe(groupNamed(doc, "tail_1").uuid);
    const second = root.children[1];
    expect(typeof second === "object" && second.uuid).toBe(groupNamed(doc, "tail_2").uuid);
    path.slice(0, 3).forEach((joint, i) => expect(groupNamed(doc, `tail_${i + 1}`).origin).toEqual(joint));
    path.slice(1).forEach((end, i) => {
      const link = cubeNamed(doc, `tail_${i + 1}_cube`);
      const start = path[i] as Vec3;
      const reach = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
      const local: Vec3 = [start[0], start[1], start[2] + reach];
      expectClose(apply(aboutPivot(link.origin, link.rotation ?? [0, 0, 0]), local), end, 4);
    });
  });

  test("refusals", () => {
    expect(() => run(model(), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 1, 0]], radius: [1] })).toThrow("one per point");
    expect(() => run(model(), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 1, 0]], radius: 1, rig: true })).toThrow("cube_chain");
    expect(() => run(model([], "java_block"), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 1, 0]], radius: 1, rig: true })).toThrow("has no bones");
    expect(() => run(model(), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 0, 0]], radius: 1 })).toThrow("are the same");
    expect(() => run(model(), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 1, 0]], radius: 0 })).toThrow("some thickness");
    expect(() => run(model([], "bedrock"), { op: "add_sweep", name: "s", path: [[0, 0, 0], [0, 1, 0], [0, 2, 0]], radius: [1, 0, 0] })).toThrow("Segment 2");
  });
});

// ---------------------------------------------------------------------------
// Animation fixtures
// ---------------------------------------------------------------------------

const rig = (loop: "loop" | "once" = "loop", length = 1): IBBModel => model([
  { op: "add_group", name: "body" },
  { op: "add_group", name: "tail_1", parent: "body" },
  { op: "add_group", name: "tail_2", parent: "tail_1" },
  { op: "add_group", name: "tail_3", parent: "tail_2" },
  { op: "add_group", name: "leg_l" },
  { op: "add_group", name: "leg_r" },
  { op: "add_animation", name: "clip", length, loop },
]);

const keyed = (doc: IBBModel, bone: string, channel: string, keys: [number, [number | string, number | string, number | string], string?][]): IBBModel =>
  applyOperations(doc, operationSchema.array().parse(keys.map(([time, value, interpolation]) => ({ op: "set_keyframe", animation: "clip", bone, channel, time, value, interpolation: interpolation ?? "linear" })))).doc;

// ---------------------------------------------------------------------------
// set_keyframes
// ---------------------------------------------------------------------------

describe("set_keyframes", () => {
  test("ease_in_out writes CSS-equivalent bezier handles on both keys", () => {
    const { doc } = run(rig(), {
      op: "set_keyframes",
      animation: "clip",
      tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: [0, 0, 0], easing: "ease_in_out" }, { time: 1, value: [90, 0, 0] }] }],
    });
    const [a, b] = keysOf(doc, "clip", "leg_l", "rotation");
    if (!a || !b) throw new Error("missing keys");
    expect(a).toMatchObject({ interpolation: "bezier", bezier_right_time: [0.42, 0.42, 0.42], bezier_right_value: [0, 0, 0], bezier_linked: false });
    expect(b).toMatchObject({ interpolation: "bezier", bezier_left_time: [-0.42, -0.42, -0.42], bezier_left_value: [0, 0, 0] });
    expect(bezierValue(a, b, 0, 0.5)).toBeCloseTo(45, 4);
    expect(bezierValue(a, b, 0, 0.2)).toBeLessThan(18);
    expect(bezierValue(a, b, 0, 0.8)).toBeGreaterThan(72);
  });

  test.each(Object.keys(EASING_CURVES))("%s follows its cubic-bezier curve", (easing) => {
    const { doc } = run(rig(), {
      op: "set_keyframes",
      animation: "clip",
      tracks: [{ bone: "leg_l", channel: "position", keys: [{ time: 0.2, value: [0, 0, 0], easing }, { time: 0.6, value: [0, 8, 0] }] }],
    });
    const [a, b] = keysOf(doc, "clip", "leg_l", "position");
    if (!a || !b) throw new Error("missing keys");
    const [x1 = 0, y1 = 0, x2 = 0, y2 = 0] = EASING_CURVES[easing as keyof typeof EASING_CURVES];
    // Reference: the CSS curve solved directly in normalized space.
    const curve = (t: number, p1: number, p2: number): number => 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3;
    [0.1, 0.3, 0.5, 0.7, 0.9].forEach((alpha) => {
      let lo = 0;
      let hi = 1;
      for (let i = 0; i < 80; i++) {
        const mid = (lo + hi) / 2;
        if (curve(mid, x1, x2) < alpha) lo = mid;
        else hi = mid;
      }
      expect(bezierValue(a, b, 1, alpha)).toBeCloseTo(8 * curve(lo, y1, y2), 4);
    });
    if (easing === "overshoot") expect(Math.max(...[0.6, 0.7, 0.8].map((alpha) => bezierValue(a, b, 1, alpha)))).toBeGreaterThan(8);
  });

  test("neighbors keep straight motion: chord handles on the eased key's incoming side and on a converted linear key", () => {
    const start = keyed(rig(), "leg_l", "rotation", [[0, [0, 0, 0]], [2, [40, 0, 0]], [3, [10, 0, 0]]]);
    const { doc } = run(start, { op: "set_keyframes", animation: "clip", tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 1, value: [20, 0, 0], easing: "ease_in" }] }] });
    const [k0, k1, k2, k3] = keysOf(doc, "clip", "leg_l", "rotation");
    if (!k0 || !k1 || !k2 || !k3) throw new Error("missing keys");
    expect([k0.interpolation, k1.interpolation, k2.interpolation, k3.interpolation]).toEqual(["linear", "bezier", "bezier", "linear"]);
    expect(bezierValue(k0, k1, 0, 0.5)).toBeCloseTo(10, 4);
    expect(bezierValue(k2, k3, 0, 0.5)).toBeCloseTo(25, 4);
    expect(bezierValue(k1, k2, 0, 0.25)).toBeLessThan(25);
  });

  test("replaces keys at the same time, keeps other channels, takes explicit handles and Molang", () => {
    const start = keyed(rig(), "leg_l", "position", [[0, [0, 1, 0]]]);
    const withRotation = keyed(start, "leg_l", "rotation", [[0, [5, 0, 0]]]);
    const { doc } = run(withRotation, {
      op: "set_keyframes",
      animation: "clip",
      tracks: [
        { bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: ["math.sin(q.anim_time * 360) * 5", 0, 0], easing: "ease_out" }, { time: 0.5, value: [0, 30, 0], bezier_left_value: [0, -3, 0], interpolation: "bezier" }] },
        { bone: "tail_1", channel: "scale", keys: [{ time: 0, value: [1, 1, 1] }] },
      ],
    });
    const rotation = keysOf(doc, "clip", "leg_l", "rotation");
    expect(rotation).toHaveLength(2);
    expect(rotation[0]?.data_points[0]?.x).toBe("math.sin(q.anim_time * 360) * 5");
    expect(rotation[0]?.bezier_right_value).toEqual([0, 0, 0]);
    expect(rotation[1]?.bezier_left_value).toEqual([0, -3, 0]);
    expect(keysOf(doc, "clip", "leg_l", "position")).toHaveLength(1);
    expect(keysOf(doc, "clip", "tail_1", "scale")[0]?.interpolation).toBe("linear");
  });

  test("notes and refusals", () => {
    const stepped = keyed(rig(), "leg_l", "rotation", [[1, [10, 0, 0], "step"]]);
    expect(detail(stepped, { op: "set_keyframes", animation: "clip", tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: [0, 0, 0], easing: "snap" }, { time: 2, value: [0, 0, 0] }] }] })).toContain("is step");
    expect(detail(rig(), { op: "set_keyframes", animation: "clip", tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: [0, 0, 0], easing: "snap" }] }] })).toContain("no following key");
    const bad = (keys: unknown[]) => () => run(rig(), { op: "set_keyframes", animation: "clip", tracks: [{ bone: "leg_l", channel: "rotation", keys }] });
    expect(bad([{ time: 0, value: [0, 0, 0], easing: "ease_in", interpolation: "step" }])).toThrow("needs interpolation bezier");
    expect(bad([{ time: 0, value: [0, 0, 0], bezier_left_time: [-0.1, -0.1, -0.1] }])).toThrow("bezier handles need");
    expect(bad([{ time: 0, value: [0, 0, 0] }, { time: 0, value: [1, 0, 0] }])).toThrow("twice");
    expect(() => run(rig(), { op: "set_keyframes", animation: "nope", tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: [0, 0, 0] }] }] })).toThrow("No animation");
  });
});

// ---------------------------------------------------------------------------
// mirror_animation
// ---------------------------------------------------------------------------

describe("mirror_animation", () => {
  test("flips like Keyframe.flip(0): rotation y/z and position x negate, Molang included", () => {
    const start = keyed(keyed(keyed(rig(), "leg_l", "rotation", [[0, [30, 5, -10]], [1, [30, 5, -10]]]), "leg_l", "position", [[0.5, [2, 1, 3]]]), "leg_l", "scale", [[0, [1, 2, 1]]]);
    const withMolang = keyed(start, "leg_l", "rotation", [[0.5, ["math.sin(q.anim_time * 360) * 10", "q.anim_time * 20", 0]]]);
    const out = run(withMolang, { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r" }).doc;
    const rotation = keysOf(out, "clip", "leg_r", "rotation");
    expect(valuesOf(rotation[0])).toEqual([30, -5, 10]);
    expect(rotation[1]?.data_points[0]).toMatchObject({ x: "math.sin(q.anim_time * 360) * 10", y: "-q.anim_time * 20" });
    expect(valuesOf(keysOf(out, "clip", "leg_r", "position")[0])).toEqual([-2, 1, 3]);
    expect(valuesOf(keysOf(out, "clip", "leg_r", "scale")[0])).toEqual([1, 2, 1]);
    expect(keysOf(out, "clip", "leg_l", "rotation")).toHaveLength(3);
  });

  test("phase 0.5 alternates a walk cycle and keeps the seam closed", () => {
    const start = keyed(rig(), "leg_l", "rotation", [[0, [0, 0, 0]], [0.25, [30, 0, 0]], [0.5, [0, 0, 0]], [0.75, [-30, 0, 0]], [1, [0, 0, 0]]]);
    const keys = keysOf(run(start, { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r", phase_offset: 0.5 }).doc, "clip", "leg_r", "rotation");
    expect(keys.map((key) => [key.time, valuesOf(key)[0]])).toEqual([[0, 0], [0.25, -30], [0.5, 0], [0.75, 30], [1, 0]]);
  });

  test("an offset that lands between keys inserts sampled boundary keys at 0 and the end", () => {
    const start = keyed(rig(), "leg_l", "rotation", [[0, [0, 0, 0]], [0.5, [40, 0, 0]], [1, [0, 0, 0]]]);
    const { doc, results } = run(start, { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r", channels: ["rotation"], phase_offset: 0.25 });
    const keys = keysOf(doc, "clip", "leg_r", "rotation");
    expect(keys.map((key) => [key.time, valuesOf(key)[0]])).toEqual([[0, 20], [0.25, 0], [0.75, 40], [1, 20]]);
    expect(results[0]?.detail).toContain("offset 0.25s");
  });

  test("bezier value handles flip with their values; refusals", () => {
    const eased = run(rig(), { op: "set_keyframes", animation: "clip", tracks: [{ bone: "leg_l", channel: "rotation", keys: [{ time: 0, value: [0, 0, 0], easing: "overshoot" }, { time: 1, value: [10, 20, 30] }] }] }).doc;
    const [first] = keysOf(run(eased, { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r" }).doc, "clip", "leg_r", "rotation");
    const [source] = keysOf(eased, "clip", "leg_l", "rotation");
    const [sx = 0, sy = 0, sz = 0] = source?.bezier_right_value ?? [];
    expect(first?.bezier_right_value).toEqual([sx, -sy || 0, -sz || 0]);
    expect(() => run(rig(), { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_l" })).toThrow("same bone");
    expect(() => run(rig(), { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r" })).toThrow("has no rotation/position/scale keys");
    expect(() => run(keyed(rig("loop", 0), "leg_l", "rotation", [[0, [1, 0, 0]]]), { op: "mirror_animation", animation: "clip", from_bone: "leg_l", to_bone: "leg_r", phase_offset: 0.5 })).toThrow("length 0");
  });
});

// ---------------------------------------------------------------------------
// cycle_wave
// ---------------------------------------------------------------------------

describe("cycle_wave", () => {
  test("keys mode writes Catmull-Rom samples whose ends match", () => {
    const keys = keysOf(run(rig("loop", 2), { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "x", amplitude: 10 }).doc, "clip", "body", "rotation");
    expect(keys).toHaveLength(9);
    expect(keys.every((key) => key.interpolation === "catmullrom")).toBe(true);
    keys.forEach((key) => {
      expect(valuesOf(key)[0]).toBeCloseTo(10 * Math.sin(Math.PI * key.time), 4);
      expect(valuesOf(key).slice(1)).toEqual([0, 0]);
    });
    expect(valuesOf(keys[0])).toEqual(valuesOf(keys.at(-1)));
  });

  test("scale defaults to offset 1; phase 0.25 starts a sine at its peak; triangle and cosine shapes", () => {
    const scale = keysOf(run(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "scale", axis: "y", amplitude: 0.05, phase: 0.25 }).doc, "clip", "body", "scale");
    expect(valuesOf(scale[0])).toEqual([1, 1.05, 1]);
    const triangle = keysOf(run(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "position", axis: "y", amplitude: 2, wave: "triangle", samples: 4 }).doc, "clip", "body", "position");
    expect(triangle.map((key) => valuesOf(key)[1])).toEqual([0, 2, 0, -2, 0]);
    const cosine = keysOf(run(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "position", axis: "z", amplitude: 1, offset: -1, wave: "cosine", cycles: 2, samples: 2 }).doc, "clip", "body", "position");
    expect(cosine.map((key) => valuesOf(key)[2])).toEqual([0, -2, 0, -2, 0]);
  });

  test("molang mode matches the sampled wave for every shape", () => {
    (["sine", "cosine", "triangle"] as const).forEach((wave) => {
      const base = { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "z", amplitude: 12, offset: 3, cycles: 2, phase: 0.1, wave, samples: 16 };
      const sampled = keysOf(run(rig("loop", 1.5), base).doc, "clip", "body", "rotation");
      const [single] = keysOf(run(rig("loop", 1.5), { ...base, as: "molang" }).doc, "clip", "body", "rotation");
      const expression = single?.data_points[0]?.z;
      expect(typeof expression).toBe("string");
      sampled.forEach((key) => expect(evaluateMolang(expression, { animTime: key.time })).toBeCloseTo(valuesOf(key)[2] ?? Number.NaN, 3));
    });
  });

  test("waves on different axes combine, in keys and molang modes", () => {
    const keys = run(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "x", amplitude: 10 }, { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "y", amplitude: 5, phase: 0.25 }).doc;
    const combined = keysOf(keys, "clip", "body", "rotation");
    expect(valuesOf(combined[2])[0]).toBeCloseTo(10, 4);
    expect(valuesOf(combined[2])[1]).toBeCloseTo(0, 4);
    expect(valuesOf(combined[0])[1]).toBeCloseTo(5, 4);
    const molang = run(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "x", amplitude: 10, as: "molang" }, { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "y", amplitude: 5, as: "molang" }).doc;
    const [only, ...rest] = keysOf(molang, "clip", "body", "rotation");
    expect(rest).toHaveLength(0);
    expect(only?.data_points[0]).toMatchObject({ x: "math.sin(q.anim_time * 360) * 10", y: "math.sin(q.anim_time * 360) * 5", z: "0" });
  });

  test("notes and refusals", () => {
    expect(detail(rig(), { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "x", amplitude: 10, cycles: 1.5 })).toContain("do not loop seamlessly");
    expect(() => run(rig("loop", 0), { op: "cycle_wave", animation: "clip", bone: "body", channel: "rotation", axis: "x", amplitude: 10 })).toThrow("length 0");
    expect(() => run(rig(), { op: "cycle_wave", animation: "clip", bone: "ghost", channel: "rotation", axis: "x", amplitude: 10 })).toThrow("No group");
  });
});

// ---------------------------------------------------------------------------
// follow_through
// ---------------------------------------------------------------------------

describe("follow_through", () => {
  test("each link lags by delay × n and scales by falloff^n, wrapped in a loop", () => {
    const start = keyed(rig(), "tail_1", "rotation", [[0, [0, 0, 0]], [0.5, [0, 30, 0]], [1, [0, 0, 0]]]);
    const { doc, results } = run(start, { op: "follow_through", animation: "clip", chain: ["tail_1", "tail_2", "tail_3"], delay: 0.1, falloff: 0.5 });
    expect(keysOf(doc, "clip", "tail_2", "rotation").map((key) => [key.time, valuesOf(key)[1]])).toEqual([[0, 3], [0.1, 0], [0.6, 15], [1, 3]]);
    expect(keysOf(doc, "clip", "tail_3", "rotation").map((key) => [key.time, valuesOf(key)[1]])).toEqual([[0, 3], [0.2, 0], [0.7, 7.5], [1, 3]]);
    expect(keysOf(doc, "clip", "tail_1", "rotation")).toHaveLength(3);
    expect(results[0]?.detail).toContain("(wrapped)");
  });

  test("without wrapping, keys pushed past the end are dropped and the end takes the delayed value", () => {
    const start = keyed(rig("once"), "tail_1", "position", [[0, [0, 0, 0]], [0.8, [0, 4, 0]], [1, [0, 0, 0]]]);
    const keys = keysOf(run(start, { op: "follow_through", animation: "clip", chain: ["tail_1", "tail_2"], channel: "position", delay: 0.2, falloff: 1 }).doc, "clip", "tail_2", "position");
    expect(keys.map((key) => [key.time, valuesOf(key)[1]])).toEqual([[0.2, 0], [1, 4]]);
  });

  test("Molang is scaled and noted; refusals", () => {
    const start = keyed(rig(), "tail_1", "rotation", [[0, ["math.sin(q.anim_time * 360) * 10", 0, 0]]]);
    const { doc, results } = run(start, { op: "follow_through", animation: "clip", chain: ["tail_1", "tail_2"], delay: 0 });
    expect(keysOf(doc, "clip", "tail_2", "rotation")[0]?.data_points[0]?.x).toBe("(math.sin(q.anim_time * 360) * 10) * 0.85");
    expect(results[0]?.detail).toContain("Molang values are scaled");
    expect(() => run(rig(), { op: "follow_through", animation: "clip", chain: ["tail_1", "tail_2"] })).toThrow("key the driver first");
    expect(() => run(start, { op: "follow_through", animation: "clip", chain: ["tail_1", "tail_1"] })).toThrow("twice");
  });
});

// ---------------------------------------------------------------------------
// close_loop
// ---------------------------------------------------------------------------

describe("close_loop", () => {
  test("adds start and end keys copied from the first value, and replaces a mismatched end", () => {
    const late = keyed(rig(), "tail_1", "rotation", [[0.2, [10, 0, 0], "catmullrom"], [0.8, [20, 0, 0]]]);
    const mismatched = keyed(late, "leg_l", "position", [[0, [0, 1, 0]], [0.5, [0, 3, 0]], [1, [0, 2, 0], "step"]]);
    const { doc, results } = run(mismatched, { op: "close_loop", animation: "clip" });
    const tail = keysOf(doc, "clip", "tail_1", "rotation");
    expect(tail.map((key) => [key.time, valuesOf(key)[0], key.interpolation])).toEqual([[0, 10, "catmullrom"], [0.2, 10, "catmullrom"], [0.8, 20, "linear"], [1, 10, "catmullrom"]]);
    const leg = keysOf(doc, "clip", "leg_l", "position");
    expect(leg.at(-1)).toMatchObject({ time: 1, interpolation: "linear" });
    expect(valuesOf(leg.at(-1))).toEqual([0, 1, 0]);
    expect(results[0]?.detail).toBe("2 channel(s): added 2, replaced 1 key(s)");
  });

  test("closed channels are left alone; bones narrows the scope; refusals", () => {
    const closed = keyed(rig(), "tail_1", "rotation", [[0, [5, 0, 0]], [1, [5, 0, 0]]]);
    const open = keyed(closed, "leg_l", "rotation", [[0, [1, 0, 0]], [2, [9, 0, 0]]]);
    const { doc, results } = run(open, { op: "close_loop", animation: "clip", bones: ["tail_1"] });
    expect(results[0]?.detail).toBe("1 channel(s): added 0, replaced 0 key(s)");
    expect(keysOf(doc, "clip", "leg_l", "rotation")).toHaveLength(2);
    expect(detail(open, { op: "close_loop", animation: "clip", bones: ["leg_l"] })).toContain("1 key(s) lie past 1s");
    expect(detail(keyed(rig("once"), "tail_1", "rotation", [[0, [1, 0, 0]]]), { op: "close_loop", animation: "clip" })).toContain("loop mode is once");
    expect(() => run(rig("loop", 0), { op: "close_loop", animation: "clip" })).toThrow("length 0");
  });
});
