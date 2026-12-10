import { describe, expect, test } from "bun:test";
import { type IBBModel, type ICube, type Vec3 } from "../document/schema";
import { indexModel } from "../document/tree";
import { applyOperations, operationSchema } from "../edit/operations";
import { creatureModel } from "../test-fixtures";
import { emptyModel } from "../tools/edit";
import { aabbOf, type IAabb } from "./bounds";
import { aboutPivot, IDENTITY } from "./math";
import {
  coplanarOverlapArea,
  cubeObb,
  elementObbs,
  extractWorldFaces,
  type IObb,
  obbDistance,
  obbPenetrationDepth,
  obbTouches,
  sapPairs,
} from "./obb";

function makeCube(from: Vec3, to: Vec3, rotation: Vec3 = [0, 0, 0], origin?: Vec3, inflate = 0): ICube {
  const center: Vec3 = origin ?? [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (from[2] + to[2]) / 2];
  return {
    uuid: crypto.randomUUID(),
    name: "cube",
    type: "cube",
    from,
    to,
    origin: center,
    rotation,
    inflate,
    faces: {},
  };
}

function obbOf(from: Vec3, to: Vec3, rotation: Vec3 = [0, 0, 0], origin?: Vec3, inflate = 0): IObb {
  const cube = makeCube(from, to, rotation, origin, inflate);
  return cubeObb(cube, aboutPivot(cube.origin, rotation));
}

describe("OBB construction", () => {
  test("accounts for inflate, cube rotation, and parent group rotation", () => {
    const doc = applyOperations(
      emptyModel("free", "obb-test", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_group", name: "wing", origin: [0, 0, 0], rotation: [0, 45, 0] },
        { op: "add_cube", name: "blade", from: [0, 0, -1], to: [10, 2, 1], inflate: 0.5, parent: "wing" },
      ]),
    ).doc;
    const index = indexModel(doc);
    const blade = doc.elements[0]!;
    const obb = elementObbs(doc, index).get(blade.uuid)!;

    // Half-extents include inflate: (10+1)/2 = 5.5, (2+1)/2 = 1.5, (2+1)/2 = 1.5.
    expect(obb.halfExtents[0]).toBeCloseTo(5.5, 10);
    expect(obb.halfExtents[1]).toBeCloseTo(1.5, 10);
    expect(obb.halfExtents[2]).toBeCloseTo(1.5, 10);
    // Rotated +45° around Y: local center (5, 1, 0) maps to (5*cos45, 1, -5*sin45).
    expect(obb.center[0]).toBeCloseTo(5 * Math.SQRT1_2, 10);
    expect(obb.center[1]).toBeCloseTo(1, 10);
    expect(obb.center[2]).toBeCloseTo(-5 * Math.SQRT1_2, 10);
    expect(obb.corners).toHaveLength(8);
  });

  test("handles non-uniform group scale on rotated child without shearing axes", () => {
    const cube = makeCube([-1, -1, -1], [1, 1, 1], [0, 45, 0], [0, 0, 0]);
    const world = aboutPivot([0, 0, 0], [0, 0, 0], [0, 0, 0], [2, 1, 1]);
    const obb = cubeObb(cube, {
      m: [
        world.m[0] * Math.SQRT1_2,
        0,
        world.m[0] * Math.SQRT1_2,
        0,
        1,
        0,
        -Math.SQRT1_2,
        0,
        Math.SQRT1_2,
      ],
      t: [0, 0, 0],
    });
    // Axes must remain orthonormal.
    for (const ax of obb.axes) {
      expect(Math.hypot(ax[0], ax[1], ax[2])).toBeCloseTo(1, 10);
    }
    expect(obb.axes[0][0] * obb.axes[2][0] + obb.axes[0][1] * obb.axes[2][1] + obb.axes[0][2] * obb.axes[2][2]).toBeCloseTo(0, 10);
  });

  test("builds fallback world OBB for meshes", () => {
    const doc: IBBModel = {
      ...emptyModel("free", "mesh-obb", false, { width: 16, height: 16 }),
      elements: [
        {
          uuid: "m1",
          name: "prism",
          type: "mesh",
          origin: [2, 0, 0],
          rotation: [0, 0, 0],
          vertices: { a: [0, 0, 0], b: [4, 0, 0], c: [0, 2, 0], d: [0, 0, 2] },
          faces: {},
        },
      ],
      outliner: ["m1"],
    };
    const obb = elementObbs(doc, indexModel(doc)).get("m1")!;
    expect(obb.aabb.min).toEqual([2, 0, 0]);
    expect(obb.aabb.max).toEqual([6, 2, 2]);
    expect(obb.halfExtents).toEqual([2, 1, 1]);
  });
});

describe("15-axis SAT penetration depth", () => {
  test("axis-aligned overlap, flush contact, and separation", () => {
    const a = obbOf([0, 0, 0], [4, 4, 4]);
    const overlap = obbOf([3, 1, 1], [7, 5, 5]);
    const flush = obbOf([4, 0, 0], [8, 4, 4]);
    const apart = obbOf([4.5, 0, 0], [8.5, 4, 4]);

    expect(obbPenetrationDepth(a, overlap)).toBeCloseTo(1, 10);
    expect(obbPenetrationDepth(a, flush)).toBe(0);
    expect(obbPenetrationDepth(a, apart)).toBe(0);
  });

  test("45-degree parallel blades with overlapping AABBs have zero OBB penetration", () => {
    // Two thin long blades rotated 45° around Y, parallel and separated by 0.8u perpendicular to their faces.
    // Their world AABBs overlap massively (by > 4 units!), yet the blades do not touch at all.
    const a = obbOf([-6, 0, -0.5], [6, 2, 0.5], [0, 45, 0], [0, 1, 0]);
    const offset = 1.8 * Math.SQRT1_2; // center-to-center perpendicular distance = 1.8 -> gap = 0.8
    const b = obbOf([-6 + offset, 0, -0.5 + offset], [6 + offset, 2, 0.5 + offset], [0, 45, 0], [offset, 1, offset]);

    // Confirm AABBs genuinely overlap deeply.
    const aabbOverlapX = Math.min(a.aabb.max[0], b.aabb.max[0]) - Math.max(a.aabb.min[0], b.aabb.min[0]);
    const aabbOverlapZ = Math.min(a.aabb.max[2], b.aabb.max[2]) - Math.max(a.aabb.min[2], b.aabb.min[2]);
    expect(aabbOverlapX).toBeGreaterThan(4);
    expect(aabbOverlapZ).toBeGreaterThan(4);

    // Exact SAT reports zero penetration and exact distance 0.8.
    expect(obbPenetrationDepth(a, b)).toBe(0);
    expect(obbDistance(a, b)).toBeCloseTo(0.8, 8);
  });

  test("45-degree overlapping blades report exact penetration depth", () => {
    const a = obbOf([-6, 0, -1], [6, 2, 1], [0, 45, 0], [0, 1, 0]);
    // Shift along normal (1/sqrt2, 0, 1/sqrt2) by 1.3 -> overlap = 2.0 - 1.3 = 0.7
    const shift = 1.3 * Math.SQRT1_2;
    const b = obbOf([-6 + shift, 0, -1 + shift], [6 + shift, 2, 1 + shift], [0, 45, 0], [shift, 1, shift]);
    expect(obbPenetrationDepth(a, b)).toBeCloseTo(0.7, 8);
    expect(obbDistance(a, b)).toBe(0);
  });

  test("separates two skewed boxes via an edge-edge cross-product axis", () => {
    // Box A along X (rotated 45° around X) and Box B along Z (rotated 45° around Z) shifted +1.5 on Y:
    // all 6 face normals overlap deeply, and ONLY cross(A.axes[0], B.axes[2]) = (0, -1, 0) separates them!
    const a = obbOf([-3, -0.5, -0.5], [3, 0.5, 0.5], [45, 0, 0], [0, 0, 0]);
    const b = obbOf([-0.5, 1.0, -3], [0.5, 2.0, 3], [0, 0, 45], [0, 1.5, 0]);
    expect(obbPenetrationDepth(a, b)).toBe(0);
    expect(obbDistance(a, b)).toBeCloseTo(1.5 - Math.SQRT2, 8);
  });
});

describe("OBB Euclidean distance & contact checks", () => {
  test("exact Euclidean distance for face, edge, and corner separations", () => {
    const a = obbOf([0, 0, 0], [2, 2, 2]);
    expect(obbDistance(a, obbOf([5, 0, 0], [7, 2, 2]))).toBeCloseTo(3, 9);
    expect(obbDistance(a, obbOf([3, 3, 0], [5, 5, 2]))).toBeCloseTo(Math.SQRT2, 9);
    expect(obbDistance(a, obbOf([3, 3, 3], [5, 5, 5]))).toBeCloseTo(Math.sqrt(3), 9);
    expect(obbDistance(a, obbOf([2, 0, 0], [4, 2, 2]))).toBeCloseTo(0, 9);
  });

  test("obbTouches distinguishes face contact from edge/corner kissing and rotated gaps", () => {
    const a = obbOf([0, 0, 0], [2, 2, 2]);
    // Flush face contact -> true.
    expect(obbTouches(a, obbOf([2, 0, 0], [4, 2, 2]), 0.12, 0.15)).toBe(true);
    // Tiny gap < tolerance -> true.
    expect(obbTouches(a, obbOf([2.08, 0, 0], [4.08, 2, 2]), 0.12, 0.15)).toBe(true);
    // Gap > tolerance -> false.
    expect(obbTouches(a, obbOf([2.2, 0, 0], [4.2, 2, 2]), 0.12, 0.15)).toBe(false);
    // Pure edge contact -> false.
    expect(obbTouches(a, obbOf([2, 2, 0], [4, 4, 2]), 0.12, 0.15)).toBe(false);
    // Pure corner contact -> false.
    expect(obbTouches(a, obbOf([2, 2, 2], [4, 4, 4]), 0.12, 0.15)).toBe(false);

    // 45° rotated parallel blades separated by 0.5u -> false despite overlapping AABBs!
    const w1 = obbOf([-5, 0, -0.5], [5, 2, 0.5], [0, 45, 0], [0, 1, 0]);
    const sGap = 1.5 * Math.SQRT1_2;
    const w2 = obbOf([-5 + sGap, 0, -0.5 + sGap], [5 + sGap, 2, 0.5 + sGap], [0, 45, 0], [sGap, 1, sGap]);
    expect(obbTouches(w1, w2, 0.12, 0.15)).toBe(false);

    // 45° rotated blades flush against each other -> true!
    const sTouch = 1.0 * Math.SQRT1_2;
    const w3 = obbOf([-5 + sTouch, 0, -0.5 + sTouch], [5 + sTouch, 2, 0.5 + sTouch], [0, 45, 0], [sTouch, 1, sTouch]);
    expect(obbTouches(w1, w3, 0.12, 0.15)).toBe(true);
  });
});

describe("Sweep-and-Prune broadphase", () => {
  test("matches brute-force O(N^2) pairs exactly with and without padding", () => {
    let seed = 42;
    const next = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };
    const items: { aabb: IAabb }[] = Array.from({ length: 120 }, () => {
      const x = next() * 40 - 20;
      const y = next() * 40 - 20;
      const z = next() * 40 - 20;
      const dx = 0.5 + next() * 4;
      const dy = 0.5 + next() * 4;
      const dz = 0.5 + next() * 4;
      return { aabb: { min: [x, y, z], max: [x + dx, y + dy, z + dz] } };
    });

    for (const pad of [0, 0.25]) {
      const expected: string[] = [];
      for (let i = 0; i < items.length; i++) {
        const a = items[i]!.aabb;
        for (let j = i + 1; j < items.length; j++) {
          const b = items[j]!.aabb;
          if (
            a.max[0] + pad >= b.min[0] &&
            b.max[0] + pad >= a.min[0] &&
            a.max[1] + pad >= b.min[1] &&
            b.max[1] + pad >= a.min[1] &&
            a.max[2] + pad >= b.min[2] &&
            b.max[2] + pad >= a.min[2]
          ) {
            expected.push(`${i},${j}`);
          }
        }
      }
      const actual = sapPairs(items, pad)
        .map(([i, j]) => `${i},${j}`)
        .sort();
      expect(actual).toEqual(expected.sort());
    }
  });
});

describe("World face extraction & coplanar overlap area", () => {
  test("detects coplanar same-normal overlap and ignores opposite-normal or adjacent faces", () => {
    const doc = applyOperations(
      emptyModel("free", "zfight", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_cube", name: "a", from: [0, 0, 0], to: [4, 4, 4] },
        // Coplanar overlapping south face (z = 4): overlaps x in [2..4], y in [1..3] -> area = 2 * 2 = 4.
        { op: "add_cube", name: "b", from: [2, 1, 2], to: [6, 3, 4] },
        // Back-to-back cube touching a.south (z = 4): its north face is at z = 4 with opposite normal -Z.
        { op: "add_cube", name: "c", from: [0, 0, 4], to: [4, 4, 8] },
        // Edge-adjacent coplanar face (z = 4, x in [4..8]) -> zero overlap area with a.south.
        { op: "add_cube", name: "d", from: [4, 0, 0], to: [8, 4, 4] },
      ]),
    ).doc;
    const faces = extractWorldFaces(doc, indexModel(doc));
    const find = (el: string, face: string) => faces.find((f) => f.elementName === el && f.faceName === face)!;

    expect(coplanarOverlapArea(find("a", "south"), find("b", "south"))).toBeCloseTo(4, 8);
    expect(coplanarOverlapArea(find("a", "south"), find("c", "north"))).toBe(0);
    expect(coplanarOverlapArea(find("a", "south"), find("d", "south"))).toBe(0);
  });

  test("computes exact 2D overlap area for a 45-degree rotated quad on the same plane", () => {
    const doc = applyOperations(
      emptyModel("free", "rot-zfight", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_cube", name: "base", from: [-1, 0, -1], to: [1, 2, 1] },
        { op: "add_cube", name: "diamond", from: [-1, 0, -1], to: [1, 2, 1], rotation: [0, 45, 0], origin: [0, 1, 0] },
      ]),
    ).doc;
    const faces = extractWorldFaces(doc, indexModel(doc));
    const upA = faces.find((f) => f.elementName === "base" && f.faceName === "up")!;
    const upB = faces.find((f) => f.elementName === "diamond" && f.faceName === "up")!;
    // Intersection of two unit-half-width squares rotated 45° is a regular octagon with area 8*(sqrt(2)-1) ≈ 3.3137085.
    expect(coplanarOverlapArea(upA, upB)).toBeCloseTo(8 * (Math.SQRT2 - 1), 6);
  });

  test("creatureModel has zero Z-fighting face pairs", () => {
    const doc = creatureModel();
    const faces = extractWorldFaces(doc, indexModel(doc));
    let worst = 0;
    for (const [i, j] of sapPairs(faces, 0.005)) {
      const fa = faces[i]!;
      const fb = faces[j]!;
      if (fa.elementUuid === fb.elementUuid) continue;
      worst = Math.max(worst, coplanarOverlapArea(fa, fb));
    }
    expect(worst).toBe(0);
  });

  test("ignores disabled faces with texture === null", () => {
    const doc = applyOperations(
      emptyModel("free", "disabled-face", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_cube", name: "a", from: [0, 0, 0], to: [4, 4, 4], faces: { south: { texture: null } } },
      ]),
    ).doc;
    const faces = extractWorldFaces(doc, indexModel(doc));
    expect(faces.some((f) => f.faceName === "south")).toBe(false);
    expect(faces).toHaveLength(5);
  });

  test("respects planeTol threshold", () => {
    const baseA = cubeObb(makeCube([0, 0, 0], [4, 4, 4]), IDENTITY);
    expect(baseA.aabb).toEqual(aabbOf(baseA.corners)!);
    const doc = applyOperations(
      emptyModel("free", "plane-tol", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_cube", name: "a", from: [0, 0, 0], to: [4, 4, 4] },
        { op: "add_cube", name: "near", from: [0, 0, 0], to: [4, 4, 4.003] },
        { op: "add_cube", name: "far", from: [0, 0, 0], to: [4, 4, 4.01] },
      ]),
    ).doc;
    const faces = extractWorldFaces(doc, indexModel(doc));
    const find = (el: string, face: string) => faces.find((f) => f.elementName === el && f.faceName === face)!;
    expect(coplanarOverlapArea(find("a", "south"), find("near", "south"))).toBeCloseTo(16, 6);
    expect(coplanarOverlapArea(find("a", "south"), find("far", "south"))).toBe(0);
  });
});
