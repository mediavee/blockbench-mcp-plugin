/**
 * Scene geometry for the texture engine: cube face frames, occluder boxes and
 * ray-traced ambient occlusion.
 *
 * Face frames follow three.js `BoxGeometry`, which Blockbench builds cubes
 * from: each face's vertices run top-left, top-right, bottom-left,
 * bottom-right as seen from outside, and Blockbench's face UV rotation
 * permutes the UV corners over them (`Cube.preview_controller.updateUV` in
 * js/outliner/types/cube.js; three-blockbench's `uvForFace`).
 *
 * Occlusion casts a fixed set of cosine-weighted Fibonacci hemisphere rays from
 * every texel. Because every texel uses the same directions, neighboring texels
 * get nearly the same answer: the result is smooth bands, not sampling noise.
 *
 * @module
 */

import type { CubeFaceName, FaceRotation, IAabb3, IFaceDescriptor, IObb, IPaintScene, UvRect, Vec3 } from "./types";
import { CUBE_FACE_NAMES } from "./types";

/** Row-major 3×3 matrix plus translation: `p ↦ m·p + t`. */
export interface IAffine3 {
  m: readonly number[];
  t: Vec3;
}

const IDENTITY: IAffine3 = { m: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] };

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

/** Unit vector, or `[0, 0, 0]` for a zero vector. */
export function normalize(a: Vec3): Vec3 {
  const l = length(a);
  return l === 0 ? [0, 0, 0] : [a[0] / l, a[1] / l, a[2] / l];
}

const linear = (m: readonly number[], v: Vec3): Vec3 => [
  (m[0] ?? 0) * v[0] + (m[1] ?? 0) * v[1] + (m[2] ?? 0) * v[2],
  (m[3] ?? 0) * v[0] + (m[4] ?? 0) * v[1] + (m[5] ?? 0) * v[2],
  (m[6] ?? 0) * v[0] + (m[7] ?? 0) * v[1] + (m[8] ?? 0) * v[2],
];

const applyAffine = (transform: IAffine3, p: Vec3): Vec3 => add(linear(transform.m, p), transform.t);

/** Normalizes any degree value to a face UV rotation. */
export function faceRotation(degrees: number | undefined): FaceRotation {
  const quarter = mod4(Math.round((degrees ?? 0) / 90));
  return (quarter * 90) as FaceRotation;
}

const mod4 = (value: number): number => ((value % 4) + 4) % 4;

/**
 * Face-local position `(s, t)` (0..1, right and down as seen from outside) to the
 * position `(a, b)` inside the face's UV rectangle, for a UV rotation.
 */
export function faceToRect(s: number, t: number, rotation: FaceRotation): [number, number] {
  if (rotation === 90) return [t, 1 - s];
  if (rotation === 180) return [1 - s, 1 - t];
  if (rotation === 270) return [1 - t, s];
  return [s, t];
}

/** Inverse of {@link faceToRect}. */
export function rectToFace(a: number, b: number, rotation: FaceRotation): [number, number] {
  if (rotation === 90) return [1 - b, a];
  if (rotation === 180) return [1 - a, 1 - b];
  if (rotation === 270) return [b, 1 - a];
  return [a, b];
}

/** Corner selectors (0 = low, 1 = high per axis) for each face: top-left, top-right, bottom-left, bottom-right. */
const FACE_CORNERS: Readonly<Record<CubeFaceName, readonly (readonly [number, number, number])[]>> = {
  north: [[1, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]],
  south: [[0, 1, 1], [1, 1, 1], [0, 0, 1], [1, 0, 1]],
  east: [[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0]],
  west: [[0, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 1]],
  up: [[0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1]],
  down: [[0, 0, 1], [1, 0, 1], [0, 0, 0], [1, 0, 0]],
};

const FACE_NORMALS: Readonly<Record<CubeFaceName, Vec3>> = {
  north: [0, 0, -1],
  south: [0, 0, 1],
  east: [1, 0, 0],
  west: [-1, 0, 0],
  up: [0, 1, 0],
  down: [0, -1, 0],
};

/** Geometric size of a face (width along its right axis, height along its down axis) for a cube size. */
export function faceSize(face: CubeFaceName, size: Vec3): [number, number] {
  if (face === "east" || face === "west") return [size[2], size[1]];
  if (face === "up" || face === "down") return [size[0], size[2]];
  return [size[0], size[1]];
}

/** One cube face in a cube's own frame. */
export interface ICubeFaceUv {
  uv: UvRect;
  rotation?: number;
}

/** A cube as the scene builder needs it. */
export interface ICubeGeometry {
  elementId: string;
  elementName: string;
  groupName: string | null;
  groupPath?: readonly string[];
  groupId?: string | null;
  from: Vec3;
  to: Vec3;
  inflate?: number;
  /** World transform of the cube (its own rotation and every ancestor's); identity when absent. */
  transform?: IAffine3;
  /** Textured faces only; leave out disabled faces and faces of other textures. */
  faces: Partial<Record<CubeFaceName, ICubeFaceUv>>;
  /** Whether the cube blocks light for other faces (default true). */
  occludes?: boolean;
}

/** World-space oriented box of an element. */
export function obbOf(from: Vec3, to: Vec3, inflate: number, transform: IAffine3, elementId: string, groupId: string | null): IObb {
  const lo: Vec3 = [Math.min(from[0], to[0]) - inflate, Math.min(from[1], to[1]) - inflate, Math.min(from[2], to[2]) - inflate];
  const hi: Vec3 = [Math.max(from[0], to[0]) + inflate, Math.max(from[1], to[1]) + inflate, Math.max(from[2], to[2]) + inflate];
  const corners = Array.from({ length: 8 }, (_, i): Vec3 => applyAffine(transform, [i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]]));
  const axisX = linear(transform.m, [1, 0, 0]);
  const axisY = linear(transform.m, [0, 1, 0]);
  const axisZ = linear(transform.m, [0, 0, 1]);
  const half = scale(sub(hi, lo), 0.5);
  return {
    center: applyAffine(transform, scale(add(lo, hi), 0.5)),
    axes: [normalize(axisX), normalize(axisY), normalize(axisZ)],
    halfExtents: [half[0] * length(axisX), half[1] * length(axisY), half[2] * length(axisZ)],
    aabb: aabbOfPoints(corners),
    elementId,
    groupId,
  };
}

function aabbOfPoints(points: readonly Vec3[]): IAabb3 {
  const min: Vec3 = [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY];
  const max: Vec3 = [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY];
  for (const p of points) {
    for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis] ?? 0, p[axis] ?? 0);
      max[axis] = Math.max(max[axis] ?? 0, p[axis] ?? 0);
    }
  }
  return { min, max };
}

/**
 * Builds a paint scene from cubes: one descriptor per textured face and one
 * occluder box per cube.
 *
 * @param extraOccluders - More boxes that cast occlusion but have no painted faces (meshes' bounds, for instance).
 */
export function buildScene(cubes: readonly ICubeGeometry[], uvSize: { width: number; height: number }, extraOccluders: readonly IObb[] = []): IPaintScene {
  const obbs: IObb[] = [];
  const faces: IFaceDescriptor[] = [];
  for (const cube of cubes) {
    const transform = cube.transform ?? IDENTITY;
    const inflate = cube.inflate ?? 0;
    const occludes = cube.occludes ?? true;
    const obbIndex = occludes ? obbs.length : -1;
    if (occludes) obbs.push(obbOf(cube.from, cube.to, inflate, transform, cube.elementId, cube.groupId ?? null));
    const lo: Vec3 = [Math.min(cube.from[0], cube.to[0]) - inflate, Math.min(cube.from[1], cube.to[1]) - inflate, Math.min(cube.from[2], cube.to[2]) - inflate];
    const hi: Vec3 = [Math.max(cube.from[0], cube.to[0]) + inflate, Math.max(cube.from[1], cube.to[1]) + inflate, Math.max(cube.from[2], cube.to[2]) + inflate];
    for (const face of CUBE_FACE_NAMES) {
      const uv = cube.faces[face];
      if (!uv) continue;
      const corners = (FACE_CORNERS[face] ?? []).map(([x, y, z]): Vec3 => applyAffine(transform, [x ? hi[0] : lo[0], y ? hi[1] : lo[1], z ? hi[2] : lo[2]]));
      const [tl, tr, bl, br] = corners;
      if (!tl || !tr || !bl || !br) continue;
      faces.push({
        elementId: cube.elementId,
        elementName: cube.elementName,
        groupName: cube.groupName,
        ...(cube.groupPath ? { groupPath: cube.groupPath } : {}),
        face,
        uvRect: [...uv.uv],
        rotation: faceRotation(uv.rotation),
        worldCorners: [tl, tr, bl, br],
        normal: normalize(linear(transform.m, FACE_NORMALS[face])),
        obbIndex,
      });
    }
  }
  return { faces, obbs: [...obbs, ...extraOccluders], uvSize };
}

/**
 * Cosine-weighted directions over the hemisphere around +Z, spread on a
 * golden-angle spiral. The same `count` always yields the same directions.
 */
export function fibonacciHemisphere(count: number): Vec3[] {
  const golden = Math.PI * (3 - Math.sqrt(5));
  return Array.from({ length: count }, (_, i): Vec3 => {
    const r = Math.sqrt((i + 0.5) / count);
    const phi = i * golden;
    return [r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(Math.max(0, 1 - r * r))];
  });
}

/**
 * Distance along a ray to an oriented box, or `Infinity` when the ray misses it
 * within `maxT`. A ray starting inside the box hits at 0.
 */
export function rayObb(origin: Vec3, dir: Vec3, box: IObb, maxT: number): number {
  const rel = sub(origin, box.center);
  let tMin = 0;
  let tMax = maxT;
  for (let axis = 0; axis < 3; axis++) {
    const a = box.axes[axis] ?? ([0, 0, 0] as Vec3);
    const half = box.halfExtents[axis] ?? 0;
    const o = dot(rel, a);
    const d = dot(dir, a);
    if (Math.abs(d) < 1e-12) {
      if (o < -half || o > half) return Number.POSITIVE_INFINITY;
      continue;
    }
    let t1 = (-half - o) / d;
    let t2 = (half - o) / d;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return Number.POSITIVE_INFINITY;
  }
  return tMin;
}

/** Whether two boxes overlap after growing `a` by `pad` on every side. */
function aabbNear(a: IAabb3, b: IAabb3, pad: number): boolean {
  for (let axis = 0; axis < 3; axis++) {
    if ((a.max[axis] ?? 0) + pad < (b.min[axis] ?? 0) || (a.min[axis] ?? 0) - pad > (b.max[axis] ?? 0)) return false;
  }
  return true;
}

/** Bounding box of a face's corners. */
function faceAabb(face: IFaceDescriptor): IAabb3 {
  return aabbOfPoints(face.worldCorners);
}

/** Occluders that can block rays of length `radius` from a face: the AABB broad phase, without the face's own element. */
export function occludersNear(scene: IPaintScene, face: IFaceDescriptor, radius: number): IObb[] {
  const box = faceAabb(face);
  return scene.obbs.filter((obb, index) => index !== face.obbIndex && obb.elementId !== face.elementId && aabbNear(box, obb.aabb, radius));
}

/** How much one point is enclosed by nearby geometry. */
export interface IOcclusion {
  /** 0 (open sky) .. 1 (fully enclosed), weighted toward close hits. */
  occlusion: number;
  /** Distance to the closest hit, or `Infinity`. */
  nearest: number;
}

/** Distance the ray origin is lifted off the surface, in model units, so touching faces do not self-hit. */
const RAY_LIFT = 0.02;

/**
 * Traces hemisphere rays from a surface point.
 *
 * @param tangent - Any unit vector in the surface plane; with the normal it orients the ray set.
 */
export function occlusionAt(point: Vec3, normal: Vec3, tangent: Vec3, dirs: readonly Vec3[], occluders: readonly IObb[], radius: number): IOcclusion {
  if (occluders.length === 0 || dirs.length === 0) return { occlusion: 0, nearest: Number.POSITIVE_INFINITY };
  const bitangent = cross(normal, tangent);
  const origin = add(point, scale(normal, RAY_LIFT));
  let sum = 0;
  let nearest = Number.POSITIVE_INFINITY;
  for (const d of dirs) {
    const dir: Vec3 = [
      tangent[0] * d[0] + bitangent[0] * d[1] + normal[0] * d[2],
      tangent[1] * d[0] + bitangent[1] * d[1] + normal[1] * d[2],
      tangent[2] * d[0] + bitangent[2] * d[1] + normal[2] * d[2],
    ];
    let hit = Number.POSITIVE_INFINITY;
    for (const box of occluders) hit = Math.min(hit, rayObb(origin, dir, box, radius));
    if (hit <= radius) {
      sum += 1 - hit / radius;
      nearest = Math.min(nearest, hit);
    }
  }
  return { occlusion: sum / dirs.length, nearest };
}
