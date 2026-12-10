/**
 * Exact Oriented Bounding Box (OBB), 15-axis Separating Axis Theorem (SAT),
 * GJK Euclidean distance, Sweep-and-Prune (SAP) broadphase, and 2D
 * Sutherland-Hodgman coplanar face polygon overlap math.
 *
 * Replaces world-AABB approximations in geometry and animation gates so rotated
 * limbs, wings, and blades produce neither false-positive interpenetrations nor
 * false-negative detachments/floats.
 *
 * @module
 */

import { type CubeFaceName, type IBBModel, type ICube, type IElement, isCube, isMesh, type Vec2, type Vec3 } from "../document/schema";
import { ancestorsOf, type IModelIndex, nodeName } from "../document/tree";
import { aabbOf, cubeCorners, groupTransforms, type IAabb, type Pose, REST_POSE } from "./bounds";
import { aboutPivot, apply, compose, type IAffine, type Mat3, sub } from "./math";

const EPS = 1e-6;
const PARALLEL_EPS_SQ = EPS * EPS;
const DEFAULT_COS_COPLANAR_TOL = Math.cos(Math.PI / 180); // cos(1°)
const DEFAULT_PLANE_TOL = 0.005;

/** Oriented Bounding Box in world space. */
export interface IObb {
  readonly center: Vec3;
  /** Orthonormal world-space local X, Y, Z axes. */
  readonly axes: readonly [Vec3, Vec3, Vec3];
  /** Non-negative half-extents along `axes`. */
  readonly halfExtents: Vec3;
  /** Tight world-space AABB enclosing this OBB. */
  readonly aabb: IAabb;
  /** 8 world-space corner vertices. */
  readonly corners: readonly Vec3[];
}

/** Anything carrying a world-space AABB for Sweep-and-Prune broadphase. */
export interface IAabbHolder {
  readonly aabb: IAabb;
}

/** A world-space polygon face of a cube or mesh, for coplanar Z-fighting checks. */
export interface IWorldFace {
  readonly elementUuid: string;
  readonly elementName: string;
  readonly faceName: string;
  readonly vertices: readonly Vec3[];
  readonly normal: Vec3;
  readonly planeOffset: number;
  readonly aabb: IAabb;
}

/** Dot product of two 3D vectors. */
export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Cross product of two 3D vectors. */
export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Squared Euclidean length of a 3D vector. */
export function lenSq(v: Vec3): number {
  return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

/** Euclidean length of a 3D vector. */
export function len(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalizeOr(v: Vec3, fallback: Vec3): Vec3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  if (l < 1e-12) return fallback;
  return [v[0] / l, v[1] / l, v[2] / l];
}

function detMat3(m: Mat3): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

/**
 * Extracts a right-handed orthonormal frame from a 3×3 matrix via Gram-Schmidt,
 * falling back cleanly if one or more columns are zero-scaled.
 */
function orthonormalBasisFromMat3(m: Mat3): [Vec3, Vec3, Vec3] {
  const cols: [Vec3, Vec3, Vec3] = [
    [m[0], m[3], m[6]],
    [m[1], m[4], m[7]],
    [m[2], m[5], m[8]],
  ];
  const l0 = len(cols[0]);
  const l1 = len(cols[1]);
  const l2 = len(cols[2]);

  const u0 = l0 > 1e-12 ? ([cols[0][0] / l0, cols[0][1] / l0, cols[0][2] / l0] as Vec3) : ([1, 0, 0] as Vec3);

  // Orthogonalize col1 against u0.
  let c1: Vec3 = l1 > 1e-12 ? cols[1] : Math.abs(u0[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
  const d01 = dot(c1, u0);
  c1 = [c1[0] - d01 * u0[0], c1[1] - d01 * u0[1], c1[2] - d01 * u0[2]];
  if (lenSq(c1) < 1e-18) {
    const helper: Vec3 = Math.abs(u0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    c1 = cross(u0, helper);
  }
  const u1 = normalizeOr(c1, [0, 1, 0]);

  let u2 = normalizeOr(cross(u0, u1), [0, 0, 1]);
  // Preserve handedness with col2 when non-degenerate.
  if (l2 > 1e-12 && dot(u2, cols[2]) < 0) {
    u2 = [-u2[0], -u2[1], -u2[2]];
  }
  return [u0, u1, u2];
}

/** Checks whether the columns of `m` are pairwise orthogonal (no shear). */
function isOrthogonalMat3(m: Mat3): boolean {
  const c0: Vec3 = [m[0], m[3], m[6]];
  const c1: Vec3 = [m[1], m[4], m[7]];
  const c2: Vec3 = [m[2], m[5], m[8]];
  const n01 = len(c0) * len(c1);
  const n02 = len(c0) * len(c2);
  const n12 = len(c1) * len(c2);
  if (n01 > 1e-12 && Math.abs(dot(c0, c1)) > 1e-6 * n01) return false;
  if (n02 > 1e-12 && Math.abs(dot(c0, c2)) > 1e-6 * n02) return false;
  if (n12 > 1e-12 && Math.abs(dot(c1, c2)) > 1e-6 * n12) return false;
  return true;
}

/** Fits a tight OBB aligned with `axes` around arbitrary world points. */
function obbFromPointsAndAxes(points: readonly Vec3[], axes: readonly [Vec3, Vec3, Vec3], tightAabb?: IAabb): IObb {
  let min0 = Infinity;
  let max0 = -Infinity;
  let min1 = Infinity;
  let max1 = -Infinity;
  let min2 = Infinity;
  let max2 = -Infinity;
  const [a0, a1, a2] = axes;
  for (let i = 0; i < points.length; i++) {
    const p = points[i]!;
    const p0 = dot(p, a0);
    const p1 = dot(p, a1);
    const p2 = dot(p, a2);
    if (p0 < min0) min0 = p0;
    if (p0 > max0) max0 = p0;
    if (p1 < min1) min1 = p1;
    if (p1 > max1) max1 = p1;
    if (p2 < min2) min2 = p2;
    if (p2 > max2) max2 = p2;
  }
  const c0 = (min0 + max0) * 0.5;
  const c1 = (min1 + max1) * 0.5;
  const c2 = (min2 + max2) * 0.5;
  const h0 = Math.max(0, (max0 - min0) * 0.5);
  const h1 = Math.max(0, (max1 - min1) * 0.5);
  const h2 = Math.max(0, (max2 - min2) * 0.5);
  const center: Vec3 = [
    a0[0] * c0 + a1[0] * c1 + a2[0] * c2,
    a0[1] * c0 + a1[1] * c1 + a2[1] * c2,
    a0[2] * c0 + a1[2] * c1 + a2[2] * c2,
  ];
  const corners: Vec3[] = new Array<Vec3>(8);
  for (let i = 0; i < 8; i++) {
    const sx = i & 1 ? h0 : -h0;
    const sy = i & 2 ? h1 : -h1;
    const sz = i & 4 ? h2 : -h2;
    corners[i] = [
      center[0] + a0[0] * sx + a1[0] * sy + a2[0] * sz,
      center[1] + a0[1] * sx + a1[1] * sy + a2[1] * sz,
      center[2] + a0[2] * sx + a1[2] * sy + a2[2] * sz,
    ];
  }
  const aabb = tightAabb ?? aabbOf(corners) ?? { min: center, max: center };
  return { center, axes, halfExtents: [h0, h1, h2], aabb, corners };
}

/** Computes the world-space OBB of a single cube under `world`. */
export function cubeObb(cube: ICube, world: IAffine): IObb {
  const inflate = cube.inflate ?? 0;
  const lo0 = Math.min(cube.from[0], cube.to[0]) - inflate;
  const lo1 = Math.min(cube.from[1], cube.to[1]) - inflate;
  const lo2 = Math.min(cube.from[2], cube.to[2]) - inflate;
  const hi0 = Math.max(cube.from[0], cube.to[0]) + inflate;
  const hi1 = Math.max(cube.from[1], cube.to[1]) + inflate;
  const hi2 = Math.max(cube.from[2], cube.to[2]) + inflate;

  const corners = cubeCorners(cube).map((point) => apply(world, point));
  const aabb = aabbOf(corners)!;
  const axes = orthonormalBasisFromMat3(world.m);

  if (isOrthogonalMat3(world.m)) {
    const localCenter: Vec3 = [(lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5, (lo2 + hi2) * 0.5];
    const center = apply(world, localCenter);
    const hx = (hi0 - lo0) * 0.5 * Math.hypot(world.m[0], world.m[3], world.m[6]);
    const hy = (hi1 - lo1) * 0.5 * Math.hypot(world.m[1], world.m[4], world.m[7]);
    const hz = (hi2 - lo2) * 0.5 * Math.hypot(world.m[2], world.m[5], world.m[8]);
    return { center, axes, halfExtents: [Math.max(0, hx), Math.max(0, hy), Math.max(0, hz)], aabb, corners };
  }

  // Non-uniform parent scale + child rotation introduces shear: fit tight OBB around exact corners.
  return obbFromPointsAndAxes(corners, axes, aabb);
}

/** Computes the world-space OBB of any geometric element (cube or mesh), or `undefined` for non-geometric elements. */
export function elementObb(index: IModelIndex, element: IElement, transforms: (uuid: string | null) => IAffine): IObb | undefined {
  if (!isCube(element) && !isMesh(element)) return undefined;
  const [parent = null] = ancestorsOf(index, element.uuid);
  const own = aboutPivot(element.origin, element.rotation ?? [0, 0, 0]);
  const world = compose(transforms(parent), own);

  if (isCube(element)) return cubeObb(element, world);

  const verts = Object.values(element.vertices);
  if (verts.length === 0) return undefined;
  const worldPoints = verts.map((v): Vec3 => apply(world, [element.origin[0] + v[0], element.origin[1] + v[1], element.origin[2] + v[2]]));
  const axes = orthonormalBasisFromMat3(world.m);
  const aabb = aabbOf(worldPoints)!;
  return obbFromPointsAndAxes(worldPoints, axes, aabb);
}

/** World-space OBB of every geometric element matching `filter`, keyed by UUID. */
export function elementObbs(
  doc: IBBModel,
  index: IModelIndex,
  pose: Pose = REST_POSE,
  filter: (element: IElement) => boolean = () => true,
): Map<string, IObb> {
  const transforms = groupTransforms(index, pose);
  const out = new Map<string, IObb>();
  for (const element of doc.elements) {
    if (!filter(element)) continue;
    const obb = elementObb(index, element, transforms);
    if (obb) out.set(element.uuid, obb);
  }
  return out;
}

/** Half-width of `obb` projected onto a unit axis `u`. */
function projectRadius(obb: IObb, u: Vec3): number {
  const [a0, a1, a2] = obb.axes;
  const [h0, h1, h2] = obb.halfExtents;
  return Math.abs(dot(a0, u)) * h0 + Math.abs(dot(a1, u)) * h1 + Math.abs(dot(a2, u)) * h2;
}

/**
 * Exact 15-axis Separating Axis Theorem penetration depth between two OBBs.
 *
 * @returns Penetration depth (`> 0`) when the OBBs overlap, or `0` when separated or merely flush.
 */
export function obbPenetrationDepth(a: IObb, b: IObb): number {
  // Fast AABB reject.
  if (
    a.aabb.max[0] <= b.aabb.min[0] ||
    b.aabb.max[0] <= a.aabb.min[0] ||
    a.aabb.max[1] <= b.aabb.min[1] ||
    b.aabb.max[1] <= a.aabb.min[1] ||
    a.aabb.max[2] <= b.aabb.min[2] ||
    b.aabb.max[2] <= a.aabb.min[2]
  ) {
    return 0;
  }

  const d: Vec3 = [b.center[0] - a.center[0], b.center[1] - a.center[1], b.center[2] - a.center[2]];
  let minOverlap = Infinity;

  // 3 face axes of A.
  for (let i = 0; i < 3; i++) {
    const u = a.axes[i]!;
    const rA = a.halfExtents[i]!;
    const rB = projectRadius(b, u);
    const overlap = rA + rB - Math.abs(dot(d, u));
    if (overlap <= 0) return 0;
    if (overlap < minOverlap) minOverlap = overlap;
  }

  // 3 face axes of B.
  for (let i = 0; i < 3; i++) {
    const u = b.axes[i]!;
    const rA = projectRadius(a, u);
    const rB = b.halfExtents[i]!;
    const overlap = rA + rB - Math.abs(dot(d, u));
    if (overlap <= 0) return 0;
    if (overlap < minOverlap) minOverlap = overlap;
  }

  // 9 edge-edge cross-product axes.
  for (let i = 0; i < 3; i++) {
    const ai = a.axes[i]!;
    for (let j = 0; j < 3; j++) {
      const bj = b.axes[j]!;
      const axis = cross(ai, bj);
      const lSq = lenSq(axis);
      if (lSq < PARALLEL_EPS_SQ) continue;
      const invL = 1 / Math.sqrt(lSq);
      const u: Vec3 = [axis[0] * invL, axis[1] * invL, axis[2] * invL];
      const rA = projectRadius(a, u);
      const rB = projectRadius(b, u);
      const overlap = rA + rB - Math.abs(dot(d, u));
      if (overlap <= 0) return 0;
      if (overlap < minOverlap) minOverlap = overlap;
    }
  }

  return Number.isFinite(minOverlap) && minOverlap > 0 ? minOverlap : 0;
}

/** Support point of an OBB in world direction `dir`. */
function obbSupport(obb: IObb, dir: Vec3): Vec3 {
  const [a0, a1, a2] = obb.axes;
  const s0 = dot(dir, a0) >= 0 ? obb.halfExtents[0] : -obb.halfExtents[0];
  const s1 = dot(dir, a1) >= 0 ? obb.halfExtents[1] : -obb.halfExtents[1];
  const s2 = dot(dir, a2) >= 0 ? obb.halfExtents[2] : -obb.halfExtents[2];
  return [
    obb.center[0] + a0[0] * s0 + a1[0] * s1 + a2[0] * s2,
    obb.center[1] + a0[1] * s0 + a1[1] * s1 + a2[1] * s2,
    obb.center[2] + a0[2] * s0 + a1[2] * s1 + a2[2] * s2,
  ];
}

function minkowskiSupport(a: IObb, b: IObb, dir: Vec3): Vec3 {
  const sa = obbSupport(a, dir);
  const sb = obbSupport(b, [-dir[0], -dir[1], -dir[2]]);
  return [sa[0] - sb[0], sa[1] - sb[1], sa[2] - sb[2]];
}

interface ISimplexClosest {
  point: Vec3;
  simplex: Vec3[];
}

/** Closest point on segment `ab` to the origin, with minimal active simplex. */
function closestOnSegment(a: Vec3, b: Vec3): ISimplexClosest {
  const ab = sub(b, a);
  const denom = dot(ab, ab);
  if (denom < 1e-24) return { point: a, simplex: [a] };
  const t = -dot(a, ab) / denom;
  if (t <= 0) return { point: a, simplex: [a] };
  if (t >= 1) return { point: b, simplex: [b] };
  return {
    point: [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t],
    simplex: [a, b],
  };
}

/**
 * Closest point on triangle `abc` to the origin (Ericson, Real-Time Collision
 * Detection §5.1.5), returning the minimal Voronoi feature simplex.
 */
function closestOnTriangle(a: Vec3, b: Vec3, c: Vec3): ISimplexClosest {
  const ab = sub(b, a);
  const ac = sub(c, a);
  const ao: Vec3 = [-a[0], -a[1], -a[2]];

  const d1 = dot(ab, ao);
  const d2 = dot(ac, ao);
  if (d1 <= 0 && d2 <= 0) return { point: a, simplex: [a] };

  const bo: Vec3 = [-b[0], -b[1], -b[2]];
  const d3 = dot(ab, bo);
  const d4 = dot(ac, bo);
  if (d3 >= 0 && d4 <= d3) return { point: b, simplex: [b] };

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return { point: [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v], simplex: [a, b] };
  }

  const co: Vec3 = [-c[0], -c[1], -c[2]];
  const d5 = dot(ab, co);
  const d6 = dot(ac, co);
  if (d6 >= 0 && d5 <= d6) return { point: c, simplex: [c] };

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return { point: [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w], simplex: [a, c] };
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    const bc = sub(c, b);
    return { point: [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w], simplex: [b, c] };
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  return {
    point: [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w],
    simplex: [a, b, c],
  };
}

/** Closest point on tetrahedron `abcd` to the origin, or `[0,0,0]` if origin lies inside. */
function closestOnTetrahedron(a: Vec3, b: Vec3, c: Vec3, d: Vec3): ISimplexClosest {
  const faces: readonly [Vec3, Vec3, Vec3, Vec3][] = [
    [a, b, c, d],
    [a, c, d, b],
    [a, d, b, c],
    [b, d, c, a],
  ];

  let best: ISimplexClosest | undefined;
  let bestDistSq = Infinity;
  let originOutsideAnyFace = false;

  for (const [p0, p1, p2, opp] of faces) {
    const n = cross(sub(p1, p0), sub(p2, p0));
    const signOpp = dot(n, sub(opp, p0));
    const signOrigin = dot(n, [-p0[0], -p0[1], -p0[2]]);
    // Origin is outside this face if it lies on the opposite side from `opp` (or degenerate face).
    if (signOpp * signOrigin <= 0) {
      originOutsideAnyFace = true;
      const candidate = closestOnTriangle(p0, p1, p2);
      const distSq = lenSq(candidate.point);
      if (distSq < bestDistSq) {
        bestDistSq = distSq;
        best = candidate;
      }
    }
  }

  if (!originOutsideAnyFace) {
    return { point: [0, 0, 0], simplex: [a, b, c, d] };
  }
  return best ?? { point: a, simplex: [a] };
}

function reduceSimplex(simplex: Vec3[]): ISimplexClosest {
  if (simplex.length === 1) return { point: simplex[0]!, simplex };
  if (simplex.length === 2) return closestOnSegment(simplex[0]!, simplex[1]!);
  if (simplex.length === 3) return closestOnTriangle(simplex[0]!, simplex[1]!, simplex[2]!);
  return closestOnTetrahedron(simplex[0]!, simplex[1]!, simplex[2]!, simplex[3]!);
}

/**
 * Exact Euclidean distance from a world-space point to an OBB (`0` when inside or on surface).
 */
export function pointToObbDistance(point: Vec3, obb: IObb): number {
  const dx = point[0] - obb.center[0];
  const dy = point[1] - obb.center[1];
  const dz = point[2] - obb.center[2];
  const [a0, a1, a2] = obb.axes;
  const p0 = dx * a0[0] + dy * a0[1] + dz * a0[2];
  const p1 = dx * a1[0] + dy * a1[1] + dz * a1[2];
  const p2 = dx * a2[0] + dy * a2[1] + dz * a2[2];
  const e0 = Math.max(0, Math.abs(p0) - obb.halfExtents[0]);
  const e1 = Math.max(0, Math.abs(p1) - obb.halfExtents[1]);
  const e2 = Math.max(0, Math.abs(p2) - obb.halfExtents[2]);
  return Math.hypot(e0, e1, e2);
}

/**
 * Exact Euclidean separation distance between two OBBs via GJK.
 *
 * @returns `0` when the OBBs overlap or touch, otherwise the exact minimum distance `> 0`.
 */
export function obbDistance(a: IObb, b: IObb): number {
  // Fast overlap exit via exact SAT.
  if (obbPenetrationDepth(a, b) > 0) return 0;

  let dir: Vec3 = sub(a.center, b.center);
  if (lenSq(dir) < 1e-24) dir = [1, 0, 0];

  let simplex: Vec3[] = [minkowskiSupport(a, b, [-dir[0], -dir[1], -dir[2]])];
  let v = simplex[0]!;

  for (let iter = 0; iter < 32; iter++) {
    const vSq = lenSq(v);
    if (vSq < 1e-24) return 0;
    const searchDir: Vec3 = [-v[0], -v[1], -v[2]];
    const w = minkowskiSupport(a, b, searchDir);
    const improvement = vSq - dot(w, v);
    if (improvement <= 1e-12 * Math.max(1, vSq)) {
      return Math.sqrt(vSq);
    }

    // Avoid duplicate support vertex stalling convergence.
    let duplicate = false;
    for (let i = 0; i < simplex.length; i++) {
      if (lenSq(sub(simplex[i]!, w)) < 1e-24) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) return Math.sqrt(vSq);

    simplex.push(w);
    const reduced = reduceSimplex(simplex);
    v = reduced.point;
    simplex = reduced.simplex;
    if (simplex.length === 4 && lenSq(v) < 1e-24) return 0;
  }

  return Math.sqrt(lenSq(v));
}

/** Per-axis overlaps of OBB `b` projected into OBB `a`'s orthonormal frame. */
function obbFrameOverlaps(a: IObb, b: IObb): [number, number, number] {
  const d: Vec3 = [b.center[0] - a.center[0], b.center[1] - a.center[1], b.center[2] - a.center[2]];
  const ov0 = a.halfExtents[0] + projectRadius(b, a.axes[0]) - Math.abs(dot(d, a.axes[0]));
  const ov1 = a.halfExtents[1] + projectRadius(b, a.axes[1]) - Math.abs(dot(d, a.axes[1]));
  const ov2 = a.halfExtents[2] + projectRadius(b, a.axes[2]) - Math.abs(dot(d, a.axes[2]));
  return [ov0, ov1, ov2];
}

/**
 * Exact rotation-invariant contact test between two OBBs.
 *
 * Matches the axis-aligned contract (`gap < contactTolerance` and overlap
 * `> contactOverlap` on at least two axes) while eliminating false positives
 * from inflated world AABBs on 45°-rotated limbs, wings, and blades.
 */
export function obbTouches(a: IObb, b: IObb, contactTolerance: number, contactOverlap: number): boolean {
  // Fast padded AABB reject.
  if (
    a.aabb.max[0] + contactTolerance <= b.aabb.min[0] ||
    b.aabb.max[0] + contactTolerance <= a.aabb.min[0] ||
    a.aabb.max[1] + contactTolerance <= b.aabb.min[1] ||
    b.aabb.max[1] + contactTolerance <= a.aabb.min[1] ||
    a.aabb.max[2] + contactTolerance <= b.aabb.min[2] ||
    b.aabb.max[2] + contactTolerance <= a.aabb.min[2]
  ) {
    return false;
  }

  if (obbDistance(a, b) >= contactTolerance) return false;

  const ovA = obbFrameOverlaps(a, b);
  let strongA = 0;
  if (ovA[0] > contactOverlap) strongA++;
  if (ovA[1] > contactOverlap) strongA++;
  if (ovA[2] > contactOverlap) strongA++;
  if (strongA < 2) return false;

  const ovB = obbFrameOverlaps(b, a);
  let strongB = 0;
  if (ovB[0] > contactOverlap) strongB++;
  if (ovB[1] > contactOverlap) strongB++;
  if (ovB[2] > contactOverlap) strongB++;
  return strongB >= 2;
}

/**
 * Sweep-and-Prune on the X axis returning candidate `(i, j)` index pairs (`i < j`)
 * whose padded 3D AABBs overlap. Runs in `O(N log N + K)` with zero `.slice()` calls.
 */
export function sapPairs<T extends IAabbHolder>(items: readonly T[], pad = 0): [number, number][] {
  const n = items.length;
  if (n < 2) return [];
  const order = new Array<number>(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => items[a]!.aabb.min[0] - items[b]!.aabb.min[0]);

  const pairs: [number, number][] = [];
  for (let aPos = 0; aPos < n; aPos++) {
    const i = order[aPos]!;
    const boxA = items[i]!.aabb;
    const maxAx = boxA.max[0] + pad;
    const minAy = boxA.min[1] - pad;
    const maxAy = boxA.max[1] + pad;
    const minAz = boxA.min[2] - pad;
    const maxAz = boxA.max[2] + pad;

    for (let bPos = aPos + 1; bPos < n; bPos++) {
      const j = order[bPos]!;
      const boxB = items[j]!.aabb;
      if (boxB.min[0] > maxAx) break;
      if (boxB.max[1] < minAy || boxB.min[1] > maxAy) continue;
      if (boxB.max[2] < minAz || boxB.min[2] > maxAz) continue;
      pairs.push(i < j ? [i, j] : [j, i]);
    }
  }
  return pairs;
}

/** Outward-facing CCW quad vertex indices into `cubeCorners()` (bit0=+X, bit1=+Y, bit2=+Z). */
const CUBE_FACE_CORNERS: Readonly<Record<CubeFaceName, readonly [number, number, number, number]>> = {
  north: [0, 2, 3, 1],
  south: [4, 5, 7, 6],
  west: [0, 4, 6, 2],
  east: [1, 3, 7, 5],
  down: [0, 1, 5, 4],
  up: [2, 6, 7, 3],
};

const CUBE_FACE_LIST: readonly CubeFaceName[] = ["north", "east", "south", "west", "up", "down"];

/** Newell's method polygon normal (unit length), or `undefined` if degenerate. */
function polygonNormal(verts: readonly Vec3[]): Vec3 | undefined {
  let nx = 0;
  let ny = 0;
  let nz = 0;
  const n = verts.length;
  for (let i = 0; i < n; i++) {
    const cur = verts[i]!;
    const next = verts[(i + 1) % n]!;
    nx += (cur[1] - next[1]) * (cur[2] + next[2]);
    ny += (cur[2] - next[2]) * (cur[0] + next[0]);
    nz += (cur[0] - next[0]) * (cur[1] + next[1]);
  }
  const l = Math.hypot(nx, ny, nz);
  if (l < 1e-9) return undefined;
  return [nx / l, ny / l, nz / l];
}

/** Extracts active world-space faces for every element matching `filter`. */
export function extractWorldFaces(
  doc: IBBModel,
  index: IModelIndex,
  pose: Pose = REST_POSE,
  filter: (element: IElement) => boolean = () => true,
): IWorldFace[] {
  const transforms = groupTransforms(index, pose);
  const faces: IWorldFace[] = [];

  for (const element of doc.elements) {
    if (!filter(element)) continue;
    if (!isCube(element) && !isMesh(element)) continue;
    const [parent = null] = ancestorsOf(index, element.uuid);
    const own = aboutPivot(element.origin, element.rotation ?? [0, 0, 0]);
    const world = compose(transforms(parent), own);
    const name = nodeName(index, element.uuid);

    if (isCube(element)) {
      const corners = cubeCorners(element).map((p) => apply(world, p));
      const flipped = detMat3(world.m) < 0;
      for (const faceName of CUBE_FACE_LIST) {
        const face = element.faces[faceName];
        if (face && face.texture === null) continue;
        const idx = CUBE_FACE_CORNERS[faceName];
        const vertices: Vec3[] = flipped
          ? [corners[idx[0]]!, corners[idx[3]]!, corners[idx[2]]!, corners[idx[1]]!]
          : [corners[idx[0]]!, corners[idx[1]]!, corners[idx[2]]!, corners[idx[3]]!];
        const normal = polygonNormal(vertices);
        if (!normal) continue;
        const aabb = aabbOf(vertices)!;
        faces.push({
          elementUuid: element.uuid,
          elementName: name,
          faceName,
          vertices,
          normal,
          planeOffset: dot(normal, vertices[0]!),
          aabb,
        });
      }
    } else if (isMesh(element)) {
      const worldVerts = new Map<string, Vec3>();
      for (const [vid, v] of Object.entries(element.vertices)) {
        worldVerts.set(vid, apply(world, [element.origin[0] + v[0], element.origin[1] + v[1], element.origin[2] + v[2]]));
      }
      for (const [faceName, face] of Object.entries(element.faces)) {
        if (face.texture === null || face.vertices.length < 3) continue;
        const vertices: Vec3[] = [];
        for (const vid of face.vertices) {
          const v = worldVerts.get(vid);
          if (v) vertices.push(v);
        }
        if (vertices.length < 3) continue;
        const normal = polygonNormal(vertices);
        if (!normal) continue;
        const aabb = aabbOf(vertices)!;
        faces.push({
          elementUuid: element.uuid,
          elementName: name,
          faceName,
          vertices,
          normal,
          planeOffset: dot(normal, vertices[0]!),
          aabb,
        });
      }
    }
  }

  return faces;
}

/** Signed area of a 2D polygon (positive for CCW winding). */
function signedArea2D(poly: readonly Vec2[]): number {
  let sum = 0;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i]!;
    const b = poly[(i + 1) % n]!;
    sum += a[0] * b[1] - b[0] * a[1];
  }
  return sum * 0.5;
}

/** 2D Sutherland-Hodgman polygon intersection (both polygons must be CCW; `clip` must be convex). */
export function clipPolygon2D(subject: readonly Vec2[], clip: readonly Vec2[]): Vec2[] {
  let output: Vec2[] = subject.slice();
  const clipCount = clip.length;
  for (let i = 0; i < clipCount; i++) {
    if (output.length < 3) return [];
    const cp1 = clip[i]!;
    const cp2 = clip[(i + 1) % clipCount]!;
    const edgeX = cp2[0] - cp1[0];
    const edgeY = cp2[1] - cp1[1];
    const input = output;
    output = [];

    const inside = (p: Vec2): boolean => edgeX * (p[1] - cp1[1]) - edgeY * (p[0] - cp1[0]) >= -1e-9;
    const intersect = (s: Vec2, e: Vec2): Vec2 => {
      const sx = e[0] - s[0];
      const sy = e[1] - s[1];
      const denom = edgeX * sy - edgeY * sx;
      if (Math.abs(denom) < 1e-12) return e;
      const t = (edgeX * (cp1[1] - s[1]) - edgeY * (cp1[0] - s[0])) / denom;
      return [s[0] + t * sx, s[1] + t * sy];
    };

    let prev = input[input.length - 1]!;
    let prevIn = inside(prev);
    for (let j = 0; j < input.length; j++) {
      const curr = input[j]!;
      const currIn = inside(curr);
      if (currIn) {
        if (!prevIn) output.push(intersect(prev, curr));
        output.push(curr);
      } else if (prevIn) {
        output.push(intersect(prev, curr));
      }
      prev = curr;
      prevIn = currIn;
    }
  }
  return output;
}

/** Options for {@link coplanarOverlapArea}. */
export interface ICoplanarTolerance {
  /** Minimum dot product of unit normals to consider coplanar (default `cos(1°)`). */
  cosAngleTol?: number;
  /** Maximum plane-to-plane distance in model units (default `0.005`). */
  planeTol?: number;
}

/**
 * Exact 2D overlap area between two coplanar, same-facing world-space faces.
 *
 * Returns `0` if normals are not aligned within `cosAngleTol` (opposite faces
 * touching back-to-back return `0`), if the planes are farther apart than
 * `planeTol`, or if the projected polygons do not overlap.
 */
export function coplanarOverlapArea(faceA: IWorldFace, faceB: IWorldFace, tol: ICoplanarTolerance = {}): number {
  const cosAngleTol = tol.cosAngleTol ?? DEFAULT_COS_COPLANAR_TOL;
  const planeTol = tol.planeTol ?? DEFAULT_PLANE_TOL;

  if (dot(faceA.normal, faceB.normal) < cosAngleTol) return 0;

  // Check distance of faceB's centroid to faceA's plane.
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < faceB.vertices.length; i++) {
    const v = faceB.vertices[i]!;
    cx += v[0];
    cy += v[1];
    cz += v[2];
  }
  const invN = 1 / faceB.vertices.length;
  const planeDist = Math.abs(faceA.normal[0] * (cx * invN) + faceA.normal[1] * (cy * invN) + faceA.normal[2] * (cz * invN) - faceA.planeOffset);
  if (planeDist > planeTol) return 0;

  // Orthonormal 2D basis in faceA's plane.
  const n = faceA.normal;
  const helper: Vec3 = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const uAxis = normalizeOr(cross(n, helper), [1, 0, 0]);
  const vAxis = cross(n, uAxis);
  const origin = faceA.vertices[0]!;

  const project = (verts: readonly Vec3[]): Vec2[] => {
    const pts = verts.map((v): Vec2 => {
      const dx = v[0] - origin[0];
      const dy = v[1] - origin[1];
      const dz = v[2] - origin[2];
      return [dx * uAxis[0] + dy * uAxis[1] + dz * uAxis[2], dx * vAxis[0] + dy * vAxis[1] + dz * vAxis[2]];
    });
    return signedArea2D(pts) < 0 ? pts.reverse() : pts;
  };

  const polyA = project(faceA.vertices);
  const polyB = project(faceB.vertices);
  const clipped = clipPolygon2D(polyA, polyB);
  if (clipped.length < 3) return 0;
  return Math.abs(signedArea2D(clipped));
}
