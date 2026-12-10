/**
 * Deterministic UV atlas packer for Blockbench cubes and meshes.
 *
 * Box-UV cubes get one island the size of Blockbench's unwrapped cross
 * (`2·(z + x)` by `z + y`) and a new `uv_offset`; per-face cubes get one island
 * per visible face at a uniform texel density; meshes get one island per group
 * of faces whose UVs touch. Islands are packed largest first with MaxRects and
 * the Best Short Side Fit rule, into the smallest power-of-two atlas that holds
 * them. The same input always yields the same layout.
 *
 * Painted pixels can follow their faces: each new face rectangle is filled by
 * sampling the old one through both UV rotations, so flips and 90° turns are
 * undone exactly and re-packing never loses art.
 *
 * @module
 */

import { faceRotation, faceSize, faceToRect, rectToFace } from "@/lib/texturing/ao";
import { CUBE_FACE_NAMES, type CubeFaceName, type FaceRotation, type IRgbaBuffer, type UvRect, type Vec3 } from "@/lib/texturing/types";
import type { ICubeLayout, IFaceLayout, ILayoutUvInput, ILayoutUvOptions, ILayoutUvResult, IPackCube, IPackedIsland, IPackMesh, IPackMeshFace, ISharedIsland } from "./types";

const EPSILON = 0.0000001;

// ---------------------------------------------------------------------------
// Box UV (ports of Blockbench, matching headless/geometry/box-uv.ts)

/** Cube size as Blockbench measures it for box UV (`Cube.size(axis, floored)`). */
export function boxUvSize(from: Vec3, to: Vec3, floatSize = false): Vec3 {
  const measure = (axis: 0 | 1 | 2): number => (floatSize ? to[axis] - from[axis] : Math.floor(to[axis] - from[axis] + EPSILON));
  return [measure(0), measure(1), measure(2)];
}

/**
 * Face rectangles of a box-UV cube, as `Cube.preview_controller.updateUV`
 * (js/outliner/types/cube.js) computes them; up and down have negative extents.
 */
export function boxUvFaces(size: Vec3, offset: readonly [number, number] = [0, 0], mirror = false): Record<CubeFaceName, UvRect> {
  const [sx, sy, sz] = size;
  const base: { face: CubeFaceName; from: [number, number]; size: [number, number] }[] = [
    { face: "east", from: [0, sz], size: [sz, sy] },
    { face: "west", from: [sz + sx, sz], size: [sz, sy] },
    { face: "up", from: [sz + sx, sz], size: [-sx, -sz] },
    { face: "down", from: [sz + sx * 2, 0], size: [-sx, sz] },
    { face: "south", from: [sz * 2 + sx, sz], size: [sx, sy] },
    { face: "north", from: [sz, sz], size: [sx, sy] },
  ];
  const flipped = mirror ? base.map((f) => ({ face: f.face, from: [f.from[0] + f.size[0], f.from[1]] as [number, number], size: [-f.size[0], f.size[1]] as [number, number] })) : base;
  const east = flipped[0];
  const west = flipped[1];
  const swapped = mirror && east && west ? [{ ...west, face: "east" as const }, { ...east, face: "west" as const }, ...flipped.slice(2)] : flipped;
  return Object.fromEntries(
    swapped.map((f) => [f.face, [f.from[0] + offset[0], f.from[1] + offset[1], f.from[0] + f.size[0] + offset[0], f.from[1] + f.size[1] + offset[1]]]),
  ) as Record<CubeFaceName, UvRect>;
}

// ---------------------------------------------------------------------------
// MaxRects (Jukka Jylänki, "A Thousand Ways to Pack the Bin"), Best Short Side Fit

interface IRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const overlaps = (a: IRect, b: IRect): boolean => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
const contains = (outer: IRect, inner: IRect): boolean => inner.x >= outer.x && inner.y >= outer.y && inner.x + inner.w <= outer.x + outer.w && inner.y + inner.h <= outer.y + outer.h;

/** A MaxRects bin: keeps every maximal free rectangle and places each item where its shorter leftover side is smallest. */
export class MaxRectsBin {
  private free: IRect[];

  constructor(width: number, height: number) {
    this.free = [{ x: 0, y: 0, w: width, h: height }];
  }

  /** Places a `w`×`h` item, or returns `undefined` when it fits nowhere. */
  insert(w: number, h: number, canRotate = false): { x: number; y: number; rotated: boolean } | undefined {
    let best: { x: number; y: number; w: number; h: number; rotated: boolean } | undefined;
    let bestShort = Number.POSITIVE_INFINITY;
    let bestLong = Number.POSITIVE_INFINITY;
    const consider = (slot: IRect, rw: number, rh: number, rotated: boolean): void => {
      if (rw > slot.w || rh > slot.h) return;
      const short = Math.min(slot.w - rw, slot.h - rh);
      const long = Math.max(slot.w - rw, slot.h - rh);
      const better =
        short < bestShort ||
        (short === bestShort && (long < bestLong || (long === bestLong && best !== undefined && (slot.y < best.y || (slot.y === best.y && slot.x < best.x)))));
      if (!better) return;
      best = { x: slot.x, y: slot.y, w: rw, h: rh, rotated };
      bestShort = short;
      bestLong = long;
    };
    for (const slot of this.free) {
      consider(slot, w, h, false);
      if (canRotate && w !== h) consider(slot, h, w, true);
    }
    if (!best) return undefined;
    this.place(best);
    return { x: best.x, y: best.y, rotated: best.rotated };
  }

  private place(used: IRect): void {
    const next: IRect[] = [];
    for (const slot of this.free) {
      if (!overlaps(slot, used)) {
        next.push(slot);
        continue;
      }
      if (used.x > slot.x) next.push({ x: slot.x, y: slot.y, w: used.x - slot.x, h: slot.h });
      if (used.x + used.w < slot.x + slot.w) next.push({ x: used.x + used.w, y: slot.y, w: slot.x + slot.w - used.x - used.w, h: slot.h });
      if (used.y > slot.y) next.push({ x: slot.x, y: slot.y, w: slot.w, h: used.y - slot.y });
      if (used.y + used.h < slot.y + slot.h) next.push({ x: slot.x, y: used.y + used.h, w: slot.w, h: slot.y + slot.h - used.y - used.h });
    }
    this.free = next.filter((rect, i) => !next.some((other, j) => j !== i && contains(other, rect) && (!contains(rect, other) || j < i)));
  }
}

// ---------------------------------------------------------------------------
// Sharing

const SIDE_SWAP: Readonly<Record<string, string>> = { l: "r", r: "l", left: "right", right: "left" };

/** The name of an element's mirror twin (`leg_l` ↔ `leg_r`, `LeftArm` ↔ `RightArm`), or `undefined`. */
export function mirrorName(name: string): string | undefined {
  let changed = false;
  const parts = name.split(/([_\-. ]+|(?<=[a-z0-9])(?=[A-Z]))/);
  const swapped = parts.map((part) => {
    const swap = SIDE_SWAP[part.toLowerCase()];
    if (!swap) return part;
    changed = true;
    if (part === part.toUpperCase()) return swap.toUpperCase();
    return part[0] === part[0]?.toUpperCase() ? swap[0]?.toUpperCase() + swap.slice(1) : swap;
  });
  return changed ? swapped.join("") : undefined;
}

const SWAP_EW: Readonly<Record<CubeFaceName, CubeFaceName>> = { north: "north", south: "south", up: "up", down: "down", east: "west", west: "east" };

interface IShare {
  owner: string;
  mirrored: boolean;
}

// ---------------------------------------------------------------------------
// Layout

interface IRequest {
  id: string;
  kind: "box" | "face" | "mesh";
  elementId: string;
  elementName: string;
  face?: CubeFaceName;
  /** Size in atlas pixels, in texture orientation. */
  w: number;
  h: number;
  canRotate: boolean;
  order: number;
}

interface IMeshIsland {
  mesh: IPackMesh;
  faces: IPackMeshFace[];
  minU: number;
  minV: number;
}

const sizeOf = (cube: IPackCube): Vec3 => [Math.abs(cube.to[0] - cube.from[0]), Math.abs(cube.to[1] - cube.from[1]), Math.abs(cube.to[2] - cube.from[2])];
const sameVec = (a: Vec3, b: Vec3): boolean => a.every((value, i) => Math.abs(value - (b[i] ?? 0)) < 1e-6);
const sameRect = (a: readonly number[], b: readonly number[]): boolean => a.length === b.length && a.every((value, i) => Math.abs(value - (b[i] ?? 0)) < 1e-6);
const ceilTo = (value: number, grid: number): number => Math.ceil(value / grid) * grid;

/** Groups mesh faces into islands: faces sharing a vertex with the same UV belong together. */
function meshIslands(mesh: IPackMesh): IPackMeshFace[][] {
  const faces = mesh.faces.filter((face) => face.enabled && face.vertices.length > 0);
  const parent = faces.map((_, i) => i);
  const find = (i: number): number => {
    let root = i;
    while (parent[root] !== root) root = parent[root] ?? root;
    return root;
  };
  const seen = new Map<string, number>();
  faces.forEach((face, i) => {
    for (const vertex of face.vertices) {
      const uv = face.uv[vertex];
      if (!uv) continue;
      const key = `${vertex}|${Math.round(uv[0] * 1e4)},${Math.round(uv[1] * 1e4)}`;
      const other = seen.get(key);
      if (other === undefined) seen.set(key, i);
      else parent[find(i)] = find(other);
    }
  });
  const groups = new Map<number, IPackMeshFace[]>();
  faces.forEach((face, i) => {
    const root = find(i);
    groups.set(root, [...(groups.get(root) ?? []), face]);
  });
  return [...groups.values()];
}

function meshBounds(faces: readonly IPackMeshFace[]): { minU: number; minV: number; maxU: number; maxV: number } {
  const uvs = faces.flatMap((face) => face.vertices.flatMap((vertex) => (face.uv[vertex] ? [face.uv[vertex]] : [])));
  return {
    minU: Math.min(...uvs.map((uv) => uv[0])),
    minV: Math.min(...uvs.map((uv) => uv[1])),
    maxU: Math.max(...uvs.map((uv) => uv[0])),
    maxV: Math.max(...uvs.map((uv) => uv[1])),
  };
}

/** Power-of-two UV sizes to try, smallest first, wide before tall (16×16, 32×16, 32×32, 64×32, ...). */
function candidateSizes(density: number, maxSize: number): [number, number][] {
  const sizes: [number, number][] = [];
  for (let side = 16; side * density <= maxSize; side *= 2) {
    sizes.push([side, side]);
    if (side * 2 * density <= maxSize) sizes.push([side * 2, side]);
  }
  return sizes;
}

/** Splits `ids` into canonical elements and elements reusing another's island. */
function planSharing(cubes: readonly IPackCube[], boxOf: (cube: IPackCube) => boolean, options: ILayoutUvOptions, floatBoxSize: boolean): Map<string, IShare> {
  const shares = new Map<string, IShare>();
  const footprint = (cube: IPackCube): Vec3 => (boxOf(cube) ? boxUvSize(cube.from, cube.to, floatBoxSize) : sizeOf(cube));
  const enabledFaces = (cube: IPackCube): string => CUBE_FACE_NAMES.filter((face) => cube.faces[face]?.enabled).join(",");
  const compatible = (a: IPackCube, b: IPackCube, mirrored: boolean): boolean => {
    if (boxOf(a) !== boxOf(b) || !sameVec(footprint(a), footprint(b))) return false;
    if (boxOf(a)) return true;
    const facesOfB = mirrored ? CUBE_FACE_NAMES.filter((face) => b.faces[SWAP_EW[face]]?.enabled).join(",") : enabledFaces(b);
    return enabledFaces(a) === facesOfB;
  };
  if (options.share?.mirrored) {
    for (const cube of cubes) {
      if (shares.has(cube.id)) continue;
      const twin = mirrorName(cube.name);
      const partner = twin === undefined ? undefined : cubes.find((other) => other !== cube && other.name === twin && !shares.has(other.id) && compatible(cube, other, true));
      if (!partner || [...shares.values()].some((share) => share.owner === partner.id)) continue;
      shares.set(partner.id, { owner: cube.id, mirrored: true });
    }
  }
  if (options.share?.identical) {
    const firsts: IPackCube[] = [];
    for (const cube of cubes) {
      if (shares.has(cube.id)) continue;
      const first = firsts.find((other) => compatible(other, cube, false));
      if (first) shares.set(cube.id, { owner: first.id, mirrored: false });
      else firsts.push(cube);
    }
  }
  // Collapse chains (a mirror twin of a cube that itself reuses another's island).
  const resolve = (id: string): IShare => {
    const share = shares.get(id);
    if (!share) return { owner: id, mirrored: false };
    const upstream = resolve(share.owner);
    return { owner: upstream.owner, mirrored: upstream.mirrored !== share.mirrored };
  };
  return new Map([...shares.keys()].map((id) => [id, resolve(id)]));
}

/** Flips a face rectangle along the face's horizontal axis, whatever its UV rotation. */
function mirrorRect(uv: UvRect, rotation: FaceRotation): UvRect {
  return rotation % 180 === 0 ? [uv[2], uv[1], uv[0], uv[3]] : [uv[0], uv[3], uv[2], uv[1]];
}

/**
 * Lays out UVs and optionally remaps the texture.
 *
 * @throws Error when there is nothing to lay out, or the islands do not fit `maxSize` (or the fixed size).
 */
export function layoutUv(input: ILayoutUvInput, options: ILayoutUvOptions = {}): ILayoutUvResult {
  const mode = options.mode ?? "auto";
  const floatBoxSize = input.floatBoxSize ?? false;
  const refWidth = input.image?.width ?? input.pixelSize?.width;
  const inferred = refWidth !== undefined ? Math.max(1, Math.round(refWidth / input.uvSize.width)) : 1;
  const density = options.texelDensity ?? inferred;
  if (!Number.isInteger(density) || density < 1 || density > 64) throw new Error(`texelDensity must be a whole number from 1 to 64, not ${density}.`);
  const maxSize = options.maxSize ?? 512;
  const boxOf = (cube: IPackCube): boolean => (mode === "auto" ? cube.boxUv : mode === "box");
  const shares = planSharing(input.cubes, boxOf, options, floatBoxSize);

  const packable = (cube: IPackCube, face: CubeFaceName): boolean => {
    const [w, h] = faceSize(face, sizeOf(cube));
    return cube.faces[face]?.enabled === true && w > EPSILON && h > EPSILON;
  };
  const requests: IRequest[] = [];
  const faceSource = new Map<string, { owner: IPackCube; face: CubeFaceName; mirrored: boolean }>();
  for (const cube of input.cubes) {
    const share = shares.get(cube.id);
    const owner = share ? input.cubes.find((other) => other.id === share.owner) : undefined;
    if (boxOf(cube)) {
      if (owner) continue;
      const [sx, sy, sz] = boxUvSize(cube.from, cube.to, floatBoxSize);
      const w = Math.ceil(2 * (sz + sx) - EPSILON) * density;
      const h = Math.ceil(sz + sy - EPSILON) * density;
      if (w <= 0 || h <= 0) continue;
      requests.push({ id: `${cube.id}:box`, kind: "box", elementId: cube.id, elementName: cube.name, w, h, canRotate: false, order: requests.length });
      continue;
    }
    for (const face of CUBE_FACE_NAMES) {
      if (!packable(cube, face)) continue;
      const source = owner && share ? (share.mirrored ? SWAP_EW[face] : face) : undefined;
      if (owner && share && source && packable(owner, source)) {
        faceSource.set(`${cube.id}:${face}`, { owner, face: source, mirrored: share.mirrored });
        continue;
      }
      const [gw, gh] = faceSize(face, sizeOf(cube));
      const fw = Math.max(1, Math.round(gw * density));
      const fh = Math.max(1, Math.round(gh * density));
      const turned = faceRotation(cube.faces[face]?.rotation) % 180 !== 0;
      requests.push({ id: `${cube.id}:${face}`, kind: "face", elementId: cube.id, elementName: cube.name, face, w: turned ? fh : fw, h: turned ? fw : fh, canRotate: options.allowRotate === true, order: requests.length });
    }
  }
  const meshIslandsById = new Map<string, IMeshIsland>();
  for (const mesh of input.meshes ?? []) {
    meshIslands(mesh).forEach((faces, k) => {
      const bounds = meshBounds(faces);
      const id = `${mesh.id}:mesh:${k}`;
      meshIslandsById.set(id, { mesh, faces, minU: bounds.minU, minV: bounds.minV });
      const w = Math.max(1, Math.ceil((bounds.maxU - bounds.minU) * density - EPSILON));
      const h = Math.max(1, Math.ceil((bounds.maxV - bounds.minV) * density - EPSILON));
      requests.push({ id, kind: "mesh", elementId: mesh.id, elementName: mesh.name, w, h, canRotate: false, order: requests.length });
    });
  }
  if (requests.length === 0) throw new Error("Nothing to lay out: no enabled cube face or mesh face uses this texture.");

  const pad = options.padding ?? (requests.some((request) => request.kind !== "box") ? 1 : 0);
  if (!Number.isInteger(pad) || pad < 0) throw new Error(`padding must be a whole number of pixels, not ${pad}.`);
  // Box offsets must stay whole UV units, so at densities above 1 every slot snaps to the density grid.
  const grid = density > 1 && requests.some((request) => request.kind === "box") ? density : 1;
  const slot = (length: number): number => (grid === 1 ? length + pad : ceilTo(length + pad, grid));
  const order = requests.toSorted((a, b) => slot(b.w) * slot(b.h) - slot(a.w) * slot(a.h) || Math.max(b.w, b.h) - Math.max(a.w, a.h) || a.order - b.order);
  const totalArea = order.reduce((sum, request) => sum + slot(request.w) * slot(request.h), 0);
  const widest = Math.max(...order.map((request) => (request.canRotate ? Math.min(request.w, request.h) : request.w)));
  const tallest = Math.max(...order.map((request) => (request.canRotate ? Math.min(request.w, request.h) : request.h)));

  // Gutters sit right of and below each island, so the last column and row may hang past the atlas edge.
  const allowance = grid === 1 ? pad : 0;
  const tryPack = (pxWidth: number, pxHeight: number): Map<string, IPackedIsland> | undefined => {
    const bin = new MaxRectsBin(pxWidth + allowance, pxHeight + allowance);
    const placed = new Map<string, IPackedIsland>();
    for (const request of order) {
      const spot = bin.insert(slot(request.w), slot(request.h), request.canRotate);
      if (!spot) return undefined;
      const w = spot.rotated ? request.h : request.w;
      const h = spot.rotated ? request.w : request.h;
      if (spot.x + w > pxWidth || spot.y + h > pxHeight) return undefined;
      placed.set(request.id, {
        id: request.id,
        kind: request.kind,
        elementId: request.elementId,
        elementName: request.elementName,
        ...(request.face ? { face: request.face } : {}),
        x: spot.x,
        y: spot.y,
        w,
        h,
        rotated: spot.rotated,
      });
    }
    return placed;
  };

  const fixedPx: [number, number] = input.image
    ? [input.image.width, input.image.height]
    : input.pixelSize
      ? [input.pixelSize.width, input.pixelSize.height]
      : [Math.round(input.uvSize.width * density), Math.round(input.uvSize.height * density)];
  const sizes: [number, number][] = options.resize === "fixed" ? [fixedPx] : candidateSizes(density, maxSize).map(([w, h]) => [w * density, h * density]);
  let atlas: { width: number; height: number; placed: Map<string, IPackedIsland> } | undefined;
  for (const [width, height] of sizes) {
    if (width < widest || height < tallest || (width + allowance) * (height + allowance) < totalArea) continue;
    const placed = tryPack(width, height);
    if (placed) {
      atlas = { width, height, placed };
      break;
    }
  }
  if (!atlas) {
    const limit = options.resize === "fixed" ? `the fixed ${fixedPx[0]}×${fixedPx[1]} px texture` : `${maxSize}×${maxSize} px`;
    throw new Error(
      `${requests.length} UV islands (${totalArea} px² with padding at texel density ${density}) do not fit ${limit}. Lower texel_density, share identical or mirrored islands, or raise max_size.`,
    );
  }

  // Apply placements (null-prototype maps prevent arbitrary element/face IDs from polluting Object.prototype).
  const cubes: Record<string, ICubeLayout> = Object.create(null);
  const shared: ISharedIsland[] = [];
  let moved = 0;
  const toUv = (island: IPackedIsland): UvRect => [island.x / density, island.y / density, (island.x + island.w) / density, (island.y + island.h) / density];
  const boxLayouts = new Map<string, { offset: [number, number]; mirror: boolean }>();
  for (const cube of input.cubes) {
    if (!boxOf(cube)) continue;
    const share = shares.get(cube.id);
    const ownerId = share?.owner ?? cube.id;
    const island = atlas.placed.get(`${ownerId}:box`);
    const ownerCube = input.cubes.find((other) => other.id === ownerId);
    if (!island || !ownerCube) continue;
    const ownerMirror = ownerCube.mirrorUv === true;
    const mirror = share ? ownerMirror !== share.mirrored : ownerMirror;
    const offset: [number, number] = [island.x / density, island.y / density];
    boxLayouts.set(cube.id, { offset, mirror });
    const rects = boxUvFaces(boxUvSize(cube.from, cube.to, floatBoxSize), offset, mirror);
    cubes[cube.id] = {
      boxUv: true,
      uvOffset: offset,
      mirrorUv: mirror,
      faces: Object.fromEntries(CUBE_FACE_NAMES.map((face) => [face, { uv: rects[face], rotation: 0 }])),
    };
    const changed = !cube.boxUv || !sameRect(cube.uvOffset ?? [0, 0], offset) || (cube.mirrorUv === true) !== mirror;
    if (changed) moved++;
    if (share) shared.push({ elementId: cube.id, elementName: cube.name, source: island.id, mirrored: share.mirrored });
  }
  const faceLayouts = new Map<string, IFaceLayout>();
  for (const island of atlas.placed.values()) {
    if (island.kind !== "face" || !island.face) continue;
    const cube = input.cubes.find((candidate) => candidate.id === island.elementId);
    const old = cube?.faces[island.face];
    if (!cube || !old) continue;
    const rotation = faceRotation((old.rotation ?? 0) + (island.rotated ? 90 : 0));
    const [u1, v1, u2, v2] = toUv(island);
    const uv: UvRect = [old.uv[2] < old.uv[0] ? u2 : u1, old.uv[3] < old.uv[1] ? v2 : v1, old.uv[2] < old.uv[0] ? u1 : u2, old.uv[3] < old.uv[1] ? v1 : v2];
    faceLayouts.set(`${cube.id}:${island.face}`, { uv, rotation });
  }
  for (const [key, source] of faceSource) {
    const owned = faceLayouts.get(`${source.owner.id}:${source.face}`);
    if (!owned) continue;
    faceLayouts.set(key, { uv: source.mirrored ? mirrorRect(owned.uv, owned.rotation) : [...owned.uv], rotation: owned.rotation });
  }
  for (const cube of input.cubes) {
    if (boxOf(cube)) continue;
    const faces: Partial<Record<CubeFaceName, IFaceLayout>> = {};
    for (const face of CUBE_FACE_NAMES) {
      const layout = faceLayouts.get(`${cube.id}:${face}`);
      if (!layout) continue;
      faces[face] = layout;
      const old = cube.faces[face];
      if (cube.boxUv || !old || !sameRect(old.uv, layout.uv) || faceRotation(old.rotation) !== layout.rotation) moved++;
      const source = faceSource.get(`${cube.id}:${face}`);
      if (source) shared.push({ elementId: cube.id, elementName: cube.name, face, source: `${source.owner.id}:${source.face}`, mirrored: source.mirrored });
    }
    cubes[cube.id] = { boxUv: false, faces };
  }
  const meshes: ILayoutUvResult["meshes"] = Object.create(null);
  for (const [id, island] of meshIslandsById) {
    const placed = atlas.placed.get(id);
    if (!placed) continue;
    const du = placed.x / density - island.minU;
    const dv = placed.y / density - island.minV;
    if (Math.abs(du) > EPSILON || Math.abs(dv) > EPSILON) moved++;
    const byFace = (meshes[island.mesh.id] ??= Object.create(null));
    for (const face of island.faces) {
      const uvMap: Record<string, [number, number]> = Object.create(null);
      for (const vertex of face.vertices) {
        if (face.uv[vertex]) uvMap[vertex] = [face.uv[vertex][0] + du, face.uv[vertex][1] + dv];
      }
      byFace[face.key] = uvMap;
    }
  }

  const islands = [...atlas.placed.values()].toSorted((a, b) => a.y - b.y || a.x - b.x);
  const used = islands.reduce((sum, island) => sum + island.w * island.h, 0);
  const result: ILayoutUvResult = {
    width: atlas.width,
    height: atlas.height,
    uvSize: { width: atlas.width / density, height: atlas.height / density },
    texelDensity: density,
    utilization: Math.round((used / (atlas.width * atlas.height)) * 1000) / 1000,
    islands,
    shared,
    moved,
    cubes,
    meshes,
  };
  if (options.remapPixels !== false) {
    if (input.image) {
      result.remappedImage = remapImage(input.image, input, result, atlas.placed, meshIslandsById, density, boxOf);
    }
    if (input.extraImages && input.extraImages.length > 0) {
      result.remappedExtras = input.extraImages.map((extra) => remapImage(extra, input, result, atlas.placed, meshIslandsById, density, boxOf));
    }
  }
  return result;
}

/** Samples old face pixels into the new layout; only islands that own space are copied. */
function remapImage(
  image: IRgbaBuffer,
  input: ILayoutUvInput,
  result: ILayoutUvResult,
  placed: ReadonlyMap<string, IPackedIsland>,
  meshIslandsById: ReadonlyMap<string, IMeshIsland>,
  density: number,
  boxOf: (cube: IPackCube) => boolean,
): IRgbaBuffer {
  const out = new Uint8Array(result.width * result.height * 4);
  const sx = image.width / input.uvSize.width;
  const sy = image.height / input.uvSize.height;
  const copy = (destX: number, destY: number, u: number, v: number): void => {
    const ox = Math.floor(u * sx + EPSILON);
    const oy = Math.floor(v * sy + EPSILON);
    if (ox < 0 || oy < 0 || ox >= image.width || oy >= image.height) return;
    const from = (oy * image.width + ox) * 4;
    out.set(image.data.subarray(from, from + 4), (destY * result.width + destX) * 4);
  };
  const blitFace = (oldUv: UvRect, oldRotation: FaceRotation, newUv: UvRect, newRotation: FaceRotation): void => {
    const [n1, m1, n2, m2] = newUv;
    const [o1, p1, o2, p2] = oldUv;
    if (Math.abs(n2 - n1) < EPSILON || Math.abs(m2 - m1) < EPSILON || Math.abs(o2 - o1) < EPSILON || Math.abs(p2 - p1) < EPSILON) return;
    const x0 = Math.max(0, Math.floor(Math.min(n1, n2) * density + EPSILON));
    const x1 = Math.min(result.width, Math.ceil(Math.max(n1, n2) * density - EPSILON));
    const y0 = Math.max(0, Math.floor(Math.min(m1, m2) * density + EPSILON));
    const y1 = Math.min(result.height, Math.ceil(Math.max(m1, m2) * density - EPSILON));
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const a = ((x + 0.5) / density - n1) / (n2 - n1);
        const b = ((y + 0.5) / density - m1) / (m2 - m1);
        const [s, t] = rectToFace(a, b, newRotation);
        const [oa, ob] = faceToRect(s, t, oldRotation);
        copy(x, y, o1 + oa * (o2 - o1), p1 + ob * (p2 - p1));
      }
    }
  };
  for (const cube of input.cubes) {
    const layout = result.cubes[cube.id];
    if (!layout) continue;
    const ownsBox = boxOf(cube) && placed.has(`${cube.id}:box`);
    for (const face of CUBE_FACE_NAMES) {
      const old = cube.faces[face];
      const next = layout.faces[face];
      if (!old?.enabled || !next) continue;
      if (!ownsBox && !placed.has(`${cube.id}:${face}`)) continue;
      blitFace(old.uv, faceRotation(old.rotation), next.uv, next.rotation);
    }
  }
  for (const [id, island] of meshIslandsById) {
    const spot = placed.get(id);
    if (!spot) continue;
    const du = spot.x / density - island.minU;
    const dv = spot.y / density - island.minV;
    for (let y = spot.y; y < spot.y + spot.h; y++) {
      for (let x = spot.x; x < spot.x + spot.w; x++) copy(x, y, (x + 0.5) / density - du, (y + 0.5) / density - dv);
    }
  }
  return { width: result.width, height: result.height, data: out };
}
