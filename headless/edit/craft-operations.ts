/**
 * Craft operations: modeling, assembly, rigging and animation edits that each
 * replace a run of primitive operations and the coordinate math between them.
 *
 * - Symmetry and arrays: `mirror` ports Blockbench's flip (`Cube.flip`,
 *   `Mesh.flip`, `Locator.flip`, the bone branch of `flipSelection` and
 *   `flipNameOnAxis` in js/modeling/transform.js, js/outliner/types/*.js) onto
 *   a copy; `duplicate` builds linear and radial arrays.
 * - Placement: `attach` seats one node flush against a side of another;
 *   `auto_pivot` moves pivots without moving geometry.
 * - Generators: `add_stack` (tiered cubes), `add_profile` (lathe), `add_sweep`
 *   (tube or cube chain along a polyline, optionally rigged).
 * - Animation: `set_keyframes` (easing presets written as the bezier handles
 *   `Keyframe.getBezierLerp` in js/animations/keyframe.js evaluates),
 *   `mirror_animation` (port of `flipCopyKeyframes` in
 *   js/animations/mirror_animating.ts), `cycle_wave`, `follow_through`, `close_loop`.
 *
 * Coordinates are Blockbench's stored bind-pose values (cube `from`/`to`,
 * every `origin`, locator `position`), which live in the frame of the node's
 * parent group. Distances measured in world space (attach, auto_pivot) are
 * converted into that frame, so they stay exact under rotated ancestors;
 * mirror and duplicate work in the stored frame, like Blockbench's flip.
 *
 * Handlers are pure, like `./mesh-operations`: they return a new document and
 * throw actionable errors. The caller's format guard checks the result; this
 * module only refuses modes a format cannot hold at all (meshes). It must not
 * import `./operations`, which will import it (see `./mesh-operations`).
 *
 * @module
 */

import { z } from "zod";
import { fixedArray } from "@/lib/fixed-array";
import {
  CUBE_FACES,
  type CubeFaceName,
  type DataPoint,
  type IAnimation,
  type IBBModel,
  type ICube,
  type ICubeFace,
  type IElement,
  type IGroup,
  type IKeyframe,
  type IMesh,
  type IOtherElement,
  isCube,
  isGroupRef,
  isMesh,
  type OutlinerNode,
  type Vec3,
  vec3Schema,
} from "../document/schema";
import { invertMolang } from "../document/molang";
import { ancestorsOf, descendantsOf, directElementsOf, findNode, groupRef, type IModelIndex, indexModel, insertNode, nodeName, resolveNode } from "../document/tree";
import { formatCapabilities } from "../formats/rules";
import { aabbOf, elementWorldPoints, groupTransforms, type IAabb } from "../geometry/bounds";
import { boxUvSize, computeBoxUv, defaultFaceUv } from "../geometry/box-uv";
import { aboutPivot, add, apply, eulerZYX, type IAffine, type Mat3, mulMat3, mulVec, sub } from "../geometry/math";
import { type Channel, numericValue, sampleChannel } from "../geometry/pose";
import { autoUvFaces } from "../mesh/auto-uv";
import { makeFace, MeshDraft } from "../mesh/draft";
import { assignMeshTexture, buildMeshElement } from "../mesh/element";
import { invertFace } from "../mesh/face";
import { EMPTY_GEOMETRY, type IMeshGeometry, type UvSize, type Vec2 } from "../mesh/types";
import { cross, dot, length, normalize, scale } from "../mesh/vector";
import { findAnimation } from "./refs";

// ---------------------------------------------------------------------------
// Shared schema pieces and small helpers
// ---------------------------------------------------------------------------

const nodeRef = z.string().min(1).describe("UUID or exact name.");
const boneRef = z.string().min(1).describe("Group (bone) UUID or exact name.");
const animationRef = z.string().min(1).describe("Animation UUID or exact name.");
const parentRef = z.string().min(1).nullable().optional().describe("Parent group UUID or name; null or omitted places it at the root.");
const textureRef = z.union([z.string().min(1), z.number().int().min(0)]).describe("Texture UUID, name, or index in textures[]; applied to every face.");
const keyValue = z.union([z.number(), z.string()]);
const AXES = ["x", "y", "z"] as const;
const axisSchema = z.enum(AXES);
const CHANNELS = ["rotation", "position", "scale"] as const;
const channelSchema = z.enum(CHANNELS);

type AxisName = (typeof AXES)[number];
type AxisIndex = 0 | 1 | 2;
type AxisValue = string | number;

const AXIS_INDEX: Readonly<Record<AxisName, AxisIndex>> = { x: 0, y: 1, z: 2 };
const AXIS_INDICES: readonly AxisIndex[] = [0, 1, 2];
const EPSILON = 1e-6;
const DEG = 180 / Math.PI;
const NEUTRAL: Readonly<Record<Channel, Vec3>> = { rotation: [0, 0, 0], position: [0, 0, 0], scale: [1, 1, 1] };

/** Rounds away float noise (and `-0`) so saved coordinates stay readable. */
const tidy = (value: number, digits = 6): number => {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor || 0;
};
const tidyVec = (v: readonly number[]): Vec3 => [tidy(v[0] ?? 0), tidy(v[1] ?? 0), tidy(v[2] ?? 0)];
const vec3 = (f: (axis: AxisIndex) => number): Vec3 => [f(0), f(1), f(2)];
const sameTime = (a: number, b: number): boolean => Math.abs(a - b) < EPSILON;
const isZeroVec = (v: Vec3): boolean => v.every((value) => Math.abs(value) < EPSILON);
const isVec3 = (value: unknown): value is Vec3 => Array.isArray(value) && value.length === 3 && value.every((n) => typeof n === "number");
const transpose = (m: Mat3): Mat3 => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const fmt = (value: number, digits = 4): string => String(tidy(value, digits));

/** Resolves a texture reference to its index (same rules as `resolveTexture` in operations.ts). */
function textureIndex(doc: IBBModel, ref: string | number): number {
  if (typeof ref === "number") {
    if (ref < doc.textures.length) return ref;
    throw new Error(`Texture index ${ref} is out of range (${doc.textures.length} textures).`);
  }
  const index = doc.textures.findIndex((texture) => texture.uuid === ref || texture.name === ref);
  if (index >= 0) return index;
  throw new Error(`No texture named or identified "${ref}".`);
}

const capabilitiesOf = (doc: IBBModel) => formatCapabilities(doc.meta.model_format, doc);

/** Groups are animatable bones; unknown plugin formats are assumed to have them. */
const hasBones = (doc: IBBModel): boolean => capabilitiesOf(doc)?.bone_rig ?? true;

/** Model center: the block center for Java block models, the origin otherwise. */
const modelCenter = (doc: IBBModel): Vec3 => (doc.meta.model_format === "java_block" ? [8, 8, 8] : [0, 0, 0]);

/**
 * Picks a generator mode: meshes where the format holds them, cubes otherwise.
 *
 * @throws Error when meshes are requested in a format without them.
 */
function resolveMode<M extends string>(doc: IBBModel, requested: M | undefined, meshMode: M, cubeMode: M): M {
  const meshes = capabilitiesOf(doc)?.meshes;
  const mode = requested ?? (meshes === true ? meshMode : cubeMode);
  if (mode === meshMode && meshes === false) throw new Error(`The ${doc.meta.model_format} format cannot hold meshes; use mode "${cubeMode}" or omit mode.`);
  return mode;
}

/** UV space of new faces: the texture's own UV size in per-texture-UV formats, else the project resolution. */
function uvSizeOf(doc: IBBModel, texture: number | undefined): UvSize {
  const entry = texture === undefined ? undefined : doc.textures[texture];
  return [entry?.uv_width ?? doc.resolution.width, entry?.uv_height ?? doc.resolution.height];
}

// ---------------------------------------------------------------------------
// Rotation, frames and bounds
// ---------------------------------------------------------------------------

/** Wraps degrees into (-180, 180]. */
function wrapDegrees(degrees: number): number {
  const wrapped = ((((degrees + 180) % 360) + 360) % 360) - 180;
  return wrapped === -180 ? 180 : wrapped;
}

/** Euler ZYX degrees of a rotation matrix (three.js `Euler.setFromRotationMatrix`, order `ZYX`). */
export function eulerFromMatrix(m: Mat3): Vec3 {
  const m31 = Math.min(1, Math.max(-1, m[6]));
  const y = Math.asin(-m31);
  if (Math.abs(m31) < 0.9999999) return [Math.atan2(m[7], m[8]) * DEG, y * DEG, Math.atan2(m[3], m[0]) * DEG];
  return [0, y * DEG, Math.atan2(-m[1], m[4]) * DEG];
}

/**
 * A rotation of `degrees` about one principal axis applied after `rotation`.
 * Angles are summed where Euler ZYX allows it (so radial arrays keep
 * single-axis rotations); otherwise the matrix product is decomposed.
 */
function prependAxisRotation(rotation: Vec3, axis: AxisIndex, degrees: number): Vec3 {
  if (degrees === 0) return rotation;
  const exact = axis === 2 || (axis === 1 && rotation[2] === 0) || (axis === 0 && rotation[1] === 0 && rotation[2] === 0);
  if (exact) return tidyVec(rotation.map((value, i) => (i === axis ? wrapDegrees(value + degrees) : value)));
  const step = eulerZYX(vec3((i) => (i === axis ? degrees : 0)));
  return tidyVec(eulerFromMatrix(mulMat3(step, eulerZYX(rotation))));
}

/** World transform of the frame a node's stored coordinates live in: its parent group's transform. */
function parentFrame(index: IModelIndex, uuid: string): IAffine {
  return groupTransforms(index)(index.placement.get(uuid)?.parent ?? null);
}

/** World point → frame coordinates. Rest-pose frames are rigid, so the inverse is the transpose. */
const toFrame = (frame: IAffine, point: Vec3): Vec3 => mulVec(transpose(frame.m), sub(point, frame.t));

/** UUIDs of a node and everything inside it. */
function subtreeSet(index: IModelIndex, uuid: string): Set<string> {
  return new Set(index.groups.has(uuid) ? [uuid, ...descendantsOf(index, uuid)] : [uuid]);
}

const isSolid = (element: IElement | undefined): boolean => element !== undefined && (isCube(element) || isMesh(element));

/** World box of the cubes and meshes in `ids`. */
function boundsOf(index: IModelIndex, ids: Iterable<string>): IAabb | undefined {
  const transforms = groupTransforms(index);
  const points = [...ids].flatMap((id) => {
    const element = index.elements.get(id);
    return element && isSolid(element) ? elementWorldPoints(index, element, transforms) : [];
  });
  return aabbOf(points);
}

/**
 * World box of a node's geometry (itself, or everything inside a group).
 *
 * @throws Error when the node holds no cube or mesh.
 */
function requireBounds(index: IModelIndex, uuid: string, skip: ReadonlySet<string> = new Set()): IAabb {
  const box = boundsOf(index, [...subtreeSet(index, uuid)].filter((id) => !skip.has(id)));
  if (!box) throw new Error(`${nodeName(index, uuid)} has no cube or mesh to measure.`);
  return box;
}

const centerOf = (box: IAabb): Vec3 => vec3((a) => (box.min[a] + box.max[a]) / 2);

/** Per-axis middle of the region two boxes share, or of the gap between them. */
const contactCenter = (a: IAabb, b: IAabb): Vec3 => vec3((axis) => (Math.max(a.min[axis], b.min[axis]) + Math.min(a.max[axis], b.max[axis])) / 2);

// ---------------------------------------------------------------------------
// Node edits shared by mirror, duplicate, attach and auto_pivot
// ---------------------------------------------------------------------------

/** The point an element turns about: cube/mesh origin, a locator's position. */
function elementPivot(element: IElement): Vec3 | undefined {
  if (isCube(element) || isMesh(element)) return element.origin;
  if (isVec3(element.position)) return element.position;
  return isVec3(element.origin) ? element.origin : undefined;
}

/** Applies `point` to every stored position of an element (mesh vertices are relative and stay). */
function mapElementPoints(element: IElement, point: (p: Vec3) => Vec3): IElement {
  if (isCube(element)) {
    const a = point(element.from);
    const b = point(element.to);
    return { ...element, from: vec3((i) => Math.min(a[i], b[i])), to: vec3((i) => Math.max(a[i], b[i])), origin: point(element.origin) };
  }
  if (isMesh(element)) return { ...element, origin: point(element.origin) };
  const other: IOtherElement = element;
  return { ...other, ...(isVec3(other.position) ? { position: point(other.position) } : {}), ...(isVec3(other.origin) ? { origin: point(other.origin) } : {}) };
}

const translateElement = (element: IElement, d: Vec3): IElement => mapElementPoints(element, (p) => tidyVec(add(p, d)));
const translateGroup = (group: IGroup, d: Vec3): IGroup => ({ ...group, origin: tidyVec(add(group.origin, d)) });

/** Sets an element's rotation, leaving cubes without one when it stays zero (like add_cube). */
function withRotation(element: IElement, rotation: Vec3): IElement {
  if (isCube(element) && element.rotation === undefined && isZeroVec(rotation)) return element;
  return { ...element, rotation };
}

/** Replaces the groups and elements in `ids` through the given edits. */
function mapNodes(doc: IBBModel, ids: ReadonlySet<string>, group: (g: IGroup) => IGroup, element: (e: IElement) => IElement): IBBModel {
  return {
    ...doc,
    groups: doc.groups.map((entry) => (ids.has(entry.uuid) ? group(entry) : entry)),
    elements: doc.elements.map((entry) => (ids.has(entry.uuid) ? element(entry) : entry)),
  };
}

/**
 * Shift that keeps geometry in place when a node's pivot moves from `from` to
 * `to` under `rotation`: `(R⁻¹ − I)(from − to)`, zero for unrotated nodes.
 */
function pivotShift(rotation: Vec3, from: Vec3, to: Vec3): Vec3 {
  const d = sub(from, to);
  return tidyVec(sub(mulVec(transpose(eulerZYX(rotation)), d), d));
}

/**
 * Moves a group's, cube's or mesh's pivot to `pivot` (stored frame) without moving its geometry.
 *
 * @throws Error for locators and other elements without a pivot.
 */
function repivot(doc: IBBModel, index: IModelIndex, uuid: string, pivot: Vec3): IBBModel {
  const target = tidyVec(pivot);
  const group = index.groups.get(uuid);
  if (group) {
    const shift = pivotShift(group.rotation, group.origin, target);
    const inside = new Set(descendantsOf(index, uuid));
    const moved = isZeroVec(shift) ? doc : mapNodes(doc, inside, (g) => translateGroup(g, shift), (e) => translateElement(e, shift));
    return { ...moved, groups: moved.groups.map((entry) => (entry.uuid === uuid ? { ...entry, origin: target } : entry)) };
  }
  const element = index.elements.get(uuid);
  if (!element || !(isCube(element) || isMesh(element))) throw new Error(`${nodeName(index, uuid)} is a ${element?.type ?? "missing node"}; pivots apply to groups, cubes and meshes.`);
  const rotation = element.rotation ?? [0, 0, 0];
  const updated: IElement = isCube(element)
    ? (() => {
        const shift = pivotShift(rotation, element.origin, target);
        return { ...element, from: tidyVec(add(element.from, shift)), to: tidyVec(add(element.to, shift)), origin: target };
      })()
    : (() => {
        const offset = mulVec(transpose(eulerZYX(rotation)), sub(element.origin, target));
        const vertices = Object.fromEntries(Object.entries(element.vertices).map(([key, v]) => [key, tidyVec(add(v, offset))]));
        return { ...element, vertices, origin: target };
      })();
  return { ...doc, elements: doc.elements.map((entry) => (entry.uuid === uuid ? updated : entry)) };
}

/** A unique name among `taken`, suffixing `_2`, `_3`, ... like Blockbench's `createUniqueName`. */
function uniqueName(name: string, taken: ReadonlySet<string>): string {
  if (!taken.has(name)) return name;
  const suffix = Array.from({ length: taken.size + 1 }, (_, i) => i + 2).find((n) => !taken.has(`${name}_${n}`));
  return `${name}_${suffix}`;
}

/** Renames new groups whose names collide, since bone names must be unique for export and animation. */
function uniqueGroupNames(existing: readonly IGroup[], added: readonly IGroup[]): IGroup[] {
  const taken = new Set(existing.map((group) => group.name));
  return added.map((group) => {
    const name = uniqueName(group.name, taken);
    taken.add(name);
    return name === group.name ? group : { ...group, name };
  });
}

/** Adds new nodes under `parent`, keeping group names unique. */
function insertNodes(doc: IBBModel, parent: string | null, node: OutlinerNode, groups: readonly IGroup[], elements: readonly IElement[]): IBBModel {
  return {
    ...doc,
    groups: [...doc.groups, ...uniqueGroupNames(doc.groups, groups)],
    elements: [...doc.elements, ...elements],
    outliner: insertNode(doc.outliner, parent, node),
  };
}

/** Name a node ended up with after {@link insertNodes}. */
const finalName = (doc: IBBModel, uuid: string): string => doc.groups.find((g) => g.uuid === uuid)?.name ?? doc.elements.find((e) => e.uuid === uuid)?.name ?? uuid;

/** Where copies go: omitted keeps them beside the source, null is the root. */
function resolveParent(index: IModelIndex, ref: string | null | undefined, source: string): string | null {
  if (ref === null) return null;
  if (ref === undefined) return index.placement.get(source)?.parent ?? null;
  return resolveNode(index, ref, ["group"]).uuid;
}

/** A group shaped like the ones `add_group` writes. */
function newGroup(name: string, origin: Vec3, rotation: Vec3 = [0, 0, 0]): IGroup {
  return { name, uuid: crypto.randomUUID(), origin: tidyVec(origin), rotation, export: true, visibility: true, mirror_uv: false, reset: false, color: 0, autouv: 0, shade: true, locked: false };
}

/** A copied subtree with fresh UUIDs. */
interface IClone {
  root: string;
  groups: IGroup[];
  elements: IElement[];
  node: OutlinerNode;
}

/**
 * Copies a node and everything inside it with fresh UUIDs, deep-copying every
 * field so the copy never shares objects with the source.
 *
 * @param nameOf - New name from the source name; `isRoot` marks the copied node itself.
 */
function cloneSubtree(doc: IBBModel, index: IModelIndex, uuid: string, nameOf: (name: string, isRoot: boolean) => string): IClone {
  const groups: IGroup[] = [];
  const elements: IElement[] = [];
  const visit = (node: OutlinerNode, isRoot: boolean): OutlinerNode[] => {
    const id = isGroupRef(node) ? node.uuid : node;
    const fresh = crypto.randomUUID();
    const group = index.groups.get(id);
    if (group) {
      groups.push({ ...structuredClone(group), uuid: fresh, name: nameOf(group.name, isRoot) });
      const children = isGroupRef(node) ? node.children.flatMap((child) => visit(child, false)) : [];
      return [{ ...(isGroupRef(node) ? structuredClone({ ...node, children: [] }) : groupRef(fresh)), uuid: fresh, children }];
    }
    const element = index.elements.get(id);
    if (!element) return [];
    elements.push({ ...structuredClone(element), uuid: fresh, name: nameOf(element.name, isRoot) });
    return [fresh];
  };
  const source = findNode(doc.outliner, uuid) ?? (index.groups.has(uuid) ? groupRef(uuid) : uuid);
  const [node] = visit(source, true);
  if (node === undefined) throw new Error(`${uuid} is not a group or element.`);
  return { root: isGroupRef(node) ? node.uuid : node, groups, elements, node };
}

/** Throws when one target sits inside another, or a target repeats. */
function assertDisjointTargets(index: IModelIndex, targets: readonly string[]): void {
  const listed = new Set(targets);
  if (listed.size !== targets.length) throw new Error("targets lists the same node twice.");
  targets.forEach((uuid) => {
    const outer = ancestorsOf(index, uuid).find((ancestor) => listed.has(ancestor));
    if (outer) throw new Error(`${nodeName(index, uuid)} is inside ${nodeName(index, outer)}, which is also a target; list only ${nodeName(index, outer)}.`);
  });
}

// ---------------------------------------------------------------------------
// Cube building (mirrors add_cube's saved shape)
// ---------------------------------------------------------------------------

/** Formats with `box_uv_float_size: true` (js/formats/java/modded_entity.ts); others floor box-UV sizes. */
const FLOAT_BOX_UV_FORMATS: ReadonlySet<string> = new Set(["modded_entity"]);

/** Recomputes box-UV faces, like `refreshBoxUv` in operations.ts (`Cube.preview_controller.updateUV`). */
function refreshBoxUv(cube: ICube, meta: IBBModel["meta"]): ICube {
  if (!(cube.box_uv ?? meta.box_uv)) return cube;
  const size = boxUvSize(cube.from, cube.to, FLOAT_BOX_UV_FORMATS.has(meta.model_format));
  const layout = computeBoxUv(size, cube.uv_offset ?? [0, 0], cube.mirror_uv === true);
  const faces = Object.fromEntries(CUBE_FACES.map((face) => {
    const existing: ICubeFace | undefined = cube.faces[face];
    if (existing?.texture === null) return [face, existing];
    return [face, { ...existing, uv: layout[face] }];
  }));
  return { ...cube, faces };
}

interface ICubeInit {
  name: string;
  from: Vec3;
  to: Vec3;
  origin: Vec3;
  rotation?: Vec3;
  texture?: number;
}

/** A new cube with the fields and default UVs `add_cube` writes. */
function buildCube(doc: IBBModel, init: ICubeInit): ICube {
  const from = tidyVec(vec3((a) => Math.min(init.from[a], init.to[a])));
  const to = tidyVec(vec3((a) => Math.max(init.from[a], init.to[a])));
  const defaults = defaultFaceUv(from, to, doc.resolution);
  const faces = Object.fromEntries(CUBE_FACES.map((face) => [face, { uv: defaults[face], ...(init.texture === undefined ? {} : { texture: init.texture }) }]));
  const rotation = init.rotation && !isZeroVec(init.rotation) ? { rotation: tidyVec(init.rotation) } : {};
  const cube: ICube = {
    name: init.name,
    box_uv: doc.meta.box_uv,
    rescale: false,
    locked: false,
    light_emission: 0,
    render_order: "default",
    allow_mirror_modeling: true,
    from,
    to,
    autouv: 0,
    color: 0,
    origin: tidyVec(init.origin),
    ...rotation,
    faces,
    type: "cube",
    uuid: crypto.randomUUID(),
  };
  return refreshBoxUv(cube, doc.meta);
}

// ---------------------------------------------------------------------------
// mirror
// ---------------------------------------------------------------------------

/** Copies nodes mirrored across a plane: bilateral symmetry in one operation. */
export const mirrorOp = z.object({
  op: z.literal("mirror"),
  targets: z.array(nodeRef).min(1).describe("Cubes, meshes, locators or groups; a group is mirrored with everything inside it."),
  axis: axisSchema.default("x").describe("Axis the mirror flips; x mirrors left and right."),
  plane: z.number().optional().describe("Mirror plane position on that axis. Defaults to 8 in java_block (the block center), else 0."),
  rename: z
    .string()
    .min(1)
    .default("auto")
    .describe("auto swaps side words like Blockbench (x: right/left, R/L, r/l as separate tokens such as _l; y: top/bottom; z: back/front) and appends _mirror when none is found. Any other value names the copies, with {name} for the source name; without {name} it names the single target's copy and its contents are renamed like auto."),
  parent: z.string().min(1).nullable().optional().describe("Group for the copies; omitted keeps each copy beside its source, null puts it at the root."),
  uv: z
    .enum(["mirror_share", "copy"])
    .default("mirror_share")
    .describe("mirror_share flips cube UVs like Blockbench's Cube.flip (box UV toggles mirror_uv on x); copy keeps cube faces untouched. Mesh UVs stay on their vertices either way, so mesh textures mirror."),
});

const FLIP_PAIRS: Readonly<Record<AxisIndex, readonly (readonly [string, string])[]>> = {
  0: [["right", "left"], ["Right", "Left"], ["RIGHT", "LEFT"], ["R", "L"], ["r", "l"]],
  1: [["top", "bottom"], ["Top", "Bottom"], ["TOP", "BOTTOM"]],
  2: [["back", "front"], ["rear", "front"], ["Back", "Front"], ["Rear", "Front"], ["BACK", "FRONT"], ["REAR", "FRONT"]],
};

/**
 * Port of `flipNameOnAxis` (js/modeling/transform.js): swaps the first side
 * word found; single letters only match as separate tokens (`arm_l`, `L.arm`).
 *
 * @returns The flipped name, or `undefined` when no side word matched.
 */
export function flipName(name: string, axis: AxisIndex): string | undefined {
  const replace = (from: string, to: string): string | undefined => {
    if (!name.includes(from)) return undefined;
    const pattern = from.length === 1 ? new RegExp(`(?<=^|[_. -])${from}(?=[_. -]|$)`) : from;
    const flipped = name.replace(pattern, to);
    return flipped === name ? undefined : flipped;
  };
  return FLIP_PAIRS[axis].reduce<string | undefined>((found, [a, b]) => found ?? replace(a, b) ?? replace(b, a), undefined);
}

/** Negates every rotation component except the mirror axis (reflection conjugates the rotation). */
const negateOthers = (rotation: Vec3, axis: AxisIndex): Vec3 => tidyVec(rotation.map((value, i) => (i === axis ? value : -value)));

const SWAPPED_FACES: Readonly<Record<AxisIndex, readonly [CubeFaceName, CubeFaceName]>> = { 0: ["west", "east"], 1: ["up", "down"], 2: ["south", "north"] };

/** `mirrorUVX` of `Cube.flip`: swaps U ends, or V ends on a face turned 90/270°. */
function mirrorUvX(face: ICubeFace, skipRotation = false): ICubeFace {
  if (!skipRotation && (face.rotation === 90 || face.rotation === 270)) return mirrorUvY(face, true);
  return { ...face, uv: [face.uv[2], face.uv[1], face.uv[0], face.uv[3]] };
}

/** `mirrorUVY` of `Cube.flip`: swaps V ends, or U ends on a face turned 90/270°. */
function mirrorUvY(face: ICubeFace, skipRotation = false): ICubeFace {
  if (!skipRotation && (face.rotation === 90 || face.rotation === 270)) return mirrorUvX(face, true);
  return { ...face, uv: [face.uv[0], face.uv[3], face.uv[2], face.uv[1]] };
}

/**
 * Face part of `Cube.flip`: swaps the two faces on the mirror axis, then
 * mirrors every face's UV. Unlike Blockbench, a Java `cullface` naming one of
 * the swapped sides is swapped too, so the copy culls against the right neighbor.
 */
function mirrorCubeFaces(faces: ICube["faces"], axis: AxisIndex): ICube["faces"] {
  const [a, b] = SWAPPED_FACES[axis];
  const swapCull = (face: ICubeFace): ICubeFace => {
    if (face.cullface === a) return { ...face, cullface: b };
    return face.cullface === b ? { ...face, cullface: a } : face;
  };
  const swapped: Partial<Record<CubeFaceName, ICubeFace>> = Object.fromEntries(
    CUBE_FACES.flatMap((face) => {
      const sourceName = face === a ? b : face === b ? a : face;
      const source = faces[sourceName];
      return source ? [[face, swapCull(source)]] : [];
    }),
  );
  const sideFlip = axis === 1 ? mirrorUvY : mirrorUvX;
  const capFlip = axis === 0 ? mirrorUvX : mirrorUvY;
  return Object.fromEntries(
    Object.entries(swapped).map(([face, data]) => [face, face === "up" || face === "down" ? capFlip(data) : sideFlip(data)]),
  );
}

/** Port of `Cube.flip(axis, center)` on a copy. */
function mirrorCube(cube: ICube, axis: AxisIndex, plane: number, uv: "mirror_share" | "copy", meta: IBBModel["meta"]): ICube {
  const flip = (value: number): number => tidy(2 * plane - value);
  const from: Vec3 = [...cube.from];
  const to: Vec3 = [...cube.to];
  const origin: Vec3 = [...cube.origin];
  from[axis] = flip(cube.to[axis]);
  to[axis] = flip(cube.from[axis]);
  origin[axis] = flip(cube.origin[axis]);
  const moved: ICube = { ...cube, from, to, origin, ...(cube.rotation ? { rotation: negateOthers(cube.rotation, axis) } : {}) };
  if (uv === "copy") return moved;
  const boxUv = cube.box_uv ?? meta.box_uv;
  const mirrored: ICube = { ...moved, faces: mirrorCubeFaces(cube.faces, axis), ...(boxUv && axis === 0 ? { mirror_uv: !cube.mirror_uv } : {}) };
  return refreshBoxUv(mirrored, meta);
}

/** Port of `Mesh.flipSelection` in object mode: negated vertices, inverted faces so normals stay outward. */
function mirrorMesh(mesh: IMesh, axis: AxisIndex, plane: number): IMesh {
  const vertices = Object.fromEntries(Object.entries(mesh.vertices).map(([key, v]) => [key, v.map((value, i) => (i === axis ? -value || 0 : value)) as Vec3]));
  const faces = Object.fromEntries(Object.entries(mesh.faces).map(([key, face]) => [key, invertFace(face)]));
  const origin: Vec3 = [...mesh.origin];
  origin[axis] = tidy(2 * plane - mesh.origin[axis]);
  return { ...mesh, vertices, faces, origin, ...(mesh.rotation ? { rotation: negateOthers(mesh.rotation, axis) } : {}) };
}

/** Mirrors any element: cubes and meshes as above, locators like `Locator.flip`. */
function mirrorElement(element: IElement, axis: AxisIndex, plane: number, uv: "mirror_share" | "copy", meta: IBBModel["meta"]): IElement {
  if (isCube(element)) return mirrorCube(element, axis, plane, uv, meta);
  if (isMesh(element)) return mirrorMesh(element, axis, plane);
  const flipPoint = (p: Vec3): Vec3 => tidyVec(p.map((value, i) => (i === axis ? 2 * plane - value : value)));
  const moved = mapElementPoints(element, flipPoint);
  return isVec3(moved.rotation) ? { ...moved, rotation: negateOthers(moved.rotation, axis) } : moved;
}

/**
 * Copies nodes mirrored across a plane, renaming side words like Blockbench.
 *
 * @throws Error for unknown, repeated or nested targets, or a literal rename with several targets.
 */
export function applyMirror(doc: IBBModel, op: z.infer<typeof mirrorOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const axis = AXIS_INDEX[op.axis];
  const plane = op.plane ?? modelCenter(doc)[axis];
  const sources = op.targets.map((ref) => resolveNode(index, ref).uuid);
  assertDisjointTargets(index, sources);
  const literal = op.rename !== "auto" && !op.rename.includes("{name}");
  if (literal && sources.length > 1) throw new Error(`rename "${op.rename}" names one copy but ${sources.length} targets were given; use {name} in it (such as "{name}_copy") or rename "auto".`);
  const auto = (name: string): string => flipName(name, axis) ?? `${name}_mirror`;
  const nameOf = (name: string, isRoot: boolean): string => {
    if (op.rename === "auto") return auto(name);
    if (!literal) return op.rename.replaceAll("{name}", name);
    return isRoot ? op.rename : auto(name);
  };
  const result = sources.reduce<{ doc: IBBModel; roots: string[]; pairs: string[] }>((state, source) => {
    const clone = cloneSubtree(doc, index, source, nameOf);
    const groups = clone.groups.map((group) => ({ ...group, origin: tidyVec(group.origin.map((value, i) => (i === axis ? 2 * plane - value : value))), rotation: negateOthers(group.rotation, axis) }));
    const elements = clone.elements.map((element) => mirrorElement(element, axis, plane, op.uv, doc.meta));
    const next = insertNodes(state.doc, resolveParent(index, op.parent, source), clone.node, groups, elements);
    const count = groups.length + elements.length;
    return { doc: next, roots: [...state.roots, clone.root], pairs: [...state.pairs, `${nodeName(index, source)} -> ${finalName(next, clone.root)} (${count} node${count === 1 ? "" : "s"})`] };
  }, { doc, roots: [], pairs: [] });
  const [first = ""] = result.roots;
  return [result.doc, { op: op.op, uuid: first, name: finalName(result.doc, first), detail: `mirrored across ${op.axis} = ${plane}: ${result.pairs.join("; ")}` }];
}

// ---------------------------------------------------------------------------
// duplicate
// ---------------------------------------------------------------------------

/** Linear and radial arrays: copies a node `count` times with stepped offset, rotation and scale. */
export const duplicateOp = z.object({
  op: z.literal("duplicate"),
  target: nodeRef.describe("Cube, mesh, locator or group; a group is copied with everything inside it."),
  count: z.number().int().min(1).max(64).describe("Number of copies (the source stays)."),
  offset: vec3Schema.optional().describe("Translation per copy: copy i moves by offset × i."),
  rotate: z
    .object({
      pivot: vec3Schema.optional().describe("Point the ring turns about. Defaults to [8, 8, 8] in java_block, else [0, 0, 0]."),
      axis: axisSchema,
      step_deg: z.number().optional().describe("Degrees per copy: copy i turns by step_deg × i."),
      full_circle: z.boolean().optional().describe("Spreads the source and its copies evenly around 360°: step_deg = 360 / (count + 1)."),
    })
    .optional()
    .describe("Radial array: give step_deg or full_circle."),
  scale_step: vec3Schema.optional().describe("Scale per copy about the target's pivot: copy i is scaled by scale_step^i (such as [0.8, 0.8, 0.8] to taper)."),
  name: z.string().min(1).optional().describe("Copy name; {i} is the copy number from 1. Defaults to <source>_{i}; a name without {i} gets _<i>. Nodes inside a copied group get _<i>."),
  parent: z.string().min(1).nullable().optional().describe("Group for the copies; omitted keeps them beside the source, null puts them at the root."),
});

interface IStep {
  /** Per-axis scale about `center`. */
  scale?: Vec3;
  center: Vec3;
  axis: AxisIndex;
  degrees: number;
  pivot: Vec3;
  offset: Vec3;
}

/** Scales a cloned element's stored geometry about `center` (mesh vertices scale in place). */
function scaleElement(element: IElement, factor: Vec3, center: Vec3): IElement {
  const point = (p: Vec3): Vec3 => tidyVec(vec3((a) => center[a] + factor[a] * (p[a] - center[a])));
  const moved = mapElementPoints(element, point);
  if (!isMesh(moved)) return moved;
  return { ...moved, vertices: Object.fromEntries(Object.entries(moved.vertices).map(([key, v]) => [key, tidyVec(vec3((a) => v[a] * factor[a]))])) };
}

/**
 * Applies one array step to a clone: scale about the source pivot, then the
 * rigid move `S(p) = R·(p − pivot) + pivot + offset`.
 *
 * In bone formats the clone moves as a whole (shifted so its root pivot lands
 * on S(pivot)) and only the root turns, which is exact for any nesting. Where
 * groups do not rotate (java_block), every element turns about its own pivot
 * instead and group origins just follow S.
 */
function stepClone(clone: IClone, step: IStep, bones: boolean): IClone {
  const scaled: IClone = step.scale
    ? (() => {
        const factor = step.scale;
        const point = (p: Vec3): Vec3 => tidyVec(vec3((a) => step.center[a] + factor[a] * (p[a] - step.center[a])));
        return { ...clone, groups: clone.groups.map((g) => ({ ...g, origin: point(g.origin) })), elements: clone.elements.map((e) => scaleElement(e, factor, step.center)) };
      })()
    : clone;
  const turn = aboutPivot(step.pivot, vec3((i) => (i === step.axis ? step.degrees : 0)), step.offset);
  const moveOf = (pivot: Vec3): Vec3 => sub(apply(turn, pivot), pivot);
  const rootGroup = scaled.groups.find((group) => group.uuid === scaled.root);
  if (rootGroup && bones) {
    const d = moveOf(rootGroup.origin);
    return {
      ...scaled,
      groups: scaled.groups.map((group) => {
        const moved = translateGroup(group, d);
        return group.uuid === scaled.root ? { ...moved, rotation: prependAxisRotation(group.rotation, step.axis, step.degrees) } : moved;
      }),
      elements: scaled.elements.map((element) => translateElement(element, d)),
    };
  }
  const elements = scaled.elements.map((element) => {
    const pivot = elementPivot(element);
    if (!pivot) return element;
    const moved = translateElement(element, moveOf(pivot));
    const rotation = isVec3(moved.rotation) ? moved.rotation : ([0, 0, 0] as Vec3);
    return step.degrees === 0 ? moved : withRotation(moved, prependAxisRotation(rotation, step.axis, step.degrees));
  });
  const groups = scaled.groups.map((group) => ({ ...group, origin: tidyVec(apply(turn, group.origin)) }));
  return { ...scaled, groups, elements };
}

/**
 * Copies a node `count` times along a line, around a ring, with a taper, or any mix.
 *
 * @throws Error for a missing target, a rotate block without step_deg or full_circle (or with both), or a non-positive scale_step.
 */
export function applyDuplicate(doc: IBBModel, op: z.infer<typeof duplicateOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const source = resolveNode(index, op.target).uuid;
  const sourceName = nodeName(index, source);
  if (op.rotate && op.rotate.step_deg !== undefined && op.rotate.full_circle) throw new Error("rotate takes step_deg or full_circle, not both.");
  if (op.rotate && op.rotate.step_deg === undefined && !op.rotate.full_circle) throw new Error("rotate needs step_deg (degrees per copy) or full_circle: true.");
  if (op.scale_step && op.scale_step.some((value) => value <= 0)) throw new Error("scale_step values must be greater than 0.");
  const stepDeg = op.rotate ? (op.rotate.full_circle ? 360 / (op.count + 1) : (op.rotate.step_deg ?? 0)) : 0;
  const pivot = op.rotate?.pivot ?? modelCenter(doc);
  const axis = AXIS_INDEX[op.rotate?.axis ?? "y"];
  const sourceElement = index.elements.get(source);
  const center = index.groups.get(source)?.origin ?? (sourceElement ? elementPivot(sourceElement) : undefined) ?? [0, 0, 0];
  const template = op.name ?? `${sourceName}_{i}`;
  const parent = resolveParent(index, op.parent, source);
  const bones = hasBones(doc);
  const copies = Array.from({ length: op.count }, (_, n) => n + 1);
  const result = copies.reduce<{ doc: IBBModel; roots: string[] }>((state, i) => {
    const rootName = template.includes("{i}") ? template.replaceAll("{i}", String(i)) : `${template}_${i}`;
    const clone = cloneSubtree(doc, index, source, (name, isRoot) => (isRoot ? rootName : `${name}_${i}`));
    const step: IStep = {
      ...(op.scale_step ? { scale: vec3((a) => (op.scale_step?.[a] ?? 1) ** i) } : {}),
      center,
      axis,
      degrees: stepDeg * i,
      pivot,
      offset: vec3((a) => (op.offset?.[a] ?? 0) * i),
    };
    const moved = stepClone(clone, step, bones);
    return { doc: insertNodes(state.doc, parent, moved.node, moved.groups, moved.elements), roots: [...state.roots, moved.root] };
  }, { doc, roots: [] });
  const [first = ""] = result.roots;
  const ring = op.rotate ? `, ${tidy(stepDeg, 4)}° steps about ${op.rotate.axis} through [${pivot.join(", ")}]` : "";
  const overlap = !op.offset && !op.rotate && !op.scale_step ? " (no offset, rotate or scale_step: copies overlap the source)" : "";
  return [result.doc, { op: op.op, uuid: first, name: finalName(result.doc, first), detail: `${op.count} cop${op.count === 1 ? "y" : "ies"} of ${sourceName}${ring}${overlap}` }];
}

// ---------------------------------------------------------------------------
// attach and auto_pivot
// ---------------------------------------------------------------------------

/** Moves a node so it sits flush (or seated) on a side of another node. */
export const attachOp = z.object({
  op: z.literal("attach"),
  target: nodeRef.describe("Cube, mesh or group to move; a group moves with everything inside it."),
  to: nodeRef.describe("Cube, mesh or group to sit against; when it contains target, target's own geometry is left out of its bounds."),
  side: z.enum(["top", "bottom", "north", "south", "east", "west"]).describe("Side of `to` to land on: top +Y, bottom -Y, north -Z, south +Z, east +X, west -X."),
  align: fixedArray(z.number().min(-1).max(1), 2)
    .default([0, 0])
    .describe("Placement along the side's two tangent axes (top/bottom: x, z; north/south: x, y; east/west: z, y): -1 lines up the low edges, 0 centers, 1 lines up the high edges."),
  gap: z.number().min(0).default(0).describe("Clearance between the two, in units."),
  seat: z.number().min(0).default(0).describe("How far target sinks into `to`, for an overlapping joint without visible seams."),
  auto_pivot: z.boolean().default(false).describe("Also move target's pivot to the middle of the contact region (a ready joint), keeping its geometry in place."),
});

const SIDES = {
  top: { axis: 1, sign: 1, tangents: [0, 2] },
  bottom: { axis: 1, sign: -1, tangents: [0, 2] },
  north: { axis: 2, sign: -1, tangents: [0, 1] },
  south: { axis: 2, sign: 1, tangents: [0, 1] },
  east: { axis: 0, sign: 1, tangents: [2, 1] },
  west: { axis: 0, sign: -1, tangents: [2, 1] },
} as const satisfies Record<string, { axis: AxisIndex; sign: 1 | -1; tangents: readonly [AxisIndex, AxisIndex] }>;

/**
 * Moves `target` flush against a side of `to`, measured on world bounds and
 * applied in target's parent frame.
 *
 * @throws Error when either node has no geometry, they are the same node, or target contains `to`.
 */
export function applyAttach(doc: IBBModel, op: z.infer<typeof attachOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const target = resolveNode(index, op.target).uuid;
  const host = resolveNode(index, op.to).uuid;
  if (target === host) throw new Error("target and to are the same node.");
  const moving = subtreeSet(index, target);
  if (moving.has(host)) throw new Error(`${op.to} is inside ${op.target}; attach target to something outside it.`);
  const own = requireBounds(index, target);
  const base = requireBounds(index, host, moving);
  const side = SIDES[op.side];
  const net = op.gap - op.seat;
  const delta = vec3((axis) => {
    if (axis === side.axis) return side.sign > 0 ? base.max[axis] + net - own.min[axis] : base.min[axis] - net - own.max[axis];
    const align = op.align[(side.tangents as readonly number[]).indexOf(axis)] ?? 0;
    const hostHalf = (base.max[axis] - base.min[axis]) / 2;
    const ownHalf = (own.max[axis] - own.min[axis]) / 2;
    return centerOf(base)[axis] + align * (hostHalf - ownHalf) - centerOf(own)[axis];
  });
  const frame = parentFrame(index, target);
  const local = tidyVec(mulVec(transpose(frame.m), delta));
  const moved = mapNodes(doc, moving, (g) => translateGroup(g, local), (e) => translateElement(e, local));
  const placed = `moved by [${local.join(", ")}] onto the ${op.side} of ${nodeName(index, host)}`;
  if (!op.auto_pivot) return [moved, { op: op.op, uuid: target, name: nodeName(index, target), detail: placed }];
  const landed: IAabb = { min: add(own.min, delta), max: add(own.max, delta) };
  const pivot = toFrame(frame, contactCenter(landed, base));
  const pivoted = repivot(moved, indexModel(moved), target, pivot);
  return [pivoted, { op: op.op, uuid: target, name: nodeName(index, target), detail: `${placed}; pivot [${tidyVec(pivot).join(", ")}]` }];
}

/** Moves pivots to joints or bounds landmarks without moving geometry. */
export const autoPivotOp = z.object({
  op: z.literal("auto_pivot"),
  targets: z.array(nodeRef).min(1).describe("Groups, cubes or meshes."),
  rule: z
    .enum(["joint", "center", "bottom_center", "top_center", "parent"])
    .describe("joint: middle of where the node meets its parent group's own geometry (a hip, shoulder or neck); falls back to center at the root and top_center when the parent has no geometry. center / bottom_center / top_center: of the node's world bounds. parent: the parent group's pivot."),
});

/** World point for a pivot rule, and the rule actually used. */
function pivotPoint(index: IModelIndex, uuid: string, rule: z.infer<typeof autoPivotOp>["rule"]): { point: Vec3; used: string } {
  const parent = index.placement.get(uuid)?.parent ?? null;
  if (rule === "parent") {
    if (parent === null) throw new Error(`${nodeName(index, uuid)} is at the root; rule parent needs a parent group.`);
    // A group's pivot is a fixed point of its own transform, so it reads the same in the child's frame.
    const origin = index.groups.get(parent)?.origin ?? [0, 0, 0];
    return { point: apply(groupTransforms(index)(parent), origin), used: "parent" };
  }
  const own = requireBounds(index, uuid);
  const center = centerOf(own);
  const top: Vec3 = [center[0], own.max[1], center[2]];
  if (rule === "center") return { point: center, used: rule };
  if (rule === "top_center") return { point: top, used: rule };
  if (rule === "bottom_center") return { point: [center[0], own.min[1], center[2]], used: rule };
  if (parent === null) return { point: center, used: "center (no parent group)" };
  const skip = subtreeSet(index, uuid);
  const direct = directElementsOf(index, parent).filter((id) => !skip.has(id) && isSolid(index.elements.get(id)));
  const host = boundsOf(index, direct.length ? direct : [...subtreeSet(index, parent)].filter((id) => !skip.has(id)));
  if (!host) return { point: top, used: "top_center (parent has no geometry)" };
  return { point: contactCenter(own, host), used: "joint" };
}

/**
 * Sets each target's pivot by a rule, keeping its geometry where it is.
 *
 * @throws Error for unknown targets, nodes without geometry, or rule parent at the root.
 */
export function applyAutoPivot(doc: IBBModel, op: z.infer<typeof autoPivotOp>): [IBBModel, ICraftOpResult] {
  const result = op.targets.reduce<{ doc: IBBModel; notes: string[] }>((state, ref) => {
    const index = indexModel(state.doc);
    const uuid = resolveNode(index, ref).uuid;
    const { point, used } = pivotPoint(index, uuid, op.rule);
    const pivot = tidyVec(toFrame(parentFrame(index, uuid), point));
    return { doc: repivot(state.doc, index, uuid, pivot), notes: [...state.notes, `${nodeName(index, uuid)} -> [${pivot.join(", ")}] (${used})`] };
  }, { doc, notes: [] });
  return [result.doc, { op: op.op, detail: result.notes.join("; ") }];
}

// ---------------------------------------------------------------------------
// add_stack
// ---------------------------------------------------------------------------

/** Footprint axes per stack axis: [first, second]. */
const TANGENTS: Readonly<Record<AxisIndex, readonly [AxisIndex, AxisIndex]>> = { 0: [1, 2], 1: [0, 2], 2: [0, 1] };

/** Tiered cubes stacked without gaps: domes, caps, spires, chimneys, pillars, collars. */
export const addStackOp = z.object({
  op: z.literal("add_stack"),
  name: z.string().min(1),
  parent: parentRef,
  axis: axisSchema.default("y").describe("Stack direction; tiers grow toward +axis."),
  base: vec3Schema.describe("Center of the first tier's base face."),
  segments: z
    .array(
      z.object({
        size: fixedArray(z.number().positive(), 2).optional().describe("Footprint on the other two axes (y stack: [x, z]; x stack: [y, z]; z stack: [x, y]). Defaults to the previous tier's footprint; the first tier needs one."),
        height: z.number().positive(),
        inset: z.number().min(0).optional().describe("Shrinks the footprint by this much on every side; without size it steps in from the previous tier, for tapers."),
        offset: fixedArray(z.number(), 2).optional().describe("Shift of this tier's center from base on the footprint axes."),
        rotation: z.number().optional().describe("Degrees about the stack axis through the tier's center."),
        name: z.string().min(1).optional().describe("Defaults to <name>_<tier number>."),
      }),
    )
    .min(1)
    .max(64)
    .describe("Tiers from the base outward."),
  texture: textureRef.optional(),
  group: z.boolean().default(true).describe("Wrap the tiers in a group named name, pivoted at base."),
});

/**
 * Builds a stack of cubes, each tier starting where the previous one ends.
 *
 * @throws Error when the first tier has no size or an inset leaves no footprint.
 */
export function applyAddStack(doc: IBBModel, op: z.infer<typeof addStackOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const parent = op.parent ? resolveNode(index, op.parent, ["group"]).uuid : null;
  const axis = AXIS_INDEX[op.axis];
  const [t1, t2] = TANGENTS[axis];
  const texture = op.texture === undefined ? undefined : textureIndex(doc, op.texture);
  const built = op.segments.reduce<{ cubes: ICube[]; cursor: number; size: readonly [number, number] | undefined }>((state, segment, i) => {
    const start = segment.size ?? state.size;
    if (!start) throw new Error("The first segment needs a size.");
    const inset = segment.inset ?? 0;
    const size: [number, number] = [start[0] - 2 * inset, start[1] - 2 * inset];
    if (size[0] <= 0 || size[1] <= 0) throw new Error(`Segment ${i + 1}: inset ${inset} leaves no footprint (${start[0]} × ${start[1]}).`);
    const center = vec3((a) => (a === t1 ? op.base[a] + (segment.offset?.[0] ?? 0) : a === t2 ? op.base[a] + (segment.offset?.[1] ?? 0) : state.cursor));
    const half = vec3((a) => (a === t1 ? size[0] / 2 : a === t2 ? size[1] / 2 : 0));
    const from = vec3((a) => (a === axis ? state.cursor : center[a] - half[a]));
    const to = vec3((a) => (a === axis ? state.cursor + segment.height : center[a] + half[a]));
    const rotation = segment.rotation ? vec3((a) => (a === axis ? (segment.rotation ?? 0) : 0)) : undefined;
    const cube = buildCube(doc, { name: segment.name ?? `${op.name}_${i + 1}`, from, to, origin: center, ...(rotation ? { rotation } : {}), ...(texture === undefined ? {} : { texture }) });
    return { cubes: [...state.cubes, cube], cursor: state.cursor + segment.height, size };
  }, { cubes: [], cursor: op.base[axis], size: undefined });
  const detail = `${built.cubes.length} tier${built.cubes.length === 1 ? "" : "s"}, ${op.axis} ${tidy(op.base[axis])} to ${tidy(built.cursor)}`;
  if (!op.group) {
    const next = built.cubes.reduce((state, cube) => insertNodes(state, parent, cube.uuid, [], [cube]), doc);
    const [first] = built.cubes;
    return [next, { op: op.op, uuid: first?.uuid, name: first?.name, detail }];
  }
  const group = newGroup(op.name, op.base);
  const next = insertNodes(doc, parent, { ...groupRef(group.uuid), children: built.cubes.map((cube) => cube.uuid) }, [group], built.cubes);
  return [next, { op: op.op, uuid: group.uuid, name: finalName(next, group.uuid), detail }];
}

// ---------------------------------------------------------------------------
// Lofted meshes shared by add_profile and add_sweep
// ---------------------------------------------------------------------------

/** One cross-section ring; an empty `points` list is a pole (the surface closes to `center`). */
interface IRing {
  center: Vec3;
  points: readonly Vec3[];
}

/**
 * Ring points for `sides` segments with flat sides facing the frame axes
 * (Blockbench's `align_edges`): rotated half a side and widened so `radius`
 * is the distance to each flat side.
 */
function ringPoints(center: Vec3, u: Vec3, v: Vec3, radius: number, sides: number): Vec3[] {
  const widened = radius / Math.cos(Math.PI / sides);
  return Array.from({ length: sides }, (_, j) => {
    const angle = (2 * Math.PI * (j + 0.5)) / sides;
    return add(center, add(scale(u, widened * Math.cos(angle)), scale(v, widened * Math.sin(angle))));
  });
}

/**
 * Lofts rings into a mesh. Each ring must be built as `center + cos·N + sin·B`
 * with `B = T × N` (T pointing to the next ring); the side quads
 * `[ring i at j, j+1, ring i+1 at j+1, j]` then face outward, and so do the
 * caps (start reversed, end forward). Side faces get a cylindrical UV over the
 * whole UV space (u around, v along the loft); caps are fans (one face up to
 * 4 sides) mapped with Blockbench Auto UV.
 */
function loftMesh(rings: readonly IRing[], sides: number, caps: { start: boolean; end: boolean }, uvSize: UvSize, flipV: boolean): IMeshGeometry {
  const draft = MeshDraft.from(EMPTY_GEOMETRY);
  const keys = rings.map((ring) => (ring.points.length ? draft.addVertices(...ring.points) : draft.addVertices(ring.center)));
  const isPole = (i: number): boolean => (keys[i]?.length ?? 0) === 1;
  const keyAt = (i: number, j: number): string => {
    const ring = keys[i] ?? [];
    return (isPole(i) ? ring[0] : ring[j % sides]) ?? "";
  };
  const firstPoint = (ring: IRing): Vec3 => ring.points[0] ?? ring.center;
  const steps = rings.slice(1).map((ring, i) => length(sub(firstPoint(ring), firstPoint(rings[i] as IRing))));
  const total = steps.reduce((sum, step) => sum + step, 0) || 1;
  const along = steps.reduce<number[]>((acc, step) => [...acc, (acc.at(-1) ?? 0) + step / total], [0]);
  const [width, height] = uvSize;
  const vAt = (i: number): number => tidy((flipV ? 1 - (along[i] ?? 0) : (along[i] ?? 0)) * height, 4);
  const uvAt = (i: number, j: number, column: number): Vec2 => [tidy(((isPole(i) ? column + 0.5 : j) / sides) * width, 4), vAt(i)];
  const columns = Array.from({ length: sides }, (_, j) => j);
  rings.slice(1).forEach((_, i) => columns.forEach((j) => {
    const corners: [number, number][] = [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]];
    const entries = corners.map(([ri, rj]) => ({ key: keyAt(ri, rj), uv: uvAt(ri, rj, j) }));
    // A pole repeats one key around the quad; dropping the repeat keeps the winding.
    const distinct = entries.filter((entry, n) => entry.key !== entries[(n + entries.length - 1) % entries.length]?.key);
    if (distinct.length < 3) return;
    draft.addFaces(makeFace(distinct.map((entry) => entry.key), Object.fromEntries(distinct.map((entry) => [entry.key, entry.uv]))));
  }));
  const capKeys = [
    ...(caps.start && !isPole(0) ? capFaces(draft, keys[0] ?? [], rings[0]?.center ?? [0, 0, 0], true) : []),
    ...(caps.end && !isPole(rings.length - 1) ? capFaces(draft, keys.at(-1) ?? [], rings.at(-1)?.center ?? [0, 0, 0], false) : []),
  ];
  return autoUvFaces(draft.toGeometry(), capKeys, () => uvSize);
}

/** Closes a ring: one face up to 4 sides, else a fan around a center vertex. `reverse` caps the start. */
function capFaces(draft: MeshDraft, ring: readonly string[], center: Vec3, reverse: boolean): string[] {
  if (ring.length <= 4) return draft.addFaces(makeFace(reverse ? [...ring].reverse() : [...ring]));
  const [hub = ""] = draft.addVertices(center);
  return draft.addFaces(...ring.map((key, j) => {
    const next = ring[(j + 1) % ring.length] ?? key;
    return makeFace(reverse ? [hub, next, key] : [hub, key, next]);
  }));
}

/** Builds and inserts a lofted mesh element. */
function insertMesh(doc: IBBModel, parent: string | null, name: string, origin: Vec3, geometry: IMeshGeometry, texture: number | undefined): { doc: IBBModel; mesh: IMesh } {
  const built = buildMeshElement({ name, uuid: crypto.randomUUID(), origin: tidyVec(origin), rotation: [0, 0, 0], geometry: { vertices: Object.fromEntries(Object.entries(geometry.vertices).map(([key, v]) => [key, tidyVec(v)])), faces: geometry.faces } });
  const mesh = texture === undefined ? built : assignMeshTexture(built, texture);
  return { doc: insertNodes(doc, parent, mesh.uuid, [], [mesh]), mesh };
}

// ---------------------------------------------------------------------------
// add_profile
// ---------------------------------------------------------------------------

/** Revolved (lathe) forms: vases, domes, goblets, bells, wheels, columns. */
export const addProfileOp = z.object({
  op: z.literal("add_profile"),
  name: z.string().min(1),
  parent: parentRef,
  origin: vec3Schema.optional().describe("Point on the vertical (+Y) revolution axis where profile y = 0. Defaults to [8, 0, 8] in java_block, else [0, 0, 0]."),
  profile: z
    .array(fixedArray(z.number(), 2))
    .min(2)
    .max(64)
    .describe("[radius, y] points up the outer surface from the bottom; continue back down an inner wall for hollow forms (cups). Radius 0 closes the surface to a point."),
  sides: z
    .number()
    .int()
    .min(3)
    .max(32)
    .default(8)
    .describe("mesh: segments around, flat sides facing the axes so radius is the distance to each flat side. cubes: round(sides / 4) steps per quadrant (at most 4), made of non-overlapping slabs."),
  mode: z.enum(["mesh", "cubes"]).optional().describe("Defaults to mesh in the free format and cubes elsewhere."),
  cap_top: z.boolean().default(true).describe("mesh: close the last ring."),
  cap_bottom: z.boolean().default(true).describe("mesh: close the first ring."),
  texture: textureRef.optional(),
});

/** Non-overlapping slabs (half extents on x and z) whose outer corners sit on a 4k-gon with apothem `radius`. */
function steppedDisc(radius: number, steps: number): { x: number; zMin: number; zMax: number }[] {
  const circum = radius / Math.cos(Math.PI / (4 * steps));
  const corners = Array.from({ length: steps }, (_, m) => {
    const angle = ((2 * m + 1) * Math.PI) / (4 * steps);
    return { x: circum * Math.cos(angle), z: circum * Math.sin(angle) };
  });
  return corners.flatMap((corner, m) => {
    const inner = m === 0 ? 0 : (corners[m - 1]?.z ?? 0);
    if (m === 0) return [{ x: corner.x, zMin: -corner.z, zMax: corner.z }];
    return [{ x: corner.x, zMin: inner, zMax: corner.z }, { x: corner.x, zMin: -corner.z, zMax: -inner }];
  });
}

/**
 * Revolves a profile around the vertical axis into a mesh, or into stepped cube tiers.
 *
 * @throws Error for negative radii, repeated points, an all-zero profile, meshes in a format without them, or (cubes) a profile that goes back down.
 */
export function applyAddProfile(doc: IBBModel, op: z.infer<typeof addProfileOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const parent = op.parent ? resolveNode(index, op.parent, ["group"]).uuid : null;
  const mode = resolveMode(doc, op.mode, "mesh", "cubes");
  if (op.profile.some(([radius]) => radius < 0)) throw new Error("Profile radii must be 0 or more.");
  if (op.profile.every(([radius]) => radius === 0)) throw new Error("Every profile radius is 0; give the shape some width.");
  op.profile.slice(1).forEach(([r, y], i) => {
    const [pr, py] = op.profile[i] ?? [0, 0];
    if (pr === r && py === y) throw new Error(`Profile points ${i + 1} and ${i + 2} are the same; remove one.`);
  });
  const origin = op.origin ?? (doc.meta.model_format === "java_block" ? [8, 0, 8] : [0, 0, 0]);
  const texture = op.texture === undefined ? undefined : textureIndex(doc, op.texture);
  if (mode === "mesh") {
    // Frame N = +X, B = −Z so B = T × N for T = +Y: profiles listed bottom-up face outward.
    const rings: IRing[] = op.profile.map(([radius, y]) => ({ center: [0, y, 0], points: radius === 0 ? [] : ringPoints([0, y, 0], [1, 0, 0], [0, 0, -1], radius, op.sides) }));
    const geometry = loftMesh(rings, op.sides, { start: op.cap_bottom, end: op.cap_top }, uvSizeOf(doc, texture), true);
    const { doc: next, mesh } = insertMesh(doc, parent, op.name, origin, geometry, texture);
    return [next, { op: op.op, uuid: mesh.uuid, name: mesh.name, detail: `mesh: ${Object.keys(mesh.vertices).length} vertices, ${Object.keys(mesh.faces).length} faces` }];
  }
  op.profile.slice(1).forEach(([, y], i) => {
    if (y < (op.profile[i]?.[1] ?? y)) throw new Error(`cubes mode stacks tiers upward, but profile point ${i + 2} goes down (y ${y}); list y in increasing order or use mode mesh.`);
  });
  const steps = Math.min(4, Math.max(1, Math.round(op.sides / 4)));
  const tiers = op.profile.slice(1).flatMap(([r, y], i) => {
    const [pr = 0, py = 0] = op.profile[i] ?? [];
    const radius = (pr + r) / 2;
    return y > py && radius > 0 ? [{ radius, bottom: py, top: y }] : [];
  });
  const cubes = tiers.flatMap((tier, t) => {
    const slabs = steppedDisc(tier.radius, steps);
    return slabs.map((slab, s) => buildCube(doc, {
      name: slabs.length === 1 ? `${op.name}_${t + 1}` : `${op.name}_${t + 1}_${s + 1}`,
      from: [origin[0] - slab.x, origin[1] + tier.bottom, origin[2] + slab.zMin],
      to: [origin[0] + slab.x, origin[1] + tier.top, origin[2] + slab.zMax],
      origin: [origin[0], origin[1] + tier.bottom, origin[2]],
      ...(texture === undefined ? {} : { texture }),
    }));
  });
  const group = newGroup(op.name, origin);
  const next = insertNodes(doc, parent, { ...groupRef(group.uuid), children: cubes.map((cube) => cube.uuid) }, [group], cubes);
  return [next, { op: op.op, uuid: group.uuid, name: finalName(next, group.uuid), detail: `cubes: ${tiers.length} tier(s), ${cubes.length} cube(s)` }];
}

// ---------------------------------------------------------------------------
// add_sweep
// ---------------------------------------------------------------------------

/** Tubes along a polyline: horns, tails, branches, pipes, tentacles; optionally a rigged cube chain. */
export const addSweepOp = z.object({
  op: z.literal("add_sweep"),
  name: z.string().min(1),
  parent: parentRef,
  path: z.array(vec3Schema).min(2).max(64).describe("Centerline points in model coordinates; the first point is the mesh origin or the chain root."),
  radius: z
    .union([z.number().min(0), z.array(z.number().min(0))])
    .describe("Cross-section radius: one value, or one per path point to taper (0 at an end closes a mesh to a tip)."),
  sides: z.number().int().min(3).max(16).default(6).describe("mesh: segments around, flat sides facing the frame axes."),
  mode: z.enum(["mesh", "cube_chain"]).optional().describe("Defaults to mesh in the free format and cube_chain elsewhere."),
  rig: z.boolean().default(false).describe("cube_chain: nest one bone per segment (<name>_1 > <name>_2 > ...), each pivoted at its joint, ready to animate."),
  cap_ends: z.boolean().default(true).describe("mesh: close both ends."),
  texture: textureRef.optional(),
});

/** Rodrigues rotation of `v` about unit `axis`. */
function rotateAbout(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return add(add(scale(v, c), scale(cross(axis, v), s)), scale(axis, dot(axis, v) * (1 - c)));
}

/**
 * Parallel-transport (Bishop) frames along a polyline: each normal is the
 * previous one turned by the minimal rotation between tangents, so the
 * cross-section never twists around the path.
 */
export function bishopFrames(path: readonly Vec3[]): { tangent: Vec3; normal: Vec3; binormal: Vec3 }[] {
  const tangents = path.map((point, i) => {
    const incoming = i > 0 ? normalize(sub(point, path[i - 1] as Vec3)) : undefined;
    const outgoing = i < path.length - 1 ? normalize(sub(path[i + 1] as Vec3, point)) : undefined;
    if (incoming && outgoing) {
      const sum = add(incoming, outgoing);
      return length(sum) < 1e-9 ? outgoing : normalize(sum);
    }
    return incoming ?? outgoing ?? ([0, 1, 0] as Vec3);
  });
  const t0: Vec3 = tangents[0] ?? [0, 1, 0];
  const reference = ([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as Vec3[]).reduce((best, axis) => (Math.abs(dot(axis, t0)) < Math.abs(dot(best, t0)) ? axis : best));
  const n0 = normalize(sub(reference, scale(t0, dot(reference, t0))));
  const normals = tangents.slice(1).reduce<Vec3[]>((acc, tangent, i) => {
    const previous = acc[i] ?? n0;
    const before = tangents[i] ?? tangent;
    const axis = cross(before, tangent);
    const turned = length(axis) < 1e-9 ? previous : rotateAbout(previous, normalize(axis), Math.acos(Math.min(1, Math.max(-1, dot(before, tangent)))));
    return [...acc, normalize(sub(turned, scale(tangent, dot(turned, tangent))))];
  }, [n0]);
  return tangents.map((tangent, i) => {
    const normal = normals[i] ?? n0;
    return { tangent, normal, binormal: cross(tangent, normal) };
  });
}

interface IChainLink {
  from: Vec3;
  to: Vec3;
  origin: Vec3;
  rotation: Vec3;
}

/**
 * One cube per path segment, pivoted at its start joint. Axis-aligned
 * segments need no rotation; others turn local +Z onto the segment
 * (Euler ZYX with no roll). At bends both cubes reach `w · tan(bend / 2)`
 * past the joint to close the outer gap; straight joints touch without overlap.
 */
function chainLinks(path: readonly Vec3[], radii: readonly number[]): IChainLink[] {
  const segments = path.slice(1).map((end, i) => {
    const start = path[i] as Vec3;
    const direction = sub(end, start);
    return { start, direction, size: length(direction), unit: normalize(direction), half: ((radii[i] ?? 0) + (radii[i + 1] ?? 0)) / 2 };
  });
  const bendExtension = (a: (typeof segments)[number] | undefined, b: (typeof segments)[number] | undefined, half: number): number => {
    if (!a || !b) return 0;
    const bend = Math.acos(Math.min(1, Math.max(-1, dot(a.unit, b.unit))));
    return bend < 1e-6 ? 0 : Math.min(half, half * Math.tan(bend / 2));
  };
  return segments.map((segment, i) => {
    const head = bendExtension(segments[i - 1], segment, segment.half);
    const tail = bendExtension(segment, segments[i + 1], segment.half);
    const w = segment.half;
    const aligned = AXIS_INDICES.find((a) => Math.abs(Math.abs(segment.unit[a]) - 1) < 1e-9);
    if (aligned !== undefined) {
      const forward = segment.unit[aligned] > 0;
      const low = forward ? segment.start[aligned] - head : segment.start[aligned] - segment.size - tail;
      const high = forward ? segment.start[aligned] + segment.size + tail : segment.start[aligned] + head;
      return {
        from: vec3((a) => (a === aligned ? low : segment.start[a] - w)),
        to: vec3((a) => (a === aligned ? high : segment.start[a] + w)),
        origin: segment.start,
        rotation: [0, 0, 0],
      };
    }
    const rotation: Vec3 = [-Math.asin(segment.unit[1]) * DEG, Math.atan2(segment.unit[0], segment.unit[2]) * DEG, 0];
    return { from: add(segment.start, [-w, -w, -head]), to: add(segment.start, [w, w, segment.size + tail]), origin: segment.start, rotation };
  });
}

/**
 * Sweeps a cross-section along a polyline into a mesh tube, or a chain of cubes (optionally rigged).
 *
 * @throws Error for a radius list of the wrong length, repeated points, zero thickness, meshes in a format without them, or rig outside cube_chain / bone formats.
 */
export function applyAddSweep(doc: IBBModel, op: z.infer<typeof addSweepOp>): [IBBModel, ICraftOpResult] {
  const index = indexModel(doc);
  const parent = op.parent ? resolveNode(index, op.parent, ["group"]).uuid : null;
  const mode = resolveMode(doc, op.mode, "mesh", "cube_chain");
  const single = op.radius;
  const radii = typeof single === "number" ? op.path.map(() => single) : single;
  if (radii.length !== op.path.length) throw new Error(`radius lists ${radii.length} values for ${op.path.length} path points; give one per point or a single number.`);
  if (radii.every((radius) => radius === 0)) throw new Error("Every radius is 0; give the sweep some thickness.");
  op.path.slice(1).forEach((point, i) => {
    if (length(sub(point, op.path[i] as Vec3)) < EPSILON) throw new Error(`Path points ${i + 1} and ${i + 2} are the same; remove one.`);
  });
  const texture = op.texture === undefined ? undefined : textureIndex(doc, op.texture);
  const [root = [0, 0, 0]] = op.path;
  if (mode === "mesh") {
    if (op.rig) throw new Error("rig builds a bone chain of cubes; use mode cube_chain with rig, or drop rig.");
    const frames = bishopFrames(op.path);
    const rings: IRing[] = op.path.map((point, i) => {
      const center = sub(point, root);
      const frame = frames[i] ?? { normal: [1, 0, 0] as Vec3, binormal: [0, 0, 1] as Vec3 };
      return { center, points: (radii[i] ?? 0) === 0 ? [] : ringPoints(center, frame.normal, frame.binormal, radii[i] ?? 0, op.sides) };
    });
    const geometry = loftMesh(rings, op.sides, { start: op.cap_ends, end: op.cap_ends }, uvSizeOf(doc, texture), false);
    const { doc: next, mesh } = insertMesh(doc, parent, op.name, root, geometry, texture);
    return [next, { op: op.op, uuid: mesh.uuid, name: mesh.name, detail: `mesh: ${Object.keys(mesh.vertices).length} vertices, ${Object.keys(mesh.faces).length} faces` }];
  }
  if (op.rig && !hasBones(doc)) throw new Error(`The ${doc.meta.model_format} format has no bones; drop rig.`);
  const links = chainLinks(op.path, radii);
  const thin = links.findIndex((_, i) => (radii[i] ?? 0) + (radii[i + 1] ?? 0) <= 0);
  if (thin >= 0) throw new Error(`Segment ${thin + 1} has radius 0 at both ends; cube_chain needs thickness on every segment.`);
  const cubeOf = (link: IChainLink, name: string): ICube => buildCube(doc, { name, from: link.from, to: link.to, origin: link.origin, rotation: link.rotation, ...(texture === undefined ? {} : { texture }) });
  if (!op.rig) {
    const cubes = links.map((link, i) => cubeOf(link, `${op.name}_${i + 1}`));
    const group = newGroup(op.name, root);
    const next = insertNodes(doc, parent, { ...groupRef(group.uuid), children: cubes.map((cube) => cube.uuid) }, [group], cubes);
    return [next, { op: op.op, uuid: group.uuid, name: finalName(next, group.uuid), detail: `cube_chain: ${cubes.length} cube(s)` }];
  }
  const bones = links.map((link, i) => newGroup(`${op.name}_${i + 1}`, link.origin));
  const cubes = links.map((link, i) => cubeOf(link, `${op.name}_${i + 1}_cube`));
  const tree = bones.reduceRight<OutlinerNode | undefined>((inner, bone, i) => ({ ...groupRef(bone.uuid), children: [cubes[i]?.uuid ?? "", ...(inner ? [inner] : [])] }), undefined);
  const [first] = bones;
  if (!tree || !first) throw new Error("The path has no segments.");
  const next = insertNodes(doc, parent, tree, bones, cubes);
  const names = bones.map((bone) => finalName(next, bone.uuid));
  return [next, { op: op.op, uuid: first.uuid, name: names[0], detail: `rigged cube_chain: ${names.join(" > ")}` }];
}

// ---------------------------------------------------------------------------
// Keyframe helpers
// ---------------------------------------------------------------------------

const AXIS_LETTERS = ["x", "y", "z"] as const;
const byTime = (a: IKeyframe, b: IKeyframe): number => a.time - b.time;

/** A keyframe shaped like the ones `set_keyframe` writes. */
function makeKey(channel: string, time: number, values: readonly AxisValue[], interpolation: string): IKeyframe {
  const [x = 0, y = 0, z = 0] = values;
  return { channel, data_points: [{ x: String(x), y: String(y), z: String(z) }], uuid: crypto.randomUUID(), time: tidy(time), color: -1, interpolation };
}

/** Numeric axis values of a key's first data point (`undefined` for Molang). */
function numericValues(key: IKeyframe | undefined): (number | undefined)[] {
  const point = key?.data_points[0];
  return AXIS_LETTERS.map((letter) => numericValue(point?.[letter], 0));
}

/** Copies a key with a fresh UUID, mapping axis values and bezier value handles. */
function mapKey(key: IKeyframe, value: (v: AxisValue, axis: AxisIndex) => AxisValue, handle: (v: number, axis: AxisIndex) => number, time = key.time): IKeyframe {
  const point = (data: DataPoint): DataPoint => ({
    ...data,
    ...Object.fromEntries(AXIS_LETTERS.flatMap((letter, axis) => {
      const current = data[letter];
      return current === undefined ? [] : [[letter, value(current, axis as AxisIndex)] as const];
    })),
  });
  const handles = (["bezier_left_value", "bezier_right_value"] as const).flatMap((field) => {
    const current = key[field];
    return current ? [[field, tidyVec(current.map((v, axis) => handle(v, axis as AxisIndex)))] as const] : [];
  });
  return { ...structuredClone(key), ...Object.fromEntries(handles), uuid: crypto.randomUUID(), time: tidy(time), data_points: key.data_points.map(point) };
}

const copyKey = (key: IKeyframe, time: number): IKeyframe => mapKey(key, (v) => v, (v) => v, time);

/** Replaces a bone's keys on some channels and puts the animation back into the document. */
function replaceChannelKeys(doc: IBBModel, animation: IAnimation, bone: { uuid: string; name: string }, channels: readonly string[], keys: readonly IKeyframe[]): { doc: IBBModel; animation: IAnimation } {
  const animator = animation.animators[bone.uuid] ?? { name: bone.name, type: "bone", keyframes: [] };
  const kept = animator.keyframes.filter((key) => !channels.includes(key.channel));
  const updated: IAnimation = { ...animation, animators: { ...animation.animators, [bone.uuid]: { ...animator, keyframes: [...kept, ...keys].toSorted(byTime) } } };
  return { doc: { ...doc, animations: (doc.animations ?? []).map((entry) => (entry.uuid === updated.uuid ? updated : entry)) }, animation: updated };
}

/** Resolves a bone reference to its UUID and name. */
function boneOf(index: IModelIndex, ref: string): { uuid: string; name: string } {
  const { uuid } = resolveNode(index, ref, ["group"]);
  return { uuid, name: nodeName(index, uuid) };
}

const channelKeys = (animation: IAnimation, bone: string, channel: string): IKeyframe[] => (animation.animators[bone]?.keyframes ?? []).filter((key) => key.channel === channel).toSorted(byTime);

/**
 * Delays keys by `shift` seconds and wraps what passes `length` back to the
 * start, like the offset branch of `flipCopyKeyframes`
 * (js/animations/mirror_animating.ts): the source value at `length − shift`
 * becomes boundary keys at `length` and 0 so the wrapped curve stays continuous.
 *
 * @returns The keys, and whether a boundary value could not be sampled (Molang).
 */
function wrapShift(keys: readonly IKeyframe[], channel: Channel, shift: number, length: number): { keys: IKeyframe[]; unsampled: boolean } {
  const sorted = keys.toSorted(byTime);
  const offset = length > 0 ? ((shift % length) + length) % length : 0;
  if (offset < EPSILON) return { keys: sorted.map((key) => copyKey(key, key.time)), unsampled: false };
  const wrapTime = length - offset;
  const hasWrapKey = sorted.some((key) => sameTime(key.time, wrapTime));
  const sampled = hasWrapKey ? undefined : sampleChannel(sorted, channel, wrapTime);
  const interpolation = sorted.filter((key) => key.time < wrapTime).at(-1)?.interpolation ?? "linear";
  // Blockbench's temporary wrap keyframe: placed at the clip end instead of wrapping to 0.
  const boundary = sampled ? [{ key: makeKey(channel, wrapTime, sampled.map((v) => tidy(v, 4)), interpolation), raw: length }] : [];
  const entries = [...sorted.map((key) => ({ key, raw: key.time + offset })), ...boundary].toSorted((a, b) => byTime(a.key, b.key));
  const placed = entries.reduce<{ keys: IKeyframe[]; occupied: number[] }>((state, { key, raw }) => {
    const time = raw > length + EPSILON ? raw - length * Math.floor(raw / length) : Math.min(raw, length);
    const free = (t: number, taken: readonly number[]): boolean => !taken.some((o) => sameTime(o, t));
    const start = sameTime(time, length) && free(0, state.occupied) ? [copyKey(key, 0)] : [];
    const occupied = start.length ? [...state.occupied, 0] : state.occupied;
    if (!free(time, occupied)) return { keys: [...state.keys, ...start], occupied };
    return { keys: [...state.keys, ...start, copyKey(key, time)], occupied: [...occupied, time] };
  }, { keys: [], occupied: [] });
  return { keys: placed.keys.toSorted(byTime), unsampled: !hasWrapKey && sampled === undefined };
}

// ---------------------------------------------------------------------------
// set_keyframes
// ---------------------------------------------------------------------------

const EASINGS = ["linear", "ease_in", "ease_out", "ease_in_out", "overshoot", "snap"] as const;
type Easing = (typeof EASINGS)[number];

/** Cubic-bezier control points `[x1, y1, x2, y2]` (CSS `cubic-bezier`) of each preset. */
export const EASING_CURVES: Readonly<Record<Exclude<Easing, "linear">, readonly [number, number, number, number]>> = {
  ease_in: [0.42, 0, 1, 1],
  ease_out: [0, 0, 0.58, 1],
  ease_in_out: [0.42, 0, 0.58, 1],
  overshoot: [0.34, 1.56, 0.64, 1],
  snap: [0.16, 1, 0.3, 1],
};

const keyInputSchema = z.object({
  time: z.number().min(0),
  value: fixedArray(keyValue, 3).describe("Numbers or Molang strings. Rotation in degrees, 5.0 sign convention."),
  interpolation: z.enum(["linear", "step", "catmullrom", "bezier"]).optional().describe("Defaults to bezier with an easing, else linear."),
  easing: z
    .enum(EASINGS)
    .optional()
    .describe("Shapes the motion from this key to the next one: ease_in (slow start), ease_out (slow end), ease_in_out, overshoot (passes the target, settles back), snap (arrives almost at once, then settles). Written as bezier handles on both keys."),
  bezier_left_value: vec3Schema.optional(),
  bezier_left_time: vec3Schema.optional(),
  bezier_right_value: vec3Schema.optional(),
  bezier_right_time: vec3Schema.optional(),
});

/** Writes many keys on many bone channels at once, with easing presets. */
export const setKeyframesOp = z.object({
  op: z.literal("set_keyframes"),
  animation: animationRef,
  tracks: z
    .array(z.object({ bone: boneRef, channel: channelSchema, keys: z.array(keyInputSchema).min(1) }))
    .min(1)
    .describe("Keys replace existing keys at the same time on the same bone and channel."),
});

type KeyInput = z.infer<typeof keyInputSchema>;

interface IHandle {
  time: Vec3;
  value: Vec3;
}

/** Per-axis value change between two keys; 0 on axes holding Molang. */
function valueDelta(from: IKeyframe, to: IKeyframe): Vec3 {
  const a = numericValues(from);
  const b = numericValues(to);
  return vec3((axis) => {
    const start = a[axis];
    const end = b[axis];
    return start === undefined || end === undefined ? 0 : end - start;
  });
}

/**
 * Handle of `key` pointing a third of the way to `toward` (the next key for a
 * right handle, the previous one for a left handle): with the neighbor's
 * handle collapsed or on the same chord, the segment stays a straight line.
 */
function chordHandle(key: IKeyframe, toward: IKeyframe): IHandle {
  const dt = (toward.time - key.time) / 3;
  return { time: tidyVec([dt, dt, dt]), value: tidyVec(valueDelta(key, toward).map((d) => d / 3)) };
}

/** Right handle of `from` and left handle of `to` for an eased segment. */
function easingHandles(from: IKeyframe, to: IKeyframe, easing: Exclude<Easing, "linear">): { right: IHandle; left: IHandle } {
  const [x1, y1, x2, y2] = EASING_CURVES[easing];
  const dt = to.time - from.time;
  const dv = valueDelta(from, to);
  return {
    right: { time: tidyVec([x1 * dt, x1 * dt, x1 * dt]), value: tidyVec(dv.map((d) => y1 * d)) },
    left: { time: tidyVec([(x2 - 1) * dt, (x2 - 1) * dt, (x2 - 1) * dt]), value: tidyVec(dv.map((d) => (y2 - 1) * d)) },
  };
}

/** Blockbench's default handles (`Keyframe` properties in js/animations/keyframe.js). */
const DEFAULT_LEFT: IHandle = { time: [-0.1, -0.1, -0.1], value: [0, 0, 0] };
const DEFAULT_RIGHT: IHandle = { time: [0.1, 0.1, 0.1], value: [0, 0, 0] };

/**
 * Places one track's keys and computes easing handles.
 *
 * `Keyframe.getBezierLerp` ignores the handles of a key that is not bezier, so
 * both ends of an eased segment become bezier. A key turned bezier only for
 * that (a following linear key, or the eased key's incoming side) gets
 * chord handles on its other side, which keep that neighbor segment linear.
 * Step and Catmull-Rom neighbors are left as they are and reported.
 */
function placeTrack(existing: readonly IKeyframe[], channel: string, inputs: readonly KeyInput[], label: string): { keys: IKeyframe[]; notes: string[] } {
  const times = inputs.map((input) => input.time);
  const repeated = times.find((time, i) => times.findIndex((other) => sameTime(other, time)) !== i);
  if (repeated !== undefined) throw new Error(`${label} lists time ${repeated} twice.`);
  inputs.forEach((input) => {
    const eased = input.easing !== undefined && input.easing !== "linear";
    if (eased && input.interpolation !== undefined && input.interpolation !== "bezier") throw new Error(`${label} at ${input.time}s: easing ${input.easing} needs interpolation bezier (or omit interpolation).`);
    const explicit = [input.bezier_left_time, input.bezier_left_value, input.bezier_right_time, input.bezier_right_value].some((handle) => handle !== undefined);
    if (explicit && !eased && input.interpolation !== "bezier") throw new Error(`${label} at ${input.time}s: bezier handles need interpolation bezier or an easing.`);
  });
  const fresh = inputs.map((input) => {
    const eased = input.easing !== undefined && input.easing !== "linear";
    return { key: makeKey(channel, input.time, input.value, input.interpolation ?? (eased ? "bezier" : "linear")), input };
  });
  const kept = existing.filter((key) => key.channel !== channel || !times.some((time) => sameTime(time, key.time)));
  const track = [...kept.filter((key) => key.channel === channel).map((key) => ({ key, input: undefined as KeyInput | undefined })), ...fresh].toSorted((a, b) => byTime(a.key, b.key));
  const left = new Map<number, IHandle>();
  const right = new Map<number, IHandle>();
  const notes: string[] = [];
  const bezier = new Set(track.flatMap((entry, i) => (entry.key.interpolation === "bezier" ? [i] : [])));
  const implicit = new Set<number>();
  track.forEach((entry, i) => {
    const easing = entry.input?.easing;
    if (easing === undefined || easing === "linear") return;
    const next = track[i + 1];
    if (!next) {
      notes.push(`${label} at ${entry.key.time}s: easing has no following key to shape`);
      return;
    }
    const handles = easingHandles(entry.key, next.key, easing);
    right.set(i, handles.right);
    left.set(i + 1, handles.left);
    if (next.key.interpolation === "linear") {
      bezier.add(i + 1);
      implicit.add(i + 1);
    } else if (next.key.interpolation !== "bezier") {
      notes.push(`${label} at ${next.key.time}s is ${next.key.interpolation}, so the ${easing} curve into it is approximate`);
    }
  });
  track.forEach((entry, i) => {
    if (!bezier.has(i)) return;
    const previous = track[i - 1];
    const next = track[i + 1];
    const eased = entry.input?.easing !== undefined && entry.input.easing !== "linear";
    if (!left.has(i) && previous && (eased || implicit.has(i))) left.set(i, chordHandle(entry.key, previous.key));
    if (!right.has(i) && next && implicit.has(i)) right.set(i, chordHandle(entry.key, next.key));
  });
  const keys = track.map((entry, i) => {
    const computed = left.has(i) || right.has(i);
    if (!bezier.has(i) || (!computed && !entry.input)) return entry.key;
    const leftHandle = left.get(i) ?? { time: entry.key.bezier_left_time ?? DEFAULT_LEFT.time, value: entry.key.bezier_left_value ?? DEFAULT_LEFT.value };
    const rightHandle = right.get(i) ?? { time: entry.key.bezier_right_time ?? DEFAULT_RIGHT.time, value: entry.key.bezier_right_value ?? DEFAULT_RIGHT.value };
    const input = entry.input;
    return {
      ...entry.key,
      interpolation: "bezier",
      ...(computed ? { bezier_linked: false } : {}),
      bezier_left_time: input?.bezier_left_time ?? leftHandle.time,
      bezier_left_value: input?.bezier_left_value ?? leftHandle.value,
      bezier_right_time: input?.bezier_right_time ?? rightHandle.time,
      bezier_right_value: input?.bezier_right_value ?? rightHandle.value,
    };
  });
  return { keys, notes };
}

/**
 * Writes keys on several bone channels, turning easing presets into bezier handles.
 *
 * @throws Error for an unknown animation or bone, a repeated time in a track, or easing/handles with a non-bezier interpolation.
 */
export function applySetKeyframes(doc: IBBModel, op: z.infer<typeof setKeyframesOp>): [IBBModel, ICraftOpResult] {
  const animation = findAnimation(doc, op.animation);
  const index = indexModel(doc);
  const result = op.tracks.reduce<{ doc: IBBModel; animation: IAnimation; notes: string[]; keys: number }>((state, track) => {
    const bone = boneOf(index, track.bone);
    const label = `${bone.name}.${track.channel}`;
    const placed = placeTrack(state.animation.animators[bone.uuid]?.keyframes ?? [], track.channel, track.keys, label);
    const late = track.keys.filter((key) => key.time > animation.length + EPSILON).length;
    const lateNote = late ? [`${label}: ${late} key(s) past the clip length ${animation.length}s`] : [];
    const updated = replaceChannelKeys(state.doc, state.animation, bone, [track.channel], placed.keys);
    return { ...updated, notes: [...state.notes, ...placed.notes, ...lateNote], keys: state.keys + track.keys.length };
  }, { doc, animation, notes: [], keys: 0 });
  const notes = result.notes.length ? `; ${result.notes.join("; ")}` : "";
  return [result.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${result.keys} key(s) on ${op.tracks.length} track(s)${notes}` }];
}

// ---------------------------------------------------------------------------
// mirror_animation
// ---------------------------------------------------------------------------

/** Copies one bone's motion onto its opposite, mirrored, optionally half a cycle later. */
export const mirrorAnimationOp = z.object({
  op: z.literal("mirror_animation"),
  animation: animationRef,
  from_bone: boneRef,
  to_bone: boneRef,
  channels: z.array(channelSchema).min(1).default(["rotation", "position", "scale"]),
  axis: axisSchema.default("x").describe("Mirror axis like Blockbench's Keyframe.flip: rotation keeps this axis and negates the others, position negates this axis, scale is copied."),
  phase_offset: z.number().min(0).lt(1).default(0).describe("Delay as a fraction of the clip length, wrapped past the end (0.5 alternates legs)."),
});

/** Port of `Keyframe.flip(axis)` on a copy. */
function flipKey(key: IKeyframe, axis: AxisIndex): IKeyframe {
  const flips = (i: AxisIndex): boolean => (key.channel === "rotation" ? i !== axis : key.channel === "position" && i === axis);
  return mapKey(key, (value, i) => (flips(i) ? invertMolang(value) : value), (value, i) => (key.interpolation === "bezier" && flips(i) ? -value : value));
}

/**
 * Replaces `to_bone`'s keys on each channel with `from_bone`'s, mirrored and phase-shifted.
 * Channels without source keys are left alone.
 *
 * @throws Error when the bones are the same, the source has no keys on the channels, or a phase offset meets a zero-length clip.
 */
export function applyMirrorAnimation(doc: IBBModel, op: z.infer<typeof mirrorAnimationOp>): [IBBModel, ICraftOpResult] {
  const animation = findAnimation(doc, op.animation);
  const index = indexModel(doc);
  const from = boneOf(index, op.from_bone);
  const to = boneOf(index, op.to_bone);
  if (from.uuid === to.uuid) throw new Error("from_bone and to_bone are the same bone.");
  if (op.phase_offset > 0 && animation.length <= 0) throw new Error(`${animation.name} has length 0; set its length before using phase_offset.`);
  const axis = AXIS_INDEX[op.axis];
  const channels = [...new Set(op.channels)].filter((channel) => channelKeys(animation, from.uuid, channel).length > 0);
  if (!channels.length) throw new Error(`${from.name} has no ${op.channels.join("/")} keys in ${animation.name}.`);
  const shift = op.phase_offset * animation.length;
  const built = channels.map((channel) => {
    const wrapped = wrapShift(channelKeys(animation, from.uuid, channel), channel, shift, animation.length);
    return { channel, keys: wrapped.keys.map((key) => flipKey(key, axis)), unsampled: wrapped.unsampled };
  });
  const next = replaceChannelKeys(doc, animation, to, channels, built.flatMap((entry) => entry.keys));
  const unsampled = built.filter((entry) => entry.unsampled).map((entry) => entry.channel);
  const note = unsampled.length ? `; no boundary keys on ${unsampled.join(", ")} (Molang values cannot be sampled)` : "";
  const counts = built.map((entry) => `${entry.channel} ${entry.keys.length}`).join(", ");
  return [next.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${from.name} -> ${to.name} mirrored on ${op.axis}, offset ${tidy(shift, 4)}s: ${counts} key(s)${note}` }];
}

// ---------------------------------------------------------------------------
// cycle_wave
// ---------------------------------------------------------------------------

/** One-call looping motion: breathing, bobbing, swaying, flapping. */
export const cycleWaveOp = z.object({
  op: z.literal("cycle_wave"),
  animation: animationRef,
  bone: boneRef,
  channel: channelSchema,
  axis: axisSchema,
  amplitude: z.number().describe("Peak deviation from offset (degrees, units, or scale factor)."),
  offset: z.number().optional().describe("Center value; defaults to 1 for scale, else 0."),
  cycles: z.number().positive().default(1).describe("Full waves per clip; whole numbers loop seamlessly."),
  phase: z.number().min(0).lt(1).default(0).describe("Start point within one wave, 0 to 1 (0.25 starts a sine at its peak)."),
  wave: z.enum(["sine", "cosine", "triangle"]).default("sine"),
  as: z.enum(["keys", "molang"]).default("keys").describe("keys: Catmull-Rom keys with matching ends; molang: one key holding an expression of q.anim_time."),
  samples: z.number().int().min(2).max(64).default(8).describe("keys: keys per wave."),
});

/** Wave value at position `u` measured in cycles, in -1..1. */
function waveAt(wave: z.infer<typeof cycleWaveOp>["wave"], u: number): number {
  if (wave === "sine") return Math.sin(2 * Math.PI * u);
  if (wave === "cosine") return Math.cos(2 * Math.PI * u);
  return 1 - 4 * Math.abs((((u + 0.25) % 1) + 1) % 1 - 0.5);
}

/** Molang for the wave; Molang trigonometry takes degrees. */
function waveMolang(op: z.infer<typeof cycleWaveOp>, length: number, offset: number): string {
  const tail = offset === 0 ? "" : offset > 0 ? ` + ${fmt(offset)}` : ` - ${fmt(-offset)}`;
  if (op.wave === "triangle") {
    return `(1 - 4 * math.abs(math.mod(q.anim_time * ${fmt(op.cycles / length, 8)} + ${fmt(op.phase + 0.25, 8)}, 1) - 0.5)) * ${fmt(op.amplitude)}${tail}`;
  }
  const fn = op.wave === "sine" ? "math.sin" : "math.cos";
  const phase = op.phase === 0 ? "" : ` + ${fmt(op.phase * 360, 6)}`;
  return `${fn}(q.anim_time * ${fmt((360 * op.cycles) / length, 6)}${phase}) * ${fmt(op.amplitude)}${tail}`;
}

/**
 * Writes a looping wave on one axis of a bone channel. Other axes keep the
 * channel's previous motion: sampled at the new key times, or kept verbatim
 * when the channel held one key (so molang waves on several axes combine).
 *
 * @throws Error for a zero-length clip or an unknown bone or animation.
 */
export function applyCycleWave(doc: IBBModel, op: z.infer<typeof cycleWaveOp>): [IBBModel, ICraftOpResult] {
  const animation = findAnimation(doc, op.animation);
  if (animation.length <= 0) throw new Error(`${animation.name} has length 0; set its length first, the wave period comes from it.`);
  const bone = boneOf(indexModel(doc), op.bone);
  const axis = AXIS_INDEX[op.axis];
  const offset = op.offset ?? (op.channel === "scale" ? 1 : 0);
  const neutral = NEUTRAL[op.channel];
  const previous = channelKeys(animation, bone.uuid, op.channel);
  const notes: string[] = [];
  const othersAt = (time: number): AxisValue[] => {
    if (previous.length === 1 && previous[0]) {
      const point = previous[0].data_points[0];
      return AXIS_LETTERS.map((letter, i) => point?.[letter] ?? neutral[i] ?? 0);
    }
    if (!previous.length) return [...neutral];
    const sampled = sampleChannel(previous, op.channel, time);
    if (!sampled) {
      if (!notes.length) notes.push(`other ${op.channel} axes reset: the previous keys use Molang`);
      return [...neutral];
    }
    return sampled.map((value) => tidy(value, 4));
  };
  if (!Number.isInteger(op.cycles)) notes.push(`${op.cycles} cycles do not loop seamlessly`);
  if (op.as === "molang") {
    if (previous.length > 1) notes.push(`other ${op.channel} axes flattened to their value at 0s`);
    const values = othersAt(0).map((value, i) => (i === axis ? waveMolang(op, animation.length, offset) : value));
    const next = replaceChannelKeys(doc, animation, bone, [op.channel], [makeKey(op.channel, 0, values, "linear")]);
    return [next.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${bone.name}.${op.channel}.${op.axis} = ${values[axis]}${notes.length ? `; ${notes.join("; ")}` : ""}` }];
  }
  const count = Math.max(2, Math.round(op.samples * op.cycles));
  const keys = Array.from({ length: count + 1 }, (_, k) => {
    const time = (animation.length * k) / count;
    const wave = offset + op.amplitude * waveAt(op.wave, (op.cycles * time) / animation.length + op.phase);
    return makeKey(op.channel, time, othersAt(time).map((value, i) => (i === axis ? tidy(wave, 4) : value)), "catmullrom");
  });
  const next = replaceChannelKeys(doc, animation, bone, [op.channel], keys);
  return [next.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${bone.name}.${op.channel}.${op.axis}: ${keys.length} catmullrom keys, ${op.cycles} ${op.wave} cycle(s)${notes.length ? `; ${notes.join("; ")}` : ""}` }];
}

// ---------------------------------------------------------------------------
// follow_through
// ---------------------------------------------------------------------------

/** Secondary motion: each link of a chain repeats the driver's motion later and weaker. */
export const followThroughOp = z.object({
  op: z.literal("follow_through"),
  animation: animationRef,
  chain: z.array(boneRef).min(2).describe("Bones from the driver outward: [driver, follower 1, follower 2, ...]."),
  channel: z.enum(["rotation", "position"]).default("rotation"),
  delay: z.number().min(0).default(0.08).describe("Seconds each link lags the one before it."),
  falloff: z.number().min(0).max(2).default(0.85).describe("Amplitude multiplier per link."),
  wrap_loop: z.boolean().optional().describe("Wrap delayed keys past the end back to the start; defaults to true for looping clips."),
});

/** Scales a key value; Molang is wrapped in a product (delayed keys keep their own q.anim_time). */
function scaleValue(value: AxisValue, factor: number): AxisValue {
  if (value === "") return value;
  const number = numericValue(value, 0);
  if (number !== undefined) return String(tidy(number * factor, 4));
  return `(${value}) * ${fmt(factor)}`;
}

/** Delays keys without wrapping: keys pushed past the end are dropped and the end gets the delayed value. */
function delayKeys(keys: readonly IKeyframe[], channel: Channel, shift: number, length: number): IKeyframe[] {
  const shifted = keys.map((key) => copyKey(key, key.time + shift));
  if (length <= 0) return shifted;
  const kept = shifted.filter((key) => key.time <= length + EPSILON);
  if (kept.length === shifted.length || kept.some((key) => sameTime(key.time, length))) return kept;
  const end = sampleChannel(keys, channel, length - shift);
  const interpolation = kept.at(-1)?.interpolation ?? keys[0]?.interpolation ?? "linear";
  return end ? [...kept, makeKey(channel, length, end.map((v) => tidy(v, 4)), interpolation)] : kept;
}

/**
 * Gives every follower in a chain the driver's keys, delayed by `delay × n`
 * and scaled by `falloff^n`, replacing the followers' keys on that channel.
 *
 * @throws Error for repeated bones, a driver without keys on the channel, or wrapping a zero-length clip.
 */
export function applyFollowThrough(doc: IBBModel, op: z.infer<typeof followThroughOp>): [IBBModel, ICraftOpResult] {
  const animation = findAnimation(doc, op.animation);
  const index = indexModel(doc);
  const bones = op.chain.map((ref) => boneOf(index, ref));
  if (new Set(bones.map((bone) => bone.uuid)).size !== bones.length) throw new Error("chain lists the same bone twice.");
  const [driver, ...followers] = bones;
  if (!driver) throw new Error("chain needs a driver bone.");
  const source = channelKeys(animation, driver.uuid, op.channel);
  if (!source.length) throw new Error(`${driver.name} has no ${op.channel} keys in ${animation.name}; key the driver first.`);
  const wrap = op.wrap_loop ?? animation.loop === "loop";
  if (wrap && animation.length <= 0) throw new Error(`${animation.name} has length 0; set its length or pass wrap_loop: false.`);
  const notes: string[] = [];
  if (source.some((key) => key.data_points.some((point) => AXIS_LETTERS.some((letter) => typeof point[letter] === "string" && numericValue(point[letter], 0) === undefined)))) {
    notes.push("Molang values are scaled but not delayed inside their expressions");
  }
  const result = followers.reduce<{ doc: IBBModel; animation: IAnimation }>((state, bone, i) => {
    const n = i + 1;
    const factor = op.falloff ** n;
    const shift = op.delay * n;
    const delayed = wrap ? wrapShift(source, op.channel, shift, animation.length) : { keys: delayKeys(source, op.channel, shift, animation.length), unsampled: false };
    if (delayed.unsampled && !notes.includes("boundary keys skipped (Molang)")) notes.push("boundary keys skipped (Molang)");
    const keys = delayed.keys.map((key) => mapKey(key, (value) => scaleValue(value, factor), (value) => value * factor));
    return replaceChannelKeys(state.doc, state.animation, bone, [op.channel], keys);
  }, { doc, animation });
  const summary = followers.map((bone, i) => `${bone.name} +${tidy(op.delay * (i + 1), 4)}s ×${tidy(op.falloff ** (i + 1), 4)}`).join(", ");
  return [result.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${op.channel} from ${driver.name}${wrap ? " (wrapped)" : ""}: ${summary}${notes.length ? `; ${notes.join("; ")}` : ""}` }];
}

// ---------------------------------------------------------------------------
// close_loop
// ---------------------------------------------------------------------------

/** Makes every animated channel end where it starts. */
export const closeLoopOp = z.object({
  op: z.literal("close_loop"),
  animation: animationRef,
  bones: z.array(boneRef).min(1).optional().describe("Defaults to every bone with keys in the clip."),
});

const sameData = (a: IKeyframe, b: IKeyframe): boolean => JSON.stringify(a.data_points) === JSON.stringify(b.data_points);

/**
 * For each bone channel, adds a start key (holding the first value) when the
 * channel starts late, and sets the key at the clip length to a copy of the
 * start key, data, interpolation and handles included.
 *
 * @throws Error for a zero-length clip or unknown bones.
 */
export function applyCloseLoop(doc: IBBModel, op: z.infer<typeof closeLoopOp>): [IBBModel, ICraftOpResult] {
  const animation = findAnimation(doc, op.animation);
  if (animation.length <= 0) throw new Error(`${animation.name} has length 0; set its length first.`);
  const index = indexModel(doc);
  const end = animation.length;
  const bones = op.bones
    ? op.bones.map((ref) => boneOf(index, ref))
    : Object.entries(animation.animators).flatMap(([uuid, animator]) => (animator.type === "bone" && animator.keyframes.length ? [{ uuid, name: animator.name || nodeName(index, uuid) }] : []));
  const result = bones.reduce<{ doc: IBBModel; animation: IAnimation; added: number; replaced: number; channels: number; past: number }>((state, bone) => {
    const plan = CHANNELS.map((channel) => {
      const keys = channelKeys(state.animation, bone.uuid, channel);
      const [first] = keys;
      if (!first) return undefined;
      const start = sameTime(first.time, 0) ? first : copyKey(first, 0);
      const closing = keys.find((key) => sameTime(key.time, end));
      const matches = closing !== undefined && sameData(closing, start) && closing.interpolation === start.interpolation;
      const body = keys.filter((key) => !sameTime(key.time, end));
      const startKeys = start === first ? [] : [start];
      return {
        channel,
        keys: [...startKeys, ...body, matches && closing ? closing : copyKey(start, end)],
        added: startKeys.length + (closing ? 0 : 1),
        replaced: closing && !matches ? 1 : 0,
        past: keys.filter((key) => key.time > end + EPSILON).length,
      };
    }).flatMap((entry) => (entry ? [entry] : []));
    if (!plan.length) return state;
    const next = replaceChannelKeys(state.doc, state.animation, bone, plan.map((entry) => entry.channel), plan.flatMap((entry) => entry.keys));
    return {
      ...next,
      added: state.added + plan.reduce((sum, entry) => sum + entry.added, 0),
      replaced: state.replaced + plan.reduce((sum, entry) => sum + entry.replaced, 0),
      channels: state.channels + plan.length,
      past: state.past + plan.reduce((sum, entry) => sum + entry.past, 0),
    };
  }, { doc, animation, added: 0, replaced: 0, channels: 0, past: 0 });
  const past = result.past ? `; ${result.past} key(s) lie past ${end}s` : "";
  const looping = animation.loop === "loop" ? "" : `; loop mode is ${animation.loop}, not loop`;
  return [result.doc, { op: op.op, uuid: animation.uuid, name: animation.name, detail: `${result.channels} channel(s): added ${result.added}, replaced ${result.replaced} key(s)${past}${looping}` }];
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

/** Every craft operation schema, for registration in the operation union. */
export const CRAFT_OPERATION_SCHEMAS = [
  mirrorOp,
  duplicateOp,
  attachOp,
  autoPivotOp,
  addStackOp,
  addProfileOp,
  addSweepOp,
  setKeyframesOp,
  mirrorAnimationOp,
  cycleWaveOp,
  followThroughOp,
  closeLoopOp,
] as const;

type CraftOperation = z.infer<(typeof CRAFT_OPERATION_SCHEMAS)[number]>;

/** What a craft operation did. */
export interface ICraftOpResult {
  op: CraftOperation["op"];
  uuid?: string;
  name?: string;
  detail?: string;
}

type CraftHandler<K extends CraftOperation["op"]> = (doc: IBBModel, op: Extract<CraftOperation, { op: K }>) => [IBBModel, ICraftOpResult];

/** Craft operation handlers keyed by op name, for `operations.ts` to merge into its handler table. */
export const CRAFT_HANDLERS: { [K in CraftOperation["op"]]: CraftHandler<K> } = {
  mirror: applyMirror,
  duplicate: applyDuplicate,
  attach: applyAttach,
  auto_pivot: applyAutoPivot,
  add_stack: applyAddStack,
  add_profile: applyAddProfile,
  add_sweep: applyAddSweep,
  set_keyframes: applySetKeyframes,
  mirror_animation: applyMirrorAnimation,
  cycle_wave: applyCycleWave,
  follow_through: applyFollowThrough,
  close_loop: applyCloseLoop,
};
