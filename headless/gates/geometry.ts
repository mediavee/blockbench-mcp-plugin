/**
 * Geometry gates: automated checks for defects that numbers catch and eyes miss.
 *
 * Uses exact world-space Oriented Bounding Boxes (OBBs), 15-axis SAT, GJK
 * Euclidean separation, Sweep-and-Prune broadphase, and 2D Sutherland-Hodgman
 * face clipping so rotated limbs, wings, and blades produce neither false
 * positives nor false negatives.
 *
 * Each gate has a matching defect injector in `./inject`, so a validation run
 * can prove the gate still detects the defect it exists for.
 *
 * @module
 */

import { blockCenter, BLOCK_CELL_SIZE, checkBlockBounds, OVERSIZED_BLOCK_MAX_CENTER_OFFSET, OVERSIZED_BLOCK_MAX_SIZE } from "@/lib/block-grid";
import { decodePng, type IRgbaImage } from "@/lib/png-codec";
import { CUBE_FACES, type CubeFaceName, type IBBModel, type ICube, type IElement, isCube, isMesh, type ITexture, type Vec3 } from "../document/schema";
import { ancestorsOf, descendantsOf, directElementsOf, type IModelIndex, indexModel, nodeName } from "../document/tree";
import { aabbSize, groupTransforms, type IAabb, overlapPerAxis, REST_POSE, round, roundVec } from "../geometry/bounds";
import { apply } from "../geometry/math";
import {
  coplanarOverlapArea,
  elementObbs,
  extractWorldFaces,
  type IObb,
  obbDistance,
  obbPenetrationDepth,
  obbTouches,
  pointToObbDistance,
  sapPairs,
} from "../geometry/obb";
import { gateResult, type IGateResult, type IGateViolation, skippedGate } from "./types";

/** Which block-size rule `block_limits` enforces. */
export type BlockLimitMode = "none" | "java_block" | "bedrock_block";

/** What counts as "the same material" for the interpenetration exemption. */
export type MaterialKey = "none" | "color" | "texture";

/** Tunable thresholds for geometry gates. */
export interface IGeometryGateOptions {
  /** Thinner than this on any axis is a sliver that renders as nothing (units). */
  minThickness: number;
  /** Allow zero-thickness planes (common for leaves, grass and flat decals). */
  allowPlanes: boolean;
  /** Largest gap on the third axis that still counts as touching. */
  contactTolerance: number;
  /** Overlap on two axes needed for a real contact face. */
  contactOverlap: number;
  /** Overlap depth that counts as penetration rather than seating. */
  interpenetrationDepth: number;
  /** Element names allowed to float (deliberately detached parts). */
  freeElements: readonly string[];
  /** Node names excluded from the mirror check (deliberately asymmetric parts). */
  asymmetric: readonly string[];
  /** X coordinate of the symmetry plane; `undefined` picks 8 for Java block models and 0 otherwise. */
  mirrorX: number | undefined;
  /** Mirror tolerance in units. */
  mirrorTolerance: number;
  blockLimits: BlockLimitMode;
  materialKey: MaterialKey;
  /** Include hidden (`visibility === false`) and non-exported (`export === false`) elements. */
  includeHidden: boolean;
}

/** Default thresholds. */
export const DEFAULT_GEOMETRY_OPTIONS: IGeometryGateOptions = {
  minThickness: 0.2,
  allowPlanes: true,
  contactTolerance: 0.12,
  contactOverlap: 0.15,
  interpenetrationDepth: 0.55,
  freeElements: [],
  asymmetric: [],
  mirrorX: undefined,
  mirrorTolerance: 0.02,
  blockLimits: "none",
  materialKey: "none",
  includeHidden: false,
};

/** Gate IDs in run order. */
export const GEOMETRY_GATE_IDS = [
  "outliner",
  "unlisted_nodes",
  "degenerate",
  "block_limits",
  "floating",
  "interpenetration",
  "mirror",
  "z_fighting",
  "uv_texture",
  "rig_sanity",
] as const;

/** One geometry gate ID. */
export type GeometryGateId = (typeof GEOMETRY_GATE_IDS)[number];

interface IGateContext {
  doc: IBBModel;
  index: IModelIndex;
  obbs: Map<string, IObb>;
  boxes: Map<string, IAabb>;
  options: IGeometryGateOptions;
  isActive: (element: IElement) => boolean;
}

/** Whether a node (group or element) is placed and visible/exported (unless `includeHidden`). */
export function isNodeActive(index: IModelIndex, uuid: string, includeHidden = false): boolean {
  if (!index.placement.has(uuid)) return false;
  if (includeHidden) return true;
  const el = index.elements.get(uuid);
  if (el && (el.export === false || el.visibility === false)) return false;
  const grp = index.groups.get(uuid);
  if (grp && (grp.export === false || grp.visibility === false)) return false;
  for (const ancId of ancestorsOf(index, uuid)) {
    const anc = index.groups.get(ancId);
    if (anc && (anc.export === false || anc.visibility === false)) return false;
  }
  return true;
}

/** Outliner references to missing nodes, and UUIDs used twice. Blockbench misloads both. */
function gateOutliner({ index }: IGateContext): IGateResult {
  const violations: IGateViolation[] = [
    ...index.danglingRefs.map((id) => ({ message: `Outliner references ${id}, which is neither a group nor an element.`, targets: [id] })),
    ...index.duplicateIds.map((id) => ({ message: `UUID ${id} is used by more than one node.`, targets: [id] })),
    ...[...new Set(index.repeatedRefs)].map((id) => ({
      message: `${nodeName(index, id)} appears more than once in the outliner, or inside itself.`,
      targets: [nodeName(index, id)],
    })),
  ];
  return gateResult("outliner", "Outliner references resolve and UUIDs are unique", "error", violations);
}

/** Nodes missing from the outliner. Blockbench appends them to the root on open, outside their intended group. */
function gateUnlisted({ doc, index }: IGateContext): IGateResult {
  const missing = [...doc.elements, ...doc.groups].filter((node) => !index.placement.has(node.uuid));
  return gateResult(
    "unlisted_nodes",
    "Every group and element is placed in the outliner",
    "warning",
    missing.map((node) => ({
      message: `${node.name || node.uuid} is not in the outliner; Blockbench will append it to the root.`,
      targets: [node.name || node.uuid],
    })),
  );
}

/** Cubes too thin to render, and inverted cubes. */
function gateDegenerate({ doc, options, isActive }: IGateContext): IGateResult {
  const violations = doc.elements
    .filter((el): el is ICube => isCube(el) && isActive(el))
    .flatMap((cube): IGateViolation[] => {
      const size = [0, 1, 2].map((axis) => (cube.to[axis] ?? 0) - (cube.from[axis] ?? 0));
      const magnitudes = size.map(Math.abs);
      const inverted = size.some((value) => value < 0);
      const thin = magnitudes.some((value) => value < options.minThickness && (value > 0 || !options.allowPlanes));
      return [
        ...(thin ? [{ message: `${cube.name} is ${roundVec(magnitudes).join("×")}; an axis is thinner than ${options.minThickness}.`, targets: [cube.name] }] : []),
        ...(inverted ? [{ message: `${cube.name} has "to" below "from" on an axis (size ${roundVec(size).join(", ")}).`, targets: [cube.name] }] : []),
      ];
    });
  return gateResult("degenerate", "No sliver or inverted cubes", "warning", violations);
}

/** Stack-safe union of AABBs. */
function unionBoxesLoop(boxes: Iterable<IAabb>): IAabb | undefined {
  let min0 = Infinity;
  let min1 = Infinity;
  let min2 = Infinity;
  let max0 = -Infinity;
  let max1 = -Infinity;
  let max2 = -Infinity;
  let count = 0;
  for (const box of boxes) {
    count++;
    if (box.min[0] < min0) min0 = box.min[0];
    if (box.min[1] < min1) min1 = box.min[1];
    if (box.min[2] < min2) min2 = box.min[2];
    if (box.max[0] > max0) max0 = box.max[0];
    if (box.max[1] > max1) max1 = box.max[1];
    if (box.max[2] > max2) max2 = box.max[2];
  }
  return count > 0 ? { min: [min0, min1, min2], max: [max0, max1, max2] } : undefined;
}

/** Geometry outside the block-model limits of the chosen format. */
function gateBlockLimits({ index, boxes, options }: IGateContext): IGateResult {
  const label = "Geometry stays inside the block-model limits";
  if (options.blockLimits === "none") return skippedGate("block_limits", label, "error", "Pass block_limits: java_block or bedrock_block to enable.");
  const javaBox: IAabb = { min: [-16, -16, -16], max: [32, 32, 32] };
  const violations: IGateViolation[] = [];
  for (const [uuid, box] of boxes) {
    const name = nodeName(index, uuid);
    if (options.blockLimits === "java_block") {
      const outside = [0, 1, 2].some((axis) => (box.min[axis] ?? 0) < (javaBox.min[axis] ?? 0) - 1e-6 || (box.max[axis] ?? 0) > (javaBox.max[axis] ?? 0) + 1e-6);
      if (outside) {
        violations.push({ message: `${name} spans ${roundVec(box.min)} → ${roundVec(box.max)}, outside Java's -16…32 element range.`, targets: [name] });
      }
    } else {
      const check = checkBlockBounds(box, { maxSize: OVERSIZED_BLOCK_MAX_SIZE, maxCenterOffset: OVERSIZED_BLOCK_MAX_CENTER_OFFSET, cellSize: BLOCK_CELL_SIZE });
      if (!check.valid) {
        violations.push({
          message: `${name} spans ${roundVec(box.min)} → ${roundVec(box.max)}, outside Bedrock's 30-unit box within 7 units of ${blockCenter()}.`,
          targets: [name],
        });
      }
    }
  }
  if (options.blockLimits === "bedrock_block" && boxes.size > 0) {
    const union = unionBoxesLoop(boxes.values());
    if (union) {
      const check = checkBlockBounds(union, { maxSize: OVERSIZED_BLOCK_MAX_SIZE, maxCenterOffset: OVERSIZED_BLOCK_MAX_CENTER_OFFSET, cellSize: BLOCK_CELL_SIZE });
      if (!check.within_size_limit) {
        violations.push({ message: `The whole model measures ${roundVec(check.size)}, over Bedrock's 30-unit limit.`, targets: [] });
      }
    }
  }
  return gateResult("block_limits", label, "error", violations);
}

/** Whether two AABBs share a contact face (retained for compatibility). */
export function touches(a: IAabb, b: IAabb, contactTolerance: number, contactOverlap: number): boolean {
  const overlap = overlapPerAxis(a, b);
  return Math.min(...overlap) > -contactTolerance && overlap.filter((value) => value > contactOverlap).length >= 2;
}

/** Groups of mutually touching elements (AABB overload retained for compatibility), largest first. */
export function contactComponents(uuids: readonly string[], boxes: ReadonlyMap<string, IAabb>, contactTolerance: number, contactOverlap: number): string[][] {
  const items = uuids.flatMap((uuid) => {
    const aabb = boxes.get(uuid);
    return aabb ? [{ uuid, aabb }] : [];
  });
  const parent = new Map(uuids.map((id) => [id, id]));
  const find = (id: string): string => {
    const up = parent.get(id) ?? id;
    if (up === id) return id;
    const root = find(up);
    parent.set(id, root);
    return root;
  };
  for (const [i, j] of sapPairs(items, contactTolerance)) {
    const a = items[i]!;
    const b = items[j]!;
    if (touches(a.aabb, b.aabb, contactTolerance, contactOverlap)) parent.set(find(a.uuid), find(b.uuid));
  }
  const components = Map.groupBy(uuids, find);
  return [...components.values()].toSorted((x, y) => y.length - x.length);
}

/** Groups of mutually touching elements using exact OBB contact + SAP broadphase, largest first. */
export function contactComponentsObb(uuids: readonly string[], obbs: ReadonlyMap<string, IObb>, contactTolerance: number, contactOverlap: number): string[][] {
  const items = uuids.flatMap((uuid) => {
    const obb = obbs.get(uuid);
    return obb ? [{ uuid, obb, aabb: obb.aabb }] : [];
  });
  const parent = new Map(uuids.map((id) => [id, id]));
  const find = (id: string): string => {
    const up = parent.get(id) ?? id;
    if (up === id) return id;
    const root = find(up);
    parent.set(id, root);
    return root;
  };
  for (const [i, j] of sapPairs(items, contactTolerance)) {
    const a = items[i]!;
    const b = items[j]!;
    if (obbTouches(a.obb, b.obb, contactTolerance, contactOverlap)) {
      parent.set(find(a.uuid), find(b.uuid));
    }
  }
  const components = Map.groupBy(uuids, find);
  return [...components.values()].toSorted((x, y) => y.length - x.length);
}

/** Parts not connected to the main body (exact OBB contact + SAP). */
function gateFloating({ index, obbs, options }: IGateContext): IGateResult {
  const label = "Every part touches the main body";
  const free = new Set(options.freeElements);
  const candidates = [...obbs.keys()].filter((uuid) => !free.has(nodeName(index, uuid)));
  if (candidates.length < 2) return skippedGate("floating", label, "warning", "Needs at least two geometric elements.");
  const [, ...detached] = contactComponentsObb(candidates, obbs, options.contactTolerance, options.contactOverlap);
  const violations = detached.map((component) => {
    const names = component.map((uuid) => nodeName(index, uuid));
    const shown = names.length > 6 ? `${names.slice(0, 6).join(", ")} and ${names.length - 6} more` : names.join(", ");
    return { message: `${shown} ${names.length === 1 ? "touches" : "touch"} nothing in the main body. Add to free_elements if intended.`, targets: names };
  });
  return gateResult("floating", label, "warning", violations);
}

/** Material key of an element for the same-material exemption. */
export function materialOf(element: IElement, key: MaterialKey): string {
  if (key === "color") return String(element.color ?? "none");
  if (key === "texture" && isCube(element)) {
    const textures = Object.values(element.faces).map((face) => String(face.texture ?? "none"));
    const counts = Map.groupBy(textures, (texture) => texture);
    return [...counts.entries()].toSorted((a, b) => b[1].length - a[1].length)[0]?.[0] ?? "none";
  }
  if (key === "texture" && isMesh(element)) {
    const textures = Object.values(element.faces).map((face) => String(face.texture ?? "none"));
    const counts = Map.groupBy(textures, (texture) => texture);
    return [...counts.entries()].toSorted((a, b) => b[1].length - a[1].length)[0]?.[0] ?? "none";
  }
  return "none";
}

/** Returns `{ childGroup, parentGroup }` if one group is the direct parent of the other, else `null`. */
export function directParentChildGroup(
  index: IModelIndex,
  groupA: string | null,
  groupB: string | null,
): { childGroup: string; parentGroup: string } | null {
  if (!groupA || !groupB || groupA === groupB) return null;
  if (index.placement.get(groupA)?.parent === groupB) return { childGroup: groupA, parentGroup: groupB };
  if (index.placement.get(groupB)?.parent === groupA) return { childGroup: groupB, parentGroup: groupA };
  return null;
}

/** Non-negative cube inflate margin (`0` for meshes or uninflated cubes). */
export function elementInflate(element: IElement | undefined): number {
  return element && isCube(element) ? Math.max(0, element.inflate ?? 0) : 0;
}

/** Base minimum radius around a child joint pivot for an overlap to count as a joint socket. */
export const JOINT_PIVOT_RADIUS = 1.5;

/** Caps the combined 2nd-layer clothing `inflate` margin subtracted when measuring core penetration. */
export const MAX_CLOTHING_INFLATE_ALLOWANCE = 1.0;

/** Core uninflated smallest extent of an OBB. */
export function coreMinExtent(obb: IObb, inflate: number): number {
  return Math.max(0, 2 * Math.min(...obb.halfExtents) - 2 * inflate);
}

/** Largest full extent of an OBB (`2 * max(halfExtents)`). */
export function obbMaxExtent(obb: IObb): number {
  return 2 * Math.max(...obb.halfExtents);
}

/** Scale-aware joint-socket proximity check: pivot must lie near both OBBs relative to each OBB's own size. */
export function isNearJointPivot(pivotWorld: Vec3, obbA: IObb, obbB: IObb): boolean {
  const limitA = Math.max(JOINT_PIVOT_RADIUS, 0.35 * obbMaxExtent(obbA));
  const limitB = Math.max(JOINT_PIVOT_RADIUS, 0.35 * obbMaxExtent(obbB));
  return pointToObbDistance(pivotWorld, obbA) <= limitA && pointToObbDistance(pivotWorld, obbB) <= limitB;
}

/** Deep overlaps between parts of different groups (exact OBB 15-axis SAT + SAP). */
function gateInterpenetration({ index, obbs, options }: IGateContext): IGateResult {
  const transforms = groupTransforms(index, REST_POSE);
  const entries = [...obbs].map(([uuid, obb]) => {
    const element = index.elements.get(uuid);
    return {
      uuid,
      obb,
      aabb: obb.aabb,
      name: nodeName(index, uuid),
      group: ancestorsOf(index, uuid)[0] ?? null,
      material: element ? materialOf(element, options.materialKey) : "none",
      inflate: elementInflate(element),
    };
  });
  const violations: IGateViolation[] = [];
  for (const [i, j] of sapPairs(entries, 0)) {
    const a = entries[i]!;
    const b = entries[j]!;
    const sameMaterial = options.materialKey !== "none" && a.material === b.material;
    if (a.group === b.group || sameMaterial) continue;
    const depth = obbPenetrationDepth(a.obb, b.obb);
    // Subtract modest 2nd-layer clothing inflate margins so flush base limbs wearing `inflate` shells do not false-positive.
    const coreDepth = depth - Math.min(a.inflate + b.inflate, MAX_CLOTHING_INFLATE_ALLOWANCE);
    if (coreDepth <= options.interpenetrationDepth) continue;

    // Allow scale-proportional joint emboitement/telescoping (up to 50% of core thickness) between direct parent-child bones at the joint pivot.
    const joint = directParentChildGroup(index, a.group, b.group);
    if (joint) {
      const childOrigin = index.groups.get(joint.childGroup)?.origin ?? [0, 0, 0];
      const pivotWorld = apply(transforms(joint.parentGroup), childOrigin);
      if (isNearJointPivot(pivotWorld, a.obb, b.obb)) {
        const minCore = Math.min(coreMinExtent(a.obb, a.inflate), coreMinExtent(b.obb, b.inflate));
        const maxJointSeating = Math.max(options.interpenetrationDepth, 0.5 * minCore);
        if (coreDepth <= maxJointSeating) continue;
      }
    }

    violations.push({
      message: `${a.name} and ${b.name} (different groups) interpenetrate by ${round(depth, 2)} units.`,
      targets: [a.name, b.name],
    });
  }
  return gateResult("interpenetration", "Parts of different groups do not pass through each other", "warning", violations);
}

const SIDE_TOKENS: Readonly<Record<string, string>> = { l: "r", r: "l", left: "right", right: "left" };

/** Splits a name into word tokens and separators, keeping both. */
const tokenize = (name: string): string[] => name.split(/([_\-. ]+)/);

/** Which side a name is on, or `undefined` for center parts. */
export function sideOf(name: string): "left" | "right" | undefined {
  const token = tokenize(name.toLowerCase()).find((part) => part in SIDE_TOKENS);
  if (token === undefined) return undefined;
  return token.startsWith("l") ? "left" : "right";
}

/** The mirrored name: `arm_l` → `arm_r`, `Left Wing` → `Right Wing`. */
export function mirrorName(name: string): string {
  return tokenize(name)
    .map((part) => {
      const swapped = SIDE_TOKENS[part.toLowerCase()];
      if (swapped === undefined) return part;
      const isUpper = part === part.toUpperCase();
      const isTitle = part[0] === part[0]?.toUpperCase();
      if (isUpper) return swapped.toUpperCase();
      return isTitle ? `${swapped[0]?.toUpperCase() ?? ""}${swapped.slice(1)}` : swapped;
    })
    .join("");
}

function pathSide(path: string): "left" | "right" | undefined {
  for (const part of path.split("/")) {
    const side = sideOf(part);
    if (side !== undefined) return side;
  }
  return undefined;
}

/** Left/right parts and group pivots that are not mirror images across the symmetry plane (bidirectional). */
function gateMirror({ doc, index, boxes, options }: IGateContext): IGateResult {
  const mirrorX = options.mirrorX ?? (doc.meta.model_format === "java_block" ? 8 : 0);
  const excluded = new Set(options.asymmetric);
  const tol = options.mirrorTolerance;
  const pathOf = (uuid: string): string =>
    [...ancestorsOf(index, uuid).toReversed().map((id) => nodeName(index, id)), nodeName(index, uuid)].join("/");
  const isExcluded = (uuid: string): boolean => [uuid, ...ancestorsOf(index, uuid)].some((id) => excluded.has(nodeName(index, id)));

  const elements = [...boxes.keys()].filter((uuid) => !isExcluded(uuid)).map((uuid) => ({ uuid, path: pathOf(uuid) }));
  const byElemPath = Map.groupBy(elements, (entry) => entry.path);
  const leftElems = elements.filter((entry) => pathSide(entry.path) === "left");
  const rightElems = elements.filter((entry) => pathSide(entry.path) === "right");

  const activeGroups = [...index.groups.keys()]
    .filter((uuid) => isNodeActive(index, uuid, options.includeHidden) && !isExcluded(uuid))
    .map((uuid) => ({ uuid, path: pathOf(uuid) }));
  const byGroupPath = Map.groupBy(activeGroups, (entry) => entry.path);
  const leftGroups = activeGroups.filter((entry) => pathSide(entry.path) === "left");
  const rightGroups = activeGroups.filter((entry) => pathSide(entry.path) === "right");

  if (leftElems.length === 0 && rightElems.length === 0 && leftGroups.length === 0 && rightGroups.length === 0) {
    return skippedGate("mirror", "Left/right parts mirror each other", "warning", "No node names carry a left/right token (l, r, left, right).");
  }

  const violations: IGateViolation[] = [];

  // Check left -> right elements (both missing counterpart and geometry symmetry).
  for (const left of leftElems) {
    const siblings = byElemPath.get(left.path) ?? [];
    const position = siblings.findIndex((entry) => entry.uuid === left.uuid);
    const matePath = left.path.split("/").map(mirrorName).join("/");
    const mate = byElemPath.get(matePath)?.[position];
    const name = nodeName(index, left.uuid);
    if (!mate) {
      violations.push({ message: `${left.path} has no mirror counterpart ${matePath}.`, targets: [name] });
      continue;
    }
    const a = boxes.get(left.uuid);
    const b = boxes.get(mate.uuid);
    if (!a || !b) continue;
    const mirroredX = Math.abs(a.min[0] + b.max[0] - 2 * mirrorX) <= tol && Math.abs(a.max[0] + b.min[0] - 2 * mirrorX) <= tol;
    const sameYZ = [1, 2].every((axis) => Math.abs((a.min[axis] ?? 0) - (b.min[axis] ?? 0)) <= tol && Math.abs((a.max[axis] ?? 0) - (b.max[axis] ?? 0)) <= tol);
    if (!mirroredX || !sameYZ) {
      violations.push({
        message: `${left.path} (x ${round(a.min[0], 2)}…${round(a.max[0], 2)}, size ${roundVec(aabbSize(a), 2)}) does not mirror ${matePath} (x ${round(b.min[0], 2)}…${round(b.max[0], 2)}, size ${roundVec(aabbSize(b), 2)}) across x = ${mirrorX}.`,
        targets: [name, nodeName(index, mate.uuid)],
      });
    }
  }

  // Bidirectional: catch orphaned right elements with no left counterpart!
  for (const right of rightElems) {
    const siblings = byElemPath.get(right.path) ?? [];
    const position = siblings.findIndex((entry) => entry.uuid === right.uuid);
    const matePath = right.path.split("/").map(mirrorName).join("/");
    const mate = byElemPath.get(matePath)?.[position];
    if (!mate) {
      violations.push({ message: `${right.path} has no mirror counterpart ${matePath}.`, targets: [nodeName(index, right.uuid)] });
    }
  }

  // Validate mirrored group pivots (`origin`) and empty orphaned sided groups.
  const transforms = groupTransforms(index, REST_POSE);
  const worldPivotOf = (groupUuid: string): Vec3 => {
    const group = index.groups.get(groupUuid);
    const parent = index.placement.get(groupUuid)?.parent ?? null;
    return apply(transforms(parent), group?.origin ?? [0, 0, 0]);
  };

  for (const left of leftGroups) {
    const siblings = byGroupPath.get(left.path) ?? [];
    const position = siblings.findIndex((entry) => entry.uuid === left.uuid);
    const matePath = left.path.split("/").map(mirrorName).join("/");
    const mate = byGroupPath.get(matePath)?.[position];
    if (!mate) {
      // Only report missing group if it had no element already reporting missing counterpart.
      const hasSidedChild = descendantsOf(index, left.uuid).some((id) => boxes.has(id));
      if (!hasSidedChild) {
        violations.push({ message: `Group ${left.path} has no mirror counterpart ${matePath}.`, targets: [nodeName(index, left.uuid)] });
      }
      continue;
    }
    const pA = worldPivotOf(left.uuid);
    const pB = worldPivotOf(mate.uuid);
    const mirroredPivot =
      Math.abs(pA[0] + pB[0] - 2 * mirrorX) <= tol &&
      Math.abs(pA[1] - pB[1]) <= tol &&
      Math.abs(pA[2] - pB[2]) <= tol;
    if (!mirroredPivot) {
      violations.push({
        message: `Group pivot ${left.path} (${roundVec(pA, 2)}) does not mirror ${matePath} (${roundVec(pB, 2)}) across x = ${mirrorX}.`,
        targets: [nodeName(index, left.uuid), nodeName(index, mate.uuid)],
      });
    }
  }

  for (const right of rightGroups) {
    const siblings = byGroupPath.get(right.path) ?? [];
    const position = siblings.findIndex((entry) => entry.uuid === right.uuid);
    const matePath = right.path.split("/").map(mirrorName).join("/");
    const mate = byGroupPath.get(matePath)?.[position];
    if (!mate) {
      const hasSidedChild = descendantsOf(index, right.uuid).some((id) => boxes.has(id));
      if (!hasSidedChild) {
        violations.push({ message: `Group ${right.path} has no mirror counterpart ${matePath}.`, targets: [nodeName(index, right.uuid)] });
      }
    }
  }

  return gateResult("mirror", "Left/right parts mirror each other", "warning", violations);
}

/** Coplanar, same-facing overlapping faces (Z-fighting) across both inter- and intra-group elements. */
function gateZFighting({ doc, index, isActive }: IGateContext): IGateResult {
  const faces = extractWorldFaces(doc, index, REST_POSE, isActive);
  const violations: IGateViolation[] = [];
  const cosTol = Math.cos(Math.PI / 180);
  const planeTol = 0.005;
  const minArea = 0.05;

  for (const [i, j] of sapPairs(faces, planeTol)) {
    const fa = faces[i]!;
    const fb = faces[j]!;
    if (fa.elementUuid === fb.elementUuid) continue;
    const area = coplanarOverlapArea(fa, fb, { cosAngleTol: cosTol, planeTol });
    if (area > minArea) {
      violations.push({
        message: `${fa.elementName}.${fa.faceName} and ${fb.elementName}.${fb.faceName} are coplanar and overlap by ${round(area, 2)} u² (Z-fighting). Offset one face by >=0.01u or disable the hidden face (texture: null).`,
        targets: [fa.elementName, fb.elementName],
      });
    }
  }
  return gateResult("z_fighting", "No coplanar overlapping faces (Z-fighting)", "error", violations);
}

interface IDecodedTexture {
  index: number;
  texture: ITexture;
  image?: IRgbaImage;
  uvWidth: number;
  uvHeight: number;
  pixelWidth: number;
  pixelHeight: number;
}

/** Decodes an embedded base64 PNG data URL if present. */
export function decodeEmbeddedTexture(texture: ITexture): { image?: IRgbaImage; error?: string } {
  const src = texture.source;
  if (!src || src.trim() === "") {
    if (texture.path && texture.path.trim() !== "") return {};
    return { error: `Texture "${texture.name}" has no embedded image data or file path.` };
  }
  if (!src.startsWith("data:")) return {};
  const comma = src.indexOf(",");
  if (comma < 0) return { error: `Texture "${texture.name}" has a malformed data URL.` };
  try {
    const bytes = Buffer.from(src.slice(comma + 1), "base64");
    return { image: decodePng(bytes) };
  } catch (err) {
    return { error: `Texture "${texture.name}" failed PNG decoding: ${err instanceof Error ? err.message : String(err)}` };
  }
}

/** Checks if every pixel in `[minU..maxU] × [minV..maxV]` on `img` has alpha === 0. */
function isUvRectFullyTransparent(
  img: IRgbaImage,
  minU: number,
  minV: number,
  maxU: number,
  maxV: number,
  uvW: number,
  uvH: number,
  repeat: boolean,
): boolean {
  const w = img.width;
  const h = img.height;
  if (w <= 0 || h <= 0) return false;
  if (!Number.isFinite(minU) || !Number.isFinite(maxU) || !Number.isFinite(minV) || !Number.isFinite(maxV)) return false;

  const data = img.data;
  if (repeat) {
    // Normalize into [0, w) and iterate a bounded span so huge UVs cannot lose integer precision.
    const spanU = maxU - minU;
    const spanV = maxV - minV;
    const normU = ((minU % uvW) + uvW) % uvW;
    const normV = ((minV % uvH) + uvH) % uvH;
    const baseX = Math.floor((normU / uvW) * w);
    const baseY = Math.floor((normV / uvH) * h);
    const lenX = spanU >= uvW ? w : Math.min(w, Math.max(0, Math.ceil(((normU + spanU) / uvW) * w) - baseX));
    const lenY = spanV >= uvH ? h : Math.min(h, Math.max(0, Math.ceil(((normV + spanV) / uvH) * h) - baseY));
    if (lenX === 0 || lenY === 0) return false;
    for (let dy = 0; dy < lenY; dy++) {
      const row = ((baseY + dy) % h) * w;
      for (let dx = 0; dx < lenX; dx++) {
        if ((data[(row + ((baseX + dx) % w)) * 4 + 3] ?? 0) > 0) return false;
      }
    }
    return true;
  }

  const startX = Math.max(0, Math.floor((minU / uvW) * w));
  const endX = Math.min(w, Math.ceil((maxU / uvW) * w));
  const startY = Math.max(0, Math.floor((minV / uvH) * h));
  const endY = Math.min(h, Math.ceil((maxV / uvH) * h));
  if (startX >= endX || startY >= endY) return false;

  for (let y = startY; y < endY; y++) {
    const row = y * w;
    for (let x = startX; x < endX; x++) {
      if ((data[(row + x) * 4 + 3] ?? 0) > 0) return false;
    }
  }
  return true;
}

function cubeFaceWorldDims(cube: ICube, faceName: CubeFaceName): [number, number] {
  const inflate = cube.inflate ?? 0;
  const sx = Math.abs(cube.to[0] - cube.from[0]) + 2 * inflate;
  const sy = Math.abs(cube.to[1] - cube.from[1]) + 2 * inflate;
  const sz = Math.abs(cube.to[2] - cube.from[2]) + 2 * inflate;
  switch (faceName) {
    case "north":
    case "south":
      return [sx, sy];
    case "east":
    case "west":
      return [sz, sy];
    case "up":
    case "down":
      return [sx, sz];
  }
}

/** Validates texture links, UV bounds, aspect ratio, texel density, transparent UV regions, and partial UV overlaps. */
function gateUvTexture({ doc, isActive }: IGateContext): IGateResult {
  const label = "UV mappings and texture links are valid";
  const activeElements = doc.elements.filter(isActive);

  // Check if any face references a texture when doc.textures is empty.
  const anyTextureRef = activeElements.some((el) => {
    if (isCube(el)) return Object.values(el.faces).some((f) => f.texture !== undefined && f.texture !== null);
    if (isMesh(el)) return Object.values(el.faces).some((f) => f.texture !== undefined && f.texture !== null);
    return false;
  });

  if (doc.textures.length === 0 && !anyTextureRef) {
    return skippedGate("uv_texture", label, "warning", "The model has no textures.");
  }

  const errorViolations: IGateViolation[] = [];
  const warningViolations: IGateViolation[] = [];

  const byIndex = new Map<number, IDecodedTexture>();
  const byUuid = new Map<string, IDecodedTexture>();
  const docUvW = doc.resolution.width || 16;
  const docUvH = doc.resolution.height || 16;

  doc.textures.forEach((tex, idx) => {
    const decoded = decodeEmbeddedTexture(tex);
    if (decoded.error) {
      errorViolations.push({ message: decoded.error, targets: [tex.name] });
    }
    const uvWidth = tex.uv_width ?? docUvW;
    const uvHeight = tex.uv_height ?? docUvH;
    const pixelWidth = decoded.image?.width ?? tex.width ?? uvWidth;
    const pixelHeight = decoded.image?.height ?? tex.height ?? uvHeight;
    const entry: IDecodedTexture = { index: idx, texture: tex, image: decoded.image, uvWidth, uvHeight, pixelWidth, pixelHeight };
    byIndex.set(idx, entry);
    byUuid.set(tex.uuid, entry);
  });

  const resolveTexture = (ref: number | string): IDecodedTexture | undefined => {
    if (typeof ref === "number") return byIndex.get(ref);
    const direct = byUuid.get(ref);
    if (direct) return direct;
    const asNum = Number(ref);
    if (Number.isInteger(asNum) && String(asNum) === ref) return byIndex.get(asNum);
    return undefined;
  };

  interface IFaceDensity {
    label: string;
    target: string;
    density: number;
  }
  interface IUvIsland {
    label: string;
    target: string;
    minU: number;
    minV: number;
    maxU: number;
    maxV: number;
    area: number;
  }

  const densities: IFaceDensity[] = [];
  const islandsByTex = new Map<number, IUvIsland[]>();

  for (const el of activeElements) {
    if (isCube(el)) {
      const untexturedFaces: string[] = [];
      for (const faceName of CUBE_FACES) {
        const face = el.faces[faceName];
        if (!face) continue;
        if (face.texture === null) continue;
        const [worldW, worldH] = cubeFaceWorldDims(el, faceName);
        if (worldW < 1e-6 || worldH < 1e-6) continue;

        if (face.texture === undefined) {
          if (doc.textures.length > 0) untexturedFaces.push(faceName);
          continue;
        }

        const resolved = resolveTexture(face.texture);
        if (!resolved) {
          errorViolations.push({
            message: `${el.name}.${faceName} references missing texture ${JSON.stringify(face.texture)}.`,
            targets: [el.name],
          });
          continue;
        }

        const [u1, v1, u2, v2] = face.uv;
        const minU = Math.min(u1, u2);
        const maxU = Math.max(u1, u2);
        const minV = Math.min(v1, v2);
        const maxV = Math.max(v1, v2);
        const du = maxU - minU;
        const dv = maxV - minV;
        const repeat = resolved.texture.wrap_mode === "repeat";

        if (!repeat && (minU < -1e-4 || minV < -1e-4 || maxU > resolved.uvWidth + 1e-4 || maxV > resolved.uvHeight + 1e-4)) {
          warningViolations.push({
            message: `${el.name}.${faceName} UV [${roundVec(face.uv, 2).join(", ")}] is out of bounds for 0..${resolved.uvWidth}×0..${resolved.uvHeight} on "${resolved.texture.name}".`,
            targets: [el.name],
          });
        }

        if (du < 1e-4 || dv < 1e-4) {
          warningViolations.push({
            message: `${el.name}.${faceName} has zero-area UV [${roundVec(face.uv, 2).join(", ")}] on a ${round(worldW, 2)}×${round(worldH, 2)} face.`,
            targets: [el.name],
          });
          continue;
        }

        // Aspect stretch and texel density accounting for face rotation.
        const rot = (((face.rotation ?? 0) % 360) + 360) % 360;
        const rotated90 = rot === 90 || rot === 270;
        const pixW = (du / resolved.uvWidth) * resolved.pixelWidth;
        const pixH = (dv / resolved.uvHeight) * resolved.pixelHeight;
        const tpuW = (rotated90 ? pixH : pixW) / worldW;
        const tpuH = (rotated90 ? pixW : pixH) / worldH;
        const minTpu = Math.min(tpuW, tpuH);
        const maxTpu = Math.max(tpuW, tpuH);
        if (minTpu > 1e-9 && maxTpu / minTpu > 2.0 + 1e-6) {
          warningViolations.push({
            message: `${el.name}.${faceName} UV is stretched ${round(maxTpu / minTpu, 2)}× (${round(tpuW, 2)} vs ${round(tpuH, 2)} px/u).`,
            targets: [el.name],
          });
        }
        const density = Math.sqrt(tpuW * tpuH);
        if (Number.isFinite(density) && density > 1e-9) {
          densities.push({ label: `${el.name}.${faceName}`, target: el.name, density });
        }

        // 100%-transparent sampled UV rectangle check.
        if (resolved.image && isUvRectFullyTransparent(resolved.image, minU, minV, maxU, maxV, resolved.uvWidth, resolved.uvHeight, repeat)) {
          warningViolations.push({
            message: `${el.name}.${faceName} samples a 100%-transparent region on "${resolved.texture.name}".`,
            targets: [el.name],
          });
        }

        // Collect island for partial UV overlap check.
        let list = islandsByTex.get(resolved.index);
        if (!list) {
          list = [];
          islandsByTex.set(resolved.index, list);
        }
        list.push({ label: `${el.name}.${faceName}`, target: el.name, minU, minV, maxU, maxV, area: du * dv });
      }
      if (untexturedFaces.length > 0) {
        warningViolations.push({
          message: `${el.name} has ${untexturedFaces.length} visible face(s) without a texture (${untexturedFaces.join(", ")}).`,
          targets: [el.name],
        });
      }
    } else if (isMesh(el)) {
      const untexturedFaces: string[] = [];
      for (const [faceId, face] of Object.entries(el.faces)) {
        if (face.texture === null) continue;
        if (face.texture === undefined) {
          if (doc.textures.length > 0) untexturedFaces.push(faceId);
          continue;
        }
        if (!resolveTexture(face.texture)) {
          errorViolations.push({
            message: `${el.name}.${faceId} references missing texture ${JSON.stringify(face.texture)}.`,
            targets: [el.name],
          });
        }
      }
      if (untexturedFaces.length > 0) {
        warningViolations.push({
          message: `${el.name} has ${untexturedFaces.length} mesh face(s) without a texture.`,
          targets: [el.name],
        });
      }
    }
  }

  // Texel density consistency check against model median.
  if (densities.length >= 2) {
    const sorted = densities.map((d) => d.density).sort((a, b) => a - b);
    const mid = sorted.length >>> 1;
    const median = sorted.length % 2 === 1 ? sorted[mid]! : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
    if (median > 1e-9) {
      for (const entry of densities) {
        const ratio = Math.max(entry.density / median, median / entry.density);
        if (ratio > 2.5 + 1e-6) {
          warningViolations.push({
            message: `${entry.label} texel density (${round(entry.density, 2)} px/u) deviates ${round(ratio, 2)}× from model median (${round(median, 2)} px/u).`,
            targets: [entry.target],
          });
        }
      }
    }
  }

  // Partial unintentional UV overlaps (0.1 < IoU < 0.98) on the same texture via 1D sweep on minU.
  for (const [texIdx, islands] of islandsByTex) {
    if (islands.length < 2) continue;
    const texName = byIndex.get(texIdx)?.texture.name ?? String(texIdx);
    islands.sort((a, b) => a.minU - b.minU);
    for (let i = 0; i < islands.length; i++) {
      const a = islands[i]!;
      for (let j = i + 1; j < islands.length; j++) {
        const b = islands[j]!;
        if (b.minU >= a.maxU) break;
        const ovU = Math.min(a.maxU, b.maxU) - Math.max(a.minU, b.minU);
        const ovV = Math.min(a.maxV, b.maxV) - Math.max(a.minV, b.minV);
        if (ovU <= 0 || ovV <= 0) continue;
        const inter = ovU * ovV;
        const union = a.area + b.area - inter;
        if (union <= 1e-9) continue;
        const iou = inter / union;
        if (iou > 0.1 && iou < 0.98) {
          warningViolations.push({
            message: `${a.label} and ${b.label} partially overlap in UV space on "${texName}" (IoU ${round(iou, 2)}).`,
            targets: a.target === b.target ? [a.target] : [a.target, b.target],
          });
        }
      }
    }
  }

  const allViolations = [...errorViolations, ...warningViolations];
  const severity = errorViolations.length > 0 ? "error" : "warning";
  return gateResult("uv_texture", label, severity, allViolations);
}

/** Rig sanity: empty groups, group pivots far outside own bounds, and child pivots far from touched parent geometry. */
function gateRigSanity({ index, obbs, options }: IGateContext): IGateResult {
  const label = "Groups contain geometry/locators and have sensible pivots";
  const activeGroups = [...index.groups.values()].filter((g) => isNodeActive(index, g.uuid, options.includeHidden));
  if (activeGroups.length === 0) return skippedGate("rig_sanity", label, "warning", "The model has no groups.");

  const transforms = groupTransforms(index, REST_POSE);
  const violations: IGateViolation[] = [];

  for (const group of activeGroups) {
    const desc = descendantsOf(index, group.uuid);
    const hasLocatorOrGeo = desc.some((id) => {
      if (obbs.has(id)) return true;
      const el = index.elements.get(id);
      return el !== undefined && (el.type === "locator" || el.type === "null_object" || isCube(el) || isMesh(el)) && isNodeActive(index, id, options.includeHidden);
    });

    if (!hasLocatorOrGeo) {
      violations.push({
        message: `Group "${group.name}" is empty (no geometric elements or locators in its subtree).`,
        targets: [group.name],
      });
      continue;
    }

    const ownObbs: IObb[] = [];
    for (const id of desc) {
      const obb = obbs.get(id);
      if (obb) ownObbs.push(obb);
    }
    if (ownObbs.length === 0) continue;

    const parentId = index.placement.get(group.uuid)?.parent ?? null;
    const worldPivot = apply(transforms(parentId), group.origin);

    // Check pivot distance to own subtree bounds.
    const subBox = unionBoxesLoop(ownObbs.map((o) => o.aabb));
    let subDiag = 0;
    if (subBox) {
      const sz = aabbSize(subBox);
      subDiag = Math.hypot(sz[0], sz[1], sz[2]);
      const limit = Math.max(4, 0.5 * subDiag);
      const dx = Math.max(0, subBox.min[0] - worldPivot[0], worldPivot[0] - subBox.max[0]);
      const dy = Math.max(0, subBox.min[1] - worldPivot[1], worldPivot[1] - subBox.max[1]);
      const dz = Math.max(0, subBox.min[2] - worldPivot[2], worldPivot[2] - subBox.max[2]);
      const dist = Math.hypot(dx, dy, dz);
      if (dist > limit) {
        violations.push({
          message: `Group "${group.name}" pivot ${roundVec(worldPivot, 2)} is ${round(dist, 2)}u outside its geometry bounds (limit ${round(limit, 2)}u).`,
          targets: [group.name],
        });
      }
    }

    // Check child group touching parent at rest whose pivot is far from parent geometry (scale-aware for large bosses).
    if (parentId !== null) {
      const parentObbs = directElementsOf(index, parentId)
        .map((id) => obbs.get(id))
        .filter((o): o is IObb => o !== undefined);
      if (parentObbs.length > 0) {
        let touchesParent = false;
        for (const ownObb of ownObbs) {
          for (const pObb of parentObbs) {
            if (obbDistance(ownObb, pObb) <= options.contactTolerance) {
              touchesParent = true;
              break;
            }
          }
          if (touchesParent) break;
        }
        if (touchesParent) {
          let minPivotDist = Infinity;
          for (const pObb of parentObbs) {
            const d = pointToObbDistance(worldPivot, pObb);
            if (d < minPivotDist) minPivotDist = d;
          }
          const parentPivotLimit = Math.max(2.5, 0.25 * subDiag);
          if (minPivotDist > parentPivotLimit) {
            const parentName = nodeName(index, parentId);
            violations.push({
              message: `Group "${group.name}" touches parent "${parentName}" at rest, but its pivot ${roundVec(worldPivot, 2)} is ${round(minPivotDist, 2)}u from parent geometry (limit ${round(parentPivotLimit, 2)}u).`,
              targets: [group.name, parentName],
            });
          }
        }
      }
    }
  }

  return gateResult("rig_sanity", label, "warning", violations);
}

const GATES: Readonly<Record<GeometryGateId, (context: IGateContext) => IGateResult>> = {
  outliner: gateOutliner,
  unlisted_nodes: gateUnlisted,
  degenerate: gateDegenerate,
  block_limits: gateBlockLimits,
  floating: gateFloating,
  interpenetration: gateInterpenetration,
  mirror: gateMirror,
  z_fighting: gateZFighting,
  uv_texture: gateUvTexture,
  rig_sanity: gateRigSanity,
};

/**
 * Runs geometry gates on a document in its bind pose.
 *
 * @param gates - Which gates to run; defaults to all.
 */
export function runGeometryGates(
  doc: IBBModel,
  options: Partial<IGeometryGateOptions> = {},
  gates: readonly GeometryGateId[] = GEOMETRY_GATE_IDS,
): IGateResult[] {
  const settings: IGeometryGateOptions = { ...DEFAULT_GEOMETRY_OPTIONS, ...options };
  const index = indexModel(doc);
  const isActive = (element: IElement): boolean => isNodeActive(index, element.uuid, settings.includeHidden);
  const obbs = elementObbs(doc, index, REST_POSE, isActive);
  const boxes = new Map<string, IAabb>();
  for (const [uuid, obb] of obbs) boxes.set(uuid, obb.aabb);
  const context: IGateContext = { doc, index, obbs, boxes, options: settings, isActive };
  return gates.map((id) => GATES[id](context));
}
