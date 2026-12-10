/**
 * Keeps edits inside what the model's Blockbench format can hold.
 *
 * Blockbench refuses, in its UI, what a format cannot represent: meshes outside
 * the Generic (`free`) format, Java block cubes with multi-axis or off-grid
 * rotations, cubes past the block bounds, and so on. A headless batch would
 * otherwise save such a file silently, and the desktop app or the game would
 * later drop or mangle it. The guard checks only the nodes a batch added or
 * changed, so an older file that already breaks a rule never locks every edit.
 *
 * @module
 */

import type { IBBModel, Vec3 } from "../document/schema";
import { indexModel } from "../document/tree";
import { checkElements, type IFormatViolation } from "../formats/rules";

/** Outcome of a guard check: errors reject the batch, warnings are reported. */
export interface IFormatGuardResult {
  errors: IFormatViolation[];
  warnings: IFormatViolation[];
}

const changed = (before: unknown, after: unknown): boolean => before !== after && JSON.stringify(before) !== JSON.stringify(after);
const changedVector = (before: Vec3, after: Vec3): boolean => before !== after && before.some((value, axis) => value !== after[axis]);

/** UUIDs affected by record edits, reparenting, or an ancestor's transform. */
export function touchedNodes(before: IBBModel, after: IBBModel, touchedUuids?: ReadonlySet<string>): string[] {
  if (touchedUuids?.size === 0) return [];
  const previousElements = new Map(before.elements.map((element) => [element.uuid, element]));
  const touched = new Set<string>();
  const changedGroups = new Set<string>();
  const sameOutliner = before.outliner === after.outliner;
  const previousTree = sameOutliner ? undefined : indexModel(before);
  let nextTree = sameOutliner ? undefined : indexModel(after);
  const moved = (uuid: string): boolean => nextTree !== undefined &&
    previousTree?.placement.get(uuid)?.parent !== nextTree.placement.get(uuid)?.parent;
  const candidate = (uuid: string): boolean => !touchedUuids || touchedUuids.has(uuid);

  for (const element of after.elements) {
    if (candidate(element.uuid) && (changed(previousElements.get(element.uuid), element) || moved(element.uuid))) touched.add(element.uuid);
  }
  const previousGroups = new Map(before.groups.map((group) => [group.uuid, group]));
  for (const group of after.groups) {
    if (!candidate(group.uuid)) continue;
    const old = previousGroups.get(group.uuid);
    const reparented = moved(group.uuid);
    if (changed(old, group) || reparented) touched.add(group.uuid);
    if (!old || reparented || changedVector(old.origin, group.origin) || changedVector(old.rotation, group.rotation)) changedGroups.add(group.uuid);
  }
  if (changedGroups.size > 0) {
    nextTree ??= indexModel(after);
    // A single pre-order walk covers overlapping transformed subtrees.
    for (const uuid of nextTree.order) {
      const place = nextTree.placement.get(uuid)!;
      if (place.parent === null || !changedGroups.has(place.parent)) continue;
      if (place.kind === "group") changedGroups.add(uuid);
      else touched.add(uuid);
    }
  }
  return [...touched];
}

/**
 * Checks the nodes a batch touched against the model's format.
 *
 * @returns Errors (the caller must refuse the write) and warnings (to report).
 */
export function checkFormat(before: IBBModel, after: IBBModel, touchedUuids?: ReadonlySet<string>): IFormatGuardResult {
  const touched = touchedNodes(before, after, touchedUuids);
  if (touched.length === 0) return { errors: [], warnings: [] };
  const violations = checkElements(after, touched);
  return { errors: violations.filter((v) => v.severity === "error"), warnings: violations.filter((v) => v.severity !== "error") };
}

/**
 * Throws when a batch breaks the format's rules; otherwise returns warning messages.
 *
 * @throws Error listing every violation and how to fix it.
 */
export function enforceFormat(before: IBBModel, after: IBBModel, touchedUuids?: ReadonlySet<string>): string[] {
  const { errors, warnings } = checkFormat(before, after, touchedUuids);
  if (errors.length > 0) {
    const format = after.meta.model_format;
    throw new Error(`The ${format} format cannot hold this edit (nothing was written):\n${errors.map((v) => `- ${v.name}: ${v.message}`).join("\n")}`);
  }
  return warnings.map((v) => `${v.name}: ${v.message}`);
}
