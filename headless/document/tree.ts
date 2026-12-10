/**
 * Read-only index over a 5.0 `.bbmodel` and immutable outliner edits.
 *
 * Blockbench keeps a live object graph (`Outliner.root`, `OutlinerNode.uuids`).
 * The headless server works on plain JSON instead, so every tool builds an
 * {@link IModelIndex} from the document: which group owns each node, which
 * nodes the outliner references, and in what order Blockbench would visit
 * them. Edits return new outliner arrays and never mutate their input.
 *
 * @module
 */

import { type IBBModel, type IElement, type IGroup, isGroupRef, type IOutlinerGroupRef, type OutlinerNode } from "./schema";

/** Whether an indexed node is a group or an element. */
export type NodeKind = "group" | "element";

/** Where one node sits in the outliner. */
export interface INodePlacement {
  kind: NodeKind;
  /** UUID of the owning group, or `null` at the outliner root. */
  parent: string | null;
  /** Depth below the root (root children are 0). */
  depth: number;
}

/** Lookup tables built from a document. */
export interface IModelIndex {
  readonly groups: ReadonlyMap<string, IGroup>;
  readonly elements: ReadonlyMap<string, IElement>;
  readonly names: Readonly<Record<NodeKind, ReadonlyMap<string, ReadonlySet<string>>>>;
  readonly childrenByParent: ReadonlyMap<string | null, readonly string[]>;
  /** Placement of every node the outliner references. */
  readonly placement: ReadonlyMap<string, INodePlacement>;
  /** Node UUIDs in depth-first pre-order, the order Blockbench visits them. */
  readonly order: readonly string[];
  /** Outliner references whose UUID matches no group or element. */
  readonly danglingRefs: readonly string[];
  /** Nodes the outliner references more than once (including cycles); only the first placement counts. */
  readonly repeatedRefs: readonly string[];
  /** UUIDs used by more than one group or element. */
  readonly duplicateIds: readonly string[];
}

/**
 * Builds lookup tables for a document.
 *
 * @param doc - A parsed 5.0 document.
 */
export function indexModel(doc: IBBModel): IModelIndex {
  const groups = new Map<string, IGroup>();
  const elements = new Map<string, IElement>();
  const duplicateIds = new Set<string>();
  for (const group of doc.groups) {
    if (groups.has(group.uuid)) duplicateIds.add(group.uuid);
    groups.set(group.uuid, group);
  }
  for (const element of doc.elements) {
    if (groups.has(element.uuid) || elements.has(element.uuid)) duplicateIds.add(element.uuid);
    elements.set(element.uuid, element);
  }
  const names = { group: indexNames(groups.values()), element: indexNames(elements.values()) };
  const placement = new Map<string, INodePlacement>();
  const childrenByParent = new Map<string | null, string[]>();
  const order: string[] = [];
  const danglingRefs: string[] = [];
  const repeatedRefs: string[] = [];
  const stack = [{ entries: doc.outliner.values(), parent: null as string | null }];
  while (stack.length > 0) {
    const { entries, parent } = stack[stack.length - 1];
    const { value: node, done } = entries.next();
    if (done) {
      stack.pop();
      continue;
    }
    const uuid = isGroupRef(node) ? node.uuid : node;
    const kind = groups.has(uuid) ? "group" : elements.has(uuid) ? "element" : undefined;
    if (!kind) {
      danglingRefs.push(uuid);
      continue;
    }
    if (placement.has(uuid)) {
      repeatedRefs.push(uuid);
      continue;
    }
    placement.set(uuid, { kind, parent, depth: stack.length - 1 });
    order.push(uuid);
    const siblings = childrenByParent.get(parent);
    if (siblings) siblings.push(uuid);
    else childrenByParent.set(parent, [uuid]);
    if (isGroupRef(node)) stack.push({ entries: node.children.values(), parent: uuid });
  }
  return { groups, elements, names, childrenByParent, placement, order, danglingRefs, repeatedRefs, duplicateIds: [...duplicateIds] };
}

/** Builds the exact-name lookup used by node resolution. */
export function indexNames(nodes: Iterable<{ name: string; uuid: string }>): Map<string, Set<string>> {
  const names = new Map<string, Set<string>>();
  for (const { name, uuid } of nodes) {
    const ids = names.get(name);
    if (ids) ids.add(uuid);
    else names.set(name, new Set([uuid]));
  }
  return names;
}

/** Group UUIDs from a node's parent up to the root, nearest first. */
export function ancestorsOf(index: IModelIndex, uuid: string): string[] {
  const ancestors: string[] = [];
  let parent = index.placement.get(uuid)?.parent ?? null;
  while (parent !== null) {
    ancestors.push(parent);
    parent = index.placement.get(parent)?.parent ?? null;
  }
  return ancestors;
}

/** Every node UUID below a group, depth-first. */
export function descendantsOf(index: IModelIndex, groupUuid: string): string[] {
  const descendants: string[] = [];
  const stack = [(index.childrenByParent.get(groupUuid) ?? []).values()];
  while (stack.length > 0) {
    const { value: uuid, done } = stack[stack.length - 1].next();
    if (done) {
      stack.pop();
      continue;
    }
    descendants.push(uuid);
    const children = index.childrenByParent.get(uuid);
    if (children) stack.push(children.values());
  }
  return descendants;
}

/** Element UUIDs directly inside a group (not in nested groups). */
export function directElementsOf(index: IModelIndex, groupUuid: string | null): string[] {
  return (index.childrenByParent.get(groupUuid) ?? []).filter((id) => index.placement.get(id)?.kind === "element");
}

/** Display name for a node UUID. */
export function nodeName(index: IModelIndex, uuid: string): string {
  return index.groups.get(uuid)?.name ?? index.elements.get(uuid)?.name ?? uuid;
}

const NODE_KINDS: readonly NodeKind[] = ["group", "element"];
const MAX_NAME_DISTANCE = 3;

function nameDistance(a: string, b: string): number {
  if (Math.abs(a.length - b.length) > MAX_NAME_DISTANCE) return Infinity;
  // Only cells within three edits of the diagonal can affect the result.
  let previous = Array.from({ length: Math.min(b.length, MAX_NAME_DISTANCE) + 1 }, (_, j) => j);
  let current: number[] = [];
  for (let i = 1; i <= a.length; i++) {
    const start = Math.max(1, i - MAX_NAME_DISTANCE);
    const end = Math.min(b.length, i + MAX_NAME_DISTANCE);
    current[start - 1] = start === 1 ? i : Infinity;
    let minimum = current[start - 1];
    for (let j = start; j <= end; j++) {
      current[j] = Math.min(
        (previous[j] ?? Infinity) + 1,
        current[j - 1] + 1,
        (previous[j - 1] ?? Infinity) + Number(a[i - 1] !== b[j - 1]),
      );
      minimum = Math.min(minimum, current[j]);
    }
    if (minimum > MAX_NAME_DISTANCE) return Infinity;
    current.length = end + 1;
    [previous, current] = [current, previous];
  }
  return previous[b.length] ?? Infinity;
}

/**
 * Resolves a node by UUID or exact name. On a miss, suggests up to three
 * substring or close edit-distance matches of the requested node kinds.
 */
export function resolveNode(
  index: Pick<IModelIndex, "groups" | "elements" | "names">,
  ref: string,
  kinds: readonly NodeKind[] = NODE_KINDS,
): { uuid: string; kind: NodeKind } {
  if (kinds.includes("group") && index.groups.has(ref)) return { uuid: ref, kind: "group" };
  if (kinds.includes("element") && index.elements.has(ref)) return { uuid: ref, kind: "element" };
  const groups = kinds.includes("group") ? index.names.group.get(ref) : undefined;
  const elements = kinds.includes("element") ? index.names.element.get(ref) : undefined;
  const count = (groups?.size ?? 0) + (elements?.size ?? 0);
  if (count === 1) return groups?.size
    ? { uuid: groups.values().next().value!, kind: "group" }
    : { uuid: elements!.values().next().value!, kind: "element" };
  if (count > 1) throw new Error(`"${ref}" matches ${count} ${kinds.join("/")} nodes; pass a UUID instead.`);

  const query = ref.toLowerCase();
  const candidates = new Set<string>();
  for (const kind of kinds) {
    for (const name of index.names[kind].keys()) candidates.add(name);
  }
  const closest: { name: string; distance: number; substring: boolean }[] = [];
  for (const name of candidates) {
    const lower = name.toLowerCase();
    const substring = lower.length > 0 && query.length > 0 && (lower.includes(query) || query.includes(lower));
    const distance = substring ? Math.abs(lower.length - query.length) : nameDistance(lower, query);
    if (!substring && distance > MAX_NAME_DISTANCE) continue;
    const position = closest.findIndex((entry) => entry.substring === substring ? entry.distance > distance : substring);
    if (position === -1) closest.push({ name, distance, substring });
    else closest.splice(position, 0, { name, distance, substring });
    if (closest.length > 3) closest.pop();
  }
  const hint = closest.length ? ` Did you mean: ${closest.map(({ name }) => JSON.stringify(name)).join(", ")}?` : "";
  throw new Error(`No ${kinds.join(" or ")} named or identified "${ref}".${hint}`);
}

/**
 * Returns a new outliner with `node` appended to `parent`'s children (or the root).
 *
 * @throws Error when `parent` is not a group in the outliner.
 */
export function insertNode(outliner: readonly OutlinerNode[], parent: string | null, node: OutlinerNode): OutlinerNode[] {
  if (parent === null) return [...outliner, node];
  if (!findNode(outliner, parent)) throw new Error(`Parent group ${parent} is not in the outliner.`);
  const walk = (entry: OutlinerNode): OutlinerNode => {
    if (!isGroupRef(entry)) return entry;
    if (entry.uuid === parent) return { ...entry, children: [...entry.children, node] };
    return { ...entry, children: entry.children.map(walk) };
  };
  return outliner.map(walk);
}

/** Finds the first outliner entry for `uuid`, depth-first. */
export function findNode(outliner: readonly OutlinerNode[], uuid: string): OutlinerNode | undefined {
  return outliner.reduce<OutlinerNode | undefined>((found, entry) => {
    if (found) return found;
    if ((isGroupRef(entry) ? entry.uuid : entry) === uuid) return entry;
    return isGroupRef(entry) ? findNode(entry.children, uuid) : undefined;
  }, undefined);
}

/**
 * Returns a new outliner without the node `uuid`, plus the removed subtree.
 *
 * @returns `removed` is `undefined` when the node was not referenced.
 */
export function detachNode(outliner: readonly OutlinerNode[], uuid: string): { outliner: OutlinerNode[]; removed: OutlinerNode | undefined } {
  const prune = (entries: readonly OutlinerNode[]): OutlinerNode[] =>
    entries.flatMap((entry): OutlinerNode[] => {
      if ((isGroupRef(entry) ? entry.uuid : entry) === uuid) return [];
      return isGroupRef(entry) ? [{ ...entry, children: prune(entry.children) }] : [entry];
    });
  return { outliner: prune(outliner), removed: findNode(outliner, uuid) };
}

/** All node UUIDs inside an outliner subtree, including its root. */
export function subtreeIds(node: OutlinerNode): string[] {
  if (!isGroupRef(node)) return [node];
  return [node.uuid, ...node.children.flatMap(subtreeIds)];
}

/** A fresh 5.0 group reference. */
export function groupRef(uuid: string): IOutlinerGroupRef {
  return { uuid, isOpen: false, children: [] };
}
