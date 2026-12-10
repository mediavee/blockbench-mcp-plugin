/**
 * Pure edit operations on `.bbmodel` documents.
 *
 * Every write tool reduces to a list of operations applied in one
 * read-modify-write cycle, so a batch either lands completely or not at all.
 * A batch owns its working state and shares untouched records with the input. Nodes are
 * addressed by UUID or exact name, the same way the desktop tools do.
 *
 * @module
 */

import { z } from "zod";
import { mergeAgents, sanitizeAgentName, UNKNOWN_AGENT } from "@/lib/ai-disclosure";
import { fixedArray } from "@/lib/fixed-array";
import {
  CUBE_FACES,
  type CubeFaceName,
  cubeFaceNameSchema,
  type IAnimation,
  type IBBModel,
  type ICube,
  type ICubeFace,
  type IElement,
  isMesh,
  type IGroup,
  type IKeyframe,
  isCube,
  isGroupRef,
  type OutlinerNode,
  type Vec3,
  type ITexture,
  type ITextureGroup,
  PBR_CHANNELS,
  type PbrChannel,
  type UvRect,
  uvRectSchema,
  vec2Schema,
  vec3Schema,
} from "../document/schema";
import { groupRef, indexNames, type NodeKind, resolveNode } from "../document/tree";
import { boxUvSize, computeBoxUv, defaultFaceUv } from "../geometry/box-uv";
import { addLocatorOp, applyAddLocator, applyRemoveParticleKeyframe, applySetParticleKeyframe, EFFECTS_ANIMATOR_KEY, removeParticleKeyframeOp, setParticleKeyframeOp } from "./particle-operations";
import { addMeshOp, addMeshPrimitiveOp, assignMeshTexture, editMeshOp, mapMeshUvOp, MESH_HANDLERS } from "./mesh-operations";
import { CRAFT_HANDLERS, CRAFT_OPERATION_SCHEMAS } from "./craft-operations";
import { applyLayoutUvOp, layoutUvOp } from "./uv-operations";
import { findAnimation, freshUuid } from "./refs";

const nodeRef = z.string().min(1).describe("UUID or exact name.");
const parentRef = z.string().min(1).nullable().optional().describe("Parent group UUID or name; null or omitted places the node at the root.");
const textureRef = z.union([z.string().min(1), z.number().int().min(0)]).describe("Texture UUID, name, or index in textures[].");
const keyValue = z.union([z.number(), z.string()]);

/** Face overrides for a cube. */
export const faceInputSchema = z.object({
  uv: uvRectSchema.optional().describe("[u1, v1, u2, v2] in project-resolution units (every texture spans 0..resolution whatever its pixel size); values past the resolution tile when the texture's wrap_mode is repeat. Ignored for box-UV cubes."),
  texture: textureRef.nullable().optional().describe("Texture for this face; null disables the face."),
  rotation: z.union([z.literal(0), z.literal(90), z.literal(180), z.literal(270)]).optional(),
});

/** Adds a group (bone). */
export const addGroupOp = z.object({
  op: z.literal("add_group"),
  name: z.string().min(1),
  origin: vec3Schema.default([0, 0, 0]).describe("Pivot point."),
  rotation: vec3Schema.default([0, 0, 0]).describe("Degrees, applied Z·Y·X about the origin."),
  parent: parentRef,
  uuid: z.string().uuid().optional(),
});

/** Adds a cube. */
export const addCubeOp = z.object({
  op: z.literal("add_cube"),
  name: z.string().min(1),
  from: vec3Schema.optional().describe("Use with to, or provide center and size instead."),
  to: vec3Schema.optional().describe("Use with from, or provide center and size instead."),
  center: vec3Schema.optional().describe("Cube center; use with size and omit from and to."),
  size: vec3Schema.optional().describe("Full [width, height, depth]; use with center."),
  origin: vec3Schema.optional().describe("Rotation pivot; defaults to the cube center."),
  rotation: vec3Schema.optional(),
  inflate: z.number().optional(),
  parent: parentRef,
  box_uv: z.boolean().optional().describe("Defaults to the model's box_uv setting."),
  uv_offset: vec2Schema.optional().describe("Box-UV layout position."),
  mirror_uv: z.boolean().optional(),
  texture: textureRef.optional().describe("Texture for every face."),
  faces: z.record(cubeFaceNameSchema, faceInputSchema).optional(),
  uuid: z.string().uuid().optional(),
});

/** Changes a group or cube. */
export const updateNodeOp = z.object({
  op: z.literal("update_node"),
  target: nodeRef,
  name: z.string().min(1).optional(),
  origin: vec3Schema.optional(),
  rotation: vec3Schema.optional(),
  from: vec3Schema.optional().describe("Cubes only."),
  to: vec3Schema.optional().describe("Cubes only."),
  center: vec3Schema.optional().describe("Cubes only. Use with size and omit from and to."),
  size: vec3Schema.optional().describe("Cubes only. Full [width, height, depth]; use with center."),
  inflate: z.number().optional().describe("Cubes only."),
  uv_offset: vec2Schema.optional().describe("Cubes only."),
  faces: z.record(cubeFaceNameSchema, faceInputSchema).optional().describe("Cubes only. Per-face UV, texture or rotation changes; unlisted faces are kept."),
  mirror_uv: z.boolean().optional(),
  parent: z.string().min(1).nullable().optional().describe("Move under this group; null moves to the root."),
});

/** Deletes a node; groups are deleted with everything inside them. */
export const removeNodeOp = z.object({ op: z.literal("remove_node"), target: nodeRef });

/** Adds an embedded texture. */
export const addTextureOp = z.object({
  op: z.literal("add_texture"),
  name: z.string().min(1),
  source: z.string().startsWith("data:image/").describe("PNG data URL."),
  width: z.number().int().positive(),
  height: z.number().int().positive(),
  material: z.string().min(1).optional().describe("Material (UUID or name) this texture belongs to."),
  channel: z.enum(PBR_CHANNELS).optional().describe("PBR channel inside the material; defaults to color."),
  wrap_mode: z.enum(["limited", "repeat"]).optional().describe("repeat tiles the image when face UVs exceed the texture."),
  render_mode: z.enum(["default", "emissive", "additive", "layered"]).optional().describe("emissive makes the texture glow in Blockbench and bb-render (signs, light panels)."),
  uuid: z.string().uuid().optional(),
});

/** Adds a PBR material (a texture group with `is_material`). */
export const addMaterialOp = z.object({
  op: z.literal("add_material"),
  name: z.string().min(1),
  color_value: fixedArray(z.number(), 4).optional().describe("Uniform RGBA 0-255, used when no color texture is assigned."),
  mer_value: fixedArray(z.number(), 3).optional().describe("Uniform metalness, emissive, roughness 0-255, used when no MER texture is assigned."),
  subsurface_value: z.number().min(0).max(255).optional(),
  uuid: z.string().uuid().optional(),
});

/** Changes a material's name or uniform values. */
export const updateMaterialOp = z.object({
  op: z.literal("update_material"),
  target: z.string().min(1).describe("Material UUID or name."),
  name: z.string().min(1).optional(),
  color_value: fixedArray(z.number(), 4).optional(),
  mer_value: fixedArray(z.number(), 3).optional(),
  subsurface_value: z.number().min(0).max(255).optional(),
});

/** Moves a texture into a material channel, renames it, or changes its wrap mode. */
export const updateTextureOp = z.object({
  op: z.literal("update_texture"),
  target: z.union([z.string().min(1), z.number().int().min(0)]).describe("Texture UUID, name, or index."),
  name: z.string().min(1).optional(),
  source: z.string().startsWith("data:image/").optional().describe("New PNG data URL; replaces the image, embeds it (dropping any link to a PNG file and any layers) and keeps every face and material assignment."),
  width: z.number().int().positive().optional().describe("Pixel width of the new source (required with source)."),
  height: z.number().int().positive().optional().describe("Pixel height of the new source (required with source)."),
  material: z.string().min(1).nullable().optional().describe("Material UUID or name; null removes the texture from its material."),
  channel: z.enum(PBR_CHANNELS).optional(),
  wrap_mode: z.enum(["limited", "repeat"]).optional(),
  render_mode: z.enum(["default", "emissive", "additive", "layered"]).optional().describe("emissive makes the texture glow in Blockbench and bb-render (signs, light panels)."),
});

/** Assigns a texture to cube faces. */
export const assignTextureOp = z.object({
  op: z.literal("assign_texture"),
  targets: z.array(nodeRef).min(1).describe("Cubes, meshes, or groups (every cube and mesh inside is assigned)."),
  texture: textureRef.nullable().describe("null disables the faces."),
  faces: z.array(cubeFaceNameSchema).optional().describe("Cube faces; defaults to all six."),
  mesh_faces: z.array(z.string().min(1)).optional().describe("Mesh face keys; defaults to every face of each mesh."),
});

/** Adds an animation clip. */
export const addAnimationOp = z.object({
  op: z.literal("add_animation"),
  name: z.string().min(1).describe("Usually animation.<model>.<action>."),
  length: z.number().min(0),
  loop: z.enum(["once", "loop", "hold"]).default("once"),
  snapping: z.number().int().positive().default(24),
  uuid: z.string().uuid().optional(),
});

/** Deletes an animation clip and all of its keyframes. */
export const removeAnimationOp = z.object({ op: z.literal("remove_animation"), animation: nodeRef.describe("Animation UUID or name.") });

/** Adds or replaces a keyframe. */
export const setKeyframeOp = z.object({
  op: z.literal("set_keyframe"),
  animation: nodeRef.describe("Animation UUID or name."),
  bone: nodeRef.describe("Group UUID or name."),
  channel: z.enum(["rotation", "position", "scale"]),
  time: z.number().min(0),
  value: fixedArray(keyValue, 3).describe("Numbers or Molang strings. Rotation in degrees, 5.0 sign convention."),
  interpolation: z.enum(["linear", "step", "catmullrom", "bezier"]).default("linear"),
  bezier_left_value: vec3Schema.optional().describe("Incoming handle value offset per axis."),
  bezier_left_time: vec3Schema.optional().describe("Incoming handle time offset in seconds per axis."),
  bezier_right_value: vec3Schema.optional().describe("Outgoing handle value offset per axis."),
  bezier_right_time: vec3Schema.optional().describe("Outgoing handle time offset in seconds per axis."),
});

/** Removes a keyframe. */
export const removeKeyframeOp = z.object({
  op: z.literal("remove_keyframe"),
  animation: nodeRef,
  bone: nodeRef,
  channel: z.enum(["rotation", "position", "scale"]),
  time: z.number().min(0),
});

/** Changes model-level properties. */
export const setModelPropertiesOp = z.object({
  op: z.literal("set_model_properties"),
  name: z.string().optional(),
  model_identifier: z.string().optional(),
  resolution: z.object({ width: z.number().int().positive(), height: z.number().int().positive() }).optional(),
});

/** Any edit operation. */
export const operationSchema = z.discriminatedUnion("op", [
  addGroupOp,
  addCubeOp,
  updateNodeOp,
  removeNodeOp,
  addTextureOp,
  addMaterialOp,
  updateMaterialOp,
  updateTextureOp,
  assignTextureOp,
  addAnimationOp,
  removeAnimationOp,
  setKeyframeOp,
  removeKeyframeOp,
  setModelPropertiesOp,
  addLocatorOp,
  setParticleKeyframeOp,
  removeParticleKeyframeOp,
  addMeshOp,
  addMeshPrimitiveOp,
  editMeshOp,
  mapMeshUvOp,
  layoutUvOp,
  ...CRAFT_OPERATION_SCHEMAS,
]);

/** One parsed edit operation. */
export type Operation = z.infer<typeof operationSchema>;

/** What one operation did. */
export interface IOperationResult {
  op: Operation["op"];
  uuid?: string;
  name?: string;
  detail?: string;
}

const round = (value: number): number => Math.round(value * 1e6) / 1e6;

/** Resolves a texture reference to its index in `textures[]`. */
export function resolveTexture(doc: IBBModel, ref: string | number): number {
  if (typeof ref === "number") {
    if (ref < doc.textures.length) return ref;
    throw new Error(`Texture index ${ref} is out of range (${doc.textures.length} textures).`);
  }
  const index = doc.textures.findIndex((texture) => texture.uuid === ref || texture.name === ref);
  if (index >= 0) return index;
  throw new Error(`No texture named or identified "${ref}".`);
}

export { freshUuid };

/** Resolves a face's texture: explicit null disables the face, an explicit reference wins, otherwise the cube-wide texture. */
function faceTexture(doc: IBBModel, input: string | number | null | undefined, fallback: number | undefined): number | null | undefined {
  if (input === null) return null;
  if (input === undefined) return fallback;
  return resolveTexture(doc, input);
}

/** Formats with `box_uv_float_size: true` (js/formats/java/modded_entity.ts); others floor box-UV sizes. */
const FLOAT_BOX_UV_FORMATS: ReadonlySet<string> = new Set(["modded_entity"]);

/**
 * Recomputes box-UV faces for a cube that uses box UV.
 *
 * @param meta - The document header: its `box_uv` is the default and its format decides float sizes.
 */
export function refreshBoxUv(cube: ICube, meta: IBBModel["meta"]): ICube {
  if (!(cube.box_uv ?? meta.box_uv)) return cube;
  const size = boxUvSize(cube.from, cube.to, FLOAT_BOX_UV_FORMATS.has(meta.model_format));
  const layout = computeBoxUv(size, cube.uv_offset ?? [0, 0], cube.mirror_uv === true);
  const faces = Object.fromEntries(
    CUBE_FACES.map((face) => {
      const existing: ICubeFace | undefined = cube.faces[face];
      if (existing?.texture === null) return [face, existing];
      return [face, { ...existing, uv: layout[face] }];
    }),
  );
  return { ...cube, faces };
}

interface IDraftRef {
  node: OutlinerNode;
  parent: IDraftRef | null;
  children: Set<IDraftRef>;
}

class DraftOutliner {
  private readonly root = new Set<IDraftRef>();
  private readonly refs = new Map<string, Set<IDraftRef>>();

  constructor(outliner: OutlinerNode[]) {
    const stack = [{ entries: outliner.values(), parent: null as IDraftRef | null }];
    while (stack.length > 0) {
      const { entries, parent } = stack[stack.length - 1];
      const { value: node, done } = entries.next();
      if (done) {
        stack.pop();
        continue;
      }
      const entry = this.insert(parent, node);
      if (isGroupRef(node)) stack.push({ entries: node.children.values(), parent: entry });
    }
  }

  first(uuid: string): IDraftRef | undefined {
    return this.refs.get(uuid)?.values().next().value;
  }

  parent(uuid: string): IDraftRef {
    const entry = this.first(uuid);
    if (!entry || !isGroupRef(entry.node)) throw new Error(`Parent group ${uuid} is not in the outliner.`);
    return entry;
  }

  insert(parent: IDraftRef | null, node: OutlinerNode): IDraftRef {
    const entry = { node, parent, children: new Set<IDraftRef>() };
    const uuid = isGroupRef(node) ? node.uuid : node;
    const refs = this.refs.get(uuid);
    if (refs) refs.add(entry);
    else this.refs.set(uuid, new Set([entry]));
    (parent?.children ?? this.root).add(entry);
    return entry;
  }

  move(uuid: string, parent: IDraftRef | null, fallback: OutlinerNode): void {
    // A move only changes the containing sibling sets, even for a large subtree.
    const entry = this.first(uuid);
    for (let ancestor = parent; ancestor !== null; ancestor = ancestor.parent) {
      if ((isGroupRef(ancestor.node) ? ancestor.node.uuid : ancestor.node) === uuid) {
        throw new Error("Cannot move a group inside itself.");
      }
    }
    if (!entry) {
      this.insert(parent, fallback);
      return;
    }
    for (const duplicate of this.refs.get(uuid) ?? []) {
      if (duplicate !== entry) this.forgetSubtree(duplicate);
    }
    (entry.parent?.children ?? this.root).delete(entry);
    entry.parent = parent;
    (parent?.children ?? this.root).add(entry);
  }

  *descendants(parent: IDraftRef, visited = new Set<IDraftRef>()): IterableIterator<string> {
    if (visited.has(parent)) return;
    visited.add(parent);
    const stack = [parent.children.values()];
    while (stack.length > 0) {
      const { value: entry, done } = stack[stack.length - 1].next();
      if (done) {
        stack.pop();
        continue;
      }
      yield isGroupRef(entry.node) ? entry.node.uuid : entry.node;
      if (entry.children.size > 0 && !visited.has(entry)) {
        visited.add(entry);
        stack.push(entry.children.values());
      }
    }
  }

  remove(uuid: string): Set<string> {
    const first = this.first(uuid);
    const removed = new Set([uuid, ...(first ? this.descendants(first) : [])]);
    for (const entry of this.refs.get(uuid) ?? []) this.forgetSubtree(entry);
    return removed;
  }

  private forgetSubtree(entry: IDraftRef): void {
    (entry.parent?.children ?? this.root).delete(entry);
    const stack = [entry];
    while (stack.length > 0) {
      const current = stack.pop()!;
      const uuid = isGroupRef(current.node) ? current.node.uuid : current.node;
      const refs = this.refs.get(uuid);
      refs?.delete(current);
      if (refs?.size === 0) this.refs.delete(uuid);
      for (const child of current.children) stack.push(child);
    }
  }

  toOutliner(): OutlinerNode[] {
    const outliner: OutlinerNode[] = [];
    const stack = [{ entries: this.root.values(), children: outliner }];
    while (stack.length > 0) {
      const { entries, children } = stack[stack.length - 1];
      const { value: entry, done } = entries.next();
      if (done) {
        stack.pop();
        continue;
      }
      if (isGroupRef(entry.node)) {
        const node = { ...entry.node, children: [] as OutlinerNode[] };
        children.push(node);
        stack.push({ entries: entry.children.values(), children: node.children });
      } else {
        children.push(entry.node);
      }
    }
    return outliner;
  }
}

/** Slots keep document order and preserve untouched duplicate records in older files. */
class DraftNodes<T extends IGroup | IElement> {
  readonly byUuid = new Map<string, T>();
  readonly names: Map<string, Set<string>>;
  private readonly slots = new Map<string, number[]>();
  private readonly entries: (T | undefined)[];

  constructor(nodes: readonly T[]) {
    this.entries = [...nodes];
    nodes.forEach((node, slot) => {
      this.byUuid.set(node.uuid, node);
      const positions = this.slots.get(node.uuid);
      if (positions) positions.push(slot);
      else this.slots.set(node.uuid, [slot]);
    });
    this.names = indexNames(this.byUuid.values());
  }

  private unname(node: T): void {
    const ids = this.names.get(node.name);
    ids?.delete(node.uuid);
    if (ids?.size === 0) this.names.delete(node.name);
  }

  set(node: T): void {
    const previous = this.byUuid.get(node.uuid);
    if (previous?.name !== node.name) {
      if (previous) this.unname(previous);
      const ids = this.names.get(node.name);
      if (ids) ids.add(node.uuid);
      else this.names.set(node.name, new Set([node.uuid]));
    }
    this.byUuid.set(node.uuid, node);
    const positions = this.slots.get(node.uuid);
    if (positions) {
      for (const slot of positions) this.entries[slot] = node;
    } else {
      this.slots.set(node.uuid, [this.entries.length]);
      this.entries.push(node);
    }
  }

  delete(uuid: string): void {
    const node = this.byUuid.get(uuid);
    if (!node) return;
    this.unname(node);
    this.byUuid.delete(uuid);
    for (const slot of this.slots.get(uuid) ?? []) this.entries[slot] = undefined;
    this.slots.delete(uuid);
  }

  toArray(): T[] {
    return this.entries.filter((node): node is T => node !== undefined);
  }
}

class ModelDraft {
  readonly doc: IBBModel;
  readonly groups: DraftNodes<IGroup>;
  readonly elements: DraftNodes<IElement>;
  readonly touchedUuids = new Set<string>();
  private readonly index: Parameters<typeof resolveNode>[0];
  private readonly ownedAnimations = new WeakSet<IAnimation>();
  private outliner?: DraftOutliner;

  constructor(doc: IBBModel) {
    this.doc = {
      ...doc,
      textures: [...doc.textures],
      ...(doc.animations ? { animations: [...doc.animations] } : {}),
      ...(doc.texture_groups ? { texture_groups: [...doc.texture_groups] } : {}),
    };
    this.groups = new DraftNodes(doc.groups);
    this.elements = new DraftNodes(doc.elements);
    this.index = {
      groups: this.groups.byUuid,
      elements: this.elements.byUuid,
      names: { group: this.groups.names, element: this.elements.names },
    };
  }

  get tree(): DraftOutliner {
    return this.outliner ??= new DraftOutliner(this.doc.outliner);
  }

  resolve(ref: string, kinds?: readonly NodeKind[]): ReturnType<typeof resolveNode> {
    return resolveNode(this.index, ref, kinds);
  }

  parent(ref: string | null | undefined): IDraftRef | null {
    return ref ? this.tree.parent(this.resolve(ref, ["group"]).uuid) : null;
  }

  uuid(requested: string | undefined): string {
    if (requested === undefined) return crypto.randomUUID();
    if (this.groups.byUuid.has(requested) || this.elements.byUuid.has(requested) ||
        [this.doc.textures, this.doc.animations ?? [], this.doc.texture_groups ?? []].some((list) => list.some(({ uuid }) => uuid === requested))) {
      throw new Error(`UUID ${requested} is already used in this model.`);
    }
    return requested;
  }

  locatorNamed(name: string): IElement | undefined {
    for (const uuid of this.elements.names.get(name) ?? []) {
      const element = this.elements.byUuid.get(uuid);
      if (element?.type === "locator") return element;
    }
  }

  setElement(element: IElement): void {
    this.elements.set(element);
    this.touchedUuids.add(element.uuid);
  }

  setGroup(group: IGroup): void {
    this.groups.set(group);
    this.touchedUuids.add(group.uuid);
  }

  editAnimation(animation: IAnimation, index?: number): IAnimation {
    if (this.ownedAnimations.has(animation)) return animation;
    const animators = Object.assign(Object.create(null) as IAnimation["animators"], animation.animators);
    const updated = { ...animation, animators };
    const animations = this.doc.animations!;
    animations[index ?? animations.indexOf(animation)] = updated;
    this.ownedAnimations.add(updated);
    return updated;
  }

  finish(): IBBModel {
    return { ...this.doc, groups: this.groups.toArray(), elements: this.elements.toArray(), outliner: this.outliner?.toOutliner() ?? this.doc.outliner };
  }
}

function applyAddGroup(draft: ModelDraft, op: z.infer<typeof addGroupOp>): IOperationResult {
  const parent = draft.parent(op.parent);
  const uuid = draft.uuid(op.uuid);
  draft.setGroup({ name: op.name, uuid, origin: op.origin, rotation: op.rotation, export: true, visibility: true, mirror_uv: false, reset: false, color: 0, autouv: 0, shade: true, locked: false });
  draft.tree.insert(parent, groupRef(uuid));
  return { op: op.op, uuid, name: op.name };
}

function cubeBounds(op: { from?: Vec3; to?: Vec3; center?: Vec3; size?: Vec3 }): { from?: Vec3; to?: Vec3 } {
  const { from, to, center, size } = op;
  if (center === undefined && size === undefined) return { from, to };
  if (from !== undefined || to !== undefined) throw new Error("Use center and size or from and to; do not mix them.");
  if (!center || !size) throw new Error("center and size must be provided together.");
  const corner = (sign: number): Vec3 => [
    center[0] + sign * size[0] / 2,
    center[1] + sign * size[1] / 2,
    center[2] + sign * size[2] / 2,
  ];
  return { from: corner(-1), to: corner(1) };
}

function buildFaces(doc: IBBModel, op: z.infer<typeof addCubeOp>, from: Vec3, to: Vec3, boxUv: boolean): Record<CubeFaceName, ICubeFace> {
  const allTexture = op.texture === undefined ? undefined : resolveTexture(doc, op.texture);
  const defaults = defaultFaceUv(from, to, doc.resolution);
  return Object.fromEntries(
    CUBE_FACES.map((face) => {
      const input = op.faces?.[face];
      const texture = faceTexture(doc, input?.texture, allTexture);
      const uv: UvRect = boxUv ? defaults[face] : input?.uv ?? defaults[face];
      const entry: ICubeFace = { uv, ...(texture === undefined ? {} : { texture }), ...(input?.rotation ? { rotation: input.rotation } : {}) };
      return [face, entry];
    }),
  ) as Record<CubeFaceName, ICubeFace>;
}

/** Applies per-face overrides to existing faces; omitted fields keep their saved values. */
function mergeFaces(doc: IBBModel, faces: ICube["faces"], overrides: Partial<Record<CubeFaceName, z.infer<typeof faceInputSchema>>>): ICube["faces"] {
  return Object.fromEntries(
    CUBE_FACES.flatMap((face) => {
      const existing = faces[face];
      const input = overrides[face];
      if (!input) return existing ? [[face, existing]] : [];
      const texture = faceTexture(doc, input.texture, undefined);
      const merged: ICubeFace = {
        ...(existing ?? { uv: [0, 0, 0, 0] }),
        ...(input.uv ? { uv: input.uv } : {}),
        ...(input.texture === undefined ? {} : { texture }),
        ...(input.rotation === undefined ? {} : { rotation: input.rotation }),
      };
      return [[face, merged]];
    }),
  );
}

function applyAddCube(draft: ModelDraft, op: z.infer<typeof addCubeOp>): IOperationResult {
  const { from, to } = cubeBounds(op);
  if (!from || !to) throw new Error("add_cube needs from and to, or center and size.");
  const parent = draft.parent(op.parent);
  const uuid = draft.uuid(op.uuid);
  const { doc } = draft;
  const boxUv = op.box_uv ?? doc.meta.box_uv;
  const center: Vec3 = [round((from[0] + to[0]) / 2), round((from[1] + to[1]) / 2), round((from[2] + to[2]) / 2)];
  const base: ICube = {
    name: op.name,
    box_uv: boxUv,
    rescale: false,
    locked: false,
    light_emission: 0,
    render_order: "default",
    allow_mirror_modeling: true,
    from,
    to,
    autouv: 0,
    color: 0,
    origin: op.origin ?? center,
    ...(op.rotation && op.rotation.some((value) => value !== 0) ? { rotation: op.rotation } : {}),
    ...(op.inflate ? { inflate: op.inflate } : {}),
    ...(op.uv_offset && op.uv_offset.some((value) => value !== 0) ? { uv_offset: op.uv_offset } : {}),
    ...(op.mirror_uv ? { mirror_uv: true } : {}),
    faces: buildFaces(doc, op, from, to, boxUv),
    type: "cube",
    uuid,
  };
  draft.setElement(refreshBoxUv(base, doc.meta));
  draft.tree.insert(parent, uuid);
  return { op: op.op, uuid, name: op.name };
}

function applyUpdateNode(draft: ModelDraft, op: z.infer<typeof updateNodeOp>): IOperationResult {
  const { uuid, kind } = draft.resolve(op.target);
  if (op.parent !== undefined) draft.tree.move(uuid, draft.parent(op.parent), kind === "group" ? groupRef(uuid) : uuid);
  const shared = {
    ...(op.name === undefined ? {} : { name: op.name }),
    ...(op.origin === undefined ? {} : { origin: op.origin }),
    ...(op.rotation === undefined ? {} : { rotation: op.rotation }),
    ...(op.mirror_uv === undefined ? {} : { mirror_uv: op.mirror_uv }),
  };
  const cubeOnly = [op.from, op.to, op.center, op.size, op.inflate, op.uv_offset, op.faces].some((value) => value !== undefined);
  if (kind === "group") {
    const group = draft.groups.byUuid.get(uuid)!;
    if (cubeOnly) throw new Error("from, to, center, size, inflate, uv_offset and faces apply to cubes, not groups.");
    draft.setGroup({ ...group, ...shared });
    return { op: op.op, uuid, name: op.name ?? group.name };
  }
  const element = draft.elements.byUuid.get(uuid)!;
  if (isCube(element)) {
    const { from, to } = cubeBounds(op);
    const updated: ICube = {
      ...element,
      ...shared,
      ...(from === undefined ? {} : { from }),
      ...(to === undefined ? {} : { to }),
      ...(op.inflate === undefined ? {} : { inflate: op.inflate }),
      ...(op.uv_offset === undefined ? {} : { uv_offset: op.uv_offset }),
      ...(op.faces === undefined ? {} : { faces: mergeFaces(draft.doc, element.faces, op.faces) }),
    };
    draft.setElement(refreshBoxUv(updated, draft.doc.meta));
  } else {
    if (cubeOnly) throw new Error(`${element.name} is a ${element.type}; from, to, center, size, inflate, uv_offset and faces apply to cubes.`);
    draft.setElement({ ...element, ...shared });
  }
  return { op: op.op, uuid, name: op.name ?? element.name };
}

function applyRemoveNode(draft: ModelDraft, op: z.infer<typeof removeNodeOp>): IOperationResult {
  const { uuid } = draft.resolve(op.target);
  const removed = draft.tree.remove(uuid);
  for (const id of removed) {
    draft.groups.delete(id);
    draft.elements.delete(id);
    draft.touchedUuids.add(id);
  }
  // Animator cleanup must precede any operation that reuses a removed UUID.
  draft.doc.animations?.forEach((animation, index) => {
    let owned: IAnimation | undefined;
    for (const id of removed) {
      if (!Object.hasOwn(animation.animators, id)) continue;
      owned ??= draft.editAnimation(animation, index);
      delete owned.animators[id];
    }
  });
  return { op: op.op, uuid, detail: `removed ${removed.size} node(s)` };
}

function applyAddTexture(draft: ModelDraft, op: z.infer<typeof addTextureOp>): IOperationResult {
  const { doc } = draft;
  const uuid = draft.uuid(op.uuid);
  const index = doc.textures.length;
  const texture: ITexture = {
    path: "",
    name: op.name,
    folder: "",
    namespace: "",
    id: String(index),
    width: op.width,
    height: op.height,
    uv_width: doc.resolution.width,
    uv_height: doc.resolution.height,
    particle: false,
    use_as_default: false,
    layers_enabled: false,
    sync_to_project: "",
    render_mode: op.render_mode ?? "default",
    render_sides: "auto",
    frame_time: 1,
    frame_order_type: "loop",
    frame_order: "",
    frame_interpolate: false,
    visible: true,
    internal: true,
    saved: false,
    uuid,
    relative_path: "",
    source: op.source,
    ...(op.wrap_mode ? { wrap_mode: op.wrap_mode } : {}),
  };
  if (op.material === undefined && op.channel !== undefined) throw new Error("channel needs a material.");
  const channel = op.channel ?? "color";
  doc.textures.push(op.material === undefined ? texture : placeInMaterial(doc, texture, op.material, channel));
  const detail = op.material === undefined ? `index ${index}` : `index ${index}, ${channel} of ${op.material}`;
  return { op: op.op, uuid, name: op.name, detail };
}

/** Resolves a material (a texture group with `is_material`) by UUID or name. */
export function resolveMaterial(doc: IBBModel, ref: string): ITextureGroup {
  const matches = (doc.texture_groups ?? []).filter((group) => group.uuid === ref || group.name === ref);
  const [only] = matches;
  if (matches.length === 1 && only) return only;
  if (matches.length > 1) throw new Error(`"${ref}" matches ${matches.length} materials; pass a UUID.`);
  throw new Error(`No material named or identified "${ref}". Create it with add_material first.`);
}

/**
 * Puts a texture into a material channel.
 *
 * @throws Error when the channel is already filled by another texture, or when normal and height would coexist
 *   (Bedrock texture sets allow only one of them).
 */
function placeInMaterial(doc: IBBModel, texture: ITexture, materialRef: string, channel: PbrChannel): ITexture {
  const material = resolveMaterial(doc, materialRef);
  const siblings = doc.textures.filter((entry) => entry.group === material.uuid && entry.uuid !== texture.uuid);
  const channelOf = (texture: ITexture): string => texture.pbr_channel ?? "color";
  const occupant = siblings.find((texture) => channelOf(texture) === channel);
  if (occupant) throw new Error(`Material ${material.name} already has a ${channel} texture (${occupant.name}); move it out with update_texture first.`);
  const exclusive = ({ normal: "height", height: "normal" } as Readonly<Record<string, string>>)[channel];
  const conflict = exclusive === undefined ? undefined : siblings.find((texture) => channelOf(texture) === exclusive);
  if (conflict) throw new Error(`Material ${material.name} already has a ${exclusive} texture (${conflict.name}); a material uses normal or height, not both.`);
  return { ...texture, group: material.uuid, pbr_channel: channel };
}

function applyAddMaterial(draft: ModelDraft, op: z.infer<typeof addMaterialOp>): IOperationResult {
  const { doc } = draft;
  const uuid = draft.uuid(op.uuid);
  const taken = (doc.texture_groups ?? []).some((group) => group.name === op.name);
  if (taken) throw new Error(`A material or texture group named ${op.name} already exists.`);
  const material: ITextureGroup = {
    uuid,
    name: op.name,
    is_material: true,
    material_config: {
      color_value: op.color_value ?? [255, 255, 255, 255],
      ...(op.mer_value ? { mer_value: op.mer_value } : {}),
      ...(op.subsurface_value === undefined ? {} : { subsurface_value: op.subsurface_value }),
      saved: false,
    },
  };
  (doc.texture_groups ??= []).push(material);
  return { op: op.op, uuid, name: op.name };
}

function applyUpdateMaterial({ doc }: ModelDraft, op: z.infer<typeof updateMaterialOp>): IOperationResult {
  const material = resolveMaterial(doc, op.target);
  const config = {
    ...material.material_config,
    ...(op.color_value ? { color_value: op.color_value } : {}),
    ...(op.mer_value ? { mer_value: op.mer_value } : {}),
    ...(op.subsurface_value === undefined ? {} : { subsurface_value: op.subsurface_value }),
    saved: false,
  };
  const updated: ITextureGroup = { ...material, ...(op.name === undefined ? {} : { name: op.name }), material_config: config };
  const groups = doc.texture_groups!;
  groups[groups.indexOf(material)] = updated;
  return { op: op.op, uuid: material.uuid, name: updated.name };
}

function applyUpdateTexture({ doc }: ModelDraft, op: z.infer<typeof updateTextureOp>): IOperationResult {
  const index = resolveTexture(doc, op.target);
  const target = doc.textures[index];
  if (!target) throw new Error(`Texture ${op.target} not found.`);
  if (op.source !== undefined && (op.width === undefined || op.height === undefined)) throw new Error("source needs width and height.");
  const updated: ITexture = {
    ...target,
    ...(op.name === undefined ? {} : { name: op.name }),
    ...(op.wrap_mode === undefined ? {} : { wrap_mode: op.wrap_mode }),
    ...(op.render_mode === undefined ? {} : { render_mode: op.render_mode }),
  };
  if (op.source !== undefined) {
    // Blockbench prefers file paths and enabled layers over an embedded source.
    delete updated.layers;
    Object.assign(updated, { source: op.source, width: op.width, height: op.height, path: "", relative_path: "", internal: true, saved: false, layers_enabled: false });
  }
  if (op.material === null) {
    delete updated.group;
    updated.pbr_channel = "color";
    doc.textures[index] = updated;
    return { op: op.op, uuid: target.uuid, detail: "removed from its material" };
  }
  const materialRef = op.material ?? target.group;
  if (materialRef === undefined) {
    if (op.channel !== undefined) throw new Error(`${target.name} is not in a material; pass material with channel.`);
    doc.textures[index] = updated;
    return { op: op.op, uuid: target.uuid };
  }
  const channel = op.channel ?? ((target.pbr_channel as PbrChannel | undefined) ?? "color");
  doc.textures[index] = placeInMaterial(doc, updated, materialRef, channel);
  return { op: op.op, uuid: target.uuid, detail: `${channel} of ${resolveMaterial(doc, materialRef).name}` };
}

function applyAssignTexture(draft: ModelDraft, op: z.infer<typeof assignTextureOp>): IOperationResult {
  const texture = op.texture === null ? null : resolveTexture(draft.doc, op.texture);
  const faces = op.faces ?? CUBE_FACES;
  const targets = new Set<string>();
  const visited = new Set<IDraftRef>();
  for (const ref of op.targets) {
    const node = draft.resolve(ref);
    if (node.kind === "element") targets.add(node.uuid);
    else {
      const parent = draft.tree.first(node.uuid);
      if (!parent) continue;
      for (const uuid of draft.tree.descendants(parent, visited)) {
        if (draft.elements.byUuid.has(uuid)) targets.add(uuid);
      }
    }
  }
  for (const uuid of targets) {
    const element = draft.elements.byUuid.get(uuid)!;
    if (isMesh(element)) draft.setElement(assignMeshTexture(element, texture, op.mesh_faces));
    if (isCube(element)) {
      const updated = Object.fromEntries(
        Object.entries(element.faces).map(([face, data]) => [face, faces.includes(face as CubeFaceName) ? { ...data, texture } : data]),
      );
      draft.setElement({ ...element, faces: updated });
    }
  }
  return { op: op.op, detail: `${targets.size} element(s)` };
}

function applyAddAnimation(draft: ModelDraft, op: z.infer<typeof addAnimationOp>): IOperationResult {
  const uuid = draft.uuid(op.uuid);
  const animation: IAnimation = {
    uuid,
    name: op.name,
    loop: op.loop,
    override: false,
    length: op.length,
    snapping: op.snapping,
    selected: false,
    anim_time_update: "",
    blend_weight: "",
    start_delay: "",
    loop_delay: "",
    animators: {},
  };
  (draft.doc.animations ??= []).push(animation);
  return { op: op.op, uuid, name: op.name };
}

function applyRemoveAnimation({ doc }: ModelDraft, op: z.infer<typeof removeAnimationOp>): IOperationResult {
  const animation = findAnimation(doc, op.animation);
  const animations = doc.animations!;
  for (let index = animations.length - 1; index >= 0; index--) {
    if (animations[index].uuid === animation.uuid) animations.splice(index, 1);
  }
  return { op: op.op, uuid: animation.uuid, name: animation.name };
}

function updateAnimator(draft: ModelDraft, animationRef: string, boneRef: string, edit: (keys: IKeyframe[]) => IKeyframe[]): { animation: IAnimation; bone: IGroup } {
  const animation = findAnimation(draft.doc, animationRef);
  const boneId = draft.resolve(boneRef, ["group"]).uuid;
  const bone = draft.groups.byUuid.get(boneId)!;
  const animator = Object.hasOwn(animation.animators, boneId)
    ? animation.animators[boneId]
    : { name: bone.name, type: "bone", keyframes: [] };
  const keyframes = edit(animator.keyframes);
  const updated = draft.editAnimation(animation);
  updated.animators[boneId] = { ...animator, keyframes };
  return { animation: updated, bone };
}

const sameSlot = (key: IKeyframe, channel: string, time: number): boolean => key.channel === channel && Math.abs(key.time - time) < 1e-6;

function applySetKeyframe(draft: ModelDraft, op: z.infer<typeof setKeyframeOp>): IOperationResult {
  const { value: [x, y, z], bezier_left_value, bezier_left_time, bezier_right_value, bezier_right_time } = op;
  const keyframe: IKeyframe = {
    channel: op.channel,
    data_points: [{ x: String(x), y: String(y), z: String(z) }],
    uuid: crypto.randomUUID(),
    time: op.time,
    color: -1,
    interpolation: op.interpolation,
    ...(bezier_left_value === undefined ? {} : { bezier_left_value }),
    ...(bezier_left_time === undefined ? {} : { bezier_left_time }),
    ...(bezier_right_value === undefined ? {} : { bezier_right_value }),
    ...(bezier_right_time === undefined ? {} : { bezier_right_time }),
  };
  const result = updateAnimator(draft, op.animation, op.bone, (keys) => [...keys.filter((key) => !sameSlot(key, op.channel, op.time)), keyframe].toSorted((a, b) => a.time - b.time));
  const extended = op.time > result.animation.length ? ` (past the clip length ${result.animation.length}s)` : "";
  return { op: op.op, uuid: keyframe.uuid, name: result.bone.name, detail: `${op.channel} at ${op.time}s${extended}` };
}

function applyRemoveKeyframe(draft: ModelDraft, op: z.infer<typeof removeKeyframeOp>): IOperationResult {
  let removed = 0;
  const { bone } = updateAnimator(draft, op.animation, op.bone, (keys) => {
    const remaining = keys.filter((key) => !sameSlot(key, op.channel, op.time));
    removed = keys.length - remaining.length;
    if (removed === 0) throw new Error(`No ${op.channel} keyframe at ${op.time}s on ${op.bone}.`);
    return remaining;
  });
  return { op: op.op, name: bone.name, detail: `removed ${removed}` };
}

function applySetModelProperties({ doc }: ModelDraft, op: z.infer<typeof setModelPropertiesOp>): IOperationResult {
  if (op.name !== undefined) doc.name = op.name;
  if (op.model_identifier !== undefined) doc.model_identifier = op.model_identifier;
  if (op.resolution !== undefined) doc.resolution = { ...doc.resolution, ...op.resolution };
  return { op: op.op };
}

type AddElementOperation = Extract<Operation, { op: "add_locator" | "add_mesh" | "add_mesh_primitive" }>;

function applyAddElement(draft: ModelDraft, op: AddElementOperation): IOperationResult {
  const parent = draft.parent(op.parent);
  const uuid = draft.uuid(op.uuid);
  const parentId = parent && isGroupRef(parent.node) ? parent.node.uuid : undefined;
  const group = parentId === undefined ? undefined : draft.groups.byUuid.get(parentId);
  // Reuse the standalone geometry builders with only the records they can edit.
  const scope: IBBModel = {
    ...draft.doc,
    elements: [],
    groups: group ? [group] : [],
    outliner: group ? [groupRef(group.uuid)] : [],
    animations: [],
    texture_groups: [],
    textures: draft.doc.textures,
  };
  if (op.op === "add_locator" && draft.locatorNamed(op.name)) {
    throw new Error(`A locator named ${op.name} already exists; locator names must be unique.`);
  }
  const input = { ...op, uuid, parent: parentId };
  const [next, result] = (() => {
    switch (input.op) {
      case "add_locator": return applyAddLocator(scope, input);
      case "add_mesh": return MESH_HANDLERS.add_mesh(scope, input);
      case "add_mesh_primitive": return MESH_HANDLERS.add_mesh_primitive(scope, input);
    }
  })();
  draft.setElement(next.elements[0]);
  draft.tree.insert(parent, uuid);
  return result;
}

function applyMeshEdit(draft: ModelDraft, op: Extract<Operation, { op: "edit_mesh" | "map_mesh_uv" }>): IOperationResult {
  const { uuid } = draft.resolve(op.target, ["element"]);
  const scope: IBBModel = { ...draft.doc, groups: [], elements: [draft.elements.byUuid.get(uuid)!], outliner: [uuid] };
  const [next, result] = op.op === "edit_mesh" ? MESH_HANDLERS.edit_mesh(scope, op) : MESH_HANDLERS.map_mesh_uv(scope, op);
  draft.setElement(next.elements[0]);
  return result;
}

function applyParticleEdit(draft: ModelDraft, op: Extract<Operation, { op: "set_particle_keyframe" | "remove_particle_keyframe" }>): IOperationResult {
  const locator = op.op === "set_particle_keyframe" && op.locator !== undefined ? draft.locatorNamed(op.locator) : undefined;
  if (op.op === "set_particle_keyframe" && op.locator !== undefined && !locator) {
    throw new Error(`Locator ${op.locator} not found. Add it with add_locator first, or omit locator.`);
  }
  const animation = findAnimation(draft.doc, op.animation);
  const effects = animation.animators[EFFECTS_ANIMATOR_KEY];
  const animators: IAnimation["animators"] = {};
  if (effects) animators[EFFECTS_ANIMATOR_KEY] = effects;
  const scope: IBBModel = { ...draft.doc, elements: locator ? [locator] : [], animations: [{ ...animation, animators }] };
  const [next, result] = op.op === "set_particle_keyframe" ? applySetParticleKeyframe(scope, op) : applyRemoveParticleKeyframe(scope, op);
  draft.editAnimation(animation).animators[EFFECTS_ANIMATOR_KEY] = next.animations![0].animators[EFFECTS_ANIMATOR_KEY];
  return result;
}

type DraftOp = Exclude<Operation["op"], keyof typeof CRAFT_HANDLERS | "layout_uv">;
type DraftHandler<K extends DraftOp> = (draft: ModelDraft, op: Extract<Operation, { op: K }>) => IOperationResult;
type DocOp = keyof typeof CRAFT_HANDLERS | "layout_uv";
type DocHandler<K extends DocOp> = (doc: IBBModel, op: Extract<Operation, { op: K }>) => [IBBModel, IOperationResult];

const DRAFT_HANDLERS: { [K in DraftOp]: DraftHandler<K> } = {
  add_group: applyAddGroup,
  add_cube: applyAddCube,
  update_node: applyUpdateNode,
  remove_node: applyRemoveNode,
  add_texture: applyAddTexture,
  add_material: applyAddMaterial,
  update_material: applyUpdateMaterial,
  update_texture: applyUpdateTexture,
  assign_texture: applyAssignTexture,
  add_animation: applyAddAnimation,
  remove_animation: applyRemoveAnimation,
  set_keyframe: applySetKeyframe,
  remove_keyframe: applyRemoveKeyframe,
  set_model_properties: applySetModelProperties,
  add_locator: applyAddElement,
  set_particle_keyframe: applyParticleEdit,
  remove_particle_keyframe: applyParticleEdit,
  add_mesh: applyAddElement,
  add_mesh_primitive: applyAddElement,
  edit_mesh: applyMeshEdit,
  map_mesh_uv: applyMeshEdit,
};

const DOC_HANDLERS: { [K in DocOp]: DocHandler<K> } = {
  layout_uv: applyLayoutUvOp,
  ...CRAFT_HANDLERS,
};

/** Marks nodes added or mutated by a pure whole-document op so format guards inspect them. */
function collectChangedUuids(before: IBBModel, after: IBBModel, into: Set<string>): void {
  const prevElements = new Map(before.elements.map((element) => [element.uuid, element]));
  const prevGroups = new Map(before.groups.map((group) => [group.uuid, group]));
  for (const element of after.elements) {
    if (prevElements.get(element.uuid) !== element) into.add(element.uuid);
  }
  for (const group of after.groups) {
    if (prevGroups.get(group.uuid) !== group) into.add(group.uuid);
  }
}

/**
 * Applies operations in order without changing the input document.
 *
 * @throws Error naming the failing operation's position and reason.
 */
export function applyOperations(doc: IBBModel, operations: readonly Operation[]): { doc: IBBModel; results: IOperationResult[]; touchedUuids: ReadonlySet<string> } {
  if (operations.length === 0) return { doc, results: [], touchedUuids: new Set() };
  let draft = new ModelDraft(doc);
  const results: IOperationResult[] = [];
  operations.forEach((operation, position) => {
    try {
      if (operation.op in DOC_HANDLERS) {
        const currentDoc = draft.finish();
        const touched = draft.touchedUuids;
        const handler = DOC_HANDLERS[operation.op as DocOp] as DocHandler<DocOp>;
        const [nextDoc, result] = handler(currentDoc, operation as Extract<Operation, { op: DocOp }>);
        collectChangedUuids(currentDoc, nextDoc, touched);
        draft = new ModelDraft(nextDoc);
        for (const uuid of touched) draft.touchedUuids.add(uuid);
        results.push(result);
        return;
      }
      const handler = DRAFT_HANDLERS[operation.op as DraftOp] as DraftHandler<DraftOp>;
      results.push(handler(draft, operation as Extract<Operation, { op: DraftOp }>));
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(`Operation ${position + 1} (${operation.op}) failed: ${reason}`);
    }
  });
  return { doc: draft.finish(), results, touchedUuids: draft.touchedUuids };
}

/**
 * Records AI involvement the way the desktop plugin does: `ai_used: true` and the
 * client name merged into the comma-separated `ai_agents` list with the plugin's
 * {@link mergeAgents}, so the name is sanitized and repeated writes add nothing.
 * A name with nothing printable left is recorded as {@link UNKNOWN_AGENT}, like
 * the plugin's `resolveAgentName`.
 */
export function stampAiUsage(doc: IBBModel, agent: string): IBBModel {
  const name = sanitizeAgentName(agent) ?? UNKNOWN_AGENT;
  return { ...doc, ai_used: true, ai_agents: mergeAgents(typeof doc.ai_agents === "string" ? doc.ai_agents : undefined, [name]) };
}

