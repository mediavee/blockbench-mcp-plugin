import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { basename, dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { BBModelLoader, type BBModelDocument } from "three-blockbench";
import { Bone, DataTexture, Mesh, Quaternion, RGBAFormat, Vector3, type AnimationClip, type Object3D, type Texture } from "three/webgpu";

import { evaluateMolang } from "../../document/molang-eval";
import { fixTextureFrames, texelsPerUvUnit, withFlattenedTextures } from "./bbmodel-textures";
import { decodePng, flipRows } from "./png";
import { blockbenchClipTiming, createPoser, type IPoser } from "./poser";
import { filterSceneTextures, type TextureFilterMode } from "./texture-filter";
import { embeddedImageBytes } from "./texture-source";
import type { IClipTiming } from "./timeline";
import { unskinRigidMeshes } from "./unskin";

export { blockbenchFrameCount } from "./bbmodel-textures";
export { findClip } from "./clips";

/** A model ready to place in a scene, with its animation clips and a way to pose them. */
export interface ILoadedModel {
  readonly name: string;
  /** First 16 hex chars of SHA-256 of the exact file bytes parsed by loadModel. */
  readonly contentRevision: string;
  readonly root: Object3D;
  /** Group bones keyed by Blockbench UUID. */
  readonly bones: ReadonlyMap<string, Bone>;
  readonly clips: readonly AnimationClip[];
  readonly warnings: readonly string[];
  /** Timing facts for a clip. */
  timing(clip: AnimationClip): IClipTiming;
  /** Starts `clip` and returns a poser for deterministic, clock-free sampling. */
  play(clip: AnimationClip): IPoser;
  /** Restores every bone/node in the scene graph back to its bind-pose transform. */
  resetPose(): void;
  /** Resolves a group or element name/UUID to the set of meshes it owns. */
  resolveFocus(query: string): ReadonlySet<Mesh>;
  dispose(): void;
}

/** Settings for {@link loadModel}. */
export interface ILoadModelOptions {
  /** Texture sampling policy; see {@link filterSceneTextures}. */
  textureFilter: TextureFilterMode;
  /**
   * When false (rest-pose still render), strips `animations` before parsing to skip 120Hz clip
   * sampling across every animation in the file. Defaults to true.
   */
  hasClip?: boolean;
}

/** Frame rate used to sample Blockbench curves; stills only need the exact pose, so this just keeps them smooth. */
const SAMPLE_RATE = 120;

/**
 * Decodes an embedded (data URL) image into an RGBA DataTexture, since Node has no Image element.
 * Any other URL is refused, not read (see `./texture-source`).
 *
 * Rows are flipped so the image's top row lands at v = 1. three-blockbench maps Blockbench's
 * top-down UVs with `v = 1 - y / height`, and a DataTexture uploads its first row at v = 0, so an
 * unflipped decode samples every face upside down (a palette texture shows its bottom rows).
 */
export async function decodeTexture(url: string): Promise<Texture> {
  const image = decodePng(embeddedImageBytes(url));
  const texture = new DataTexture(flipRows(image), image.width, image.height, RGBAFormat);
  texture.needsUpdate = true;
  return texture;
}

/** Collects every `Mesh` matching a group or element UUID/name inside `root`. */
export function resolveFocusMeshes(root: Object3D, bones: ReadonlyMap<string, Bone>, query: string): ReadonlySet<Mesh> {
  const trimmed = query.trim();
  if (trimmed === "") throw new Error("Focus target cannot be empty.");
  const lower = trimmed.toLowerCase();
  const matched = new Set<Mesh>();

  const collectSubtreeMeshes = (node: Object3D): void => {
    node.traverse((obj) => {
      if (obj instanceof Mesh) matched.add(obj);
    });
  };

  // 1. Exact group UUID match.
  const boneByUuid = bones.get(trimmed);
  if (boneByUuid !== undefined) collectSubtreeMeshes(boneByUuid);

  // 2. Exact group name match.
  if (matched.size === 0) {
    for (const bone of bones.values()) {
      if (bone.name === trimmed) collectSubtreeMeshes(bone);
    }
  }

  // 3. Exact element UUID or name match.
  if (matched.size === 0) {
    root.traverse((obj) => {
      if (!(obj instanceof Mesh)) return;
      const uuid = typeof obj.userData.elementUuid === "string"
        ? obj.userData.elementUuid
        : typeof obj.userData.blockbenchUUID === "string"
          ? obj.userData.blockbenchUUID
          : undefined;
      if (uuid === trimmed || obj.name === trimmed || obj.userData.elementName === trimmed) {
        matched.add(obj);
      }
    });
  }

  // 4. Case-insensitive fallback on group names and element names.
  if (matched.size === 0) {
    for (const bone of bones.values()) {
      if (bone.name.toLowerCase() === lower) collectSubtreeMeshes(bone);
    }
    root.traverse((obj) => {
      if (!(obj instanceof Mesh)) return;
      if (obj.name.toLowerCase() === lower || String(obj.userData.elementName ?? "").toLowerCase() === lower) {
        matched.add(obj);
      }
    });
  }

  if (matched.size === 0) {
    const groupNames = [...bones.values()].map((b) => b.name).filter(Boolean);
    const elementNames: string[] = [];
    root.traverse((obj) => {
      if (obj instanceof Mesh && obj.name) elementNames.push(obj.name);
    });
    const sample = [...new Set([...groupNames, ...elementNames])].slice(0, 20).join(", ");
    throw new Error(`No group or element matches focus "${query}". Available: ${sample || "(none)"}`);
  }
  return matched;
}

/** Loads a Blockbench `.bbmodel` through three-blockbench into three.js objects. */
export async function loadModel(path: string, options: ILoadModelOptions): Promise<ILoadedModel> {
  const rawBytes = await readFile(path);
  const contentRevision = createHash("sha256").update(rawBytes).digest("hex").slice(0, 16);
  const document = JSON.parse(rawBytes.toString("utf8")) as BBModelDocument;
  const loader = new BBModelLoader(undefined, {
    animationSampleRate: SAMPLE_RATE,
    maxAnimationSampleRate: SAMPLE_RATE,
    textureFactory: ({ url }) => decodeTexture(url),
    expressionEvaluator: (expression, ctx) =>
      evaluateMolang(expression, { animTime: ctx.time, lifeTime: ctx.time }, 0) ?? 0,
  });
  const flattened = withFlattenedTextures(document);
  const parseDoc = options.hasClip === false ? { ...flattened, animations: [] } : flattened;
  const model = await loader.parseAsync(parseDoc, `${pathToFileURL(dirname(path)).href}/`);
  fixTextureFrames(model.textures.values(), document);
  unskinRigidMeshes(model.scene);
  filterSceneTextures(model.scene, options.textureFilter, (texture) => texelsPerUvUnit(texture, document), false);

  const modelName = typeof document.name === "string" && document.name.trim() !== ""
    ? document.name.trim()
    : basename(path, ".bbmodel");

  // Snapshot every node's bind-pose transform so cached models never leak bone poses across clips.
  const restTransforms: { node: Object3D; pos: Vector3; quat: Quaternion; scale: Vector3 }[] = [];
  model.scene.traverse((node) => {
    restTransforms.push({
      node,
      pos: node.position.clone(),
      quat: node.quaternion.clone(),
      scale: node.scale.clone(),
    });
  });

  const resetPose = (): void => {
    for (const entry of restTransforms) {
      entry.node.position.copy(entry.pos);
      entry.node.quaternion.copy(entry.quat);
      entry.node.scale.copy(entry.scale);
    }
    model.scene.updateMatrixWorld(true);
  };

  return {
    name: modelName,
    contentRevision,
    root: model.scene,
    bones: model.bones,
    clips: model.animations,
    warnings: model.warnings.map((warning) => `${warning.code}: ${warning.message}`),
    timing: blockbenchClipTiming,
    play(clip) {
      const mixer = model.createMixer();
      return createPoser(mixer, model.createAction(mixer, clip));
    },
    resetPose,
    resolveFocus(query) {
      return resolveFocusMeshes(model.scene, model.bones, query);
    },
    dispose() {
      model.dispose();
      model.scene.traverse((object) => {
        if (object instanceof Mesh) object.geometry.dispose();
      });
    },
  };
}

/**
 * Fails fast with an absolute path when the input model is missing, before the GPU starts.
 *
 * @throws Error naming the resolved path, which shows relative-path mistakes at a glance.
 */
export async function assertInputExists(path: string): Promise<void> {
  const found = await stat(path).then((info) => info.isFile(), () => false);
  if (!found) throw new Error(`Input model not found: ${resolve(path)}`);
}
