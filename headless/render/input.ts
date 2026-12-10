/**
 * The model copy a render reads.
 *
 * The render engine (like bb-render) loads each texture as the `.bbmodel` says:
 * from its embedded data URL, or from a file its `relative_path`, `path` or a
 * non-data `source` names. A model is data, so those paths could make the
 * renderer read any image on the machine and show it in the render. Renders
 * therefore ensure every texture carries image data only: the embedded data URL,
 * or else the PNG that `relative_path` or `path` names inside the workspace,
 * inlined. Any other texture renders without its image, with a warning.
 *
 * Zero-copy fast path: when a `.bbmodel` already has all textures embedded (or
 * none) and contains no `path`, `relative_path`, or non-data `source` links, it
 * is passed directly to the renderer without writing a temporary copy, along
 * with a content-revision `modelKey` so the worker's LRU model cache hits across
 * repeated renders.
 *
 * @module
 */

import { mkdir, unlink, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { pngDataUrl, pngSize } from "../document/png";
import { revisionOf, type ModelStore } from "../document/store";

/** A model input prepared for the renderer. */
export interface IRenderInput {
  /** File to pass to the renderer (either the original model on fast path, or a sanitized copy). */
  path: string;
  /** Stable cache key (`${modelPath}:${revision}`) for LRU model reuse inside `--serve` workers. */
  modelKey: string;
  /** True when the original model file is passed directly with zero temp-file copy. */
  direct: boolean;
  /** Textures that render without their image because it could not be used, and why. */
  warnings: string[];
  /** Deletes the temporary copy, if one was written. */
  dispose(): Promise<void>;
}

/** Optional pre-parsed model snapshot to avoid re-reading and re-parsing disk JSON. */
export interface IPreloadedModel {
  doc: Record<string, unknown>;
  revision: string;
}

type JsonRecord = Record<string, unknown>;

const isRecord = (value: unknown): value is JsonRecord => typeof value === "object" && value !== null && !Array.isArray(value);

/**
 * True when every texture entry in `doc` is already safe to pass straight to the renderer:
 * no `path`, no `relative_path`, and `source` is either empty/absent or an embedded `data:` URL.
 */
export function hasOnlySafeTextures(doc: JsonRecord): boolean {
  const entries = doc.textures;
  if (!Array.isArray(entries) || entries.length === 0) return true;
  for (const entry of entries) {
    if (!isRecord(entry)) continue;
    if (typeof entry.path === "string" && entry.path !== "") return false;
    if (typeof entry.relative_path === "string" && entry.relative_path !== "") return false;
    if (typeof entry.source === "string" && entry.source !== "" && !entry.source.startsWith("data:")) return false;
  }
  return true;
}

/** Reads a PNG the model links to, when the link resolves to one inside the workspace. */
async function workspacePng(store: ModelStore, target: string): Promise<{ source: string } | { problem: string }> {
  try {
    const path = store.resolvePath(target, [".png"]);
    const file = Bun.file(path);
    if (!(await file.exists())) return { problem: `${path} does not exist.` };
    const bytes = new Uint8Array(await file.arrayBuffer());
    pngSize(bytes);
    return { source: pngDataUrl(bytes) };
  } catch (error) {
    return { problem: error instanceof Error ? error.message : String(error) };
  }
}

/** The image a texture renders with, if any, and why its links could not be used. */
async function textureImage(store: ModelStore, modelDir: string, texture: JsonRecord): Promise<{ source?: string; problems: string[] }> {
  const { source } = texture;
  // An embedded image is used as it is, so models that carry their images render as before.
  if (typeof source === "string" && source.startsWith("data:")) return { source, problems: [] };
  const problems = typeof source === "string" && source !== "" ? ["its source is not an embedded image, so it was not read."] : [];
  // Links in the order Blockbench's .bbmodel codec tries them: relative_path, then path.
  for (const link of [texture.relative_path, texture.path]) {
    if (typeof link !== "string" || link === "") continue;
    const found = await workspacePng(store, resolve(modelDir, link));
    if ("source" in found) return { source: found.source, problems: [] };
    problems.push(found.problem);
  }
  return { problems };
}

/**
 * Reads a model with its textures reduced to image data: the embedded data URL,
 * or the workspace PNG a texture links to, inlined. Local paths are dropped.
 *
 * @param modelPath - Model path already resolved inside the workspace.
 * @throws Error when the model is not a JSON object.
 */
export async function readWithInlinedTextures(
  store: ModelStore,
  modelPath: string,
  preloadedDoc?: JsonRecord,
): Promise<{ doc: JsonRecord; warnings: string[] }> {
  const doc: unknown = preloadedDoc ?? JSON.parse(await Bun.file(modelPath).text());
  if (!isRecord(doc)) throw new Error(`${modelPath} does not hold a JSON object.`);
  const entries: unknown[] = Array.isArray(doc.textures) ? doc.textures : [];
  const prepared = await Promise.all(
    entries.map(async (texture, index): Promise<{ texture: unknown; warning?: string }> => {
      if (!isRecord(texture)) return { texture };
      const { path: _path, relative_path: _relativePath, source: _source, ...rest } = texture;
      const image = await textureImage(store, dirname(modelPath), texture);
      if (image.source !== undefined) return { texture: { ...rest, source: image.source } };
      const name = typeof texture.name === "string" ? texture.name : String(index);
      return image.problems.length > 0 ? { texture: rest, warning: `Texture "${name}" renders without its image: ${image.problems.join(" ")}` } : { texture: rest };
    }),
  );
  const copy = Array.isArray(doc.textures) ? { ...doc, textures: prepared.map((entry) => entry.texture) } : doc;
  return { doc: copy, warnings: prepared.flatMap((entry) => (entry.warning === undefined ? [] : [entry.warning])) };
}

/**
 * Prepares the model input that a render reads.
 *
 * Uses a zero-copy fast path when every texture is already embedded or empty (no external paths to
 * inline or strip), avoiding redundant parsing and scratch-disk writes.
 *
 * @param modelPath - Model path already resolved inside the workspace.
 * @param dir - Folder for the temporary sanitized copy when inlining is needed.
 * @param preloaded - Optional already-parsed doc & revision from `store.read()` to skip re-reading.
 * @throws Error when the model is not a JSON object.
 */
export async function writeRenderInput(
  store: ModelStore,
  modelPath: string,
  dir: string,
  preloaded?: IPreloadedModel,
): Promise<IRenderInput> {
  let doc: JsonRecord;
  let revision: string;
  if (preloaded !== undefined) {
    doc = preloaded.doc;
    revision = preloaded.revision;
  } else {
    const text = await Bun.file(modelPath).text();
    const parsed: unknown = JSON.parse(text);
    if (!isRecord(parsed)) throw new Error(`${modelPath} does not hold a JSON object.`);
    doc = parsed;
    revision = revisionOf(text);
  }

  // Zero-copy fast path: all textures are embedded or empty with no external path fields.
  if (hasOnlySafeTextures(doc)) {
    return {
      path: modelPath,
      modelKey: `${modelPath}:${revision}`,
      direct: true,
      warnings: [],
      dispose: () => Promise.resolve(),
    };
  }

  const { doc: sanitized, warnings } = await readWithInlinedTextures(store, modelPath, doc);
  const serialized = JSON.stringify(sanitized);
  await mkdir(dir, { recursive: true, mode: 0o700 });
  const path = join(dir, `${basename(modelPath, ".bbmodel")}-render-${crypto.randomUUID().slice(0, 8)}.bbmodel`);
  await writeFile(path, serialized, { flag: "wx", mode: 0o600 });
  return {
    path,
    modelKey: `${modelPath}:${revisionOf(serialized)}`,
    direct: false,
    warnings,
    dispose: () => unlink(path).catch(() => undefined),
  };
}
