import { mkdir, writeFile } from "node:fs/promises";
import { dirname, extname } from "node:path";

import { compositeGrid, type ICompositeTile } from "./composite";
import { resolveEffectiveFrameStyle } from "./diagnostics";
import { createFrameRenderer, type IFrameRenderer, type IGpu } from "./gpu";
import { assertInputExists, findClip, loadModel, type ILoadedModel } from "./load";
import {
  CAMERA_VIEWS,
  resolveCameraAngles,
  resolveOptions,
  type CameraView,
  type IsolateMode,
  type RenderMode,
  type RenderOptions,
} from "./options";
import { encodePng } from "./png";
import { createStage, measureBounds } from "./stage";

/** Diagnostics callbacks; all optional so library callers can stay silent. */
export interface IRenderReporter {
  warn?(message: string): void;
  info?(message: string): void;
}

/** Timing and size facts about a finished still render. */
export interface IRenderResult {
  output: string;
  width: number;
  height: number;
  clip: string | undefined;
  totalMs: number;
}

/** One shot inside a single-load {@link IBatchRenderRequest}. */
export interface IBatchShot {
  /** Header label used when compositing into a grid or filmstrip. */
  label: string;
  view?: CameraView;
  azimuth?: number;
  elevation?: number;
  /** Clip time in seconds (when `clip` is set on the batch). */
  time?: number;
  /** Output PNG path when rendering individual files (ignored when `composite` is set). */
  output?: string;
}

/** Composite grid output configuration for {@link IBatchRenderRequest}. */
export interface IBatchCompositeSpec {
  output: string;
  columns?: number;
  iconScales?: boolean;
  heroTileIndex?: number;
  footer?: string;
}

/** Structured single-load batch render request sent to `cli --serve`. */
export interface IBatchRenderRequest {
  input: string;
  /** Stable cache key (e.g. `${modelPath}:${revision}`) for LRU model reuse across requests. */
  modelKey?: string;
  width: number;
  height: number;
  supersample?: 1 | 2;
  background?: string;
  toneMapping?: RenderOptions["toneMapping"];
  exposure?: number;
  textureFilter?: RenderOptions["textureFilter"];
  mode?: RenderMode;
  focus?: string;
  isolate?: IsolateMode;
  camera?: Partial<RenderOptions["camera"]>;
  lighting?: Partial<RenderOptions["lighting"]>;
  /** Animation clip name or index shared across all shots in the batch. */
  clip?: string;
  /** When true, measures bounds across every shot time so camera framing holds steady (filmstrip). */
  unifiedTimeBounds?: boolean;
  shots: IBatchShot[];
  composite?: IBatchCompositeSpec;
}

/** Result returned by {@link renderBatch}. */
export interface IBatchRenderResult {
  outputs: string[];
  width: number;
  height: number;
  clip: string | undefined;
  clipDuration: number | undefined;
  shotCount: number;
  modelDimensions: [number, number, number];
  totalMs: number;
}

/** Small LRU cache of parsed three.js models kept inside `cli --serve`. */
export class ModelCache {
  private readonly entries = new Map<string, ILoadedModel>();

  constructor(private readonly maxEntries = 3) {}

  async getOrLoad(
    cacheKey: string | undefined,
    path: string,
    textureFilter: RenderOptions["textureFilter"],
    hasClip: boolean,
  ): Promise<{ model: ILoadedModel; owned: boolean }> {
    if (cacheKey === undefined || cacheKey === "") {
      const model = await loadModel(path, { textureFilter, hasClip });
      return { model, owned: true };
    }
    const fullKey = `${cacheKey}|${textureFilter}|${hasClip ? 1 : 0}`;
    const existing = this.entries.get(fullKey);
    if (existing !== undefined) {
      // Refresh LRU recency.
      this.entries.delete(fullKey);
      this.entries.set(fullKey, existing);
      return { model: existing, owned: false };
    }
    const model = await loadModel(path, { textureFilter, hasClip });
    // Store under the revision of the bytes actually parsed so a concurrent edit cannot poison an older cache slot.
    const verifiedPrefix = cacheKey.endsWith(`:${model.contentRevision}`) ? cacheKey : `${path}:${model.contentRevision}`;
    const storeKey = `${verifiedPrefix}|${textureFilter}|${hasClip ? 1 : 0}`;
    const alreadyCached = this.entries.get(storeKey);
    if (alreadyCached !== undefined) {
      model.dispose();
      this.entries.delete(storeKey);
      this.entries.set(storeKey, alreadyCached);
      return { model: alreadyCached, owned: false };
    }
    if (this.entries.size >= this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey !== undefined) {
        this.entries.get(oldestKey)?.dispose();
        this.entries.delete(oldestKey);
      }
    }
    this.entries.set(storeKey, model);
    return { model, owned: false };
  }

  dispose(): void {
    for (const model of this.entries.values()) {
      model.dispose();
    }
    this.entries.clear();
  }
}

/** Formats model size from three.js world units into Blockbench units (`1 unit = 1/16 block`). */
function modelDimensionsBbUnits(min: readonly [number, number, number], max: readonly [number, number, number]): [number, number, number] {
  const fmt = (delta: number): number => Math.round(delta * 16 * 10) / 10;
  return [fmt(max[0] - min[0]), fmt(max[1] - min[1]), fmt(max[2] - min[2])];
}

function formatDim(n: number): string {
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

/**
 * Renders one still of a Blockbench model to a PNG.
 *
 * With `animation.clip`, the model is posed at `animation.start` seconds of that clip; the pose is
 * derived from the time alone, so the same request always renders the same image.
 */
export async function render(
  options: RenderOptions,
  reporter: IRenderReporter = {},
  shared?: IGpu,
  modelCache?: ModelCache,
  modelKey?: string,
): Promise<IRenderResult> {
  const startedAt = performance.now();
  if (extname(options.output).toLowerCase() !== ".png") throw new Error(`Output must be a .png file (got "${options.output}")`);
  if (extname(options.input).toLowerCase() !== ".bbmodel") throw new Error(`Input must be a .bbmodel file (got "${options.input}")`);
  await assertInputExists(options.input);

  const style = resolveEffectiveFrameStyle(options.mode, options.lighting.preset, options.toneMapping, options.background);
  const frameOptions = {
    width: options.width,
    height: options.height,
    supersample: options.supersample,
    toneMapping: style.toneMapping,
    exposure: options.exposure,
    background: style.background,
  };
  const gpu: IFrameRenderer = shared === undefined ? await createFrameRenderer(frameOptions) : shared.frame(frameOptions);

  try {
    const hasClip = options.animation.clip !== undefined;
    const loaded = modelCache !== undefined
      ? await modelCache.getOrLoad(modelKey, options.input, options.textureFilter, hasClip)
      : { model: await loadModel(options.input, { textureFilter: options.textureFilter, hasClip }), owned: true };
    const { model, owned } = loaded;
    try {
      model.resetPose();
      model.warnings.forEach((warning) => reporter.warn?.(warning));
      const clip = options.animation.clip === undefined ? undefined : findClip(model.clips, options.animation.clip);
      const poser = clip === undefined ? undefined : model.play(clip);
      const time = options.animation.start;
      const focusMeshes = options.focus === undefined ? undefined : model.resolveFocus(options.focus);
      const groundBounds = measureBounds(model.root, poser, [time]);
      const bounds = focusMeshes === undefined ? groundBounds : measureBounds(model.root, poser, [time], focusMeshes);
      const angles = resolveCameraAngles(options.camera);
      const stage = await createStage({
        model: model.root,
        bones: model.bones,
        bounds,
        groundBounds,
        width: options.width,
        height: options.height,
        azimuth: angles.azimuth,
        elevation: angles.elevation,
        camera: options.camera,
        lighting: options.lighting,
        mode: options.mode,
        focusMeshes,
        isolate: options.isolate,
        renderer: gpu.renderer,
      });
      try {
        poser?.pose(time);
        stage.syncPose();
        stage.aim(angles.azimuth, angles.elevation);
        const frame = await gpu.render(stage.scene, stage.camera);
        await mkdir(dirname(options.output), { recursive: true });
        await writeFile(options.output, encodePng(frame, options.width, options.height));
      } finally {
        stage.dispose();
      }
      reporter.info?.(`${options.width}x${options.height}${clip === undefined ? "" : ` at ${time}s of ${clip.name}`} -> ${options.output}`);
      return { output: options.output, width: options.width, height: options.height, clip: clip?.name, totalMs: performance.now() - startedAt };
    } finally {
      if (owned) model.dispose();
      else model.resetPose();
    }
  } finally {
    await gpu.dispose();
  }
}

/**
 * Renders multiple camera angles and/or animation timestamps on ONE loaded model and ONE staged
 * scene, outputting either individual PNGs or ONE labeled composite PNG grid.
 */
export async function renderBatch(
  request: IBatchRenderRequest,
  reporter: IRenderReporter = {},
  shared?: IGpu,
  modelCache?: ModelCache,
): Promise<IBatchRenderResult> {
  const startedAt = performance.now();
  if (request.shots.length === 0) throw new Error("Batch render requires at least one shot.");
  if (extname(request.input).toLowerCase() !== ".bbmodel") throw new Error(`Input must be a .bbmodel file (got "${request.input}")`);
  await assertInputExists(request.input);

  // Resolve and validate shared options via resolveOptions using a placeholder output path.
  const firstOutput = request.composite?.output ?? request.shots[0]?.output ?? "batch.png";
  const resolved = resolveOptions({
    input: request.input,
    output: firstOutput,
    width: request.width,
    height: request.height,
    supersample: request.supersample ?? 1,
    background: request.background,
    toneMapping: request.toneMapping,
    exposure: request.exposure,
    textureFilter: request.textureFilter,
    mode: request.mode,
    focus: request.focus,
    isolate: request.isolate,
    camera: request.camera,
    lighting: request.lighting,
    animation: request.clip === undefined ? undefined : { clip: request.clip, start: request.shots[0]?.time ?? 0 },
  });

  const style = resolveEffectiveFrameStyle(resolved.mode, resolved.lighting.preset, resolved.toneMapping, resolved.background);
  const frameOptions = {
    width: resolved.width,
    height: resolved.height,
    supersample: resolved.supersample,
    toneMapping: style.toneMapping,
    exposure: resolved.exposure,
    background: style.background,
  };
  const gpu: IFrameRenderer = shared === undefined ? await createFrameRenderer(frameOptions) : shared.frame(frameOptions);

  try {
    const hasClip = request.clip !== undefined;
    const loaded = modelCache !== undefined
      ? await modelCache.getOrLoad(request.modelKey, resolved.input, resolved.textureFilter, hasClip)
      : { model: await loadModel(resolved.input, { textureFilter: resolved.textureFilter, hasClip }), owned: true };
    const { model, owned } = loaded;

    try {
      model.resetPose();
      model.warnings.forEach((warning) => reporter.warn?.(warning));
      const clip = request.clip === undefined ? undefined : findClip(model.clips, request.clip);
      const poser = clip === undefined ? undefined : model.play(clip);
      const focusMeshes = resolved.focus === undefined ? undefined : model.resolveFocus(resolved.focus);

      const shotTimes = request.shots.map((shot) => shot.time ?? 0);
      const sampleTimes = poser === undefined
        ? [0]
        : request.unifiedTimeBounds
          ? [...new Set(shotTimes)]
          : [shotTimes[0] ?? 0];

      const groundBounds = measureBounds(model.root, poser, sampleTimes);
      const frameBounds = focusMeshes === undefined ? groundBounds : measureBounds(model.root, poser, sampleTimes, focusMeshes);
      const dims = modelDimensionsBbUnits(groundBounds.min, groundBounds.max);

      const initialAngles = resolveCameraAngles(resolved.camera);
      const stage = await createStage({
        model: model.root,
        bones: model.bones,
        bounds: frameBounds,
        groundBounds,
        width: resolved.width,
        height: resolved.height,
        azimuth: initialAngles.azimuth,
        elevation: initialAngles.elevation,
        camera: resolved.camera,
        lighting: resolved.lighting,
        mode: resolved.mode,
        focusMeshes,
        isolate: resolved.isolate,
        renderer: gpu.renderer,
      });

      const tiles: ICompositeTile[] = [];
      const outputs: string[] = [];

      try {
        let lastTime: number | undefined;
        for (const shot of request.shots) {
          const shotTime = shot.time ?? 0;
          if (poser !== undefined && shotTime !== lastTime) {
            poser.pose(shotTime);
            stage.syncPose();
            lastTime = shotTime;
          }
          const viewPreset = shot.view !== undefined ? CAMERA_VIEWS[shot.view] : CAMERA_VIEWS[resolved.camera.view];
          const azimuth = shot.azimuth ?? (shot.view !== undefined ? viewPreset.azimuth : resolved.camera.azimuth ?? viewPreset.azimuth);
          const elevation = shot.elevation ?? (shot.view !== undefined ? viewPreset.elevation : resolved.camera.elevation ?? viewPreset.elevation);
          stage.aim(azimuth, elevation);
          const rgba = await gpu.render(stage.scene, stage.camera);

          if (request.composite !== undefined) {
            tiles.push({ label: shot.label, width: resolved.width, height: resolved.height, data: rgba });
          } else {
            if (shot.output === undefined || extname(shot.output).toLowerCase() !== ".png") {
              throw new Error(`Batch shot "${shot.label}" requires a .png output path.`);
            }
            await mkdir(dirname(shot.output), { recursive: true });
            await writeFile(shot.output, encodePng(rgba, resolved.width, resolved.height));
            outputs.push(shot.output);
          }
        }
      } finally {
        stage.dispose();
      }

      let outWidth = resolved.width;
      let outHeight = resolved.height;
      if (request.composite !== undefined) {
        if (extname(request.composite.output).toLowerCase() !== ".png") {
          throw new Error(`Composite output must be a .png file (got "${request.composite.output}")`);
        }
        const dimLabel = `${formatDim(dims[0])}x${formatDim(dims[1])}x${formatDim(dims[2])}u`;
        const defaultFooter = [
          model.name,
          dimLabel,
          resolved.lighting.preset,
          resolved.mode,
          ...(clip === undefined ? [] : [clip.name]),
          ...(resolved.focus === undefined ? [] : [`focus:${resolved.focus}`]),
        ].join(" | ");
        const sheet = compositeGrid(tiles, {
          columns: request.composite.columns,
          iconScales: request.composite.iconScales,
          heroTileIndex: request.composite.heroTileIndex,
          footer: request.composite.footer ?? defaultFooter,
        });
        outWidth = sheet.width;
        outHeight = sheet.height;
        await mkdir(dirname(request.composite.output), { recursive: true });
        await writeFile(request.composite.output, encodePng(sheet.data, sheet.width, sheet.height));
        outputs.push(request.composite.output);
      }

      return {
        outputs,
        width: outWidth,
        height: outHeight,
        clip: clip?.name,
        clipDuration: clip?.duration,
        shotCount: request.shots.length,
        modelDimensions: dims,
        totalMs: performance.now() - startedAt,
      };
    } finally {
      if (owned) model.dispose();
      else model.resetPose();
    }
  } finally {
    await gpu.dispose();
  }
}
