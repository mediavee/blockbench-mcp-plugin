import { createRendererRuntime, type RendererRuntime } from "@rendergl/headless-three-webgpu";
import { float, max, mix, renderOutput, texture, uniform, uv, vec4 } from "three/tsl";
import {
  ACESFilmicToneMapping,
  AgXToneMapping,
  Color,
  HalfFloatType,
  LinearToneMapping,
  NeutralToneMapping,
  NodeMaterial,
  NoToneMapping,
  QuadMesh,
  RenderTarget,
  SRGBColorSpace,
  UnsignedByteType,
  Vector3,
  WebGPURenderer,
  type Camera,
  type Scene,
  type ToneMapping,
} from "three/webgpu";

import type { RenderOptions } from "./options";
import { packRows } from "./readback";

const TONE_MAPPINGS: Record<RenderOptions["toneMapping"], ToneMapping> = {
  agx: AgXToneMapping,
  aces: ACESFilmicToneMapping,
  neutral: NeutralToneMapping,
  linear: LinearToneMapping,
  none: NoToneMapping,
};

/** Maximum cached frame renderer slots kept per GPU device. */
const FRAME_CACHE_CAPACITY = 4;

/** Settings for {@link createFrameRenderer}. */
export interface IFrameRendererOptions {
  width: number;
  height: number;
  /** Internal resolution multiplier; 2 renders 4x the pixels and box-filters them down. */
  supersample: 1 | 2;
  toneMapping: RenderOptions["toneMapping"];
  exposure: number;
  /** Hex background color composited after tone mapping, or undefined for straight-alpha output. */
  background: string | undefined;
}

/** A headless WebGPU renderer that turns a scene and camera into one finished RGBA8 frame. */
export interface IFrameRenderer {
  /** The underlying three.js renderer, for PMREM generation and loaders that need it. */
  readonly renderer: WebGPURenderer;
  /** Renders and reads back one frame: sRGB, straight alpha, top row first, tightly packed. */
  render(scene: Scene, camera: Camera): Promise<Uint8Array>;
  dispose(): Promise<void>;
}

/**
 * Builds the output pass: un-premultiply the MSAA-resolved HDR color, tone map and sRGB-encode it,
 * then composite over the background uniform in display space so changing the background color
 * never recompiles the WebGPU shader.
 */
function createOutputMaterial(
  hdr: RenderTarget,
  toneMapping: RenderOptions["toneMapping"],
  hasBackground: boolean,
): { material: NodeMaterial; bgUniform?: ReturnType<typeof uniform<Vector3>> } {
  const sample = texture(hdr.texture, uv());
  const alpha = sample.a;
  const straight = sample.rgb.div(max(alpha, float(1e-4)));
  const mapped = renderOutput(vec4(straight, 1), TONE_MAPPINGS[toneMapping], SRGBColorSpace).rgb;
  const material = new NodeMaterial();
  if (!hasBackground) {
    material.fragmentNode = vec4(mapped, alpha);
    return { material };
  }
  const bgUniform = uniform(new Vector3(0, 0, 0));
  material.fragmentNode = vec4(mix(bgUniform, mapped, alpha), 1);
  return { material, bgUniform };
}

/** One Dawn device and three.js renderer, shared by every frame size a process renders. */
export interface IGpu {
  readonly renderer: WebGPURenderer;
  /**
   * Returns a frame renderer for these settings from a 4-slot LRU cache keyed by
   * `(width, height, supersample, toneMapping, hasBackground)`. Changing `background` color or
   * `exposure` updates uniforms in-place without recompiling pipelines or reallocating targets.
   */
  frame(options: IFrameRendererOptions): IFrameRenderer;
  dispose(): Promise<void>;
}

interface ICachedSlot {
  frame: IFrameRenderer;
  update(options: IFrameRendererOptions): void;
  free(): void;
}

/**
 * Creates the Dawn device and the three.js renderer once per process.
 *
 * Only one Dawn instance may exist per process, so a long-lived process keeps this and asks it for
 * frame renderers; each frame renderer draws into a 4x MSAA half-float target at `supersample` times
 * the output size, then resolves it to 8-bit through a tone-mapping pass.
 */
export async function createGpu(): Promise<IGpu> {
  const runtime: RendererRuntime = await createRendererRuntime();
  const renderer = new WebGPURenderer({ device: runtime.device, antialias: false, alpha: true });
  await renderer.init();
  renderer.shadowMap.enabled = true;
  renderer.setClearColor(0x000000, 0);

  const cache = new Map<string, ICachedSlot>();
  const tmpColor = new Color();
  const tmpRgb = { r: 0, g: 0, b: 0 };

  const build = (options: IFrameRendererOptions): ICachedSlot => {
    const scale = options.supersample;
    const hasBackground = options.background !== undefined;
    const hdr = new RenderTarget(options.width * scale, options.height * scale, { type: HalfFloatType, samples: 4 });
    const ldr = new RenderTarget(options.width, options.height, { type: UnsignedByteType });
    const { material: outputMaterial, bgUniform } = createOutputMaterial(hdr, options.toneMapping, hasBackground);
    const quad = new QuadMesh(outputMaterial);
    let currentExposure = options.exposure;

    const update = (next: IFrameRendererOptions): void => {
      currentExposure = next.exposure;
      if (bgUniform !== undefined && next.background !== undefined) {
        tmpColor.set(next.background).getRGB(tmpRgb, SRGBColorSpace);
        bgUniform.value.set(tmpRgb.r, tmpRgb.g, tmpRgb.b);
      }
    };
    update(options);

    const frame: IFrameRenderer = {
      renderer,
      async render(scene, camera) {
        renderer.toneMappingExposure = currentExposure;
        renderer.setRenderTarget(hdr);
        renderer.render(scene, camera);
        renderer.setRenderTarget(ldr);
        quad.render(renderer);
        renderer.setRenderTarget(null);
        const pixels = await renderer.readRenderTargetPixelsAsync(ldr, 0, 0, options.width, options.height);
        const bytes = new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength);
        return packRows(bytes, options.width, options.height);
      },
      // Freed by the shared GPU on LRU eviction or process shutdown.
      dispose: () => Promise.resolve(),
    };

    return {
      frame,
      update,
      free: () => {
        hdr.dispose();
        ldr.dispose();
        outputMaterial.dispose();
      },
    };
  };

  return {
    renderer,
    frame(options) {
      const hasBackground = options.background !== undefined;
      const key = `${options.width}x${options.height}@${options.supersample}:${options.toneMapping}:${hasBackground ? 1 : 0}`;
      let slot = cache.get(key);
      if (slot !== undefined) {
        // Refresh LRU position.
        cache.delete(key);
        cache.set(key, slot);
        slot.update(options);
        return slot.frame;
      }
      if (cache.size >= FRAME_CACHE_CAPACITY) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey !== undefined) {
          cache.get(oldestKey)?.free();
          cache.delete(oldestKey);
        }
      }
      slot = build(options);
      cache.set(key, slot);
      return slot.frame;
    },
    async dispose() {
      for (const slot of cache.values()) {
        slot.free();
      }
      cache.clear();
      renderer.dispose();
      await runtime.dispose();
    },
  };
}

/** Creates a GPU and one frame renderer that owns it, for a process that renders a single frame. */
export async function createFrameRenderer(options: IFrameRendererOptions): Promise<IFrameRenderer> {
  const gpu = await createGpu();
  return { ...gpu.frame(options), dispose: () => gpu.dispose() };
}
