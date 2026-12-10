import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import {
  AmbientLight,
  BufferGeometry,
  Color,
  DirectionalLight,
  Float32BufferAttribute,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  PMREMGenerator,
  Scene,
  ShadowMaterial,
  type Bone,
  type Camera,
  type Light,
  type Object3D,
  type Texture,
  type WebGPURenderer,
} from "three/webgpu";

import { applyPlacement, createRenderCamera } from "./camera";
import { applyDiagnosticMode, applyIsolate, resolveEffectiveFrameStyle } from "./diagnostics";
import { boundingSphere, frameCamera, type IBounds } from "./framing";
import { LIGHTING_PRESETS, presetCastsShadows, SHADOW_GROUND_OPACITY, type ILightingPreset, type ILightSpec } from "./lighting";
import type { IsolateMode, RenderMode, RenderOptions } from "./options";

export { measureBounds } from "./bounds";
export { LIGHTING_PRESETS } from "./lighting";

const LIGHT_FACTORIES: Record<ILightSpec["type"], (spec: ILightSpec) => Light> = {
  directional: (spec) => new DirectionalLight(spec.color, spec.intensity),
  hemisphere: (spec) => new HemisphereLight(spec.color, spec.groundColor ?? 0x000000, spec.intensity),
  ambient: (spec) => new AmbientLight(spec.color, spec.intensity),
};

/** A staged scene whose camera and light rig can be moved dynamically across shots. */
export interface IStage {
  scene: Scene;
  camera: Camera;
  /**
   * Moves the camera (and the light rig with it) to an azimuth (and optional elevation / bounds)
   * without rebuilding the stage.
   */
  aim(azimuth: number, elevation?: number, overrideBounds?: IBounds): void;
  /** Refreshes dynamic diagnostic overlays (such as rig bone connectors) after posing an animation. */
  syncPose(): void;
  dispose(): void;
}

/** Settings for {@link createStage}. */
export interface IStageOptions {
  model: Object3D;
  bones?: ReadonlyMap<string, Bone>;
  bounds: IBounds;
  /** Full model bounds used for ground placement when `bounds` is narrowed by `focus`. */
  groundBounds?: IBounds;
  width: number;
  height: number;
  /** Initial camera azimuth in degrees. */
  azimuth: number;
  /** Initial camera elevation in degrees. */
  elevation: number;
  camera: RenderOptions["camera"];
  lighting: RenderOptions["lighting"];
  mode?: RenderMode;
  focusMeshes?: ReadonlySet<Mesh>;
  isolate?: IsolateMode;
  renderer: WebGPURenderer;
}

/** An environment map and the function that frees everything used to build it. */
interface IEnvironment {
  texture: Texture | null;
  dispose(): void;
}

/**
 * Room environment maps by renderer. Building one compiles the PMREM pipelines and renders six faces,
 * which costs more than a whole frame, and it never depends on the model, so a renderer that draws
 * many frames builds it once. It lives as long as its renderer.
 */
const ENVIRONMENTS = new WeakMap<WebGPURenderer, Texture>();

function createEnvironment(options: IStageOptions, preset: ILightingPreset, useBeautyLighting: boolean): IEnvironment {
  if (!useBeautyLighting || preset.room <= 0) return { texture: null, dispose: () => undefined };
  let texture = ENVIRONMENTS.get(options.renderer);
  if (texture === undefined) {
    const pmrem = new PMREMGenerator(options.renderer);
    const room = new RoomEnvironment();
    texture = pmrem.fromScene(room, 0.04).texture;
    pmrem.dispose();
    room.dispose();
    ENVIRONMENTS.set(options.renderer, texture);
  }
  return { texture, dispose: () => undefined };
}

function createLight(spec: ILightSpec, radius: number, shadows: boolean): Light {
  const light = LIGHT_FACTORIES[spec.type](spec);
  const [x, y, z] = spec.direction ?? [0, 1, 0];
  light.position.set(x * radius * 4, y * radius * 4, z * radius * 4);
  if (!(light instanceof DirectionalLight) || spec.castShadow !== true || !shadows) return light;
  light.castShadow = true;
  const shadowCamera = light.shadow.camera;
  shadowCamera.left = -radius * 1.6;
  shadowCamera.right = radius * 1.6;
  shadowCamera.top = radius * 1.6;
  shadowCamera.bottom = -radius * 1.6;
  shadowCamera.near = radius * 0.5;
  shadowCamera.far = radius * 10;
  light.shadow.mapSize.set(2048, 2048);
  light.shadow.bias = -0.0005;
  light.shadow.normalBias = radius * 0.004;
  light.shadow.radius = 3;
  return light;
}

interface IGroundHandle {
  object: Object3D;
  dispose(): void;
}

/**
 * Builds a subtle 16-unit (1 Minecraft block = 1.0 world unit) floor grid with a red X axis and a
 * blue Z axis (with a small front arrow on `-Z`) so agents immediately verify scale, grounding,
 * and `-Z` front orientation.
 */
function createGridGround(radius: number, floorY: number): IGroundHandle {
  const group = new Group();
  // Choose a clean integer block extent around the model (1 world unit = 16 Blockbench units = 1 block).
  const halfBlocks = Math.max(3, Math.min(20, Math.ceil(radius * 2.2) + 1));
  const step = radius > 12 ? 2 : 1;

  const gridVerts: number[] = [];
  for (let i = -halfBlocks; i <= halfBlocks; i += step) {
    if (i === 0) continue; // Center lines are drawn in red/blue axis colors.
    gridVerts.push(i, floorY, -halfBlocks, i, floorY, halfBlocks);
    gridVerts.push(-halfBlocks, floorY, i, halfBlocks, floorY, i);
  }
  const gridGeo = new BufferGeometry();
  gridGeo.setAttribute("position", new Float32BufferAttribute(gridVerts, 3));
  const gridMat = new LineBasicMaterial({ color: 0x5c6478, transparent: true, opacity: 0.45, depthWrite: false });
  const gridLines = new LineSegments(gridGeo, gridMat);
  group.add(gridLines);

  // Subtle red X axis (left/right) and blue Z axis (front = -Z) slightly above grid to prevent Z-fighting.
  const axisY = floorY + Math.max(2e-4, radius * 2e-5);
  const xGeo = new BufferGeometry();
  xGeo.setAttribute("position", new Float32BufferAttribute([-halfBlocks, axisY, 0, halfBlocks, axisY, 0], 3));
  const xMat = new LineBasicMaterial({ color: 0xd9534f, transparent: true, opacity: 0.78, depthWrite: false });
  group.add(new LineSegments(xGeo, xMat));

  // Blue Z axis + small chevron pointing toward -Z (Blockbench front).
  const tip = -halfBlocks;
  const arrow = Math.max(0.2, Math.min(0.5, step * 0.35));
  const zGeo = new BufferGeometry();
  zGeo.setAttribute(
    "position",
    new Float32BufferAttribute(
      [
        0, axisY, -halfBlocks, 0, axisY, halfBlocks,
        0, axisY, tip, -arrow, axisY, tip + arrow,
        0, axisY, tip, arrow, axisY, tip + arrow,
      ],
      3,
    ),
  );
  const zMat = new LineBasicMaterial({ color: 0x4a90e2, transparent: true, opacity: 0.82, depthWrite: false });
  group.add(new LineSegments(zGeo, zMat));

  return {
    object: group,
    dispose() {
      gridGeo.dispose();
      gridMat.dispose();
      xGeo.dispose();
      xMat.dispose();
      zGeo.dispose();
      zMat.dispose();
    },
  };
}

function createGround(
  options: IStageOptions,
  preset: ILightingPreset,
  hasShadows: boolean,
  suppressShadowGround: boolean,
  radius: number,
  floor: number,
): IGroundHandle | null {
  const mode = options.lighting.ground;
  if (mode === "none") return null;

  // Offset slightly below the model's lowest vertex to eliminate Z-fighting with feet/bases.
  const floorY = floor - Math.max(1e-3, radius * 1e-4);

  if (mode === "grid") {
    return createGridGround(radius, floorY);
  }
  if (mode === "shadow") {
    // Skip ShadowMaterial ground when no light casts shadows (e.g. `game` / `flat` or shadows disabled).
    if (!hasShadows || suppressShadowGround || !presetCastsShadows(preset)) return null;
    const geometry = new PlaneGeometry(radius * 60, radius * 60);
    const material = new ShadowMaterial({ opacity: SHADOW_GROUND_OPACITY });
    const mesh = new Mesh(geometry, material);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = floorY;
    mesh.receiveShadow = true;
    return {
      object: mesh,
      dispose() {
        geometry.dispose();
        material.dispose();
      },
    };
  }
  // mode === "solid"
  const geometry = new PlaneGeometry(radius * 60, radius * 60);
  const material = new MeshStandardMaterial({ color: new Color(options.lighting.groundColor), roughness: 1 });
  const mesh = new Mesh(geometry, material);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = floorY;
  mesh.receiveShadow = hasShadows;
  return {
    object: mesh,
    dispose() {
      geometry.dispose();
      material.dispose();
    },
  };
}

/**
 * Builds the scene: model, preset lights on a rig that follows the camera, studio environment
 * lighting, diagnostic material/overlay modes, focus isolation, and ground plane.
 */
export async function createStage(options: IStageOptions): Promise<IStage> {
  const mode = options.mode ?? "beauty";
  const preset = LIGHTING_PRESETS[options.lighting.preset];
  const style = resolveEffectiveFrameStyle(mode, options.lighting.preset, "none", "#000000");
  const groundBounds = options.groundBounds ?? options.bounds;
  const { center, radius } = boundingSphere(groundBounds);
  const scene = new Scene();
  const shadows = options.lighting.shadows && style.useBeautyLighting && presetCastsShadows(preset);

  const savedShadowFlags = new Map<Object3D, { cast: boolean; receive: boolean }>();
  options.model.traverse((object) => {
    savedShadowFlags.set(object, { cast: object.castShadow, receive: object.receiveShadow });
    object.castShadow = shadows;
    object.receiveShadow = shadows;
  });
  scene.add(options.model);

  // Apply diagnostic mode (or game shade for beauty/wireframe) first, then focus isolation on top.
  const diagnostic = applyDiagnosticMode({
    mode,
    root: options.model,
    scene,
    bones: options.bones,
    lightingPreset: options.lighting.preset,
    modelRadius: radius,
  });
  const freeIsolate = applyIsolate(options.model, options.focusMeshes, options.isolate ?? "none");

  const rig = new Group();
  rig.position.set(center[0], center[1], center[2]);
  const lights = style.useBeautyLighting ? preset.lights.map((spec) => createLight(spec, radius, shadows)) : [];
  lights.forEach((light) => {
    rig.add(light);
    if (light instanceof DirectionalLight) rig.add(light.target);
  });
  scene.add(rig);

  const environment = createEnvironment(options, preset, style.useBeautyLighting);
  scene.environment = environment.texture;
  scene.environmentIntensity = style.useBeautyLighting ? preset.room : 0;

  const ground = createGround(options, preset, shadows, style.suppressShadowGround, radius, groundBounds.min[1]);
  if (ground !== null) scene.add(ground.object);

  const aspect = options.width / options.height;
  const camera = createRenderCamera(options.camera, aspect);

  const baseFraming = {
    bounds: options.bounds,
    elevation: options.elevation,
    fov: options.camera.fov,
    aspect,
    padding: options.camera.padding,
    orthographic: options.camera.orthographic,
    fit: options.camera.fit === "auto" ? "box" : options.camera.fit,
  } as const;

  const aim = (azimuth: number, elevation?: number, overrideBounds?: IBounds): void => {
    const activeElevation = elevation ?? baseFraming.elevation;
    const activeBounds = overrideBounds ?? baseFraming.bounds;
    applyPlacement(camera, frameCamera({ ...baseFraming, bounds: activeBounds, azimuth, elevation: activeElevation }), aspect);
    rig.rotation.y = (-azimuth * Math.PI) / 180;
  };

  return {
    scene,
    camera,
    aim,
    syncPose() {
      diagnostic.update();
    },
    dispose() {
      // Restore in reverse order so cached models come back 100% pristine.
      freeIsolate();
      diagnostic.dispose();
      scene.remove(options.model);
      for (const [obj, flags] of savedShadowFlags) {
        obj.castShadow = flags.cast;
        obj.receiveShadow = flags.receive;
      }
      environment.dispose();
      lights.forEach((light) => light.dispose());
      ground?.dispose();
    },
  };
}
