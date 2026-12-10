import {
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  length,
  log2,
  materialColor,
  max,
  min,
  mix,
  mod,
  positionWorld,
  step,
  uv,
  vec2,
  vec3,
  vec4,
} from "three/tsl";
import {
  Bone,
  BufferGeometry,
  Color,
  DoubleSide,
  EdgesGeometry,
  Float32BufferAttribute,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicNodeMaterial,
  SphereGeometry,
  Vector3,
  type Material,
  type Object3D,
  type Scene,
} from "three/webgpu";

import {
  DEFAULT_TEXELS_PER_BLOCK,
  rigBoneColor,
  SILHOUETTE_INK_HEX,
} from "./diagnostics-spec";
import { applyGameShade, minecraftShadeNode } from "./game-shade";
import type { IsolateMode, RenderMode, RenderOptions } from "./options";

export * from "./diagnostics-spec";

/** Options for {@link applyDiagnosticMode}. */
export interface IDiagnosticApplyOptions {
  mode: RenderMode;
  root: Object3D;
  scene: Scene;
  bones?: ReadonlyMap<string, Bone>;
  lightingPreset: RenderOptions["lighting"]["preset"];
  modelRadius: number;
}

/** Active diagnostic overlay/material override with frame-update and clean restoration. */
export interface IDiagnosticHandle {
  /** Updates dynamic overlays (e.g. bone connector lines) after posing a clip. */
  update(): void;
  /** Restores every mesh's original material and disposes all diagnostic resources. */
  dispose(): void;
}

const NOOP_HANDLE: IDiagnosticHandle = { update: () => undefined, dispose: () => undefined };

interface IMaterialProps {
  map: Material extends { map?: infer T } ? T : unknown;
  color?: Color;
  side: Material["side"];
  transparent: boolean;
  alphaTest: number;
  depthWrite: boolean;
}

function readMatProps(material: Material): IMaterialProps {
  const m = material as Material & { map?: unknown; color?: Color };
  return {
    map: m.map ?? null,
    color: m.color,
    side: material.side,
    transparent: material.transparent,
    alphaTest: material.alphaTest,
    depthWrite: material.depthWrite,
  };
}

/** Replaces every mesh's material(s) using `convert` and returns a clean restore/dispose handle. */
function swapAllMaterials(
  root: Object3D,
  convert: (material: Material, mesh: Mesh) => Material,
): IDiagnosticHandle {
  const originals = new Map<Mesh, Material | Material[]>();
  const created: Material[] = [];

  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    originals.set(object, object.material);
    if (Array.isArray(object.material)) {
      object.material = object.material.map((mat) => {
        const next = convert(mat, object);
        if (next !== mat) created.push(next);
        return next;
      });
    } else {
      const next = convert(object.material, object);
      if (next !== object.material) created.push(next);
      object.material = next;
    }
  });

  return {
    update: () => undefined,
    dispose() {
      for (const [mesh, original] of originals) {
        mesh.material = original;
      }
      for (const mat of created) {
        mat.dispose();
      }
    },
  };
}

function applySilhouette(root: Object3D): IDiagnosticHandle {
  const ink = new Color(SILHOUETTE_INK_HEX);
  const inkVec = vec3(ink.r, ink.g, ink.b);
  const cache = new Map<Material, Material>();

  return swapAllMaterials(root, (material) => {
    const existing = cache.get(material);
    if (existing !== undefined) return existing;
    const props = readMatProps(material);
    const hasAlphaMap = props.map !== null && (props.alphaTest > 0 || props.transparent);
    const mat = new MeshBasicNodeMaterial({
      color: SILHOUETTE_INK_HEX,
      map: hasAlphaMap ? (props.map as never) : null,
      side: props.side,
      alphaTest: hasAlphaMap ? Math.max(0.5, props.alphaTest) : 0,
      transparent: false,
      depthWrite: true,
    });
    if (hasAlphaMap) {
      mat.colorNode = vec4(inkVec, materialColor.a);
    }
    cache.set(material, mat);
    return mat;
  });
}

function applyValue(root: Object3D, lightingPreset: RenderOptions["lighting"]["preset"]): IDiagnosticHandle {
  const useShade = lightingPreset !== "flat";
  const cache = new Map<Material, Material>();

  return swapAllMaterials(root, (material) => {
    const existing = cache.get(material);
    if (existing !== undefined) return existing;
    const props = readMatProps(material);
    const mat = new MeshBasicNodeMaterial({
      color: props.color ?? 0xffffff,
      map: props.map as never,
      side: props.side,
      transparent: props.transparent,
      alphaTest: props.alphaTest,
      depthWrite: props.depthWrite,
    });
    const luma = dot(materialColor.rgb, vec3(0.2126, 0.7152, 0.0722));
    const finalLuma = useShade ? luma.mul(minecraftShadeNode()) : luma;
    mat.colorNode = vec4(finalLuma, finalLuma, finalLuma, materialColor.a);
    cache.set(material, mat);
    return mat;
  });
}

function applyWireframe(root: Object3D, lightingPreset: RenderOptions["lighting"]["preset"]): IDiagnosticHandle {
  const freeShade = lightingPreset === "game" ? applyGameShade(root) : () => undefined;
  const edgeMaterial = new LineBasicMaterial({
    color: 0x0f172a,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
  });
  const overlays: { parent: Mesh; line: LineSegments; geometry: EdgesGeometry }[] = [];

  // Collect meshes first so adding children does not visit our own overlays.
  const meshes: Mesh[] = [];
  root.traverse((object) => {
    if (object instanceof Mesh) meshes.push(object);
  });

  for (const mesh of meshes) {
    const geometry = new EdgesGeometry(mesh.geometry, 15);
    const line = new LineSegments(geometry, edgeMaterial);
    line.renderOrder = 10;
    mesh.add(line);
    overlays.push({ parent: mesh, line, geometry });
  }

  return {
    update: () => undefined,
    dispose() {
      for (const item of overlays) {
        item.parent.remove(item.line);
        item.geometry.dispose();
      }
      edgeMaterial.dispose();
      freeShade();
    },
  };
}

function createUvCheckerMaterial(side: Material["side"]): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ side });
  const coord = uv();
  const cells = floor(coord.mul(float(16)));
  const parity = mod(cells.x.add(cells.y), float(2));
  const check = mix(float(0.24), float(0.92), parity);

  // UV quadrant tints make flipped, mirrored, or rotated faces pop immediately.
  const qx = step(float(0.5), coord.x);
  const qy = step(float(0.5), coord.y);
  const bottomTint = mix(vec3(0.74, 0.88, 1.0), vec3(1.0, 0.88, 0.72), qx);
  const topTint = mix(vec3(0.76, 1.0, 0.82), vec3(1.0, 0.78, 0.88), qx);
  const quadTint = mix(bottomTint, topTint, qy);

  // Flag out-of-bounds UVs (< 0 or > 1) in bright magenta.
  const oobX = max(step(coord.x, float(-0.001)), step(float(1.001), coord.x));
  const oobY = max(step(coord.y, float(-0.001)), step(float(1.001), coord.y));
  const oob = max(oobX, oobY);

  const shade = mix(float(0.68), float(1.0), minecraftShadeNode());
  const baseColor = quadTint.mul(check).mul(shade);
  const finalColor = mix(baseColor, vec3(1.0, 0.12, 0.82), oob);
  mat.colorNode = vec4(finalColor, float(1));
  return mat;
}

function applyUvChecker(root: Object3D): IDiagnosticHandle {
  const bySide = new Map<Material["side"], MeshBasicNodeMaterial>();
  let missingUvMat: MeshBasicNodeMaterial | undefined;

  return swapAllMaterials(root, (material, mesh) => {
    if (mesh.geometry.getAttribute("uv") === undefined) {
      missingUvMat ??= new MeshBasicNodeMaterial({ color: 0xff00dd, side: DoubleSide });
      return missingUvMat;
    }
    let cached = bySide.get(material.side);
    if (cached === undefined) {
      cached = createUvCheckerMaterial(material.side);
      bySide.set(material.side, cached);
    }
    return cached;
  });
}

function createTexelDensityMaterial(texW: number, texH: number, side: Material["side"]): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ side });
  const texCoord = vec2(uv().x.mul(float(texW)), uv().y.mul(float(texH)));
  const dTexX = length(dFdx(texCoord));
  const dTexY = length(dFdy(texCoord));
  const dPosX = max(length(dFdx(positionWorld)), float(1e-5));
  const dPosY = max(length(dFdy(positionWorld)), float(1e-5));
  const densX = dTexX.div(dPosX);
  const densY = dTexY.div(dPosY);
  const avgDensity = densX.add(densY).mul(float(0.5));
  const stretch = max(densX, densY).div(max(min(densX, densY), float(1e-4)));

  const logRatio = log2(max(avgDensity, float(0.25)).div(float(DEFAULT_TEXELS_PER_BLOCK)));
  const stretchBias = clamp(stretch.sub(float(1.5)).mul(float(0.25)), float(0), float(0.45));
  const t = clamp(logRatio.mul(float(0.25)).add(float(0.5)).add(stretchBias), float(0), float(1));

  const blue = vec3(0.1, 0.42, 0.96);
  const green = vec3(0.14, 0.82, 0.36);
  const red = vec3(0.96, 0.2, 0.14);
  const low = mix(blue, green, clamp(t.mul(float(2)), float(0), float(1)));
  const heat = mix(low, red, clamp(t.sub(float(0.5)).mul(float(2)), float(0), float(1)));
  const shade = mix(float(0.72), float(1.0), minecraftShadeNode());
  mat.colorNode = vec4(heat.mul(shade), float(1));
  return mat;
}

function applyTexelDensity(root: Object3D): IDiagnosticHandle {
  const cache = new Map<string, MeshBasicNodeMaterial>();
  let missingUvMat: MeshBasicNodeMaterial | undefined;

  return swapAllMaterials(root, (material, mesh) => {
    if (mesh.geometry.getAttribute("uv") === undefined) {
      missingUvMat ??= new MeshBasicNodeMaterial({ color: 0xff00dd, side: DoubleSide });
      return missingUvMat;
    }
    const map = (material as Material & { map?: { image?: { width?: number; height?: number } } }).map;
    const rawW = map?.image?.width;
    const rawH = map?.image?.height;
    const texW = typeof rawW === "number" && rawW > 1 ? rawW : 64;
    const texH = typeof rawH === "number" && rawH > 1 ? rawH : 64;
    const key = `${texW}x${texH}:${material.side}`;
    let cached = cache.get(key);
    if (cached === undefined) {
      cached = createTexelDensityMaterial(texW, texH, material.side);
      cache.set(key, cached);
    }
    return cached;
  });
}

function applyRig(root: Object3D, scene: Scene, bonesMap: ReadonlyMap<string, Bone> | undefined, modelRadius: number): IDiagnosticHandle {
  // 1. Ghost all model meshes so bone pivots and hierarchy lines shine through.
  const ghostMat = new MeshBasicNodeMaterial({
    color: 0x9aa5b8,
    transparent: true,
    opacity: 0.35,
    depthWrite: false,
    side: DoubleSide,
  });
  const shade = mix(float(0.65), float(1.0), minecraftShadeNode());
  ghostMat.colorNode = vec4(vec3(0.62, 0.67, 0.76).mul(shade), float(0.35));
  const swapHandle = swapAllMaterials(root, () => ghostMat);

  // 2. Collect group bones (skipping three-blockbench per-element `__pivot` helper bones).
  // Use three.js's `.isBone` duck flag instead of `instanceof Bone` because `three` and
  // `three/webgpu` can load as distinct module instances in Node ESM.
  const groupBones: Bone[] = [];
  if (bonesMap !== undefined && bonesMap.size > 0) {
    for (const bone of bonesMap.values()) groupBones.push(bone);
  } else {
    root.traverse((obj) => {
      if ((obj as { isBone?: boolean }).isBone === true && !obj.name.endsWith("__pivot")) {
        groupBones.push(obj as Bone);
      }
    });
  }
  const groupBoneSet = new Set<Object3D>(groupBones);

  const pivotRadius = Math.max(0.02, Math.min(0.1, modelRadius * 0.035));
  const axisLen = pivotRadius * 3.0;
  const sphereGeo = new SphereGeometry(pivotRadius, 12, 8);
  const attached: { parent: Object3D; child: Object3D }[] = [];
  const geometries: BufferGeometry[] = [sphereGeo];
  const materials: Material[] = [];

  // Shared local RGB axis geometries/materials.
  const axisXGeo = new BufferGeometry();
  axisXGeo.setAttribute("position", new Float32BufferAttribute([0, 0, 0, axisLen, 0, 0], 3));
  const axisYGeo = new BufferGeometry();
  axisYGeo.setAttribute("position", new Float32BufferAttribute([0, 0, 0, 0, axisLen, 0], 3));
  const axisZGeo = new BufferGeometry();
  axisZGeo.setAttribute("position", new Float32BufferAttribute([0, 0, 0, 0, 0, axisLen], 3));
  const matX = new LineBasicMaterial({ color: 0xef4444, depthTest: false, depthWrite: false });
  const matY = new LineBasicMaterial({ color: 0x22c55e, depthTest: false, depthWrite: false });
  const matZ = new LineBasicMaterial({ color: 0x3b82f6, depthTest: false, depthWrite: false });
  geometries.push(axisXGeo, axisYGeo, axisZGeo);
  materials.push(matX, matY, matZ);

  const links: [Bone, Bone][] = [];

  groupBones.forEach((bone, index) => {
    const parentBone = bone.parent !== null && groupBoneSet.has(bone.parent) ? (bone.parent as Bone) : undefined;
    const isRoot = parentBone === undefined;
    if (parentBone !== undefined) links.push([parentBone, bone]);

    const sphereMat = new MeshBasicNodeMaterial({ color: rigBoneColor(index, isRoot), depthTest: false, depthWrite: false });
    materials.push(sphereMat);
    const sphere = new Mesh(sphereGeo, sphereMat);
    sphere.renderOrder = 25;
    bone.add(sphere);
    attached.push({ parent: bone, child: sphere });

    const lx = new LineSegments(axisXGeo, matX);
    const ly = new LineSegments(axisYGeo, matY);
    const lz = new LineSegments(axisZGeo, matZ);
    lx.renderOrder = 26;
    ly.renderOrder = 26;
    lz.renderOrder = 26;
    bone.add(lx, ly, lz);
    attached.push({ parent: bone, child: lx }, { parent: bone, child: ly }, { parent: bone, child: lz });
  });

  // 3. Parent -> child bone connector lines updated dynamically in world space.
  let connectorLine: LineSegments | undefined;
  let connectorAttr: Float32BufferAttribute | undefined;
  if (links.length > 0) {
    connectorAttr = new Float32BufferAttribute(new Float32Array(links.length * 6), 3);
    const connectorGeo = new BufferGeometry();
    connectorGeo.setAttribute("position", connectorAttr);
    const connectorMat = new LineBasicMaterial({ color: 0xfef08a, depthTest: false, depthWrite: false });
    connectorLine = new LineSegments(connectorGeo, connectorMat);
    connectorLine.renderOrder = 24;
    connectorLine.frustumCulled = false;
    scene.add(connectorLine);
    geometries.push(connectorGeo);
    materials.push(connectorMat);
  }

  const posA = new Vector3();
  const posB = new Vector3();
  const update = (): void => {
    if (connectorAttr === undefined) return;
    root.updateMatrixWorld(true);
    for (let i = 0; i < links.length; i++) {
      const [parentBone, childBone] = links[i]!;
      parentBone.getWorldPosition(posA);
      childBone.getWorldPosition(posB);
      connectorAttr.setXYZ(i * 2, posA.x, posA.y, posA.z);
      connectorAttr.setXYZ(i * 2 + 1, posB.x, posB.y, posB.z);
    }
    connectorAttr.needsUpdate = true;
  };
  update();

  return {
    update,
    dispose() {
      for (const item of attached) {
        item.parent.remove(item.child);
      }
      if (connectorLine !== undefined) scene.remove(connectorLine);
      for (const geo of geometries) geo.dispose();
      for (const mat of materials) mat.dispose();
      swapHandle.dispose();
    },
  };
}

/**
 * Applies a visual diagnostic mode to `root`/`scene` and returns a handle that updates dynamic
 * overlays and cleanly restores every original mesh material on `dispose()`.
 */
export function applyDiagnosticMode(options: IDiagnosticApplyOptions): IDiagnosticHandle {
  switch (options.mode) {
    case "beauty": {
      const free = options.lightingPreset === "game" ? applyGameShade(options.root) : () => undefined;
      return { update: () => undefined, dispose: free };
    }
    case "silhouette":
      return applySilhouette(options.root);
    case "value":
      return applyValue(options.root, options.lightingPreset);
    case "wireframe":
      return applyWireframe(options.root, options.lightingPreset);
    case "uv_checker":
      return applyUvChecker(options.root);
    case "texel_density":
      return applyTexelDensity(options.root);
    case "rig":
      return applyRig(options.root, options.scene, options.bones, options.modelRadius);
    default:
      return NOOP_HANDLE;
  }
}

/**
 * Applies `focus` isolation (`dim` or `hide`) to all meshes outside `focusMeshes`, returning a
 * `dispose()` function that restores every affected mesh cleanly.
 */
export function applyIsolate(
  root: Object3D,
  focusMeshes: ReadonlySet<Mesh> | undefined,
  isolate: IsolateMode,
): () => void {
  if (focusMeshes === undefined || isolate === "none") return () => undefined;

  if (isolate === "hide") {
    const savedVis = new Map<Mesh, boolean>();
    root.traverse((obj) => {
      if (!(obj instanceof Mesh) || focusMeshes.has(obj)) return;
      savedVis.set(obj, obj.visible);
      obj.visible = false;
    });
    return () => {
      for (const [mesh, visible] of savedVis) {
        mesh.visible = visible;
      }
    };
  }

  // isolate === "dim"
  const dimMat = new MeshBasicNodeMaterial({
    color: 0x7c8596,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
    side: DoubleSide,
  });
  const savedMats = new Map<Mesh, Material | Material[]>();
  root.traverse((obj) => {
    if (!(obj instanceof Mesh) || focusMeshes.has(obj)) return;
    savedMats.set(obj, obj.material);
    obj.material = dimMat;
  });
  return () => {
    for (const [mesh, original] of savedMats) {
      mesh.material = original;
    }
    dimMat.dispose();
  };
}
