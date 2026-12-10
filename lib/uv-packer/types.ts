/**
 * Types of the UV atlas packer. Inputs are neutral element descriptors, so the
 * desktop plugin and the headless server can both feed it.
 *
 * @module
 */

import type { CubeFaceName, FaceRotation, IRgbaBuffer, UvRect, Vec3 } from "@/lib/texturing/types";

/** One cube face as it is now. */
export interface IPackFace {
  uv: UvRect;
  rotation?: number;
  /** Disabled faces, and faces using another texture, keep their UVs and get no island. */
  enabled: boolean;
}

/** A cube to lay out. */
export interface IPackCube {
  id: string;
  name: string;
  from: Vec3;
  to: Vec3;
  boxUv: boolean;
  uvOffset?: [number, number];
  mirrorUv?: boolean;
  faces: Partial<Record<CubeFaceName, IPackFace>>;
}

/** One mesh face: vertex keys and their UVs. */
export interface IPackMeshFace {
  key: string;
  vertices: readonly string[];
  uv: Readonly<Record<string, [number, number]>>;
  enabled: boolean;
}

/** A mesh to lay out; faces sharing a vertex with the same UV form one island. */
export interface IPackMesh {
  id: string;
  name: string;
  faces: readonly IPackMeshFace[];
}

/** What to lay out. */
export interface ILayoutUvInput {
  cubes: readonly IPackCube[];
  meshes?: readonly IPackMesh[];
  /** UV units the current texture spans (the project or texture UV size). */
  uvSize: { width: number; height: number };
  /** Box-UV sizes are fractional instead of floored (Blockbench `box_uv_float_size`, modded_entity). */
  floatBoxSize?: boolean;
  /** Pixel dimensions of the current texture, used to preserve texel density even when `image` is omitted. */
  pixelSize?: { width: number; height: number };
  /** The current texture image, to carry painted pixels into the new layout. */
  image?: IRgbaBuffer;
  /** Sibling PBR material maps (normal, MER, height) remapped with the exact same UV layout as `image`. */
  extraImages?: readonly IRgbaBuffer[];
}

/** How to lay out. */
export interface ILayoutUvOptions {
  /** `auto` follows each cube's own box UV setting; `box` and `per_face` convert every cube. */
  mode?: "auto" | "box" | "per_face";
  /** Image pixels per model unit (default 1, a 1:1 Minecraft texel); the UV size stays in model units. */
  texelDensity?: number;
  /** Pixel gutter between islands (default 0 with only box-UV islands, 1 otherwise). */
  padding?: number;
  /** Lets per-face islands turn 90° to pack tighter (default false, so grain and shading keep their direction). */
  allowRotate?: boolean;
  share?: {
    /** Cubes of the same size share one island (per face direction in per-face mode). */
    identical?: boolean;
    /** `_l`/`_r` (`left`/`right`) pairs of the same size share a mirrored island. */
    mirrored?: boolean;
  };
  /** `grow_pow2` picks the smallest power-of-two atlas that fits; `fixed` keeps the current size. */
  resize?: "grow_pow2" | "fixed";
  /** Largest atlas side in pixels (default 512). */
  maxSize?: number;
  /** Copies painted pixels from each face's old rectangle into its new one (default true when an image is given). */
  remapPixels?: boolean;
}

/** One packed rectangle, in atlas pixels. */
export interface IPackedIsland {
  id: string;
  kind: "box" | "face" | "mesh";
  elementId: string;
  elementName: string;
  face?: CubeFaceName;
  x: number;
  y: number;
  w: number;
  h: number;
  /** Turned 90° to fit (per-face islands only). */
  rotated: boolean;
}

/** An island reused by another element instead of getting its own space. */
export interface ISharedIsland {
  elementId: string;
  elementName: string;
  face?: CubeFaceName;
  /** ID of the island it reuses. */
  source: string;
  mirrored: boolean;
}

/** New UV state of one cube face. */
export interface IFaceLayout {
  uv: UvRect;
  rotation: FaceRotation;
}

/** New UV state of one cube. Faces left out keep their UVs. */
export interface ICubeLayout {
  boxUv: boolean;
  uvOffset?: [number, number];
  mirrorUv?: boolean;
  faces: Partial<Record<CubeFaceName, IFaceLayout>>;
}

/** Result of a layout. */
export interface ILayoutUvResult {
  /** Atlas size in pixels. */
  width: number;
  height: number;
  /** New UV size in UV units (atlas pixels ÷ texel density). */
  uvSize: { width: number; height: number };
  texelDensity: number;
  /** Share of the atlas covered by islands, 0..1. */
  utilization: number;
  islands: IPackedIsland[];
  shared: ISharedIsland[];
  /** Cube faces, box layouts and mesh islands whose UVs changed. */
  moved: number;
  cubes: Record<string, ICubeLayout>;
  /** New mesh UVs: mesh ID → face key → vertex key → `[u, v]`. */
  meshes: Record<string, Record<string, Record<string, [number, number]>>>;
  /** The image with painted pixels moved into the new layout, when an image was given and remapping is on. */
  remappedImage?: IRgbaBuffer;
  /** Sibling PBR maps remapped in the same order as `input.extraImages`. */
  remappedExtras?: IRgbaBuffer[];
}
