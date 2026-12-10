import { describe, expect, test } from "bun:test";
import { faceRotation, faceSize, faceToRect } from "@/lib/texturing/ao";
import { CUBE_FACE_NAMES, type CubeFaceName, type IRgbaBuffer, type UvRect, type Vec3 } from "@/lib/texturing/types";
import { boxUvFaces, layoutUv, MaxRectsBin, mirrorName } from "./packer";
import type { ILayoutUvResult, IPackCube, IPackedIsland } from "./types";

/** A cube with every face enabled, UVs from the default per-face layout or box UV. */
function cube(name: string, from: Vec3, to: Vec3, boxUv = false, extra: Partial<IPackCube> = {}): IPackCube {
  const size: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
  const box = boxUvFaces([Math.floor(size[0]), Math.floor(size[1]), Math.floor(size[2])], extra.uvOffset ?? [0, 0], extra.mirrorUv === true);
  const faces = Object.fromEntries(
    CUBE_FACE_NAMES.map((face) => {
      const [w, h] = faceSize(face, size);
      return [face, { uv: boxUv ? box[face] : ([0, 0, w, h] as UvRect), enabled: true }];
    }),
  );
  return { id: `${name}-id`, name, from, to, boxUv, faces, ...extra };
}

const pixelRect = (island: IPackedIsland) => ({ x0: island.x, y0: island.y, x1: island.x + island.w, y1: island.y + island.h });

function expectNoOverlap(islands: readonly IPackedIsland[], gap = 0): void {
  for (const [i, a] of islands.entries()) {
    for (const b of islands.slice(i + 1)) {
      const ra = pixelRect(a);
      const rb = pixelRect(b);
      const apart = ra.x1 + gap <= rb.x0 || rb.x1 + gap <= ra.x0 || ra.y1 + gap <= rb.y0 || rb.y1 + gap <= ra.y0;
      expect(apart).toBe(true);
    }
  }
}

const isPow2 = (n: number): boolean => n > 0 && (n & (n - 1)) === 0;

/** Atlas pixel holding face-local pixel (lx, ly) of a `w`×`h` face. */
function facePixel(uv: UvRect, rotation: number, pxPerUv: number, lx: number, ly: number, w: number, h: number): [number, number] {
  const [a, b] = faceToRect((lx + 0.5) / w, (ly + 0.5) / h, faceRotation(rotation));
  return [Math.floor((uv[0] + a * (uv[2] - uv[0])) * pxPerUv), Math.floor((uv[1] + b * (uv[3] - uv[1])) * pxPerUv)];
}

/** An image where every face pixel has a unique color, painted through the face's current UVs. */
function paintFaces(cubes: readonly IPackCube[], width: number, height: number, pxPerUv: number): IRgbaBuffer {
  const data = new Uint8Array(width * height * 4);
  cubes.forEach((c, ci) => {
    for (const face of CUBE_FACE_NAMES) {
      const saved = c.faces[face];
      if (!saved?.enabled) continue;
      const [w, h] = faceSize(face, [c.to[0] - c.from[0], c.to[1] - c.from[1], c.to[2] - c.from[2]]).map((v) => Math.round(v * pxPerUv)) as [number, number];
      for (let ly = 0; ly < h; ly++) {
        for (let lx = 0; lx < w; lx++) {
          const [x, y] = facePixel(saved.uv, saved.rotation ?? 0, pxPerUv, lx, ly, w, h);
          data.set([ci * 40 + 10, CUBE_FACE_NAMES.indexOf(face) * 40 + lx, ly * 8 + 3, 255], (y * width + x) * 4);
        }
      }
    }
  });
  return { width, height, data };
}

/** Colors of a face in face-local order, read through its UVs. */
function readFace(image: IRgbaBuffer, uv: UvRect, rotation: number, pxPerUv: number, w: number, h: number): number[] {
  const out: number[] = [];
  for (let ly = 0; ly < h; ly++) {
    for (let lx = 0; lx < w; lx++) {
      const [x, y] = facePixel(uv, rotation, pxPerUv, lx, ly, w, h);
      const o = (y * image.width + x) * 4;
      out.push(((image.data[o] ?? 0) << 16) | ((image.data[o + 1] ?? 0) << 8) | (image.data[o + 2] ?? 0));
    }
  }
  return out;
}

function expectFacesPreserved(cubes: readonly IPackCube[], before: IRgbaBuffer, oldPxPerUv: number, result: ILayoutUvResult): void {
  const after = result.remappedImage;
  expect(after).toBeDefined();
  if (!after) return;
  for (const c of cubes) {
    const size: Vec3 = [c.to[0] - c.from[0], c.to[1] - c.from[1], c.to[2] - c.from[2]];
    for (const face of CUBE_FACE_NAMES) {
      const old = c.faces[face];
      const next = result.cubes[c.id]?.faces[face];
      if (!old?.enabled || !next) continue;
      const [gw, gh] = faceSize(face, size);
      const w = Math.round(gw * oldPxPerUv);
      const h = Math.round(gh * oldPxPerUv);
      expect(readFace(after, next.uv, next.rotation, result.texelDensity, w, h)).toEqual(readFace(before, old.uv, old.rotation ?? 0, oldPxPerUv, w, h));
    }
  }
}

describe("box UV", () => {
  test("boxUvFaces matches Blockbench's unwrapped cross", () => {
    expect(boxUvFaces([8, 6, 12], [0, 0])).toEqual({
      east: [0, 12, 12, 18],
      west: [20, 12, 32, 18],
      up: [20, 12, 12, 0],
      down: [28, 0, 20, 12],
      south: [32, 12, 40, 18],
      north: [12, 12, 20, 18],
    });
    const mirrored = boxUvFaces([8, 6, 12], [4, 2], true);
    expect(mirrored.east).toEqual([36, 14, 24, 20]);
    expect(mirrored.north).toEqual([24, 14, 16, 20]);
  });

  test("packs crosses without overlap into a power-of-two atlas with whole offsets", () => {
    const cubes = [cube("body", [-4, 6, -6], [4, 12, 6], true), cube("head", [-3, 8, -11], [3, 13, -6], true), ...[0, 1, 2, 3].map((i) => cube(`leg${i}`, [0, 0, 0], [2, 6, 2], true))];
    const result = layoutUv({ cubes, uvSize: { width: 16, height: 16 } });
    expect(isPow2(result.width) && isPow2(result.height)).toBe(true);
    expect(result.islands).toHaveLength(cubes.length);
    expectNoOverlap(result.islands);
    for (const island of result.islands) {
      expect(island.x + island.w).toBeLessThanOrEqual(result.width);
      expect(island.y + island.h).toBeLessThanOrEqual(result.height);
    }
    const body = result.cubes["body-id"];
    expect(body?.boxUv).toBe(true);
    expect(body?.uvOffset?.every(Number.isInteger)).toBe(true);
    expect(body?.faces).toEqual(Object.fromEntries(Object.entries(boxUvFaces([8, 6, 12], body?.uvOffset ?? [0, 0])).map(([face, uv]) => [face, { uv, rotation: 0 }])));
    // Footprint 2·(z + x) by z + y, at 0 padding by default.
    expect(result.islands.find((island) => island.elementId === "body-id")).toMatchObject({ w: 40, h: 18 });
  });

  test("texel density scales pixels but keeps UV offsets whole", () => {
    const cubes = [cube("a", [0, 0, 0], [3, 5, 2], true), cube("b", [0, 0, 0], [7, 1, 3], true)];
    const result = layoutUv({ cubes, uvSize: { width: 16, height: 16 } }, { texelDensity: 2 });
    expect(result.texelDensity).toBe(2);
    expect(result.uvSize).toEqual({ width: result.width / 2, height: result.height / 2 });
    for (const layout of Object.values(result.cubes)) expect(layout.uvOffset?.every(Number.isInteger)).toBe(true);
  });

  test("identical cubes share one island; mirrored pairs share it with mirror_uv", () => {
    const legs = ["leg_front_l", "leg_front_r", "leg_back_l", "leg_back_r"].map((name) => cube(name, [0, 0, 0], [2, 6, 2], true));
    const solo = layoutUv({ cubes: legs, uvSize: { width: 16, height: 16 } });
    expect(solo.islands).toHaveLength(4);

    const mirrored = layoutUv({ cubes: legs, uvSize: { width: 16, height: 16 } }, { share: { mirrored: true } });
    expect(mirrored.islands).toHaveLength(2);
    expect(mirrored.cubes["leg_front_r-id"]).toMatchObject({ mirrorUv: true, uvOffset: mirrored.cubes["leg_front_l-id"]?.uvOffset });

    const both = layoutUv({ cubes: legs, uvSize: { width: 16, height: 16 } }, { share: { identical: true, mirrored: true } });
    expect(both.islands).toHaveLength(1);
    expect(both.shared).toHaveLength(3);
    const offsets = new Set(Object.values(both.cubes).map((layout) => JSON.stringify(layout.uvOffset)));
    expect(offsets.size).toBe(1);
    expect(both.cubes["leg_back_r-id"]?.mirrorUv).toBe(true);
    expect(both.cubes["leg_back_l-id"]?.mirrorUv).toBe(false);
  });
});

describe("per-face UV", () => {
  test("packs visible faces at uniform density with a 1 px gutter and skips disabled or flat faces", () => {
    const plane = cube("plane", [0, 0, 0], [4, 4, 0]);
    const tile = cube("tile", [0, 0, 0], [3, 2, 5]);
    const north = tile.faces.north;
    if (north) north.enabled = false;
    const result = layoutUv({ cubes: [plane, tile], uvSize: { width: 16, height: 16 } });
    expect(result.islands.map((island) => `${island.elementName}:${island.face}`).toSorted()).toEqual(
      ["plane:north", "plane:south", "tile:east", "tile:west", "tile:up", "tile:down", "tile:south"].toSorted(),
    );
    expectNoOverlap(result.islands, 1);
    expect(result.cubes["tile-id"]?.faces.north).toBeUndefined();
    const east = result.cubes["tile-id"]?.faces.east;
    expect(east && Math.abs(east.uv[2] - east.uv[0])).toBe(5);
    expect(east && Math.abs(east.uv[3] - east.uv[1])).toBe(2);
  });

  test("grows through power-of-two sizes and refuses what exceeds max_size", () => {
    const many = Array.from({ length: 24 }, (_, i) => cube(`block${i}`, [0, 0, 0], [6, 6, 6]));
    const result = layoutUv({ cubes: many, uvSize: { width: 16, height: 16 } });
    expect(isPow2(result.width) && isPow2(result.height)).toBe(true);
    expect(result.width).toBeGreaterThanOrEqual(64);
    expectNoOverlap(result.islands, 1);
    expect(result.utilization).toBeGreaterThan(0.4);
    expect(() => layoutUv({ cubes: many, uvSize: { width: 16, height: 16 } }, { maxSize: 32 })).toThrow("do not fit 32×32 px");
    expect(() => layoutUv({ cubes: many, uvSize: { width: 16, height: 16 } }, { resize: "fixed" })).toThrow("fixed 16×16");
  });

  test("is deterministic", () => {
    const cubes = [cube("a", [0, 0, 0], [5, 3, 2]), cube("b", [0, 0, 0], [1, 7, 4]), cube("c", [0, 0, 0], [3, 3, 3])];
    expect(layoutUv({ cubes, uvSize: { width: 16, height: 16 } }, { allowRotate: true })).toEqual(layoutUv({ cubes, uvSize: { width: 16, height: 16 } }, { allowRotate: true }));
  });

  test("mirrored pairs reuse flipped rectangles with east and west swapped", () => {
    const left = cube("arm_left", [0, 0, 0], [2, 5, 3]);
    const right = cube("arm_right", [4, 0, 0], [6, 5, 3]);
    const result = layoutUv({ cubes: [left, right], uvSize: { width: 16, height: 16 } }, { share: { mirrored: true } });
    expect(result.islands.every((island) => island.elementName === "arm_left")).toBe(true);
    const l = result.cubes["arm_left-id"]?.faces;
    const r = result.cubes["arm_right-id"]?.faces;
    const flip = (uv: UvRect | undefined): UvRect | undefined => uv && [uv[2], uv[1], uv[0], uv[3]];
    expect(r?.north?.uv).toEqual(flip(l?.north?.uv));
    expect(r?.east?.uv).toEqual(flip(l?.west?.uv));
    expect(r?.west?.uv).toEqual(flip(l?.east?.uv));
  });

  test("allow_rotate turns islands and compensates with the face rotation", () => {
    const tall = cube("tall", [0, 0, 0], [1, 14, 1]);
    const wide = cube("wide", [0, 0, 0], [14, 1, 1]);
    const result = layoutUv({ cubes: [tall, wide], uvSize: { width: 16, height: 16 } }, { allowRotate: true, padding: 0 });
    const turned = result.islands.filter((island) => island.rotated);
    for (const island of turned) {
      const layout = island.face ? result.cubes[island.elementId]?.faces[island.face] : undefined;
      expect(layout?.rotation).toBe(90);
    }
    expectNoOverlap(result.islands);
  });
});

describe("pixel remapping", () => {
  test("per-face art follows its faces through flips, rotations and island turns", () => {
    const a = cube("a", [0, 0, 0], [4, 3, 2]);
    const b = cube("b", [0, 0, 0], [2, 5, 3]);
    // Spread the old layout out and give faces flips and rotations.
    let x = 0;
    for (const c of [a, b]) {
      for (const face of CUBE_FACE_NAMES) {
        const saved = c.faces[face];
        if (!saved) continue;
        const [w, h] = faceSize(face, [c.to[0] - c.from[0], c.to[1] - c.from[1], c.to[2] - c.from[2]]);
        const rotation = (CUBE_FACE_NAMES.indexOf(face) % 4) * 90;
        const [tw, th] = rotation % 180 === 0 ? [w, h] : [h, w];
        const flipU = face === "up" || face === "west";
        saved.uv = flipU ? [x + tw, 0, x, th] : [x, 0, x + tw, th];
        saved.rotation = rotation;
        x += tw + 1;
      }
    }
    const before = paintFaces([a, b], 64, 16, 1);
    const result = layoutUv({ cubes: [a, b], uvSize: { width: 64, height: 16 }, image: before }, { allowRotate: true });
    expect(result.width).toBeLessThan(64);
    expectFacesPreserved([a, b], before, 1, result);
  });

  test("box UV art survives a move to a new offset and a conversion to per-face", () => {
    const body = cube("body", [0, 0, 0], [4, 3, 2], true, { uvOffset: [10, 20] });
    const legs = cube("leg", [0, 0, 0], [1, 2, 1], true, { uvOffset: [0, 40] });
    const before = paintFaces([body, legs], 64, 64, 1);
    const moved = layoutUv({ cubes: [body, legs], uvSize: { width: 64, height: 64 }, image: before });
    expect(moved.width).toBe(16);
    expectFacesPreserved([body, legs], before, 1, moved);
    const converted = layoutUv({ cubes: [body, legs], uvSize: { width: 64, height: 64 }, image: before }, { mode: "per_face" });
    expect(converted.cubes["body-id"]?.boxUv).toBe(false);
    expectFacesPreserved([body, legs], before, 1, converted);
  });

  test("density changes upscale each texel without blending", () => {
    const c = cube("c", [0, 0, 0], [3, 2, 2]);
    const before = paintFaces([c], 16, 16, 1);
    const result = layoutUv({ cubes: [c], uvSize: { width: 16, height: 16 }, image: before }, { texelDensity: 2 });
    const after = result.remappedImage;
    const north = result.cubes["c-id"]?.faces.north;
    if (!after || !north) throw new Error("missing layout");
    const old = readFace(before, c.faces.north?.uv ?? [0, 0, 0, 0], 0, 1, 3, 2);
    const scaled = readFace(after, north.uv, north.rotation, 2, 6, 4);
    expect(scaled.filter((_, i) => i % 2 === 0 && Math.floor(i / 6) % 2 === 0)).toEqual(old);
  });
});

describe("meshes", () => {
  test("connected faces form one island, translated as a whole", () => {
    const quad = (key: string, keys: string[], uvs: [number, number][]) => ({ key, vertices: keys, uv: Object.fromEntries(keys.map((k, i) => [k, uvs[i] ?? [0, 0]])), enabled: true });
    const mesh = {
      id: "m",
      name: "mesh",
      faces: [
        quad("f1", ["a", "b", "c", "d"], [[20, 20], [24, 20], [24, 24], [20, 24]]),
        quad("f2", ["b", "e", "f", "c"], [[24, 20], [26, 20], [26, 24], [24, 24]]),
        quad("f3", ["g", "h", "i", "j"], [[40, 40], [43, 40], [43, 41], [40, 41]]),
      ],
    };
    const result = layoutUv({ cubes: [], meshes: [mesh], uvSize: { width: 64, height: 64 } });
    expect(result.islands).toHaveLength(2);
    const uv = result.meshes.m;
    const f1 = uv?.f1;
    const f2 = uv?.f2;
    expect(f1?.b).toEqual(f2?.b);
    expect((f1?.b?.[0] ?? 0) - (f1?.a?.[0] ?? 0)).toBe(4);
    expect((f2?.e?.[0] ?? 0) - (f1?.a?.[0] ?? 0)).toBe(6);
    expectNoOverlap(result.islands, 1);
  });

  test("arbitrary mesh IDs like __proto__ never pollute Object.prototype", () => {
    const quad = (key: string, keys: string[], uvs: [number, number][]) => ({
      key,
      vertices: keys,
      uv: Object.fromEntries(keys.map((k, i) => [k, uvs[i] ?? [0, 0]])),
      enabled: true,
    });
    const mesh = {
      id: "__proto__",
      name: "proto_mesh",
      faces: [quad("pollutedKey", ["a", "b", "c", "d"], [[0, 0], [4, 0], [4, 4], [0, 4]])],
    };
    const result = layoutUv({ cubes: [], meshes: [mesh], uvSize: { width: 16, height: 16 } });
    expect(({} as Record<string, unknown>).pollutedKey).toBeUndefined();
    expect(Object.getPrototypeOf(result.meshes)).toBeNull();
    expect(result.meshes["__proto__"]?.pollutedKey).toBeDefined();
  });
});

describe("helpers", () => {
  test("mirrorName swaps side tokens and keeps their case", () => {
    expect(mirrorName("leg_l")).toBe("leg_r");
    expect(mirrorName("arm.Right.upper")).toBe("arm.Left.upper");
    expect(mirrorName("LeftWing")).toBe("RightWing");
    expect(mirrorName("EAR_L")).toBe("EAR_R");
    expect(mirrorName("lantern")).toBeUndefined();
  });

  test("MaxRects fills a bin exactly and then refuses", () => {
    const bin = new MaxRectsBin(16, 16);
    const spots = [0, 1, 2, 3].map(() => bin.insert(8, 8));
    expect(spots.every(Boolean)).toBe(true);
    expect(new Set(spots.map((spot) => `${spot?.x},${spot?.y}`)).size).toBe(4);
    expect(bin.insert(1, 1)).toBeUndefined();
  });

  test("refuses an empty layout", () => {
    const off = cube("off", [0, 0, 0], [2, 2, 2]);
    for (const face of CUBE_FACE_NAMES) {
      const saved = off.faces[face as CubeFaceName];
      if (saved) saved.enabled = false;
    }
    expect(() => layoutUv({ cubes: [off], uvSize: { width: 16, height: 16 } })).toThrow("Nothing to lay out");
  });
});
