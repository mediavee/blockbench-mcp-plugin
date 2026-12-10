import { describe, expect, test } from "bun:test";
import { buildScene, faceToRect, type ICubeGeometry } from "./ao";
import { imageStats, inferUvTexelDensity, paintTexture } from "./engine";
import { buildHueShiftedRamp, parseHex } from "./palettes";
import { derivePbrMaps } from "./pbr";
import { RECIPES } from "./recipes";
import type { FaceRotation, IRgbaBuffer, PaintLayerInput, UvRect, Vec3 } from "./types";

/** OKLab lightness and hue (degrees) of a hex color, for checking ramp temperature. */
function oklch(hex: string): { l: number; h: number } {
  const [r = 0, g = 0, b = 0] = parseHex(hex).map((c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  const L = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
  const A = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  const B = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
  return { l: L, h: ((Math.atan2(B, A) * 180) / Math.PI + 360) % 360 };
}

const arc = (a: number, b: number): number => Math.abs(((a - b + 540) % 360) - 180);

const blank = (width: number, height: number): IRgbaBuffer => ({ width, height, data: new Uint8Array(width * height * 4) });

/** One cube whose north face fills a `size`×`size` image. */
function singleFace(size: number, rotation = 0, uv: UvRect = [0, 0, size, size]) {
  return buildScene([{ elementId: "c", elementName: "c", groupName: null, from: [0, 0, 0], to: [size, size, size], faces: { north: { uv, rotation } } }], { width: size, height: size });
}

const pixel = (image: IRgbaBuffer, x: number, y: number): [number, number, number, number] => {
  const o = (y * image.width + x) * 4;
  return [image.data[o] ?? 0, image.data[o + 1] ?? 0, image.data[o + 2] ?? 0, image.data[o + 3] ?? 0];
};
const lumaAt = (image: IRgbaBuffer, x: number, y: number): number => {
  const [r, g, b] = pixel(image, x, y);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** Share of pixels that match at least one 4-neighbor: crisp clusters score high, per-pixel noise low. */
function clustering(image: IRgbaBuffer): number {
  const key = (x: number, y: number): number => (x < 0 || y < 0 || x >= image.width || y >= image.height ? -1 : pixel(image, x, y).reduce((acc, c) => acc * 256 + c, 0));
  let clustered = 0;
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) if ([key(x - 1, y), key(x + 1, y), key(x, y - 1), key(x, y + 1)].includes(key(x, y))) clustered++;
  }
  return clustered / (image.width * image.height);
}

describe("hue-shifted ramps", () => {
  test("keep the base, rise evenly in lightness, cool the shadows and warm the lights", () => {
    const ramp = buildHueShiftedRamp("#b8945f", 5);
    expect(ramp).toHaveLength(5);
    expect(ramp[2]).toBe("#b8945f");
    const lab = ramp.map(oklch);
    for (let i = 1; i < lab.length; i++) expect(lab[i]?.l ?? 0).toBeGreaterThan((lab[i - 1]?.l ?? 0) + 0.04);
    const base = lab[2]?.h ?? 0;
    expect(arc(lab[0]?.h ?? 0, 275)).toBeLessThan(arc(base, 275));
    expect(arc(lab[4]?.h ?? 0, 95)).toBeLessThan(arc(base, 95));
  });

  test("give grays a cool shadow and a warm light", () => {
    const [dark = "", , , , light = ""] = buildHueShiftedRamp("#808080", 5);
    const [dr, , db] = parseHex(dark);
    const [lr, , lb] = parseHex(light);
    expect(db).toBeGreaterThan(dr);
    expect(lr).toBeGreaterThanOrEqual(lb);
  });

  test("honor lightness bounds and step counts", () => {
    const ramp = buildHueShiftedRamp("#3fd6e8", 8, { darkLum: 0.3, lightLum: 0.95 });
    expect(ramp).toHaveLength(8);
    expect(oklch(ramp[0] ?? "").l).toBeCloseTo(0.3, 1);
    expect(oklch(ramp[7] ?? "").l).toBeCloseTo(0.95, 1);
  });
});

describe("material recipes", () => {
  const ids = Object.keys(RECIPES);

  test("ship at least 18 recipes", () => {
    expect(ids.length).toBeGreaterThanOrEqual(18);
  });

  for (const id of ids) {
    test(`${id} paints opaque, contrasted, clustered and repeatable pixel art`, () => {
      const scene = singleFace(16);
      const layers: PaintLayerInput[] = [{ op: "material", targets: ["*"], recipe: id }];
      const first = paintTexture(blank(16, 16), scene, layers);
      const second = paintTexture(blank(16, 16), scene, layers);
      expect(first.image.data).toEqual(second.image.data);
      expect(first.coveragePercent).toBe(100);
      expect(first.colorsUsed).toBeGreaterThanOrEqual(3);
      expect(first.colorsUsed).toBeLessThanOrEqual(16);
      expect(first.valueRange[1] - first.valueRange[0]).toBeGreaterThanOrEqual(60);
      expect(clustering(first.image)).toBeGreaterThanOrEqual(0.75);
      expect(first.paintedFaces).toEqual([{ elementId: "c", face: "north" }]);
    });
  }

  test("random noise fails the clustering bar the recipes pass", () => {
    const noise = blank(16, 16);
    for (let i = 0; i < 256; i++) noise.data.set([((i * 2654435761) >>> 28) * 40, 0, 0, 255], i * 4);
    expect(clustering(noise)).toBeLessThan(0.75);
  });

  test("tint recolors a recipe and keeps its values", () => {
    const scene = singleFace(16);
    const plain = paintTexture(blank(16, 16), scene, [{ op: "material", targets: ["c"], recipe: "oak_planks" }]);
    const blue = paintTexture(blank(16, 16), scene, [{ op: "material", targets: ["c"], recipe: "oak_planks", tint: "#3060c0" }]);
    const mean = (image: IRgbaBuffer, channel: number) => Array.from({ length: 256 }, (_, i) => image.data[i * 4 + channel] ?? 0).reduce((a, b) => a + b, 0) / 256;
    expect(mean(blue.image, 2)).toBeGreaterThan(mean(blue.image, 0));
    expect(mean(plain.image, 0)).toBeGreaterThan(mean(plain.image, 2));
    expect(Math.abs(blue.valueRange[0] - plain.valueRange[0])).toBeLessThan(30);
  });

  test("glowing and metal recipes carry emissive and metalness into the maps", () => {
    const glow = paintTexture(blank(16, 16), singleFace(16), [{ op: "material", targets: ["c"], recipe: "glow_amber" }]);
    expect(glow.maps.emissive[8 * 16 + 8]).toBeGreaterThan(0.8);
    expect(glow.maps.emissive[0]).toBe(0);
    const iron = paintTexture(blank(16, 16), singleFace(16), [{ op: "material", targets: ["c"], recipe: "forged_iron" }]);
    expect(iron.maps.metalness.every((value) => value === 1)).toBe(true);
  });
});

describe("layers", () => {
  test("bayer4 dithers between ramp steps; none bands them", () => {
    const scene = buildScene([{ elementId: "c", elementName: "c", groupName: null, from: [0, 0, 0], to: [4, 16, 4], faces: { north: { uv: [0, 0, 4, 16] } } }], { width: 4, height: 16 });
    const palettes = { duo: ["#000000", "#ffffff"] };
    const dithered = paintTexture(blank(4, 16), scene, [{ op: "gradient", targets: ["c"], palette: "duo", dither: "bayer4" }], { palettes });
    const banded = paintTexture(blank(4, 16), scene, [{ op: "gradient", targets: ["c"], palette: "duo", dither: "none" }], { palettes });
    const row = (image: IRgbaBuffer, y: number) => [0, 1, 2, 3].map((x) => pixel(image, x, y)[0]);
    const mixedRows = Array.from({ length: 16 }, (_, y) => new Set(row(dithered.image, y)).size > 1).filter(Boolean).length;
    expect(mixedRows).toBeGreaterThanOrEqual(6);
    for (let y = 0; y < 16; y++) expect(new Set(row(banded.image, y)).size).toBe(1);
    const brightness = (y: number) => row(dithered.image, y).reduce((a, b) => a + b, 0);
    expect(brightness(0)).toBeGreaterThan(brightness(15));
    expect(dithered.colorsUsed).toBe(2);
  });

  test("pixels glyphs land upright whatever the face's UV rotation or flip", () => {
    const rows = ["#..", "#..", "##."];
    for (const rotation of [0, 90, 180, 270] as const) {
      for (const uv of [[0, 0, 4, 4], [4, 0, 0, 4], [0, 4, 4, 0]] as UvRect[]) {
        const scene = singleFace(4, rotation, uv);
        const { image } = paintTexture(blank(4, 4), scene, [{ op: "pixels", target: "c", face: "north", rows, legend: { "#": "#ff0000" } }]);
        for (let ly = 0; ly < 4; ly++) {
          for (let lx = 0; lx < 4; lx++) {
            const [a, b] = faceToRect((lx + 0.5) / 4, (ly + 0.5) / 4, rotation as FaceRotation);
            const x = Math.floor(uv[0] + a * (uv[2] - uv[0]));
            const y = Math.floor(uv[1] + b * (uv[3] - uv[1]));
            expect([rotation, uv.join(), lx, ly, pixel(image, x, y)[0]]).toEqual([rotation, uv.join(), lx, ly, rows[ly]?.[lx] === "#" ? 255 : 0]);
          }
        }
      }
    }
  });

  test("pixels center sprites and reject glyphs missing from the legend", () => {
    const { image } = paintTexture(blank(8, 8), singleFace(8), [{ op: "pixels", target: "c", face: "north", align: "center", rows: ["##", "##"], legend: { "#": "gold:5" } }]);
    expect(pixel(image, 4, 3)[3]).toBe(255);
    expect(pixel(image, 2, 2)[3]).toBe(0);
    expect(() => paintTexture(blank(8, 8), singleFace(8), [{ op: "pixels", target: "c", face: "north", rows: ["#x"], legend: { "#": "gold" } }])).toThrow('Glyph "x" in row 1');
  });

  test("edge lights the top and left and shades the bottom and right in ramp steps", () => {
    const { image } = paintTexture(blank(8, 8), singleFace(8), [
      { op: "fill", targets: ["c"], color: "iron" },
      { op: "edge", targets: ["c"] },
    ]);
    const center = lumaAt(image, 4, 4);
    expect(lumaAt(image, 4, 0)).toBeGreaterThan(center);
    expect(lumaAt(image, 0, 4)).toBeGreaterThan(center);
    expect(lumaAt(image, 4, 7)).toBeLessThan(center);
    expect(lumaAt(image, 7, 4)).toBeLessThan(center);
  });

  test("ray-traced AO darkens a crevice under an overhang and leaves an exposed face alone", () => {
    const cubes: ICubeGeometry[] = [
      { elementId: "base", elementName: "base", groupName: null, from: [0, 0, 0], to: [8, 8, 8], faces: { north: { uv: [0, 0, 8, 8] } } },
      { elementId: "roof", elementName: "roof", groupName: null, from: [-2, 8, -4], to: [10, 10, 10], faces: {} },
      { elementId: "lone", elementName: "lone", groupName: null, from: [40, 0, 0], to: [48, 8, 8], faces: { north: { uv: [8, 0, 16, 8] } } },
    ];
    const scene = buildScene(cubes, { width: 16, height: 8 });
    const flat = paintTexture(blank(16, 8), scene, [{ op: "fill", targets: ["*"], color: "stone" }]);
    const baked = paintTexture(blank(16, 8), scene, [{ op: "fill", targets: ["*"], color: "stone" }, { op: "ao", radius: 6 }]);
    const rowMean = (image: IRgbaBuffer, x0: number, y: number) => [0, 1, 2, 3, 4, 5, 6, 7].reduce((sum, dx) => sum + lumaAt(image, x0 + dx, y), 0) / 8;
    expect(rowMean(baked.image, 0, 0)).toBeLessThan(rowMean(baked.image, 8, 0) - 20);
    expect(rowMean(baked.image, 0, 0)).toBeLessThan(rowMean(baked.image, 0, 7));
    for (let y = 0; y < 8; y++) for (let x = 8; x < 16; x++) expect(pixel(baked.image, x, y)).toEqual(pixel(flat.image, x, y));
    // Palette steps: every darkened pixel is still a color of the stone ramp.
    const stone = new Set(buildHueShiftedRamp("#8b8b8b", 6, { hueShift: 6 }));
    for (let x = 0; x < 8; x++) {
      const [r, g, b] = pixel(baked.image, x, 0);
      expect(stone.has(`#${[r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")}`)).toBe(true);
    }
  });

  test("AO leaves glowing pixels alone", () => {
    const cubes: ICubeGeometry[] = [
      { elementId: "lamp", elementName: "lamp", groupName: null, from: [0, 0, 0], to: [8, 8, 8], faces: { north: { uv: [0, 0, 8, 8] } } },
      { elementId: "hood", elementName: "hood", groupName: null, from: [-2, 8, -4], to: [10, 10, 10], faces: {} },
    ];
    const scene = buildScene(cubes, { width: 8, height: 8 });
    const lit = paintTexture(blank(8, 8), scene, [{ op: "material", targets: ["lamp"], recipe: "glow_cyan" }]);
    const baked = paintTexture(blank(8, 8), scene, [{ op: "material", targets: ["lamp"], recipe: "glow_cyan" }, { op: "ao" }]);
    for (let x = 1; x < 7; x++) expect(pixel(baked.image, x, 1)).toEqual(pixel(lit.image, x, 1));
    expect(pixel(baked.image, 3, 0)).not.toEqual(pixel(lit.image, 3, 0));
  });

  test("AO multiply mode darkens smoothly instead of by steps", () => {
    const cubes: ICubeGeometry[] = [
      { elementId: "floor", elementName: "floor", groupName: null, from: [0, 0, 0], to: [16, 1, 16], faces: { up: { uv: [0, 0, 16, 16] } } },
      { elementId: "wall", elementName: "wall", groupName: null, from: [0, 1, 0], to: [16, 9, 2], faces: {} },
    ];
    const scene = buildScene(cubes, { width: 16, height: 16 });
    const { image } = paintTexture(blank(16, 16), scene, [{ op: "fill", targets: ["floor"], color: "#c0c0c0" }, { op: "ao", mode: "multiply", strength: 1 }]);
    const column = Array.from({ length: 16 }, (_, y) => lumaAt(image, 8, y));
    expect(column[2]).toBeLessThan(column[15] ?? 0);
    for (let y = 3; y < 15; y++) expect(column[y + 1] ?? 0).toBeGreaterThanOrEqual((column[y] ?? 0) - 1);
  });

  test("light brightens faces turned to the light and darkens the underside", () => {
    const faces = { up: { uv: [0, 0, 4, 4] as UvRect }, down: { uv: [4, 0, 8, 4] as UvRect } };
    const scene = buildScene([{ elementId: "c", elementName: "c", groupName: null, from: [0, 0, 0], to: [4, 4, 4], faces }], { width: 8, height: 4 });
    const { image } = paintTexture(blank(8, 4), scene, [{ op: "fill", targets: ["c"], color: "stone" }, { op: "light", strength: 1 }]);
    expect(lumaAt(image, 1, 1)).toBeGreaterThan(lumaAt(image, 5, 1));
  });

  test("overlay patterns paint only their motif in the given palette", () => {
    const { image } = paintTexture(blank(16, 16), singleFace(16), [
      { op: "fill", targets: ["c"], color: "iron" },
      { op: "pattern", targets: ["c"], kind: "rivets", palette: "gold" },
    ]);
    const gold = new Set(buildHueShiftedRamp("#f2c23a", 6, { hueShift: 12 }));
    const golden = Array.from({ length: 256 }, (_, i) => pixel(image, i % 16, Math.floor(i / 16))).filter(([r, g, b]) => gold.has(`#${[r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")}`));
    expect(golden.length).toBeGreaterThanOrEqual(4);
    expect(golden.length).toBeLessThan(24);
  });

  test("quantize caps the color count", () => {
    const scene = buildScene(
      ["oak_planks", "mossy_stone", "glow_cyan"].map((recipe, i) => ({ elementId: recipe, elementName: recipe, groupName: null, from: [i * 20, 0, 0] as Vec3, to: [i * 20 + 8, 8, 8] as Vec3, faces: { north: { uv: [i * 8, 0, i * 8 + 8, 8] as UvRect } } })),
      { width: 24, height: 8 },
    );
    const layers: PaintLayerInput[] = ["oak_planks", "mossy_stone", "glow_cyan"].map((recipe) => ({ op: "material", targets: [recipe], recipe }));
    const rich = paintTexture(blank(24, 8), scene, layers);
    const reduced = paintTexture(blank(24, 8), scene, [...layers, { op: "quantize", max_colors: 4 }]);
    expect(rich.colorsUsed).toBeGreaterThan(4);
    expect(reduced.colorsUsed).toBeLessThanOrEqual(4);
  });

  test("targets resolve by name, group and glob; mistakes name the layer", () => {
    const scene = buildScene(
      [
        { elementId: "u1", elementName: "leg_l", groupName: "legs", groupPath: ["legs", "g1"], from: [0, 0, 0], to: [2, 2, 2], faces: { north: { uv: [0, 0, 2, 2] } } },
        { elementId: "u2", elementName: "leg_r", groupName: "legs", groupPath: ["legs", "g1"], from: [4, 0, 0], to: [6, 2, 2], faces: { north: { uv: [2, 0, 4, 2] } } },
        { elementId: "u3", elementName: "head", groupName: null, from: [0, 4, 0], to: [2, 6, 2], faces: { north: { uv: [4, 0, 6, 2] } } },
      ],
      { width: 8, height: 2 },
    );
    const painted = (targets: string[]) => paintTexture(blank(8, 2), scene, [{ op: "fill", targets, color: "#ff0000" }]).paintedFaces.map((face) => face.elementId);
    expect(painted(["leg_*"])).toEqual(["u1", "u2"]);
    expect(painted(["legs"])).toEqual(["u1", "u2"]);
    expect(painted(["g1"])).toEqual(["u1", "u2"]);
    expect(painted(["u3"])).toEqual(["u3"]);
    expect(painted(["*"])).toEqual(["u1", "u2", "u3"]);
    expect(() => painted(["tail"])).toThrow('Layer 1 (fill): targets ["tail"] match no face');
    expect(() => paintTexture(blank(8, 2), scene, [{ op: "material", targets: ["head"], recipe: "marble" }])).toThrow("Unknown recipe");
    expect(() => paintTexture(blank(8, 2), scene, [{ op: "fill", targets: ["head"], color: "iron:9" }])).toThrow("steps 0..5");
    expect(() => paintTexture(blank(8, 2), scene, [{ op: "fill", targets: ["head"], color: "unobtainium" }])).toThrow("Unknown palette");
  });
});

describe("PBR maps", () => {
  test("normals follow relief inside islands; MER carries metal, glow and roughness; Bedrock flips green", () => {
    const scene = buildScene(
      [
        { elementId: "plate", elementName: "plate", groupName: null, from: [0, 0, 0], to: [16, 16, 16], faces: { north: { uv: [0, 0, 16, 16] } } },
        { elementId: "lamp", elementName: "lamp", groupName: null, from: [40, 0, 0], to: [56, 16, 16], faces: { north: { uv: [16, 0, 32, 16] } } },
      ],
      { width: 32, height: 16 },
    );
    const painted = paintTexture(blank(32, 16), scene, [
      { op: "material", targets: ["plate"], recipe: "forged_iron" },
      { op: "material", targets: ["lamp"], recipe: "glow_cyan" },
    ]);
    const free = derivePbrMaps(painted.image, painted.maps.height, painted.maps, { format: "free" });
    const bedrock = derivePbrMaps(painted.image, painted.maps.height, painted.maps, { format: "bedrock" });
    expect(free.greenUp).toBe(true);
    expect(bedrock.greenUp).toBe(false);
    const tilted = Array.from({ length: 32 * 16 }, (_, i) => free.normal.data[i * 4] ?? 128).filter((x) => Math.abs(x - 128) > 12);
    expect(tilted.length).toBeGreaterThan(20);
    for (let i = 0; i < 32 * 16; i++) {
      expect(free.normal.data[i * 4 + 2] ?? 0).toBeGreaterThanOrEqual(128);
      expect(Math.abs((free.normal.data[i * 4 + 1] ?? 0) + (bedrock.normal.data[i * 4 + 1] ?? 0) - 255)).toBeLessThanOrEqual(1);
    }
    expect(pixel(free.mer, 4, 4)[0]).toBe(255);
    expect(pixel(free.mer, 24, 8)[1]).toBeGreaterThan(200);
    expect(pixel(free.mer, 4, 4)[1]).toBe(0);
    expect(pixel(free.mer, 4, 4)[2]).toBeGreaterThan(60);
    // Islands never tilt each other: the lamp's normals match a render of the lamp alone.
    const lampOnly = buildScene([{ elementId: "lamp", elementName: "lamp", groupName: null, from: [40, 0, 0], to: [56, 16, 16], faces: { north: { uv: [16, 0, 32, 16] } } }], { width: 32, height: 16 });
    const alone = paintTexture(blank(32, 16), lampOnly, [{ op: "material", targets: ["lamp"], recipe: "glow_cyan" }]);
    const aloneMaps = derivePbrMaps(alone.image, alone.maps.height, alone.maps, { format: "free" });
    for (let y = 0; y < 16; y++) for (let x = 16; x < 32; x++) expect(pixel(free.normal, x, y)).toEqual(pixel(aloneMaps.normal, x, y));
    expect(imageStats(free.mer).coveragePercent).toBe(100);
  });

  test("fractional UV bounds cover every overlapped texel without gaps across rotations, and inferUvTexelDensity detects packed densities", () => {
    for (const rotation of [0, 90, 180, 270] as const) {
      const scene = buildScene(
        [
          {
            elementId: "frac",
            elementName: "frac",
            groupName: null,
            from: [0, 0, 0],
            to: [5, 2, 2],
            faces: { north: { uv: [1.5, 1.5, 6.5, 3.5], rotation } },
          },
        ],
        { width: 16, height: 16 },
      );
      const painted = paintTexture(blank(16, 16), scene, [{ op: "fill", targets: ["frac"], color: "#44aa88" }]);
      for (let y = 1; y <= 3; y++) {
        for (let x = 1; x <= 6; x++) {
          expect(pixel(painted.image, x, y)[3]).toBe(255);
        }
      }
    }
    expect(inferUvTexelDensity([[0, 0, 8, 8]], { width: 32, height: 32 })).toBe(1);
    expect(inferUvTexelDensity([[79.5, 61.5, 84.5, 63.5]], { width: 128, height: 64 })).toBe(2);
    expect(inferUvTexelDensity([[1 / 3, 2 / 3, 2, 4 / 3]], { width: 64, height: 64 })).toBe(3);
    expect(inferUvTexelDensity([[1.25, 2.5, 3.75, 4.0]], { width: 64, height: 64 })).toBe(4);
  });
});
