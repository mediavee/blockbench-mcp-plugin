import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { decodePng, encodePng } from "@/lib/png-codec";
import { faceRotation, faceSize, faceToRect } from "@/lib/texturing";
import { decodePngDataUrl } from "../document/png";
import { bbmodelSchema, CUBE_FACES, type CubeFaceName, type IBBModel, type ICube, isCube } from "../document/schema";
import { ModelStore } from "../document/store";
import { applyOperations, operationSchema, refreshBoxUv } from "../edit/operations";
import { BbRenderer } from "../render/bb-render";
import { creatureModel } from "../test-fixtures";
import { emptyModel } from "./edit";
import { applyLayoutUvOp, layoutUvOp, paintTools } from "./paint";

type Call = <T = Record<string, unknown>>(name: string, args: Record<string, unknown>) => Promise<T>;

interface IPaintResult {
  revision: string;
  texture: { uuid: string; name: string; width: number; height: number; created: boolean };
  resolution: { width: number; height: number };
  colors_used: number;
  value_range: [number, number];
  coverage_percent: number;
  faces_painted: number;
  layout?: string;
  pbr?: { material: string; normal: string; mer: string; green_up: boolean };
  web_app?: unknown;
}

const LAYERS = [
  { op: "material", targets: ["torso"], recipe: "forged_iron" },
  { op: "material", targets: ["leg_*"], recipe: "dark_oak", grain: "v" },
  { op: "material", targets: ["head"], recipe: "mossy_stone" },
  { op: "edge", targets: ["torso"] },
  { op: "pixels", target: "skull", face: "north", align: "center", rows: ["#..#"], legend: { "#": "glow_cyan:5" } },
  { op: "ao", strength: 0.8 },
];

/** A box-UV Bedrock model with a mirrored pair of legs. */
function golem(): IBBModel {
  const ops = operationSchema.array().parse([
    { op: "add_group", name: "body", origin: [0, 6, 0] },
    { op: "add_cube", name: "torso", from: [-4, 6, -3], to: [4, 14, 3], parent: "body" },
    { op: "add_cube", name: "head", from: [-3, 14, -3], to: [3, 19, 2], parent: "body" },
    { op: "add_cube", name: "leg_l", from: [1, 0, -1], to: [3, 6, 1], parent: "body" },
    { op: "add_cube", name: "leg_r", from: [-3, 0, -1], to: [-1, 6, 1], parent: "body" },
  ]);
  return applyOperations(emptyModel("bedrock", "golem", true, { width: 64, height: 64 }), ops).doc;
}

/** Decodes a model's texture. */
function textureImage(doc: IBBModel, index = 0) {
  const source = doc.textures[index]?.source;
  if (!source) throw new Error("texture is not embedded");
  return decodePng(decodePngDataUrl(source));
}

/** A cube face's pixels in face-local order (as seen upright on the model), read through its UVs. */
function faceColors(doc: IBBModel, cubeName: string, face: CubeFaceName): number[] {
  const cube = doc.elements.find((element): element is ICube => isCube(element) && element.name === cubeName);
  const saved = cube && refreshBoxUv(cube, doc.meta).faces[face];
  if (!cube || !saved) throw new Error(`${cubeName}.${face} missing`);
  const image = textureImage(doc);
  const texture = doc.textures[0];
  const scale = image.width / (texture?.uv_width ?? doc.resolution.width);
  const [gw, gh] = faceSize(face, [cube.to[0] - cube.from[0], cube.to[1] - cube.from[1], cube.to[2] - cube.from[2]]);
  const w = Math.round(gw * scale);
  const h = Math.round(gh * scale);
  const out: number[] = [];
  for (let ly = 0; ly < h; ly++) {
    for (let lx = 0; lx < w; lx++) {
      const [a, b] = faceToRect((lx + 0.5) / w, (ly + 0.5) / h, faceRotation(saved.rotation));
      const x = Math.floor((saved.uv[0] + a * (saved.uv[2] - saved.uv[0])) * scale);
      const y = Math.floor((saved.uv[1] + b * (saved.uv[3] - saved.uv[1])) * scale);
      const o = (y * image.width + x) * 4;
      out.push(((image.data[o] ?? 0) << 24) | ((image.data[o + 1] ?? 0) << 16) | ((image.data[o + 2] ?? 0) << 8) | (image.data[o + 3] ?? 0));
    }
  }
  return out;
}

/** Pixel rectangles of every enabled face, for overlap checks. */
function faceRects(doc: IBBModel): { key: string; x0: number; y0: number; x1: number; y1: number }[] {
  return doc.elements.filter(isCube).flatMap((cube) =>
    CUBE_FACES.flatMap((face) => {
      const uv = cube.faces[face]?.uv;
      if (!uv) return [];
      return [{ key: `${cube.name}.${face}`, x0: Math.min(uv[0], uv[2]), y0: Math.min(uv[1], uv[3]), x1: Math.max(uv[0], uv[2]), y1: Math.max(uv[1], uv[3]) }];
    }),
  );
}

describe("paint tools", () => {
  let root = "";

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "bb-headless-paint-"));
  });

  afterEach(async () => {
    await rm(root, { recursive: true, force: true });
  });

  async function connect(): Promise<Call> {
    const store = new ModelStore({ roots: [root] });
    const server = new McpServer({ name: "paint-test", version: "1.0.0" }, { capabilities: { tools: {} } });
    const context = {
      store,
      renderer: new BbRenderer({ node: "node", concurrency: 1, timeoutMs: 1000, prepare: () => Promise.reject(new Error("runtime disabled in tests")) }),
      scratchDir: join(root, "renders"),
      aiDisclosure: true,
      clientName: () => "paint-test",
      webApp: { enabled: true, baseUrl: "https://web.blockbench.net/", inlineMax: 8000, browserMax: 2_000_000, launcherDir: join(root, "renders", "web-app") },
      desktop: { executable: process.execPath, mcpUrl: "http://127.0.0.1:9/bb-mcp" },
      shareUrl: "http://127.0.0.1:9/",
    };
    paintTools.forEach((tool) => tool.register(server, context));
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "paint-test", version: "1.0.0" });
    await server.connect(serverTransport);
    await client.connect(clientTransport);
    return async <T,>(name: string, args: Record<string, unknown>): Promise<T> => {
      const result = (await client.callTool({ name, arguments: args })) as CallToolResult;
      const first = result.content[0];
      const text = first?.type === "text" ? first.text : "";
      if (result.isError) throw new Error(text);
      return JSON.parse(text) as T;
    };
  }

  const readModel = async (name: string): Promise<IBBModel> => bbmodelSchema.parse(await Bun.file(join(root, name)).json());

  test("bbmodel_paint packs, creates, assigns and embeds a rich texture with PBR maps", async () => {
    const call = await connect();
    await Bun.write(join(root, "creature.bbmodel"), JSON.stringify(creatureModel()));
    const result = await call<IPaintResult>("bbmodel_paint", { file: "creature.bbmodel", layers: LAYERS, generate_pbr: true });

    expect(result.texture.created).toBe(true);
    expect(result.texture.width & (result.texture.width - 1)).toBe(0);
    expect(result.texture.height & (result.texture.height - 1)).toBe(0);
    expect(result.resolution).toEqual({ width: result.texture.width, height: result.texture.height });
    expect(result.faces_painted).toBe(36);
    expect(result.colors_used).toBeGreaterThanOrEqual(12);
    expect(result.value_range[1] - result.value_range[0]).toBeGreaterThanOrEqual(120);
    expect(result.coverage_percent).toBeGreaterThan(25);
    expect(result.layout).toContain("36 islands");
    expect(result.pbr).toMatchObject({ material: "creature_material", normal: "creature_normal.png", mer: "creature_mer.png", green_up: true });
    expect(result.web_app).toBeDefined();

    const doc = await readModel("creature.bbmodel");
    expect(doc.ai_used).toBe(true);
    const color = doc.textures.findIndex((texture) => texture.uuid === result.texture.uuid);
    const image = textureImage(doc, color);
    expect([image.width, image.height]).toEqual([result.texture.width, result.texture.height]);
    for (const cube of doc.elements.filter(isCube)) for (const face of CUBE_FACES) expect(cube.faces[face]?.texture).toBe(color);
    const rects = faceRects(doc);
    for (const [i, a] of rects.entries()) {
      for (const b of rects.slice(i + 1)) expect(a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0).toBe(true);
    }
    // The eyes are the brightest cyan step, upright on the skull's front.
    const eyes = faceColors(doc, "skull", "north");
    expect(new Set(eyes).size).toBeGreaterThan(2);
    const material = doc.texture_groups?.find((group) => group.name === "creature_material");
    expect(material?.is_material).toBe(true);
    const channels = doc.textures.filter((texture) => texture.group === material?.uuid).map((texture) => texture.pbr_channel).toSorted();
    expect(channels).toEqual(["color", "mer", "normal"]);
    for (const texture of doc.textures) expect(texture.source?.startsWith("data:image/png;base64,")).toBe(true);
  });

  test("repainting one face leaves every other pixel alone and honors revisions", async () => {
    const call = await connect();
    await Bun.write(join(root, "creature.bbmodel"), JSON.stringify(creatureModel()));
    const first = await call<IPaintResult>("bbmodel_paint", { file: "creature.bbmodel", layers: LAYERS });
    const before = await readModel("creature.bbmodel");
    const torsoBefore = faceColors(before, "torso", "east");
    const skullBefore = faceColors(before, "skull", "south");

    const second = await call<IPaintResult>("bbmodel_paint", {
      file: "creature.bbmodel",
      expected_revision: first.revision,
      layers: [{ op: "fill", targets: ["skull"], faces: ["south"], color: "#ff00ff" }],
    });
    expect(second.texture.created).toBe(false);
    expect(second.layout).toBeUndefined();
    const after = await readModel("creature.bbmodel");
    expect(faceColors(after, "torso", "east")).toEqual(torsoBefore);
    expect(faceColors(after, "skull", "south")).not.toEqual(skullBefore);
    expect(new Set(faceColors(after, "skull", "south"))).toEqual(new Set([0xff00ffff | 0]));
    await expect(call("bbmodel_paint", { file: "creature.bbmodel", expected_revision: first.revision, layers: [{ op: "fill", targets: ["*"], color: "#000000" }] })).rejects.toThrow();
  });

  test("bbmodel_layout_uv shares mirrored legs, matches Blockbench's box UV, and keeps painted art", async () => {
    const call = await connect();
    await Bun.write(join(root, "golem.bbmodel"), JSON.stringify(golem()));
    await call("bbmodel_paint", {
      file: "golem.bbmodel",
      layers: [
        { op: "material", targets: ["torso"], recipe: "stone_brick" },
        { op: "material", targets: ["head"], recipe: "gold_trim" },
        { op: "material", targets: ["leg_*"], recipe: "leather" },
        { op: "pixels", target: "head", face: "north", rows: ["#.", ".#"], legend: { "#": "#ff0000" } },
        { op: "ao" },
      ],
    });
    const painted = await readModel("golem.bbmodel");
    const art = (doc: IBBModel, names: string[]) => Object.fromEntries(names.flatMap((name) => CUBE_FACES.map((face) => [`${name}.${face}`, faceColors(doc, name, face)])));
    const before = art(painted, ["torso", "head", "leg_l"]);

    const shared = await call<{ islands: number; shared: number; moved: number; remapped: boolean; width: number; height: number }>("bbmodel_layout_uv", {
      file: "golem.bbmodel",
      share: { mirrored: true },
    });
    expect(shared).toMatchObject({ islands: 3, shared: 1, remapped: true });
    const repacked = await readModel("golem.bbmodel");
    const cubes = Object.fromEntries(repacked.elements.filter(isCube).map((cube) => [cube.name, cube]));
    expect(cubes.leg_r?.mirror_uv).toBe(true);
    expect(cubes.leg_r?.uv_offset).toEqual(cubes.leg_l?.uv_offset);
    for (const cube of Object.values(cubes)) expect(cube.faces).toEqual(refreshBoxUv(cube, repacked.meta).faces);
    expect(art(repacked, ["torso", "head", "leg_l"])).toEqual(before);
    // The mirrored twin shows the left leg's art flipped left to right.
    const flipRows = (colors: number[], width: number) => colors.flatMap((_, i) => colors[Math.floor(i / width) * width + (width - 1 - (i % width))] ?? 0);
    expect(faceColors(repacked, "leg_r", "north")).toEqual(flipRows(faceColors(repacked, "leg_l", "north"), 2));

    const converted = await call<{ islands: number }>("bbmodel_layout_uv", { file: "golem.bbmodel", mode: "per_face" });
    expect(converted.islands).toBe(24);
    const perFace = await readModel("golem.bbmodel");
    expect(perFace.meta.box_uv).toBe(false);
    expect(perFace.elements.filter(isCube).every((cube) => cube.box_uv === false)).toBe(true);
    expect(art(perFace, ["torso", "head", "leg_l"])).toEqual(before);
  });

  test("format rules and bad layers come back as tool errors, writing nothing", async () => {
    const call = await connect();
    // Modded entities only support box UV, so a per-face layout must be refused.
    const mob = applyOperations(emptyModel("modded_entity", "mob", true, { width: 64, height: 32 }), operationSchema.array().parse([{ op: "add_cube", name: "body", from: [0, 0, 0], to: [8, 8, 8] }])).doc;
    await Bun.write(join(root, "mob.bbmodel"), JSON.stringify(mob));
    const original = await Bun.file(join(root, "mob.bbmodel")).text();
    await expect(call("bbmodel_layout_uv", { file: "mob.bbmodel", mode: "per_face" })).rejects.toThrow("modded_entity format cannot hold");
    await expect(call("bbmodel_paint", { file: "mob.bbmodel", layers: [{ op: "fill", targets: ["tail"], color: "#ffffff" }] })).rejects.toThrow('targets ["tail"] match no face');
    expect(await Bun.file(join(root, "mob.bbmodel")).text()).toBe(original);
  });
});

describe("layout_uv operation", () => {
  test("applies inside an edit batch and reports a one-line summary", () => {
    const [doc, result] = applyLayoutUvOp(creatureModel(), layoutUvOp.parse({ op: "layout_uv", mode: "box" }));
    expect(result.op).toBe("layout_uv");
    expect(result.detail).toMatch(/^\d+×\d+ px atlas/);
    expect(doc.meta.box_uv).toBe(true);
    expect(doc.elements.filter(isCube).every((cube) => cube.box_uv === true && cube.uv_offset !== undefined)).toBe(true);
    expect(doc.resolution.width & (doc.resolution.width - 1)).toBe(0);
  });

  test("mixed-texture cubes refuse box UV mode and preserve other textures' face UVs in auto mode", () => {
    const texA = `data:image/png;base64,${encodePng(new Uint8Array(16 * 16 * 4).fill(255), 16, 16).toString("base64")}`;
    const mixed = applyOperations(
      emptyModel("free", "mixed", false, { width: 16, height: 16 }),
      operationSchema.array().parse([
        { op: "add_texture", name: "front.png", source: texA, width: 16, height: 16 },
        { op: "add_texture", name: "back.png", source: texA, width: 16, height: 16 },
        {
          op: "add_cube",
          name: "panel",
          from: [0, 0, 0],
          to: [4, 4, 2],
          box_uv: true,
          uv_offset: [6, 2],
          faces: {
            north: { uv: [0, 0, 4, 4], texture: 0 },
            south: { uv: [0, 0, 4, 4], texture: 1 },
          },
        },
      ]),
    ).doc;
    expect(() => applyLayoutUvOp(mixed, layoutUvOp.parse({ op: "layout_uv", texture: "front.png", mode: "box" }))).toThrow("another texture");
    const [autoDoc] = applyLayoutUvOp(mixed, layoutUvOp.parse({ op: "layout_uv", texture: "front.png", mode: "auto" }));
    const cube = autoDoc.elements.find(isCube);
    // South face belonged to back.png and was driven by box_uv offset [6, 2]; converting to per-face keeps its computed box UV, not raw [0,0,4,4].
    expect(cube?.faces.south?.uv).toEqual([14, 4, 18, 8]);
  });

  test("re-packing UVs on a PBR material remaps sibling normal and MER maps to the new atlas size", async () => {
    const { doc: painted } = (await import("./paint")).paintModel(
      applyOperations(
        emptyModel("free", "pbr_repack", false, { width: 16, height: 16 }),
        operationSchema.array().parse([
          { op: "add_cube", name: "a", from: [0, 0, 0], to: [8, 8, 8] },
          { op: "add_cube", name: "b", from: [8, 0, 0], to: [16, 8, 8] },
        ]),
      ).doc,
      {
        auto_layout_uv: true,
        base: "keep",
        seed: 1,
        generate_pbr: true,
        normal_strength: 2,
        layers: [{ op: "material", targets: ["*"], recipe: "forged_iron" }],
      },
    );
    expect(painted.textures).toHaveLength(3);
    const [repacked] = applyLayoutUvOp(painted, layoutUvOp.parse({ op: "layout_uv", texture: 0, texel_density: 2, padding: 2 }));
    const [color, normal, mer] = repacked.textures;
    expect(normal?.width).toBe(color?.width);
    expect(normal?.height).toBe(color?.height);
    expect(normal?.uv_width).toBe(color?.uv_width);
    expect(mer?.width).toBe(color?.width);
    expect(mer?.height).toBe(color?.height);
    expect(mer?.uv_width).toBe(color?.uv_width);
  });
});
