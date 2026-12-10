import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { encodePng } from "@/lib/png-codec";
import { type IBBModel, type ICubeFace, isCube } from "../document/schema";
import { ModelStore } from "../document/store";
import { applyOperations, operationSchema } from "../edit/operations";
import { BbRenderer } from "../render/bb-render";
import { creatureModel } from "../test-fixtures";
import { emptyModel } from "./edit";
import { type IModelReview, reviewModel, reviewTools } from "./review";

const edit = (doc: IBBModel, operations: unknown[]): IBBModel => applyOperations(doc, operationSchema.array().parse(operations)).doc;

function makePngDataUrl(width: number, height: number, fill: (x: number, y: number) => [number, number, number, number]): string {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b, a] = fill(x, y);
      const o = (y * width + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = a;
    }
  }
  return `data:image/png;base64,${encodePng(rgba, width, height, { stripOpaqueAlpha: false }).toString("base64")}`;
}

/** Builds a rich, grounded, multi-tier textured creature aiming for S/A tier. */
function craftedCreature(): IBBModel {
  // 32x32 shaded gradient + palette variation texture (wide dynamic range, many colors).
  const richPng = makePngDataUrl(32, 32, (x, y) => {
    const shade = Math.round(35 + ((x + y) / 62) * 195);
    const r = Math.min(255, shade + (x % 4) * 8);
    const g = Math.min(255, Math.round(shade * 0.85) + (y % 4) * 6);
    const b = Math.min(255, Math.round(shade * 0.65) + ((x ^ y) % 5) * 5);
    return [r, g, b, 255];
  });
  const base = edit(creatureModel(true), [
    // Add tertiary detail cubes (ears + eyes) so all 3 scale tiers are present.
    { op: "add_cube", name: "ear_l", from: [1.5, 13, -9], to: [2.5, 15, -8], parent: "head" },
    { op: "add_cube", name: "ear_r", from: [-2.5, 13, -9], to: [-1.5, 15, -8], parent: "head" },
    { op: "add_cube", name: "tail", from: [-1, 9, 6], to: [1, 10.5, 9], parent: "body" },
    { op: "add_texture", name: "fur_atlas", source: richPng, width: 32, height: 32 },
  ]);
  // Assign clean non-overlapping-or-identically-shared UVs with consistent ~1 px/u density across 32x32 resolution.
  const resDoc: IBBModel = { ...base, resolution: { width: 32, height: 32 } };
  let cursorU = 0;
  let cursorV = 0;
  let rowH = 0;
  const packedElements = resDoc.elements.map((el) => {
    if (!isCube(el)) return el;
    const sx = Math.abs(el.to[0] - el.from[0]);
    const sy = Math.abs(el.to[1] - el.from[1]);
    const sz = Math.abs(el.to[2] - el.from[2]);
    const dims: Record<string, [number, number]> = {
      north: [sx, sy],
      south: [sx, sy],
      east: [sz, sy],
      west: [sz, sy],
      up: [sx, sz],
      down: [sx, sz],
    };
    const faces: Record<string, ICubeFace> = {};
    for (const [fname, [w, h]] of Object.entries(dims)) {
      if (cursorU + w > 32) {
        cursorU = 0;
        cursorV += rowH;
        rowH = 0;
      }
      if (cursorV + h > 32) {
        // Reuse start tile identically if packing wraps, keeping valid bounds & density.
        faces[fname] = { uv: [0, 0, Math.min(w, 32), Math.min(h, 32)], texture: 0 };
      } else {
        faces[fname] = { uv: [cursorU, cursorV, cursorU + w, cursorV + h], texture: 0 };
        cursorU += w;
        rowH = Math.max(rowH, h);
      }
    }
    return { ...el, faces };
  });
  return { ...resDoc, elements: packedElements };
}

describe("reviewModel heuristics and scoring", () => {
  test("well-crafted, textured, animated creature earns S or A grade with high breakdown", () => {
    const review = reviewModel(craftedCreature());
    expect(review.summary.errors).toBe(0);
    expect(review.score).toBeGreaterThanOrEqual(85);
    expect(["S", "A"]).toContain(review.grade);
    expect(review.silhouette.grounding.status).toBe("grounded");
    expect(review.silhouette.scale_hierarchy.primary).toBeGreaterThan(0);
    expect(review.silhouette.scale_hierarchy.secondary).toBeGreaterThan(0);
    expect(review.silhouette.scale_hierarchy.tertiary).toBeGreaterThan(0);
    expect(review.texture_craft.unique_colors).toBeGreaterThan(20);
    expect(review.texture_craft.luminance_range).toBeGreaterThan(0.4);
    expect(review.animation_gates?.checked).toEqual(["animation.creature.walk"]);
  });

  test("flags monotonous cube-stack tower and ungrounded models", () => {
    const stack = edit(emptyModel("free", "stack", false, { width: 16, height: 16 }), [
      { op: "add_group", name: "tower", origin: [0, 5, 0] },
      { op: "add_cube", name: "b1", from: [0, 5, 0], to: [4, 9, 4], parent: "tower" },
      { op: "add_cube", name: "b2", from: [0, 9, 0], to: [4, 13, 4], parent: "tower" },
      { op: "add_cube", name: "b3", from: [0, 13, 0], to: [4, 17, 4], parent: "tower" },
      { op: "add_cube", name: "b4", from: [0, 17, 0], to: [4, 21, 4], parent: "tower" },
      { op: "add_cube", name: "b5", from: [0, 21, 0], to: [4, 25, 4], parent: "tower" },
    ]);
    const review = reviewModel(stack);
    expect(review.silhouette.cube_stack_index).toBeCloseTo(0.8, 3);
    expect(review.silhouette.grounding.status).toBe("floating_above_ground");
    expect(review.fixes.some((f) => f.issue.includes("cube-stack monotony"))).toBe(true);
    expect(review.fixes.some((f) => f.issue.includes("not grounded"))).toBe(true);
  });

  test("flags single-color programmer-art texture and flat dynamic range", () => {
    const flatPng = makePngDataUrl(16, 16, () => [120, 120, 120, 255]);
    const doc = edit(emptyModel("free", "flat", false, { width: 16, height: 16 }), [
      { op: "add_texture", name: "flat_gray", source: flatPng, width: 16, height: 16 },
      { op: "add_cube", name: "box", from: [0, 0, 0], to: [4, 4, 4], texture: 0 },
    ]);
    const review = reviewModel(doc);
    expect(review.texture_craft.unique_colors).toBe(1);
    expect(review.texture_craft.luminance_range).toBe(0);
    expect(review.fixes.some((f) => f.issue.includes("Single-color"))).toBe(true);
  });

  test("caps grade at C or below when error gates fail and caps fixes at 10 ordered by priority", () => {
    const broken = edit(creatureModel(true), [
      // Plant Z-fighting error (duplicate cube on same plane).
      { op: "add_cube", name: "torso_dup", from: [-4, 6, -6], to: [4, 12, 6], parent: "body" },
      // Plant broken loop continuity.
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "rotation", time: 0, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "rotation", time: 1, value: [40, 0, 0] },
    ]);
    const review = reviewModel(broken);
    expect(review.summary.errors).toBeGreaterThan(0);
    expect(["C", "D", "F"]).toContain(review.grade);
    expect(review.fixes.length).toBeLessThanOrEqual(10);
    expect(review.fixes[0]?.priority).toBe(1);
    // Verify non-decreasing priorities.
    for (let i = 1; i < review.fixes.length; i++) {
      expect(review.fixes[i]!.priority).toBeGreaterThanOrEqual(review.fixes[i - 1]!.priority);
    }
  });
});

describe("bbmodel_review MCP tool", () => {
  let root = "";

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "bb-review-tool-"));
  });

  afterEach(async () => {
    await rm(root, { recursive: true, force: true });
  });

  test("registers cleanly via reviewTools and returns JSON review for a file on disk", async () => {
    const doc = craftedCreature();
    await Bun.write(join(root, "creature.bbmodel"), JSON.stringify(doc));

    const server = new McpServer({ name: "review-test", version: "1.0.0" }, { capabilities: { tools: {} } });
    const store = new ModelStore({ roots: [root] });
    const context = {
      store,
      renderer: new BbRenderer({ node: "node", concurrency: 1, timeoutMs: 1000, prepare: () => Promise.reject(new Error("disabled")) }),
      aiDisclosure: false,
      scratchDir: join(root, "renders"),
      clientName: () => "test",
      webApp: { enabled: false, baseUrl: "https://web.blockbench.net/", inlineMax: 8000, browserMax: 2_000_000, launcherDir: join(root, "renders") },
      desktop: { executable: process.execPath, mcpUrl: "http://127.0.0.1:9/bb-mcp" },
      shareUrl: "http://127.0.0.1:9/",
    };
    reviewTools.forEach((tool) => tool.register(server, context));

    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "review-client", version: "1.0.0" });
    await server.connect(serverTransport);
    await client.connect(clientTransport);

    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name)).toEqual(["bbmodel_review"]);
    expect(tools[0]?.annotations?.readOnlyHint).toBe(true);

    const res = (await client.callTool({ name: "bbmodel_review", arguments: { file: "creature.bbmodel" } })) as CallToolResult;
    expect(res.isError).toBeUndefined();
    const first = res.content[0];
    const parsed = JSON.parse(first?.type === "text" ? first.text : "{}") as IModelReview & { revision: string; format: string };
    expect(parsed.revision).toBeTruthy();
    expect(parsed.format).toBe("free");
    expect(parsed.score).toBeGreaterThanOrEqual(85);
    expect(parsed.breakdown).toHaveProperty("geometry");
    expect(parsed.breakdown).toHaveProperty("proportions");
    expect(parsed.breakdown).toHaveProperty("uv_texture");
    expect(parsed.breakdown).toHaveProperty("rig_animation");
    expect(Array.isArray(parsed.fixes)).toBe(true);
  });

  test("huge repeated UV coordinates terminate immediately without precision-loss infinite loops", () => {
    const doc = craftedCreature();
    doc.textures[0] = { ...doc.textures[0]!, wrap_mode: "repeat" };
    const firstCube = doc.elements.find(isCube);
    if (firstCube) {
      firstCube.faces.north = { ...firstCube.faces.north!, uv: [1e20, 1e20, 1e20 + 16, 1e20 + 16] };
    }
    const review = reviewModel(doc);
    expect(review.score).toBeGreaterThanOrEqual(0);
  });

  test("excludes auxiliary PBR normal/MER maps from color palette and UV atlas utilization metrics", () => {
    const base = craftedCreature();
    const baselineReview = reviewModel(base);

    const flatNormal = makePngDataUrl(32, 32, () => [128, 128, 255, 255]);
    const flatMer = makePngDataUrl(32, 32, () => [0, 0, 200, 255]);
    const withPbr: IBBModel = {
      ...base,
      textures: [
        { ...base.textures[0]!, pbr_channel: "color" },
        {
          uuid: crypto.randomUUID(),
          name: "fur_atlas_normal.png",
          source: flatNormal,
          width: 32,
          height: 32,
          pbr_channel: "normal",
        },
        {
          uuid: crypto.randomUUID(),
          name: "fur_atlas_mer.png",
          source: flatMer,
          width: 32,
          height: 32,
          pbr_channel: "mer",
        },
      ],
    };

    const pbrReview = reviewModel(withPbr);
    expect(pbrReview.texture_craft.texture_count).toBe(1);
    expect(pbrReview.texture_craft.decoded_count).toBe(1);
    expect(pbrReview.texture_craft.uv_atlas_utilization).toBe(baselineReview.texture_craft.uv_atlas_utilization);
    expect(pbrReview.texture_craft.unique_colors).toBe(baselineReview.texture_craft.unique_colors);
    expect(pbrReview.texture_craft.luminance_range).toBe(baselineReview.texture_craft.luminance_range);
    expect(pbrReview.score).toBe(baselineReview.score);
  });
});
