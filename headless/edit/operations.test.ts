import { describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { creatureModel } from "../test-fixtures";
import { isCube } from "../document/schema";
import { ancestorsOf, descendantsOf, directElementsOf, indexModel } from "../document/tree";
import { ModelStore } from "../document/store";
import { BbRenderer } from "../render/bb-render";
import { editTools, emptyModel } from "../tools/edit";
import { enforceFormat, touchedNodes } from "./format-guard";
import { matchesName } from "../tools/inspect";
import { applyOperations, operationSchema, stampAiUsage } from "./operations";

const ops = (list: unknown[]) => operationSchema.array().parse(list);

describe("caller-supplied UUIDs", () => {
  test("a UUID already in the model is refused", () => {
    const uuid = crypto.randomUUID();
    expect(() => applyOperations(creatureModel(), ops([
      { op: "add_group", name: "a", uuid },
      { op: "add_group", name: "b", uuid },
    ]))).toThrow("already used");
  });
});

describe("PBR materials (Blockbench texture groups)", () => {
  const png = "data:image/png;base64,iVBORw0KGgo=";
  const texture = (name: string, extra: Record<string, unknown> = {}) => ({ op: "add_texture", name, source: png, width: 256, height: 256, ...extra });

  test("textures fill material channels the way Blockbench saves them", () => {
    const doc = applyOperations(creatureModel(), ops([
      { op: "add_material", name: "steel", mer_value: [255, 0, 60] },
      texture("steel_color", { material: "steel", wrap_mode: "repeat" }),
      texture("steel_normal", { material: "steel", channel: "normal" }),
      texture("steel_mer", { material: "steel", channel: "mer" }),
    ])).doc;
    const [material] = doc.texture_groups ?? [];
    expect(material).toMatchObject({ name: "steel", is_material: true, material_config: { mer_value: [255, 0, 60] } });
    expect(doc.textures.map((t) => [t.name, t.group === material?.uuid, t.pbr_channel, t.wrap_mode ?? null])).toEqual([
      ["steel_color", true, "color", "repeat"],
      ["steel_normal", true, "normal", null],
      ["steel_mer", true, "mer", null],
    ]);
  });

  test("a filled channel, or normal plus height, is refused", () => {
    const base = ops([{ op: "add_material", name: "m" }, texture("a", { material: "m", channel: "normal" })]);
    expect(() => applyOperations(creatureModel(), [...base, ...ops([texture("b", { material: "m", channel: "normal" })])])).toThrow("already has a normal");
    expect(() => applyOperations(creatureModel(), [...base, ...ops([texture("c", { material: "m", channel: "height" })])])).toThrow("normal or height");
  });

  test("update_texture moves a texture between materials and out of them", () => {
    const doc = applyOperations(creatureModel(), ops([
      { op: "add_material", name: "a" },
      { op: "add_material", name: "b" },
      texture("t", { material: "a" }),
      { op: "update_texture", target: "t", material: "b", channel: "mer" },
    ])).doc;
    const b = doc.texture_groups?.find((g) => g.name === "b");
    expect(doc.textures[0]).toMatchObject({ group: b?.uuid, pbr_channel: "mer" });
    const detached = applyOperations(doc, ops([{ op: "update_texture", target: "t", material: null }])).doc;
    expect(detached.textures[0]?.group).toBeUndefined();
  });
});

describe("texture images", () => {
  const onePixel = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

  test("update_texture with a new source embeds it and drops the file link and layers Blockbench would show instead", () => {
    const layers = [{ name: "paint", uuid: crypto.randomUUID(), type: "pixel_layer", data_url: onePixel }];
    const linked = { ...creatureModel(), textures: [{ uuid: crypto.randomUUID(), name: "skin", path: "C:/models/skin.png", relative_path: "../skin.png", source: onePixel, width: 1, height: 1, internal: false, saved: true, layers_enabled: true, layers }] };
    const renamed = applyOperations(linked, ops([{ op: "update_texture", target: "skin", name: "hide" }])).doc;
    expect(renamed.textures[0]).toMatchObject({ name: "hide", path: "C:/models/skin.png", relative_path: "../skin.png", internal: false, saved: true, layers_enabled: true, layers });
    const replacement = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAAECAYAAACk7+45AAAAFklEQVR4nGP838Dwn4GBgYEJRGBnAABUcQKGuqbVnwAAAABJRU5ErkJggg==";
    const replaced = applyOperations(renamed, ops([{ op: "update_texture", target: "hide", source: replacement, width: 2, height: 4 }])).doc;
    expect(replaced.textures[0]).toMatchObject({ name: "hide", source: replacement, width: 2, height: 4, path: "", relative_path: "", internal: true, saved: false, layers_enabled: false });
    expect(replaced.textures[0]).not.toHaveProperty("layers");
  });
});

describe("AI usage stamp", () => {
  test("a client is listed once however often it writes, even when its name contains the list separator", () => {
    const once = stampAiUsage(creatureModel(), "Claude, Code");
    expect(once).toMatchObject({ ai_used: true, ai_agents: "Claude Code" });
    expect(stampAiUsage(stampAiUsage(once, "Claude, Code"), "Claude, Code").ai_agents).toBe("Claude Code");
    expect(stampAiUsage(once, "other").ai_agents).toBe("Claude Code, other");
  });

  test("a client name with nothing printable is recorded as the unknown client, like the plugin does", () => {
    expect(stampAiUsage(creatureModel(), " ,\u0000, ").ai_agents).toBe("Unknown MCP client");
    expect(stampAiUsage({ ...creatureModel(), ai_agents: "Claude Code" }, "").ai_agents).toBe("Claude Code, Unknown MCP client");
  });
});

describe("box UV sizes follow the format", () => {
  test("modded_entity keeps fractional sizes (box_uv_float_size), others floor them", () => {
    const cube = { op: "add_cube", name: "fin", from: [0, 0, 0], to: [2.5, 1, 1], box_uv: true };
    const northOf = (format: string): unknown => {
      const doc = applyOperations(emptyModel(format, "", true, { width: 64, height: 64 }), ops([cube])).doc;
      const [element] = doc.elements;
      return element && isCube(element) ? element.faces.north?.uv : undefined;
    };
    expect(northOf("modded_entity")).toEqual([1, 1, 3.5, 2]);
    expect(northOf("bedrock")).toEqual([1, 1, 3, 2]);
  });
});

describe("element name search", () => {
  test.each([
    ["leg_front_l", "leg_*", true],
    ["leg_front_l", "*_l", true],
    ["leg_front_l", "LEG*FRONT*L", true],
    ["leg_front_l", "front", true],
    ["leg_front_l", "arm*", false],
    ["a", "a*a", false],
  ])("%s matches %s: %p", (name, pattern, expected) => {
    expect(matchesName(name, pattern)).toBe(expected);
  });

  test("patterns that would backtrack catastrophically as regexes finish immediately", () => {
    const started = performance.now();
    expect(matchesName(`${"a".repeat(5000)}!`, "(a+)+$")).toBe(false);
    expect(matchesName("a".repeat(5000), `${"*a".repeat(100)}*`)).toBe(true);
    expect(performance.now() - started).toBeLessThan(250);
  });
});

describe("animations", () => {
  test("remove_animation deletes a clip by name", () => {
    const doc = applyOperations(creatureModel(true), ops([{ op: "remove_animation", animation: "animation.creature.walk" }])).doc;
    expect(doc.animations).toEqual([]);
    expect(() => applyOperations(doc, ops([{ op: "remove_animation", animation: "nope" }]))).toThrow("No animation");
  });
});

describe("incremental edit batches", () => {
  const blank = (format = "free") => emptyModel(format, "", false, { width: 16, height: 16 });

  test("resolves new and renamed nodes, updates outliner order, and reports touched UUIDs", () => {
    const { doc, results, touchedUuids } = applyOperations(blank(), ops([
      { op: "add_group", name: "old" },
      { op: "add_group", name: "new_parent" },
      { op: "add_group", name: "inner", parent: "old" },
      { op: "add_cube", name: "cube", parent: "inner", center: [4, 5, 6], size: [2, 4, 6] },
      { op: "update_node", target: "old", name: "arm_l", parent: "new_parent" },
      { op: "add_cube", name: "other_cube", parent: "arm_l", from: [0, 0, 0], to: [1, 1, 1] },
      { op: "update_node", target: "cube", center: [10, 20, 30], size: [4, 6, 8] },
    ]));
    const [arm, parent, inner, cube, , other] = results.map((entry) => entry.uuid!);
    expect(touchedUuids).toEqual(new Set([arm, parent, inner, cube, other]));
    expect(doc.elements[0]).toMatchObject({ from: [8, 17, 26], to: [12, 23, 34], origin: [4, 5, 6] });
    const index = indexModel(doc);
    expect(index.childrenByParent.get(null)).toEqual([parent]);
    expect(ancestorsOf(index, cube)).toEqual([inner, arm, parent]);
    expect(descendantsOf(index, parent)).toEqual([arm, inner, cube, other]);
    expect(directElementsOf(index, arm)).toEqual([other]);
  });

  test("rejects mixed or incomplete bounds and leaves the input untouched after an earlier move", () => {
    const doc = applyOperations(blank(), ops([
      { op: "add_group", name: "box" },
      { op: "add_cube", name: "cube", parent: "box", center: [0, 0, 0], size: [2, 2, 2] },
    ])).doc;
    const saved = JSON.stringify(doc);
    expect(() => applyOperations(doc, ops([
      { op: "update_node", target: "cube", parent: null, name: "moved" },
      { op: "update_node", target: "moved", from: [0, 0, 0], size: [1, 1, 1] },
    ]))).toThrow("Operation 2 (update_node) failed: Use center and size or from and to");
    expect(JSON.stringify(doc)).toBe(saved);
    expect(() => applyOperations(doc, ops([{ op: "add_cube", name: "missing", center: [0, 0, 0] }]))).toThrow("center and size must be provided together");
  });

  test("suggests close names on misses and still requires UUIDs for ambiguous exact names", () => {
    const doc = applyOperations(blank(), ops([
      { op: "add_group", name: "arm_l" },
      { op: "add_group", name: "arm_r" },
      { op: "add_group", name: "arm_tip" },
      { op: "add_group", name: "arm_tip" },
      { op: "add_group", name: "completely_different" },
    ])).doc;
    expect(() => applyOperations(doc, ops([{ op: "remove_node", target: "ARM_I" }]))).toThrow('Did you mean: "arm_l", "arm_r", "arm_tip"?');
    expect(() => applyOperations(doc, ops([{ op: "remove_node", target: "arm_tip" }]))).toThrow("matches 2 group/element nodes");
  });

  test("removing a subtree cleans its animators before a deleted UUID is reused", () => {
    const uuid = crypto.randomUUID();
    const { doc } = applyOperations(blank(), ops([
      { op: "add_group", name: "parent" },
      { op: "add_group", name: "old_bone", uuid, parent: "parent" },
      { op: "add_animation", name: "clip", length: 1 },
      { op: "set_keyframe", animation: "clip", bone: "old_bone", channel: "position", time: 0, value: [1, 2, 3] },
      { op: "remove_node", target: "parent" },
      { op: "add_group", name: "new_bone", uuid },
      { op: "set_keyframe", animation: "clip", bone: "new_bone", channel: "position", time: 1, value: [2, 3, 4], interpolation: "bezier",
        bezier_left_time: [-0.1, -0.2, -0.3], bezier_right_time: [0.1, 0.2, 0.3], bezier_left_value: [5, 6, 7], bezier_right_value: [8, 9, 10] },
    ]));
    expect(doc.groups.map((group) => group.name)).toEqual(["new_bone"]);
    expect(doc.animations?.[0]?.animators[uuid]).toMatchObject({
      name: "new_bone",
      keyframes: [{
        time: 1,
        interpolation: "bezier",
        bezier_left_time: [-0.1, -0.2, -0.3],
        bezier_right_time: [0.1, 0.2, 0.3],
        bezier_left_value: [5, 6, 7],
        bezier_right_value: [8, 9, 10],
      }],
    });
  });
});

describe("Bedrock block group transforms", () => {
  const base = () => applyOperations(emptyModel("bedrock_block", "", false, { width: 16, height: 16 }), ops([
    { op: "add_group", name: "outer" },
    { op: "add_group", name: "inner", parent: "outer" },
    { op: "add_cube", name: "edge", parent: "inner", from: [18, 6, 0], to: [20, 8, 2] },
  ])).doc;
  const rotate = { op: "update_node", target: "outer", rotation: [0, 0, -90] };

  test("rotation, pivot changes, and reparenting check descendants with a touched-ID hint", () => {
    const before = base();
    const empty = { ...before, elements: [], groups: [], outliner: [] };
    expect(enforceFormat(empty, before)).toEqual([]);
    const { doc: rotated, touchedUuids } = applyOperations(before, ops([rotate]));
    expect(touchedNodes(before, rotated)).toContain(before.elements[0].uuid);
    expect(() => enforceFormat(before, rotated, touchedUuids)).toThrow(/edge:.*Bedrock block geometry/);

    const root = applyOperations(before, ops([{ op: "add_group", name: "tilted", rotation: [0, 0, -90] }])).doc;
    const moved = applyOperations(root, ops([{ op: "update_node", target: "inner", parent: "tilted" }]));
    expect(() => enforceFormat(root, moved.doc, moved.touchedUuids)).toThrow(/edge:.*Bedrock block geometry/);

    const pivot = applyOperations(before, ops([{ ...rotate, origin: [18, 6, 0] }])).doc;
    expect(enforceFormat(before, pivot)).toEqual([]);
    const changed = applyOperations(pivot, ops([{ op: "update_node", target: "outer", origin: [0, 0, 0] }]));
    expect(() => enforceFormat(pivot, changed.doc, changed.touchedUuids)).toThrow(/edge:.*Bedrock block geometry/);

    const renamed = applyOperations(rotated, ops([{ op: "update_node", target: "outer", name: "renamed" }]));
    expect(enforceFormat(rotated, renamed.doc, renamed.touchedUuids)).toEqual([]);
  });

  test("bbmodel_edit rejects rotating an ancestor outside bounds and leaves the file intact", async () => {
    const dir = await mkdtemp(join(tmpdir(), "bb-edit-bounds-"));
    const server = new McpServer({ name: "bb-edit-test", version: "1.0.0" });
    const client = new Client({ name: "bounds-test", version: "1.0.0" });
    try {
      const store = new ModelStore({ roots: [dir] });
      const { path, revision } = await store.create("block.bbmodel", base(), false);
      const saved = await Bun.file(path).text();
      for (const tool of editTools) tool.register(server, {
        store,
        renderer: new BbRenderer({ node: "node", concurrency: 1, timeoutMs: 1000 }),
        aiDisclosure: false,
        scratchDir: dir,
        clientName: () => "bounds-test",
        webApp: { enabled: false, baseUrl: "https://web.blockbench.net/", inlineMax: 8000, browserMax: 2_000_000, launcherDir: dir },
        desktop: { executable: process.execPath, mcpUrl: "http://127.0.0.1:9/bb-mcp" },
        shareUrl: "http://127.0.0.1:9/",
      });
      const [transport, peer] = InMemoryTransport.createLinkedPair();
      await server.connect(peer);
      await client.connect(transport);
      const result = await client.callTool({ name: "bbmodel_edit", arguments: { file: "block.bbmodel", expected_revision: revision, operations: [rotate] } });
      expect(result.isError).toBe(true);
      expect(result.content).toEqual([{ type: "text", text: expect.stringMatching(/edge:.*Bedrock block geometry/) }]);
      expect(await Bun.file(path).text()).toBe(saved);
    } finally {
      await client.close();
      await server.close();
      await rm(dir, { recursive: true, force: true });
    }
  });
});
