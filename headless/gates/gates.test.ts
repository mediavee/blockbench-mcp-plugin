import { describe, expect, test } from "bun:test";
import { encodePng } from "@/lib/png-codec";
import type { IBBModel, ICube } from "../document/schema";
import { applyOperations, operationSchema } from "../edit/operations";
import { creatureModel } from "../test-fixtures";
import { emptyModel } from "../tools/edit";
import { runAnimationGates } from "./animation";
import { GEOMETRY_GATE_IDS, mirrorName, runGeometryGates, sideOf } from "./geometry";
import { selfTestGeometryGates } from "./inject";

const edit = (doc: IBBModel, operations: unknown[]): IBBModel => applyOperations(doc, operationSchema.array().parse(operations)).doc;
const violations = (doc: IBBModel, gate: (typeof GEOMETRY_GATE_IDS)[number], options = {}) => runGeometryGates(doc, options, [gate])[0]?.violations ?? [];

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

describe("side names", () => {
  test.each([
    ["leg_l", "left", "leg_r"],
    ["Left Wing", "left", "Right Wing"],
    ["arm.R", "right", "arm.L"],
    ["LEFT_EAR", "left", "RIGHT_EAR"],
    ["torso", undefined, "torso"],
    ["lid", undefined, "lid"],
  ])("%s", (name, side, mate) => {
    expect(sideOf(name)).toBe(side as "left" | "right" | undefined);
    expect(mirrorName(name)).toBe(mate);
  });
});

describe("geometry gates on a clean model", () => {
  test("report nothing", () => {
    const results = runGeometryGates(creatureModel(), { blockLimits: "none" });
    const found = results.flatMap((result) => result.violations.map((violation) => `${result.id}: ${violation.message}`));
    expect(found).toEqual([]);
    expect(results.find((result) => result.id === "mirror")?.ran).toBe(true);
    expect(results.find((result) => result.id === "z_fighting")?.ran).toBe(true);
    expect(results.find((result) => result.id === "rig_sanity")?.ran).toBe(true);
  });
});

describe("geometry gates catch planted defects", () => {
  test("floating part", () => {
    const doc = edit(creatureModel(), [{ op: "update_node", target: "skull", from: [-3, 8, -12.5], to: [3, 13, -7.5] }]);
    expect(violations(doc, "floating").map((v) => v.targets)).toEqual([["skull"]]);
    expect(violations(doc, "floating", { freeElements: ["skull"] })).toEqual([]);
  });

  test("OBB prevents false-positive interpenetration and false-negative floating on 45-degree blades", () => {
    const offset = 1.8 * Math.SQRT1_2; // 0.8u gap between 1u-thick 45° blades whose AABBs overlap > 4u
    const doc = edit(emptyModel("free", "blades", false, { width: 16, height: 16 }), [
      { op: "add_group", name: "g1", origin: [0, 1, 0] },
      { op: "add_cube", name: "blade_a", from: [-6, 0, -0.5], to: [6, 2, 0.5], rotation: [0, 45, 0], origin: [0, 1, 0], parent: "g1" },
      { op: "add_group", name: "g2", origin: [offset, 1, offset] },
      {
        op: "add_cube",
        name: "blade_b",
        from: [-6 + offset, 0, -0.5 + offset],
        to: [6 + offset, 2, 0.5 + offset],
        rotation: [0, 45, 0],
        origin: [offset, 1, offset],
        parent: "g2",
      },
    ]);
    // Zero false-positive interpenetration!
    expect(violations(doc, "interpenetration")).toEqual([]);
    // Zero false-negative floating (they really are separated by 0.8u)!
    expect(violations(doc, "floating")).toHaveLength(1);
  });

  test("excludes hidden and non-exported guide elements by default unless includeHidden is true", () => {
    const base = creatureModel();
    const withGuide = edit(base, [{ op: "add_cube", name: "guide_float", from: [50, 50, 50], to: [52, 52, 52] }]);
    const hiddenDoc: IBBModel = {
      ...withGuide,
      elements: withGuide.elements.map((el) => (el.name === "guide_float" ? { ...el, export: false } : el)),
    };
    expect(violations(hiddenDoc, "floating")).toEqual([]);
    expect(violations(hiddenDoc, "floating", { includeHidden: true })).toHaveLength(1);
  });

  test("interpenetration across groups, not within one", () => {
    const doc = edit(creatureModel(), [{ op: "update_node", target: "skull", from: [-3, 8, -8], to: [3, 13, -3] }]);
    expect(violations(doc, "interpenetration")[0]?.targets.toSorted()).toEqual(["skull", "torso"]);
    const sameGroup = edit(creatureModel(), [{ op: "add_cube", name: "belly", from: [-3, 5, -3], to: [3, 8, 3], parent: "body" }]);
    expect(violations(sameGroup, "interpenetration")).toEqual([]);
  });

  test("interpenetration allows direct parent-child inflate clothing seams at the joint pivot while still catching deep collisions", () => {
    const humanoid = edit(emptyModel("bedrock", "bandit", false, { width: 64, height: 64 }), [
      { op: "add_group", name: "body", origin: [0, 12, 0] },
      { op: "add_cube", name: "torso", from: [-4, 12, -2], to: [4, 24, 2], parent: "body" },
      { op: "add_cube", name: "jacket", from: [-4, 12, -2], to: [4, 24, 2], inflate: 0.35, parent: "body" },
      { op: "add_group", name: "arm_l", origin: [4, 22, 0], parent: "body" },
      { op: "add_cube", name: "upper_arm_l", from: [4, 18, -2], to: [8, 24, 2], parent: "arm_l" },
      { op: "add_cube", name: "sleeve_l", from: [4, 18, -2], to: [8, 24, 2], inflate: 0.35, parent: "arm_l" },
      { op: "add_group", name: "forearm_l", origin: [6, 18, 0], parent: "arm_l" },
      { op: "add_cube", name: "lower_arm_l", from: [4, 12, -2], to: [8, 18, 2], parent: "forearm_l" },
      { op: "add_cube", name: "cuff_l", from: [4, 12, -2], to: [8, 18, 2], inflate: 0.35, parent: "forearm_l" },
    ]);
    // jacket (inflate 0.35) + sleeve_l (inflate 0.35) overlap by 0.70u at the shoulder seam: clean pass!
    expect(violations(humanoid, "interpenetration")).toEqual([]);

    // Non-adjacent group collision (forearm_l shoved into torso, not its direct parent) MUST still fail.
    const badCollision = edit(humanoid, [{ op: "update_node", target: "lower_arm_l", from: [0, 14, -2], to: [4, 20, 2] }]);
    expect(violations(badCollision, "interpenetration").some((v) => v.targets.toSorted().join(",") === "lower_arm_l,torso")).toBe(true);
  });

  test("interpenetration and animated_interpenetration allow scale-proportional socketed joints on giant bosses without gaps", () => {
    const boss = edit(emptyModel("bedrock", "giant_boss", false, { width: 128, height: 128 }), [
      { op: "add_group", name: "torso", origin: [0, 40, 0] },
      { op: "add_cube", name: "chest", from: [-10, 50, -7], to: [10, 68, 7], parent: "torso" },
      { op: "add_cube", name: "waist", from: [-7, 40, -6], to: [7, 50, 6], parent: "torso" },
      // 12u-thick upper arm seated 3u inside the chest shoulder socket around a centered shoulder pivot.
      { op: "add_group", name: "arm_l", origin: [10, 62, 0], parent: "torso" },
      { op: "add_cube", name: "upper_arm_l", from: [7, 46, -6], to: [19, 66, 6], parent: "arm_l" },
      // 8u-thick forearm telescoped 4u inside upper_arm_l (inset from east=19 to prevent Z-fighting, clear of chest=10).
      { op: "add_group", name: "forearm_l", origin: [14.5, 48, 0], parent: "arm_l" },
      { op: "add_cube", name: "lower_arm_l", from: [10.5, 30, -4.5], to: [18.5, 50, 4.5], parent: "forearm_l" },
      { op: "add_animation", name: "animation.boss.swing", length: 1, loop: "loop" },
      { op: "set_keyframe", animation: "animation.boss.swing", bone: "arm_l", channel: "rotation", time: 0, value: [-45, 0, 0] },
      { op: "set_keyframe", animation: "animation.boss.swing", bone: "forearm_l", channel: "rotation", time: 0, value: [-95, 0, 0] },
    ]);
    expect(violations(boss, "interpenetration")).toEqual([]);
    expect(violations(boss, "z_fighting")).toEqual([]);
    expect(violations(boss, "rig_sanity")).toEqual([]);
    const animGate = runAnimationGates(boss).results.find((r) => r.id === "animated_interpenetration")!;
    expect(animGate.violations).toEqual([]);
  });

  test("broken mirror, bidirectional orphan right, and mismatched group pivot", () => {
    const doc = edit(creatureModel(), [{ op: "update_node", target: "leg_front_l_cube", from: [2.5, 0, -5], to: [4.5, 6, -3] }]);
    expect(violations(doc, "mirror")[0]?.targets).toEqual(["leg_front_l_cube", "leg_front_r_cube"]);

    // Missing right counterpart (left -> right).
    const missingRight = edit(creatureModel(), [{ op: "remove_node", target: "leg_back_r" }]);
    expect(violations(missingRight, "mirror")[0]?.message).toContain("no mirror counterpart");

    // Bidirectional: orphaned right counterpart (right -> left).
    const missingLeft = edit(creatureModel(), [{ op: "remove_node", target: "leg_back_l" }]);
    expect(violations(missingLeft, "mirror")[0]?.message).toContain("no mirror counterpart");

    // Mismatched group pivot (`origin`) even when cube geometry still mirrors!
    const badPivot = edit(creatureModel(), [{ op: "update_node", target: "leg_front_l", origin: [4.5, 6, -4] }]);
    expect(violations(badPivot, "mirror").some((v) => v.message.includes("Group pivot"))).toBe(true);
  });

  test("slivers, but not intentional planes", () => {
    const sliver = edit(creatureModel(), [{ op: "add_cube", name: "whisker", from: [0, 10, -11], to: [0.05, 11, -12], parent: "head" }]);
    expect(violations(sliver, "degenerate").some((v) => v.targets.includes("whisker"))).toBe(true);
    const plane = edit(creatureModel(), [{ op: "add_cube", name: "decal", from: [-1, 9, -11], to: [1, 11, -11], parent: "head" }]);
    expect(violations(plane, "degenerate")).toEqual([]);
    expect(violations(plane, "degenerate", { allowPlanes: false })).toHaveLength(1);
  });

  test("block limits", () => {
    const doc = edit(creatureModel(), [{ op: "add_cube", name: "antenna", from: [0, 12, 0], to: [1, 40, 1], parent: "body" }]);
    expect(violations(doc, "block_limits", { blockLimits: "java_block" }).map((v) => v.targets)).toEqual([["antenna"]]);
    expect(runGeometryGates(doc, {}, ["block_limits"])[0]?.ran).toBe(false);
  });

  test("z_fighting catches inter-group and intra-group coplanar faces with actionable message", () => {
    // Inter-group Z-fighting: armor overlays torso.north at exact z = -6.
    const interGroup = edit(creatureModel(), [
      { op: "add_group", name: "armor", origin: [0, 9, -6], parent: "body" },
      { op: "add_cube", name: "chestplate", from: [-3, 7, -6], to: [3, 11, -5], parent: "armor" },
    ]);
    const zf1 = runGeometryGates(interGroup, {}, ["z_fighting"])[0]!;
    expect(zf1.severity).toBe("error");
    expect(zf1.violations.some((v) => v.message.includes("torso.north") && v.message.includes("chestplate.north"))).toBe(true);

    // Intra-group Z-fighting: two cubes inside the same group share south face at z = 6.
    const intraGroup = edit(creatureModel(), [
      { op: "add_cube", name: "trim", from: [-2, 7, 4], to: [2, 11, 6], parent: "body" },
    ]);
    const zf2 = violations(intraGroup, "z_fighting");
    expect(zf2.some((v) => v.message.includes("torso.south") && v.message.includes("trim.south"))).toBe(true);
  });

  test("uv_texture catches broken links, unassigned faces, OOB, zero-area, stretch, density, transparency, and partial overlaps", () => {
    // 16x16 texture: left half [0..8) opaque blue, right half [8..16) 100% transparent.
    const png = makePngDataUrl(16, 16, (x) => (x < 8 ? [60, 120, 210, 255] : [0, 0, 0, 0]));
    const base = edit(emptyModel("free", "uv-test", false, { width: 16, height: 16 }), [
      { op: "add_texture", name: "atlas", source: png, width: 16, height: 16 },
      {
        op: "add_cube",
        name: "good",
        from: [0, 0, 0],
        to: [4, 4, 4],
        faces: {
          north: { uv: [0, 0, 4, 4], texture: 0 },
          south: { uv: [0, 0, 4, 4], texture: 0 }, // 100% identical island sharing -> MUST be exempt!
          east: { uv: [0, 4, 4, 8], texture: 0 },
          west: { uv: [0, 4, 4, 8], texture: 0 },
          up: { uv: [4, 0, 8, 4], texture: 0 },
          down: { uv: [4, 4, 8, 8], texture: 0 },
        },
      },
    ]);
    expect(violations(base, "uv_texture")).toEqual([]);

    // Broken texture link -> severity error.
    const brokenLink: IBBModel = {
      ...base,
      elements: base.elements.map((el) =>
        el.name === "good" ? { ...el, faces: { ...(el as ICube).faces, north: { uv: [0, 0, 4, 4], texture: 42 } } } : el,
      ),
    };
    const brokenGate = runGeometryGates(brokenLink, {}, ["uv_texture"])[0]!;
    expect(brokenGate.severity).toBe("error");
    expect(brokenGate.violations.some((v) => v.message.includes("missing texture"))).toBe(true);

    // Out-of-bounds UV when wrap_mode != repeat.
    const oob = edit(base, [{ op: "update_node", target: "good", faces: { north: { uv: [0, 0, 20, 4], texture: 0 } } }]);
    expect(violations(oob, "uv_texture").some((v) => v.message.includes("out of bounds"))).toBe(true);

    // Zero-area UV.
    const zeroUv = edit(base, [{ op: "update_node", target: "good", faces: { north: { uv: [2, 2, 2, 4], texture: 0 } } }]);
    expect(violations(zeroUv, "uv_texture").some((v) => v.message.includes("zero-area UV"))).toBe(true);

    // Stretched UV (> 2.0x) and rotation awareness.
    const stretched = edit(base, [{ op: "update_node", target: "good", faces: { north: { uv: [0, 0, 1, 4], texture: 0 } } }]);
    expect(violations(stretched, "uv_texture").some((v) => v.message.includes("stretched"))).toBe(true);

    // 100% transparent UV rectangle (x in [8..12]).
    const transparent = edit(base, [{ op: "update_node", target: "good", faces: { north: { uv: [8, 0, 12, 4], texture: 0 } } }]);
    expect(violations(transparent, "uv_texture").some((v) => v.message.includes("100%-transparent"))).toBe(true);

    // Partial unintentional UV overlap (0.1 < IoU < 0.98): [0,0,4,4] vs [1,0,5,4] -> inter=12, union=20, IoU=0.60.
    const partialOverlap = edit(base, [{ op: "update_node", target: "good", faces: { south: { uv: [1, 0, 5, 4], texture: 0 } } }]);
    expect(violations(partialOverlap, "uv_texture").some((v) => v.message.includes("partially overlap"))).toBe(true);

    // Texel density inconsistency (> 2.5x from median): 4x4 face mapped to 0.5x0.5 UV (0.125 px/u vs 1.0 px/u median = 8x).
    const badDensity = edit(base, [{ op: "update_node", target: "good", faces: { north: { uv: [0, 0, 0.5, 0.5], texture: 0 } } }]);
    expect(violations(badDensity, "uv_texture").some((v) => v.message.includes("texel density"))).toBe(true);

    // Unassigned face when model has textures.
    const unassigned: IBBModel = {
      ...base,
      elements: base.elements.map((el) =>
        el.name === "good" ? { ...el, faces: { ...(el as ICube).faces, north: { uv: [0, 0, 4, 4] } } } : el,
      ),
    };
    expect(violations(unassigned, "uv_texture").some((v) => v.message.includes("without a texture"))).toBe(true);
  });

  test("rig_sanity catches empty groups, off-bounds pivots, and detached child pivots", () => {
    const withEmpty = edit(creatureModel(), [{ op: "add_group", name: "unused_bone", origin: [0, 0, 0], parent: "body" }]);
    expect(violations(withEmpty, "rig_sanity").some((v) => v.message.includes("empty"))).toBe(true);

    // Pivot far outside own geometry bounds (> max(4, 0.5 * diag)).
    const farPivot = edit(creatureModel(), [{ op: "update_node", target: "head", origin: [0, 30, -6] }]);
    expect(violations(farPivot, "rig_sanity").some((v) => v.message.includes("outside its geometry bounds"))).toBe(true);

    // Child group touching parent at rest, pivot at bottom of leg (y=0) is 6u away from torso (y=6..12) > 2.5u.
    const badJoint = edit(creatureModel(), [{ op: "update_node", target: "leg_front_l", origin: [3, 0, -4] }]);
    expect(violations(badJoint, "rig_sanity").some((v) => v.message.includes("from parent geometry"))).toBe(true);
  });

  test("a cyclic outliner is reported instead of overflowing the stack", () => {
    const base = creatureModel();
    const body = base.outliner[0];
    if (typeof body === "string" || !body) throw new Error("fixture root is not a group");
    const cyclic: IBBModel = { ...base, outliner: [{ ...body, children: [...body.children, { uuid: body.uuid, children: [] }] }] };
    const found = violations(cyclic, "outliner");
    expect(found.map((violation) => violation.targets)).toEqual([["body"]]);
    expect(runAnimationGates(cyclic).results.length).toBeGreaterThan(0);
  });

  test("outliner problems", () => {
    const base = creatureModel();
    const dangling: IBBModel = { ...base, outliner: [...base.outliner, "ghost"] };
    expect(violations(dangling, "outliner")).toHaveLength(1);
    const unlisted: IBBModel = { ...base, outliner: base.outliner.filter((node) => typeof node !== "string") };
    const withLoose = edit(base, [{ op: "add_cube", name: "loose", from: [0, 0, 0], to: [1, 1, 1] }]);
    expect(violations({ ...withLoose, outliner: unlisted.outliner }, "unlisted_nodes")[0]?.targets).toEqual(["loose"]);
  });
});

describe("differential self-test", () => {
  test("every gate discriminates on the creature, or says why it cannot", () => {
    const results = selfTestGeometryGates(creatureModel(), { blockLimits: "bedrock_block" }, GEOMETRY_GATE_IDS);
    const summary = Object.fromEntries(results.map((result) => [result.gate, result.discriminates]));
    expect(summary).toEqual({
      outliner: true,
      unlisted_nodes: true,
      degenerate: true,
      block_limits: true,
      floating: true,
      interpenetration: true,
      mirror: true,
      z_fighting: true,
      uv_texture: true,
      rig_sanity: true,
    });
  });

  test("interpenetration injector works cleanly with materialKey: texture", () => {
    const png = makePngDataUrl(8, 8, () => [128, 128, 128, 255]);
    const doc = edit(creatureModel(), [
      { op: "add_texture", name: "skin", source: png, width: 8, height: 8 },
      { op: "add_texture", name: "fur", source: png, width: 8, height: 8 },
      { op: "update_node", target: "torso", faces: { north: { texture: 0 }, south: { texture: 0 }, east: { texture: 0 }, west: { texture: 0 }, up: { texture: 0 }, down: { texture: 0 } } },
      { op: "update_node", target: "skull", faces: { north: { texture: 1 }, south: { texture: 1 }, east: { texture: 1 }, west: { texture: 1 }, up: { texture: 1 }, down: { texture: 1 } } },
    ]);
    const [result] = selfTestGeometryGates(doc, { materialKey: "texture" }, ["interpenetration"]);
    expect(result?.discriminates).toBe(true);
  });

  test("reports impossible injections instead of a false pass", () => {
    const lonely = edit(creatureModel(), [{ op: "remove_node", target: "body" }, { op: "add_cube", name: "only", from: [0, 0, 0], to: [4, 4, 4] }]);
    const [interpenetration] = selfTestGeometryGates(lonely, {}, ["interpenetration"]);
    expect(interpenetration?.discriminates).toBeNull();
    expect(interpenetration?.impossible).toContain("different groups");
  });

  test("z_fighting injector skips invisible anchor cubes whose faces all have texture: null", () => {
    const doc = edit(emptyModel("bedrock", "anchor_first", false, { width: 16, height: 16 }), [
      {
        op: "add_cube",
        name: "hidden_anchor",
        from: [-4, 0, -2],
        to: [4, 4, 2],
        faces: {
          north: { texture: null },
          south: { texture: null },
          east: { texture: null },
          west: { texture: null },
          up: { texture: null },
          down: { texture: null },
        },
      },
      { op: "add_cube", name: "visible_torso", from: [-4, 4, -2], to: [4, 16, 2] },
    ]);
    const [result] = selfTestGeometryGates(doc, {}, ["z_fighting"]);
    expect(result?.discriminates).toBe(true);
    expect(result?.injected).toContain("visible_torso");
  });
});

describe("animation gates", () => {
  test("a clean walk passes", () => {
    const report = runAnimationGates(creatureModel(true));
    expect(report.checked).toEqual(["animation.creature.walk"]);
    expect(report.results.flatMap((result) => result.violations)).toEqual([]);
    expect(report.results.find((result) => result.id === "detachment")?.ran).toBe(true);
    expect(report.results.find((result) => result.id === "loop_continuity")?.ran).toBe(true);
    expect(report.results.find((result) => result.id === "animated_interpenetration")?.ran).toBe(true);
  });

  test("ground sink and detachment are caught with the offending time", () => {
    const doc = edit(creatureModel(true), [
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "position", time: 0, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "position", time: 0.5, value: [0, -3, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "position", time: 1, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "leg_back_l", channel: "position", time: 0.25, value: [0, -4, 0] },
    ]);
    const report = runAnimationGates(doc);
    const byId = Object.fromEntries(report.results.map((result) => [result.id, result.violations]));
    expect(byId.ground_sink?.[0]?.message).toContain("at 0.5s");
    expect(byId.detachment?.some((violation) => violation.targets[0] === "leg_back_l")).toBe(true);
  });

  test("loop_continuity catches start/end mismatches in rotation, position, and scale", () => {
    const doc = edit(creatureModel(true), [
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "rotation", time: 0, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "rotation", time: 1, value: [15, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "position", time: 0, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "position", time: 1, value: [0, 0.5, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "scale", time: 0, value: [1, 1, 1] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "body", channel: "scale", time: 1, value: [1.1, 1, 1] },
    ]);
    const loopGate = runAnimationGates(doc).results.find((r) => r.id === "loop_continuity")!;
    expect(loopGate.violations).toHaveLength(3);
    expect(loopGate.violations.some((v) => v.message.includes("rotation jumps"))).toBe(true);
    expect(loopGate.violations.some((v) => v.message.includes("position jumps"))).toBe(true);
    expect(loopGate.violations.some((v) => v.message.includes("scale jumps"))).toBe(true);
  });

  test("animated_interpenetration catches deep new inter-group collision during playback", () => {
    // Push head backward into torso at t = 0.5 by +3u on Z.
    const doc = edit(creatureModel(true), [
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "position", time: 0, value: [0, 0, 0] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "position", time: 0.5, value: [0, 0, 3] },
      { op: "set_keyframe", animation: "animation.creature.walk", bone: "head", channel: "position", time: 1, value: [0, 0, 0] },
    ]);
    const gate = runAnimationGates(doc).results.find((r) => r.id === "animated_interpenetration")!;
    expect(gate.violations.some((v) => v.targets.toSorted().join(",") === "skull,torso")).toBe(true);
  });

  test("animated_interpenetration allows natural 90-degree direct parent-child elbow and knee bends around joint pivots", () => {
    const doc = edit(emptyModel("bedrock", "bandit_rig", false, { width: 64, height: 64 }), [
      { op: "add_group", name: "body", origin: [0, 12, 0] },
      { op: "add_cube", name: "torso", from: [-4, 12, -2], to: [4, 24, 2], parent: "body" },
      { op: "add_group", name: "arm_l", origin: [4, 22, 0], parent: "body" },
      { op: "add_cube", name: "upper_arm_l", from: [4, 18, -2], to: [8, 24, 2], parent: "arm_l" },
      { op: "add_cube", name: "sleeve_l", from: [4, 18, -2], to: [8, 24, 2], inflate: 0.35, parent: "arm_l" },
      { op: "add_group", name: "forearm_l", origin: [6, 18, 0], parent: "arm_l" },
      { op: "add_cube", name: "lower_arm_l", from: [4, 12, -2], to: [8, 18, 2], parent: "forearm_l" },
      { op: "add_cube", name: "cuff_l", from: [4, 12, -2], to: [8, 18, 2], inflate: 0.35, parent: "forearm_l" },
      { op: "add_group", name: "leg_l", origin: [2, 12, 0], parent: "body" },
      { op: "add_cube", name: "thigh_l", from: [0, 6, -2], to: [4, 12, 2], parent: "leg_l" },
      { op: "add_group", name: "shin_l", origin: [2, 6, 0], parent: "leg_l" },
      { op: "add_cube", name: "calf_l", from: [0, 0, -2], to: [4, 6, 2], parent: "shin_l" },
      { op: "add_animation", name: "animation.bandit.sit", length: 1, loop: "loop" },
      // Natural 85° hip flexion, 85° knee bend, and 90° elbow bend around clean joint pivots.
      { op: "set_keyframe", animation: "animation.bandit.sit", bone: "leg_l", channel: "rotation", time: 0, value: [-85, 0, 0] },
      { op: "set_keyframe", animation: "animation.bandit.sit", bone: "shin_l", channel: "rotation", time: 0, value: [85, 0, 0] },
      { op: "set_keyframe", animation: "animation.bandit.sit", bone: "forearm_l", channel: "rotation", time: 0, value: [-90, 0, 0] },
    ]);
    const gate = runAnimationGates(doc).results.find((r) => r.id === "animated_interpenetration")!;
    expect(gate.violations).toEqual([]);

    // Swinging arm_l 90° sideways directly through torso MUST still be caught (> 2.2u penetration).
    const badSwing = edit(doc, [
      { op: "set_keyframe", animation: "animation.bandit.sit", bone: "arm_l", channel: "rotation", time: 0.5, value: [0, 0, -90] },
    ]);
    const badGate = runAnimationGates(badSwing).results.find((r) => r.id === "animated_interpenetration")!;
    expect(badGate.violations.length).toBeGreaterThan(0);
  });

  test("Molang-driven animation is evaluated by animation gates", () => {
    const doc = edit(creatureModel(), [
      { op: "add_animation", name: "animation.creature.bob", length: 1, loop: "loop" },
      { op: "set_keyframe", animation: "animation.creature.bob", bone: "body", channel: "position", time: 0, value: ["0", "-math.sin(q.anim_time * 180) * 3", "0"] },
    ]);
    const report = runAnimationGates(doc);
    expect(report.sampling.skippedChannels).toEqual([]);
    const sink = report.results.find((r) => r.id === "ground_sink")!;
    expect(sink.violations).toHaveLength(1);
    expect(sink.violations[0]?.message).toContain("at 0.5s");
  });

  test("keyframes for missing bones and outside the clip are reported", () => {
    const doc = creatureModel(true);
    const [animation] = doc.animations ?? [];
    if (!animation) throw new Error("fixture has no animation");
    const broken: IBBModel = {
      ...doc,
      animations: [{ ...animation, length: 0.75, animators: { ...animation.animators, ghost: { name: "ghost", type: "bone", keyframes: [] } } }],
    };
    const byId = Object.fromEntries(runAnimationGates(broken).results.map((result) => [result.id, result.violations.length]));
    expect(byId.animated_bones_exist).toBe(1);
    expect(byId.keyframe_timing).toBe(4);
  });
});
