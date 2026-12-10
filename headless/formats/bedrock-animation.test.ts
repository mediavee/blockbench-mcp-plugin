import { describe, expect, test } from "bun:test";
import type { IAnimation, IBBModel, IKeyframe } from "../document/schema";
import { creatureModel } from "../test-fixtures";
import { compileBedrockAnimations } from "./bedrock-animation";

const keyframe = (
  uuid: string,
  time: number,
  channel: string,
  values: [string | number, string | number, string | number],
  interpolation = "linear",
): IKeyframe => ({
  uuid,
  time,
  channel,
  interpolation,
  data_points: [{ x: values[0], y: values[1], z: values[2] }],
});

interface ICompiledAnimation {
  loop?: string;
  animation_length?: number;
  bones?: Record<string, Record<string, unknown>>;
}

describe("compileBedrockAnimations (port of Blockbench's Bedrock animation codec)", () => {
  test("mirrors coordinates and preserves loop, length, Molang, and step keyframes", () => {
    const model = creatureModel(true);
    const group = model.groups.find((entry) => entry.name === "body");
    const animation = model.animations?.[0];
    expect(group).toBeDefined();
    expect(animation).toBeDefined();
    if (!group || !animation) return;

    const customized: IAnimation = {
      ...animation,
      loop: "hold",
      snapping: 4,
      animators: {
        [group.uuid]: {
          name: group.name,
          type: "bone",
          keyframes: [
            keyframe("rotation", 0, "rotation", ["12.5", "math.sin(q.anim_time)", 5]),
            keyframe("position-start", 0, "position", [1, 2, 3], "step"),
            keyframe("position-end", 0.5, "position", ["math.sin(q.anim_time)", 0, 0]),
            keyframe("scale-catmullrom", 0.26, "scale", [1, 2, 3], "catmullrom"),
            keyframe("scale", 0.75, "scale", [1, 2, 3]),
          ],
        },
      },
    };
    const doc: IBBModel = { ...model, animations: [customized] };
    const { animation: exported } = compileBedrockAnimations(doc);
    expect(exported.format_version).toBe("1.8.0");
    const body = (exported.animations as Record<string, ICompiledAnimation>)[customized.name];
    const bodyBones = body?.bones?.body;
    expect(body).toMatchObject({ loop: "hold_on_last_frame", animation_length: 1 });
    expect(bodyBones?.rotation).toMatchObject({ "0.0": ["-12.5", "-math.sin(q.anim_time)", 5] });
    expect(bodyBones?.position).toMatchObject({
      "0.0": [-1, 2, 3],
      "0.5": { pre: [-1, 2, 3], post: ["-math.sin(q.anim_time)", 0, 0] },
    });
    expect(bodyBones?.scale).toMatchObject({
      "0.25": { pre: [1, 2, 3], post: [1, 2, 3], lerp_mode: "catmullrom" },
      "0.75": [1, 2, 3],
    });
  });

  test("exports particle, sound, and timeline effects in the Bedrock 1.8 fields", () => {
    const doc = creatureModel(true);
    const clip = doc.animations![0];
    clip.animators = {
      effects: {
        name: "Effects",
        type: "effect",
        keyframes: [
          { uuid: "p1", time: 0.25, channel: "particle", interpolation: "linear", data_points: [
            { effect: "smoke", locator: "mouth", script: "v.amount = 2", bind_to_actor: false, file: "particles/smoke.json" },
            { effect: "spark", bind_to_actor: true },
          ] },
          { uuid: "p2", time: 1, channel: "particle", interpolation: "linear", data_points: [{ effect: "dust" }] },
          { uuid: "s1", time: 0.25, channel: "sound", interpolation: "linear", data_points: [{ effect: "roar", file: "roar.ogg" }] },
          { uuid: "t1", time: 0.25, channel: "timeline", interpolation: "linear", data_points: [{ script: "v.hit = 1\n/playanimation @s idle\n ; ." }] },
        ],
      },
    };
    const { animation } = compileBedrockAnimations(doc);
    expect((animation.animations as Record<string, unknown>)[clip.name]).toMatchObject({
      particle_effects: {
        "0.25": [{ effect: "smoke", locator: "mouth", pre_effect_script: "v.amount = 2;", bind_to_actor: false }, { effect: "spark" }],
        "1.0": { effect: "dust" },
      },
      sound_effects: { "0.25": { effect: "roar" } },
      timeline: { "0.25": ["v.hit = 1;", "/playanimation @s idle"] },
    });
  });

  test("keeps authored times when snapping or four-decimal rounding would overwrite keys", () => {
    const doc = creatureModel(true);
    const clip = doc.animations![0];
    clip.snapping = 4;
    const [group] = doc.groups;
    clip.animators = {
      [group.uuid]: { name: group.name, type: "bone", keyframes: [
        keyframe("a", 0.241, "scale", [1, 1, 1]),
        keyframe("b", 0.249, "scale", [2, 2, 2]),
        keyframe("c", 0.24901, "scale", [3, 3, 3]),
        keyframe("d", 0.51, "scale", [4, 4, 4]),
      ] },
    };
    const { animation } = compileBedrockAnimations(doc);
    const clips = animation.animations as Record<string, ICompiledAnimation>;
    expect(clips[clip.name].bones?.[group.name]?.scale).toEqual({
      "0.241": [1, 1, 1],
      "0.249": [2, 2, 2],
      "0.24901": [3, 3, 3],
      "0.5": [4, 4, 4],
    });
  });

  test.each([8, undefined])("bakes the true curve using both time and value handles at snapping %s", (snapping) => {
    const doc = creatureModel(true);
    const clip = doc.animations![0];
    clip.snapping = snapping;
    const [group] = doc.groups;
    clip.animators = {
      [group.uuid]: { name: group.name, type: "bone", keyframes: [
        { ...keyframe("a", 0, "rotation", [0, 0, 0], "bezier"),
          bezier_right_time: [0, 1 / 3, 0], bezier_right_value: [8, 8, 8] },
        { ...keyframe("b", 1, "rotation", [0, 0, 0], "bezier"),
          bezier_left_time: [-1, -1 / 3, -1], bezier_left_value: [4, 4, 4] },
      ] },
    };
    const { animation } = compileBedrockAnimations(doc);
    const clips = animation.animations as Record<string, ICompiledAnimation>;
    const values = clips[clip.name].bones?.[group.name]?.rotation as Record<string, number[]>;
    expect(Object.keys(values)).toHaveLength((snapping ?? 24) + 1);
    // X and Z have time = t³, while Y has time = t.
    const [x, y, z] = values["0.125"];
    expect(x).toBeCloseTo(-4.5, 6);
    expect(y).toBeCloseTo(-2.4609375, 6);
    expect(z).toBeCloseTo(4.5, 6);
  });

  test("retains a step leading into a Bezier keyframe", () => {
    const doc = creatureModel(true);
    const clip = doc.animations![0];
    clip.snapping = 4;
    const [group] = doc.groups;
    clip.animators = {
      [group.uuid]: { name: group.name, type: "bone", keyframes: [
        keyframe("a", 0, "position", [1, 2, 3], "step"),
        keyframe("b", 0.5, "position", [4, 5, 6], "bezier"),
        keyframe("c", 1, "position", [7, 8, 9]),
      ] },
    };
    const clips = compileBedrockAnimations(doc).animation.animations as Record<string, ICompiledAnimation>;
    const values = clips[clip.name].bones?.[group.name]?.position as Record<string, unknown>;
    expect(values["0.25"]).toBeUndefined();
    expect(values["0.5"]).toEqual({ pre: [-1, 2, 3], post: [-4, 5, 6] });
    expect(values["0.75"]).toBeDefined();
  });

  test("selects by UUID and reports unknown animation references", () => {
    const doc = creatureModel(true);
    const animation = doc.animations?.[0];
    expect(animation).toBeDefined();
    if (!animation) return;
    const { animation: exported, names } = compileBedrockAnimations(doc, { animations: [animation.uuid] });
    expect(names).toEqual([animation.name]);
    expect(Object.keys(exported.animations as Record<string, unknown>)).toEqual([animation.name]);
    expect(compileBedrockAnimations(doc, { animations: [animation.name] }).names).toEqual([animation.name]);
    expect(() => compileBedrockAnimations(doc, { animations: ["missing"] })).toThrow('No animation named or identified "missing".');
    expect(JSON.stringify(compileBedrockAnimations(doc).animation)).toBe(JSON.stringify(compileBedrockAnimations(doc).animation));
  });
});
