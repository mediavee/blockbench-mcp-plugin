import { describe, expect, test } from "bun:test";
import { compileMolang, evaluateCompiledMolang, evaluateMolang } from "./molang-eval";

describe("headless/document/molang-eval", () => {
  test("evaluates plain numbers and trig in degrees", () => {
    expect(evaluateMolang(42)).toBe(42);
    expect(evaluateMolang("12.5f")).toBe(12.5);
    expect(evaluateMolang("math.sin(90)")).toBeCloseTo(1, 6);
    expect(evaluateMolang("math.cos(180)")).toBeCloseTo(-1, 6);
    expect(evaluateMolang("math.sin(q.anim_time * 360) * 15", { animTime: 0.25 })).toBeCloseTo(15, 6);
    expect(evaluateMolang("math.sin(query.anim_time * 180)", { animTime: 0.5 })).toBeCloseTo(1, 6);
  });

  test("supports multi-statement temp/var assignments, ternary, and return", () => {
    const program = compileMolang("t.a = math.sin(q.anim_time * 90); t.b = t.a > 0 ? t.a * 10 : -5; return t.b + v.offset;");
    expect(evaluateCompiledMolang(program, { animTime: 1, variables: { offset: 2 } })).toBeCloseTo(12, 6);
    expect(evaluateCompiledMolang(program, { animTime: 3, variables: { offset: 2 } })).toBeCloseTo(-3, 6);
  });

  test("supports clamp, lerp, lerprotate, hermite_blend, and comparisons", () => {
    expect(evaluateMolang("math.clamp(25, -10, 10)")).toBe(10);
    expect(evaluateMolang("math.lerp(10, 20, 0.25)")).toBeCloseTo(12.5, 6);
    expect(evaluateMolang("math.lerprotate(350, 10, 0.5)")).toBeCloseTo(0, 6);
    expect(evaluateMolang("math.hermite_blend(0.5)")).toBeCloseTo(0.5, 6);
    expect(evaluateMolang("(q.anim_time >= 0.5 && q.anim_time <= 1.0) ? 1 : 0", { animTime: 0.75 })).toBe(1);
  });

  test("returns undefined safely for unsupported syntax or unknown functions", () => {
    expect(evaluateMolang("unknown.func(1)")).toBeUndefined();
    expect(evaluateMolang("1 + * 2")).toBeUndefined();
    expect(evaluateMolang("1 / 0")).toBe(0);
    expect(evaluateMolang("1 + ".repeat(3000))).toBeUndefined();
  });

  test("null-coalescing ?? preserves defined zero values and falls back only when undefined", () => {
    expect(evaluateMolang("v.amount = 0; return v.amount ?? 5;")).toBe(0);
    expect(evaluateMolang("return v.missing ?? 5;")).toBe(5);
    expect(evaluateMolang("t.flag = 0; return t.flag ?? 7;")).toBe(0);
    expect(evaluateMolang("return t.unset ?? 7;")).toBe(7);
  });
});
