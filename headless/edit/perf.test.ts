import { expect, test } from "bun:test";
import { emptyModel } from "../tools/edit";
import { applyOperations, operationSchema } from "./operations";

test("edits 2,000 cubes with a 500-operation batch in under 35 ms", () => {
  const cube = { op: "add_cube", from: [0, 0, 0], to: [1, 1, 1] };
  const doc = applyOperations(
    emptyModel("free", "", false, { width: 16, height: 16 }),
    operationSchema.array().parse(Array.from({ length: 2_000 }, (_, i) => ({ ...cube, name: `cube_${i}` }))),
  ).doc;
  const operations = operationSchema.array().parse(Array.from({ length: 250 }, (_, i) => [
    { op: "update_node", target: `cube_${i}`, to: [2, 2, 2] },
    { ...cube, name: `added_${i}` },
  ]).flat());

  applyOperations(doc, operations);
  const durations = Array.from({ length: 5 }, () => {
    const started = performance.now();
    const result = applyOperations(doc, operations);
    const duration = performance.now() - started;
    expect(result.doc.elements).toHaveLength(2_250);
    expect(result.results).toHaveLength(500);
    return duration;
  }).sort((a, b) => a - b);
  console.info(`500 edits / 2,000 cubes, median ${durations[2].toFixed(2)} ms`);
  expect(durations[2]).toBeLessThan(35);
});
