import { describe, expect, test } from "bun:test";

import {
  compositeGrid,
  createCanvas,
  downsampleBox,
  drawLine,
  drawText,
  formatViewLabel,
  measureText,
  optimalGridColumns,
  type ICompositeTile,
} from "./composite";
import { decodePng, encodePng } from "./png";

function solidTile(label: string, width: number, height: number, r: number, g: number, b: number): ICompositeTile {
  const canvas = createCanvas(width, height, [r, g, b, 255]);
  return { label, width, height, data: canvas.data };
}

describe("composite grid & bitmap font", () => {
  test("optimalGridColumns chooses compact grids", () => {
    expect(optimalGridColumns(1)).toBe(1);
    expect(optimalGridColumns(2)).toBe(2);
    expect(optimalGridColumns(3)).toBe(3);
    expect(optimalGridColumns(4)).toBe(2);
    expect(optimalGridColumns(6)).toBe(3);
    expect(optimalGridColumns(8)).toBe(4);
    expect(optimalGridColumns(9)).toBe(3);
    expect(optimalGridColumns(12)).toBe(4);
    expect(optimalGridColumns(6, 2)).toBe(2);
  });

  test("bitmap font renders visible pixels and scales cleanly", () => {
    const canvas = createCanvas(120, 30, [0, 0, 0, 255]);
    drawText(canvas, "FRONT 3/4 T=0.25S", 4, 4, [255, 255, 255, 255], 1);
    let lit = 0;
    for (let i = 0; i < canvas.data.length; i += 4) {
      if (canvas.data[i] === 255) lit++;
    }
    expect(lit).toBeGreaterThan(80);
    expect(measureText("AB", 1)).toEqual({ width: 11, height: 7 });
    expect(measureText("AB", 2)).toEqual({ width: 22, height: 14 });
  });

  test("drawLine draws diagonal line from start to end", () => {
    const canvas = createCanvas(16, 16, [0, 0, 0, 255]);
    drawLine(canvas, 2, 2, 12, 12, [255, 0, 128, 255]);
    expect(canvas.data[(2 * 16 + 2) * 4]).toBe(255);
    expect(canvas.data[(7 * 16 + 7) * 4]).toBe(255);
    expect(canvas.data[(12 * 16 + 12) * 4]).toBe(255);
  });

  test("downsampleBox averages colors accurately", () => {
    const src = createCanvas(4, 4, [0, 0, 0, 255]);
    // Half red, half blue -> average should be ~(128, 0, 128, 255)
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const i = (y * 4 + x) * 4;
        src.data[i] = x < 2 ? 200 : 0;
        src.data[i + 2] = x < 2 ? 0 : 100;
      }
    }
    const down = downsampleBox(src, 1, 1);
    expect(down.width).toBe(1);
    expect(down.height).toBe(1);
    expect(down.data[0]).toBe(100);
    expect(down.data[2]).toBe(50);
    expect(down.data[3]).toBe(255);
  });

  test("compositeGrid stitches 6 views into 3x2 with icon scales and footer and round-trips via PNG", () => {
    const tiles = [
      solidTile(formatViewLabel("front"), 128, 128, 200, 40, 40),
      solidTile(formatViewLabel("right"), 128, 128, 40, 200, 40),
      solidTile(formatViewLabel("back"), 128, 128, 40, 40, 200),
      solidTile(formatViewLabel("left"), 128, 128, 200, 200, 40),
      solidTile(formatViewLabel("three-quarter"), 128, 128, 40, 200, 200),
      solidTile(formatViewLabel("top"), 128, 128, 200, 40, 200),
    ];
    const sheet = compositeGrid(tiles, {
      iconScales: true,
      footer: "creature | 8x13x17u | game | beauty",
    });
    expect(sheet.width).toBeGreaterThan(3 * 128);
    expect(sheet.height).toBeGreaterThan(2 * 128 + 80 + 20);
    // Verify PNG encoding produces valid RGB24 PNG (colorType 2) because composite is opaque.
    const png = encodePng(sheet.data, sheet.width, sheet.height);
    expect(png[25]).toBe(2); // IHDR colorType === 2 (RGB24)
    const decoded = decodePng(png);
    expect(decoded.width).toBe(sheet.width);
    expect(decoded.height).toBe(sheet.height);
  });
});
