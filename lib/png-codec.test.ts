import { describe, expect, test } from "bun:test";
import { decodePng, encodePng, flipRows } from "./png-codec";

describe("lib/png-codec", () => {
  test("round-trips RGBA with transparency and preserves exact pixels", () => {
    const w = 16;
    const h = 16;
    const rgba = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4;
        rgba[o] = (x * 17) & 0xff;
        rgba[o + 1] = (y * 19) & 0xff;
        rgba[o + 2] = ((x + y) * 13) & 0xff;
        rgba[o + 3] = x === 0 ? 0 : x === 1 ? 128 : 255;
      }
    }
    const png = encodePng(rgba, w, h);
    expect(png[25]).toBe(6); // RGBA color type
    const decoded = decodePng(png);
    expect(decoded.width).toBe(w);
    expect(decoded.height).toBe(h);
    expect(decoded.data).toEqual(rgba);
  });

  test("encodes fully opaque frames as RGB24 and round-trips to RGBA8", () => {
    const w = 32;
    const h = 24;
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = (i * 7) & 0xff;
      rgba[i * 4 + 1] = (i * 11) & 0xff;
      rgba[i * 4 + 2] = (i * 23) & 0xff;
      rgba[i * 4 + 3] = 255;
    }
    const png = encodePng(rgba, w, h);
    expect(png[25]).toBe(2); // RGB24 color type
    const decoded = decodePng(png);
    expect(decoded.data).toEqual(rgba);
  });

  test("decodes and encodes 512x512 quickly", () => {
    const w = 512;
    const h = 512;
    const rgba = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4;
        rgba[o] = (x >> 1) & 0xff;
        rgba[o + 1] = (y >> 1) & 0xff;
        rgba[o + 2] = 64;
        rgba[o + 3] = 255;
      }
    }
    const t0 = performance.now();
    const png = encodePng(rgba, w, h);
    const encMs = performance.now() - t0;
    const t1 = performance.now();
    const decoded = decodePng(png);
    const decMs = performance.now() - t1;
    expect(decoded.data[0]).toBe(rgba[0]);
    expect(decoded.data[rgba.length - 1]).toBe(255);
    expect(encMs).toBeLessThan(150);
    expect(decMs).toBeLessThan(150);
  });

  test("flipRows flips vertical order cleanly", () => {
    const img = { width: 1, height: 2, data: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]) };
    expect(flipRows(img)).toEqual(new Uint8Array([5, 6, 7, 8, 1, 2, 3, 4]));
  });

  test("rejects oversized PNG dimensions before decompressing", () => {
    const valid = Buffer.from(encodePng(new Uint8Array([255, 0, 0, 255]), 1, 1));
    // Overwrite IHDR width/height (offset 16..24) with 20000x20000.
    valid.writeUInt32BE(20_000, 16);
    valid.writeUInt32BE(20_000, 20);
    expect(() => decodePng(valid)).toThrow("exceed decoder safety limit");
  });
});
