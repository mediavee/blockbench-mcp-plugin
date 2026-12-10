/**
 * Fast, zero-dependency PNG codec on `node:zlib` for headless Node/Bun tools.
 *
 * Decoding covers everything Blockbench writes: non-interlaced grayscale,
 * gray+alpha, RGB, RGBA and palette images at 1-16 bits, with `tRNS`
 * transparency. Encoding supports RGB24 (opaque) and RGBA32 with Sub scanline
 * filtering and native `zlib.crc32` when available.
 *
 * @module
 */

import * as zlib from "node:zlib";

const SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Decoded pixels: tightly packed RGBA8, top row first. */
export interface IRgbaImage {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Options for {@link encodePng}. */
export interface IEncodePngOptions {
  /** zlib compression level 0..9 (default 3: fast and compact). */
  level?: number;
  /** When true, inspect alpha and drop the alpha channel (RGB24) if every pixel is opaque (default true). */
  stripOpaqueAlpha?: boolean;
  /** PNG scanline filter: 0 = None, 1 = Sub (default 1). */
  filter?: 0 | 1;
}

/** Samples per pixel for each PNG color type. */
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  return c >>> 0;
});

const nativeCrc32: ((data: Uint8Array) => number) | undefined =
  typeof (zlib as { crc32?: unknown }).crc32 === "function"
    ? (zlib as unknown as { crc32(data: Uint8Array): number }).crc32
    : undefined;

function crc32(bytes: Uint8Array): number {
  if (nativeCrc32 !== undefined) return nativeCrc32(bytes) >>> 0;
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** Reverses PNG scanline filtering in place of per-byte closures/arrays. */
function unfilter(raw: Uint8Array, height: number, bpp: number, rowBytes: number): Uint8Array {
  const out = new Uint8Array(rowBytes * height);
  const stride = rowBytes + 1;

  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    const filter = raw[rowStart]!;
    const src = rowStart + 1;
    const dst = y * rowBytes;

    switch (filter) {
      case 0: {
        out.set(raw.subarray(src, src + rowBytes), dst);
        break;
      }
      case 1: {
        for (let x = 0; x < bpp && x < rowBytes; x++) {
          out[dst + x] = raw[src + x]!;
        }
        for (let x = bpp; x < rowBytes; x++) {
          out[dst + x] = (raw[src + x]! + out[dst + x - bpp]!) & 0xff;
        }
        break;
      }
      case 2: {
        if (y === 0) {
          out.set(raw.subarray(src, src + rowBytes), dst);
        } else {
          const prev = dst - rowBytes;
          for (let x = 0; x < rowBytes; x++) {
            out[dst + x] = (raw[src + x]! + out[prev + x]!) & 0xff;
          }
        }
        break;
      }
      case 3: {
        const prev = dst - rowBytes;
        for (let x = 0; x < rowBytes; x++) {
          const left = x >= bpp ? out[dst + x - bpp]! : 0;
          const up = y > 0 ? out[prev + x]! : 0;
          out[dst + x] = (raw[src + x]! + ((left + up) >>> 1)) & 0xff;
        }
        break;
      }
      case 4: {
        const prev = dst - rowBytes;
        for (let x = 0; x < rowBytes; x++) {
          const a = x >= bpp ? out[dst + x - bpp]! : 0;
          const b = y > 0 ? out[prev + x]! : 0;
          const c = y > 0 && x >= bpp ? out[prev + x - bpp]! : 0;
          const p = a + b - c;
          const pa = p >= a ? p - a : a - p;
          const pb = p >= b ? p - b : b - p;
          const pc = p >= c ? p - c : c - p;
          const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
          out[dst + x] = (raw[src + x]! + pred) & 0xff;
        }
        break;
      }
      default:
        throw new Error(`PNG has an invalid filter type ${filter}`);
    }
  }
  return out;
}

/** Reads sample `index` of a scanline; 16-bit keeps high byte and sub-byte depths scale to 0-255 unless `raw`. */
function readSample(row: Uint8Array, index: number, depth: number, raw: boolean): number {
  if (depth === 8) return row[index]!;
  if (depth === 16) return row[index * 2]!;
  const perByte = 8 / depth;
  const shift = 8 - depth * ((index % perByte) + 1);
  const value = (row[Math.floor(index / perByte)]! >> shift) & ((1 << depth) - 1);
  return raw ? value : Math.round((value * 255) / ((1 << depth) - 1));
}

/**
 * Decodes a PNG to tightly packed RGBA8.
 *
 * @throws Error for non-PNG data, interlaced images and truncated files.
 */
export function decodePng(bytes: Uint8Array): IRgbaImage {
  const buffer = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buffer.length < 8 || !buffer.subarray(0, 8).equals(SIGNATURE)) {
    throw new Error("Texture is not a PNG (only PNG textures can be rendered)");
  }

  let header: Buffer | undefined;
  let palette: Buffer | undefined;
  let trns: Buffer | undefined;
  const idatChunks: Buffer[] = [];

  for (let offset = 8; offset + 8 <= buffer.length; ) {
    const length = buffer.readUInt32BE(offset);
    if (offset + 12 + length > buffer.length) throw new Error("PNG is truncated");
    const type = buffer.toString("latin1", offset + 4, offset + 8);
    const data = buffer.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") header = data;
    else if (type === "IDAT") idatChunks.push(data);
    else if (type === "PLTE") palette = data;
    else if (type === "tRNS") trns = data;
    else if (type === "IEND") break;
    offset += 12 + length;
  }

  if (header === undefined || header.length < 13) throw new Error("PNG has no IHDR chunk");
  const width = header.readUInt32BE(0);
  const height = header.readUInt32BE(4);
  const depth = header[8]!;
  const colorType = header[9]!;
  if (width === 0 || height === 0) throw new Error("PNG dimensions must be positive");
  if (width > 16_384 || height > 16_384 || width * height > 67_108_864) {
    throw new Error(`PNG dimensions ${width}x${height} exceed decoder safety limit`);
  }
  if (header[12] !== 0) throw new Error("Interlaced PNG textures are not supported; re-save the texture without interlacing");
  const channels = CHANNELS[colorType];
  if (channels === undefined || ![1, 2, 4, 8, 16].includes(depth)) {
    throw new Error(`Unsupported PNG format (color type ${colorType}, ${depth}-bit)`);
  }

  const bitsPerPixel = channels * depth;
  const rowBytes = Math.ceil((width * bitsPerPixel) / 8);
  const expectedRawBytes = (rowBytes + 1) * height;
  const idatBytes = idatChunks.reduce((sum, chunk) => sum + chunk.length, 0);
  if (idatBytes > 64 * 1024 * 1024) throw new Error("PNG IDAT payload exceeds decoder safety limit");

  const compressed = idatChunks.length === 1 ? idatChunks[0]! : Buffer.concat(idatChunks, idatBytes);
  const raw = zlib.inflateSync(compressed, { maxOutputLength: expectedRawBytes });
  if (raw.length < expectedRawBytes) throw new Error("PNG pixel data is truncated");
  const pixels = unfilter(raw, height, Math.max(1, bitsPerPixel >> 3), rowBytes);

  // Zero-copy fast path for 8-bit RGBA (by far the most common Blockbench texture format).
  if (colorType === 6 && depth === 8) {
    return { width, height, data: pixels };
  }

  const out = new Uint8Array(width * height * 4);

  // Fast path for 8-bit RGB without tRNS transparency key.
  if (colorType === 2 && depth === 8 && trns === undefined) {
    let src = 0;
    let dst = 0;
    const total = width * height;
    for (let i = 0; i < total; i++) {
      out[dst] = pixels[src]!;
      out[dst + 1] = pixels[src + 1]!;
      out[dst + 2] = pixels[src + 2]!;
      out[dst + 3] = 255;
      src += 3;
      dst += 4;
    }
    return { width, height, data: out };
  }

  // Fast path for 8-bit palette images.
  if (colorType === 3) {
    if (palette === undefined) throw new Error("Palette PNG has no PLTE chunk");
    if (depth === 8) {
      let dst = 0;
      const total = width * height;
      for (let i = 0; i < total; i++) {
        const idx = pixels[i]!;
        const p = idx * 3;
        out[dst] = palette[p] ?? 0;
        out[dst + 1] = palette[p + 1] ?? 0;
        out[dst + 2] = palette[p + 2] ?? 0;
        out[dst + 3] = trns !== undefined && idx < trns.length ? trns[idx]! : 255;
        dst += 4;
      }
      return { width, height, data: out };
    }
  }

  for (let y = 0; y < height; y++) {
    const row = pixels.subarray(y * rowBytes, (y + 1) * rowBytes);
    const rowOut = y * width * 4;
    for (let x = 0; x < width; x++) {
      const o = rowOut + x * 4;
      if (colorType === 3) {
        const idx = readSample(row, x, depth, true);
        const p = idx * 3;
        out[o] = palette![p] ?? 0;
        out[o + 1] = palette![p + 1] ?? 0;
        out[o + 2] = palette![p + 2] ?? 0;
        out[o + 3] = trns !== undefined && idx < trns.length ? trns[idx]! : 255;
      } else if (colorType === 0) {
        const v = readSample(row, x, depth, false);
        const keyed = trns !== undefined && trns.length >= 2 && depth <= 8 && readSample(row, x, depth, true) === trns.readUInt16BE(0);
        out[o] = v;
        out[o + 1] = v;
        out[o + 2] = v;
        out[o + 3] = keyed ? 0 : 255;
      } else if (colorType === 4) {
        const v = readSample(row, x * 2, depth, false);
        out[o] = v;
        out[o + 1] = v;
        out[o + 2] = v;
        out[o + 3] = readSample(row, x * 2 + 1, depth, false);
      } else if (colorType === 2) {
        const r = readSample(row, x * 3, depth, false);
        const g = readSample(row, x * 3 + 1, depth, false);
        const b = readSample(row, x * 3 + 2, depth, false);
        const keyed = trns !== undefined && trns.length >= 6 && depth === 8 && row[x * 3] === trns[1] && row[x * 3 + 1] === trns[3] && row[x * 3 + 2] === trns[5];
        out[o] = r;
        out[o + 1] = g;
        out[o + 2] = b;
        out[o + 3] = keyed ? 0 : 255;
      } else {
        out[o] = readSample(row, x * 4, depth, false);
        out[o + 1] = readSample(row, x * 4 + 1, depth, false);
        out[o + 2] = readSample(row, x * 4 + 2, depth, false);
        out[o + 3] = readSample(row, x * 4 + 3, depth, false);
      }
    }
  }
  return { width, height, data: out };
}

/** Checks if every pixel in an RGBA buffer has alpha === 255. */
function isFullyOpaque(rgba: Uint8Array): boolean {
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] !== 255) return false;
  }
  return true;
}

/** Builds one PNG chunk with its length and CRC. */
function makeChunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.allocUnsafe(data.length + 12);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 4, "latin1");
  out.set(data, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

/**
 * Encodes tightly packed RGBA8 pixels (top row first) as an 8-bit PNG.
 * Uses RGB24 when opaque (by default) and Sub scanline filtering for high speed and small payloads.
 */
export function encodePng(rgba: Uint8Array, width: number, height: number, options: IEncodePngOptions = {}): Buffer {
  if (rgba.length !== width * height * 4) {
    throw new Error(`Expected ${width * height * 4} RGBA bytes for ${width}x${height}, got ${rgba.length}`);
  }
  const level = options.level ?? 3;
  const filter = options.filter ?? 1;
  const opaque = (options.stripOpaqueAlpha ?? true) && isFullyOpaque(rgba);
  const colorType = opaque ? 2 : 6;
  const bpp = opaque ? 3 : 4;

  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = colorType;

  const rowBytes = width * bpp;
  const raw = Buffer.allocUnsafe((rowBytes + 1) * height);

  if (opaque) {
    if (filter === 0) {
      for (let y = 0; y < height; y++) {
        let src = y * width * 4;
        let dst = y * (rowBytes + 1);
        raw[dst++] = 0;
        for (let x = 0; x < width; x++) {
          raw[dst++] = rgba[src]!;
          raw[dst++] = rgba[src + 1]!;
          raw[dst++] = rgba[src + 2]!;
          src += 4;
        }
      }
    } else {
      for (let y = 0; y < height; y++) {
        let src = y * width * 4;
        let dst = y * (rowBytes + 1);
        raw[dst++] = 1;
        let pr = 0;
        let pg = 0;
        let pb = 0;
        for (let x = 0; x < width; x++) {
          const r = rgba[src]!;
          const g = rgba[src + 1]!;
          const b = rgba[src + 2]!;
          raw[dst++] = (r - pr) & 0xff;
          raw[dst++] = (g - pg) & 0xff;
          raw[dst++] = (b - pb) & 0xff;
          pr = r;
          pg = g;
          pb = b;
          src += 4;
        }
      }
    }
  } else if (filter === 0) {
    for (let y = 0; y < height; y++) {
      const dst = y * (rowBytes + 1);
      raw[dst] = 0;
      raw.set(rgba.subarray(y * rowBytes, (y + 1) * rowBytes), dst + 1);
    }
  } else {
    for (let y = 0; y < height; y++) {
      const srcRow = y * rowBytes;
      const dst = y * (rowBytes + 1);
      raw[dst] = 1;
      const dstRow = dst + 1;
      for (let x = 0; x < 4 && x < rowBytes; x++) {
        raw[dstRow + x] = rgba[srcRow + x]!;
      }
      for (let x = 4; x < rowBytes; x++) {
        raw[dstRow + x] = (rgba[srcRow + x]! - rgba[srcRow + x - 4]!) & 0xff;
      }
    }
  }

  return Buffer.concat([
    SIGNATURE,
    makeChunk("IHDR", header),
    makeChunk("IDAT", zlib.deflateSync(raw, { level })),
    makeChunk("IEND", new Uint8Array(0)),
  ]);
}

/** Flips an RGBA image vertically into a new array. */
export function flipRows(image: IRgbaImage): Uint8Array {
  const rowBytes = image.width * 4;
  const out = new Uint8Array(image.data.length);
  for (let y = 0; y < image.height; y++) {
    out.set(image.data.subarray(y * rowBytes, (y + 1) * rowBytes), (image.height - 1 - y) * rowBytes);
  }
  return out;
}
