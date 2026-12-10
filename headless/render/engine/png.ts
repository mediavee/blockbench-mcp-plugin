/**
 * Fast PNG codec for the headless render engine.
 *
 * Re-exports the shared zero-dependency codec in `lib/png-codec.ts` (zero-copy RGBA8 decode,
 * switch-outside-loop unfilter, RGB24 opaque encoding with Sub filter, deflate level 3, and
 * native `zlib.crc32` with table fallback).
 *
 * @module
 */
export { decodePng, encodePng, flipRows, type IEncodePngOptions, type IRgbaImage } from "../../../lib/png-codec";
