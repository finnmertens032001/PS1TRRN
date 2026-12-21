/**
 * Procedural PS1/PS2-era ground detail textures packed into three 256x256 atlases
 * (each a 2x2 grid of seamless 128x128 tiles). All tiles are quantized & Bayer-dithered
 * against EARTHY_TERRAIN_PALETTE with NearestFilter and zero mipmaps.
 *
 * Pure pixel buffer builders (generateDetailTileBuffer / packAtlas2x2) have zero DOM
 * or Three.js runtime dependencies so they are directly unit-testable in Node.
 */

import * as THREE from 'three';
import { hash2D, tileableNoise2D } from '../core/noise';
import { ditherBufferToPalette } from '../style/dither';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';

export const DETAIL_TILE_SIZE = 128;
export const DETAIL_ATLAS_SIZE = 256; // 2x2 grid of 128x128 tiles

export type DetailTileKind =
  | 'shortGrass'
  | 'tallGrass'
  | 'dryGrass'
  | 'clover'
  | 'dirtPebbles'
  | 'moss'
  | 'rockyScree'
  | 'dirtPebblesAlt'
  | 'needles'
  | 'leafLitter'
  | 'needlesAlt'
  | 'leafLitterAlt';

export const DETAIL_ATLAS_LAYOUT = {
  meadowAtlas: ['shortGrass', 'tallGrass', 'dryGrass', 'clover'] as const,
  earthAtlas: ['dirtPebbles', 'moss', 'rockyScree', 'dirtPebblesAlt'] as const,
  forestDetailAtlas: ['needles', 'leafLitter', 'needlesAlt', 'leafLitterAlt'] as const,
};

export interface GroundDetailTextureSet {
  meadowAtlas: THREE.DataTexture;
  earthAtlas: THREE.DataTexture;
  forestDetailAtlas: THREE.DataTexture;
  meadowMeanLuma: THREE.Vector4;
  earthMeanLuma: THREE.Vector4;
  forestMeanLuma: THREE.Vector4;
  dispose: () => void;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function setPixel(
  buf: Uint8ClampedArray,
  size: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
): void {
  const rx = Math.round(x);
  const ry = Math.round(y);
  const wx = ((rx % size) + size) % size;
  const wy = ((ry % size) + size) % size;
  const idx = (wy * size + wx) * 4;
  buf[idx] = clampByte(r);
  buf[idx + 1] = clampByte(g);
  buf[idx + 2] = clampByte(b);
  buf[idx + 3] = 255;
}

function blendPixel(
  buf: Uint8ClampedArray,
  size: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
  alpha: number,
): void {
  const rx = Math.round(x);
  const ry = Math.round(y);
  const wx = ((rx % size) + size) % size;
  const wy = ((ry % size) + size) % size;
  const idx = (wy * size + wx) * 4;
  const inv = 1 - alpha;
  buf[idx] = clampByte(buf[idx] * inv + r * alpha);
  buf[idx + 1] = clampByte(buf[idx + 1] * inv + g * alpha);
  buf[idx + 2] = clampByte(buf[idx + 2] * inv + b * alpha);
  buf[idx + 3] = 255;
}

function stampDisc(
  buf: Uint8ClampedArray,
  size: number,
  cx: number,
  cy: number,
  rad: number,
  r: number,
  g: number,
  b: number,
  alpha = 1,
): void {
  const ir = Math.ceil(rad);
  for (let dy = -ir; dy <= ir; dy++) {
    for (let dx = -ir; dx <= ir; dx++) {
      if (dx * dx + dy * dy <= rad * rad) {
        if (alpha >= 0.999) {
          setPixel(buf, size, cx + dx, cy + dy, r, g, b);
        } else {
          blendPixel(buf, size, cx + dx, cy + dy, r, g, b, alpha);
        }
      }
    }
  }
}

function stampStroke(
  buf: Uint8ClampedArray,
  size: number,
  x0: number,
  y0: number,
  dx: number,
  dy: number,
  steps: number,
  r0: number,
  g0: number,
  b0: number,
  r1: number,
  g1: number,
  b1: number,
  alpha = 0.9,
): void {
  for (let i = 0; i <= steps; i++) {
    const t = steps > 0 ? i / steps : 0;
    const x = Math.round(x0 + dx * t);
    const y = Math.round(y0 + dy * t);
    blendPixel(
      buf,
      size,
      x,
      y,
      r0 + (r1 - r0) * t,
      g0 + (g1 - g0) * t,
      b0 + (b1 - b0) * t,
      alpha,
    );
  }
}

function fillShortGrass(buf: Uint8ClampedArray, size: number, seed: number): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n1 = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, seed);
      const n2 = tileableNoise2D((x / size) * 16, (y / size) * 16, 16, 16, seed + 19);
      const fine = hash2D(x, y, seed + 37);
      // 3 subtle tonal variants via coarse isotropic mask
      const variant = n1 < 0.36 ? -6 : n1 > 0.68 ? 7 : 0;
      const grit = (n2 - 0.5) * 18 + (fine - 0.5) * 14;
      setPixel(buf, size, x, y, 82 + variant + grit * 0.85, 102 + variant + grit, 50 + variant * 0.6 + grit * 0.55);
    }
  }
  const fleckCount = Math.round(size * size * 0.045);
  for (let i = 0; i < fleckCount; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 71) * size);
    const y = Math.floor(hash2D(i, 2, seed + 73) * size);
    const ang = hash2D(i, 3, seed + 79) * Math.PI * 2;
    const len = 1 + Math.floor(hash2D(i, 4, seed + 83) * 2);
    const tone = hash2D(i, 5, seed + 89);
    const delta = tone < 0.38 ? -10 : tone > 0.7 ? 11 : 0;
    stampStroke(
      buf,
      size,
      x,
      y,
      Math.cos(ang) * len,
      Math.sin(ang) * len,
      len,
      68 + delta,
      86 + delta,
      42 + Math.round(delta * 0.5),
      98 + delta,
      118 + delta,
      58 + Math.round(delta * 0.5),
      0.55,
    );
  }
}

function fillTallGrass(buf: Uint8ClampedArray, size: number, seed: number): void {
  // Isotropic matted tuft base (no directional Y streaks, no black shadow holes)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const clump = tileableNoise2D((x / size) * 5, (y / size) * 5, 5, 5, seed);
      const med = tileableNoise2D((x / size) * 14, (y / size) * 14, 14, 14, seed + 23);
      const fine = hash2D(x, y, seed + 41);
      const v = clump < 0.35 ? -8 : clump > 0.68 ? 9 : 0;
      const mod = (med - 0.5) * 22 + (fine - 0.5) * 14;
      setPixel(buf, size, x, y, 78 + v + mod * 0.85, 98 + v + mod, 48 + v * 0.5 + mod * 0.5);
    }
  }
  // Radiating 360-degree top-down grass rosettes with balanced mid-tone contrast
  const clumps = Math.round(size * 1.65);
  for (let c = 0; c < clumps; c++) {
    const cx = Math.floor(hash2D(c, 1, seed + 101) * size);
    const cy = Math.floor(hash2D(c, 2, seed + 103) * size);
    const tone = hash2D(c, 3, seed + 107);
    const warm = tone > 0.68 ? 14 : tone < 0.28 ? -6 : 0;
    const blades = 4 + Math.floor(hash2D(c, 4, seed + 109) * 3);
    const baseAng = hash2D(c, 5, seed + 111) * Math.PI * 2;
    for (let b = 0; b < blades; b++) {
      const ang = baseAng + (b / blades) * Math.PI * 2 + (hash2D(c, b * 2 + 10, seed + 113) - 0.5) * 0.65;
      const len = 2 + Math.floor(hash2D(c, b * 2 + 11, seed + 127) * 2.4);
      stampStroke(
        buf,
        size,
        cx,
        cy,
        Math.cos(ang) * len,
        Math.sin(ang) * len,
        len,
        66 + Math.round(warm * 0.4),
        84 + Math.round(warm * 0.3),
        40,
        102 + warm,
        120 + Math.round(warm * 0.6),
        58 + Math.round(warm * 0.3),
        0.58,
      );
    }
  }
}

function fillDryGrass(buf: Uint8ClampedArray, size: number, seed: number): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const patch = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, seed);
      const med = tileableNoise2D((x / size) * 16, (y / size) * 16, 16, 16, seed + 29);
      const fine = hash2D(x, y, seed + 47);
      const v = patch < 0.35 ? -8 : patch > 0.68 ? 9 : 0;
      const mod = (med - 0.5) * 20 + (fine - 0.5) * 14;
      setPixel(buf, size, x, y, 124 + v + mod, 114 + v + mod * 0.85, 70 + v * 0.55 + mod * 0.5);
    }
  }
  const straws = Math.round(size * size * 0.04);
  for (let i = 0; i < straws; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 137) * size);
    const y = Math.floor(hash2D(i, 2, seed + 139) * size);
    const ang = hash2D(i, 3, seed + 149) * Math.PI * 2;
    const len = 2 + hash2D(i, 4, seed + 151) * 2.5;
    const isOlive = hash2D(i, 5, seed + 157) < 0.28;
    stampStroke(
      buf,
      size,
      x,
      y,
      Math.cos(ang) * len,
      Math.sin(ang) * len,
      Math.ceil(len),
      isOlive ? 88 : 104,
      isOlive ? 92 : 90,
      isOlive ? 48 : 54,
      isOlive ? 118 : 148,
      isOlive ? 120 : 134,
      isOlive ? 66 : 84,
      0.55,
    );
  }
}

function fillClover(buf: Uint8ClampedArray, size: number, seed: number): void {
  fillShortGrass(buf, size, seed);
  // Dark low clover mats
  const matCount = Math.round(size * 0.9);
  for (let i = 0; i < matCount; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 163) * size);
    const y = Math.floor(hash2D(i, 2, seed + 167) * size);
    const rad = 2 + hash2D(i, 3, seed + 173) * 3.5;
    const shade = hash2D(i, 4, seed + 179);
    stampDisc(buf, size, x, y, rad, 64 + shade * 16, 86 + shade * 18, 40 + shade * 8, 0.45);
    // Tiny clover leaflets
    for (let k = 0; k < 3; k++) {
      const a = k * 2.09 + shade * 6.28;
      stampDisc(buf, size, x + Math.round(Math.cos(a) * 1.4), y + Math.round(Math.sin(a) * 1.4), 0.9, 76, 102, 50, 0.68);
    }
  }
  // Sparse pale wildflower speckles (stay muted inside EARTHY_TERRAIN_PALETTE)
  const flowers = Math.round(size * 0.55);
  for (let i = 0; i < flowers; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 181) * size);
    const y = Math.floor(hash2D(i, 2, seed + 191) * size);
    const kind = hash2D(i, 3, seed + 193);
    if (kind < 0.58) {
      // Muted cream daisy speck
      stampDisc(buf, size, x, y, 0.85, 178, 174, 152, 0.9);
      setPixel(buf, size, x, y, 168, 146, 98);
    } else if (kind < 0.86) {
      // Soft buttercup ochre
      stampDisc(buf, size, x, y, 0.85, 180, 158, 106, 0.9);
    } else {
      // Pale faded rose/rust bud
      stampDisc(buf, size, x, y, 0.75, 150, 118, 104, 0.85);
    }
  }
}

function fillDirtPebbles(buf: Uint8ClampedArray, size: number, seed: number, drier: boolean): void {
  const baseR = drier ? 122 : 94;
  const baseG = drier ? 104 : 78;
  const baseB = drier ? 76 : 56;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const coarse = tileableNoise2D((x / size) * 5, (y / size) * 5, 5, 5, seed);
      const med = tileableNoise2D((x / size) * 14, (y / size) * 14, 14, 14, seed + 31);
      const fine = hash2D(x, y, seed + 53);
      const crackN = tileableNoise2D((x / size) * 9, (y / size) * 9, 9, 9, seed + 61);
      const crack = Math.abs(crackN - 0.5) < 0.025 ? -22 : 0;
      const v = coarse < 0.35 ? -14 : coarse > 0.68 ? 14 : 0;
      const mod = (med - 0.5) * 32 + (fine - 0.5) * 20 + crack;
      setPixel(buf, size, x, y, baseR + v + mod, baseG + v * 0.9 + mod * 0.9, baseB + v * 0.75 + mod * 0.8);
    }
  }
  // Scattered pebbles with top highlight & dark rim
  const pebbles = drier ? Math.round(size * 2.1) : Math.round(size * 1.4);
  for (let i = 0; i < pebbles; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 211) * size);
    const y = Math.floor(hash2D(i, 2, seed + 223) * size);
    const rad = 0.8 + hash2D(i, 3, seed + 227) * (drier ? 2.4 : 1.9);
    const t = hash2D(i, 4, seed + 229);
    const pr = Math.round(86 + t * 62);
    const pg = Math.round(82 + t * 56);
    const pb = Math.round(74 + t * 48);
    stampDisc(buf, size, x + 0.5, y + 0.7, rad + 0.4, 46, 40, 32, 0.7);
    stampDisc(buf, size, x, y, rad, pr, pg, pb, 0.95);
    if (rad >= 1.4) {
      setPixel(buf, size, x, y - 1, pr + 26, pg + 24, pb + 20);
    }
  }
}

function fillMoss(buf: Uint8ClampedArray, size: number, seed: number): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cushion = tileableNoise2D((x / size) * 7, (y / size) * 7, 7, 7, seed);
      const bump = tileableNoise2D((x / size) * 18, (y / size) * 18, 18, 18, seed + 17);
      const fine = hash2D(x, y, seed + 43);
      const crevice = cushion < 0.28 ? -20 : cushion > 0.7 ? 14 : 0;
      const mod = (bump - 0.5) * 30 + (fine - 0.5) * 20;
      setPixel(
        buf,
        size,
        x,
        y,
        54 + crevice * 0.7 + mod * 0.85,
        74 + crevice + mod,
        36 + crevice * 0.5 + mod * 0.5,
      );
    }
  }
  const tufts = Math.round(size * 1.9);
  for (let i = 0; i < tufts; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 233) * size);
    const y = Math.floor(hash2D(i, 2, seed + 239) * size);
    const rad = 1.6 + hash2D(i, 3, seed + 241) * 3.2;
    const yellow = hash2D(i, 4, seed + 251) > 0.65 ? 18 : 0;
    stampDisc(buf, size, x, y + 1, rad, 42, 56, 28, 0.26);
    stampDisc(buf, size, x, y, rad * 0.85, 62 + yellow, 88 + yellow * 0.6, 38, 0.8);
    stampDisc(buf, size, x - 0.5, y - 0.5, rad * 0.42, 92 + yellow, 114 + yellow * 0.5, 50, 0.75);
  }
}

function fillRockyScree(buf: Uint8ClampedArray, size: number, seed: number): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const coarse = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, seed);
      const med = tileableNoise2D((x / size) * 16, (y / size) * 16, 16, 16, seed + 37);
      const fine = hash2D(x, y, seed + 59);
      const crack = Math.abs(tileableNoise2D((x / size) * 12, (y / size) * 12, 12, 12, seed + 67) - 0.5) < 0.04 ? -28 : 0;
      const base = 78 + (coarse - 0.5) * 32 + (med - 0.5) * 30 + (fine - 0.5) * 20 + crack;
      const warm = coarse > 0.66 ? 10 : coarse < 0.34 ? -4 : 2;
      setPixel(buf, size, x, y, base + warm, base + warm * 0.4, base - 4);
    }
  }
  // Angular rock chips / scree slabs
  const chips = Math.round(size * 1.9);
  for (let i = 0; i < chips; i++) {
    const cx = Math.floor(hash2D(i, 1, seed + 257) * size);
    const cy = Math.floor(hash2D(i, 2, seed + 263) * size);
    const rx = 1 + Math.floor(hash2D(i, 3, seed + 269) * 3.5);
    const ry = 1 + Math.floor(hash2D(i, 4, seed + 271) * 2.8);
    const shade = 64 + Math.round(hash2D(i, 5, seed + 277) * 76);
    const warm = Math.round((hash2D(i, 6, seed + 281) - 0.45) * 16);
    for (let dy = -ry; dy <= ry; dy++) {
      for (let dx = -rx; dx <= rx; dx++) {
        if (Math.abs(dx) / Math.max(1, rx) + Math.abs(dy) / Math.max(1, ry) > 1.28) continue;
        const rim = dx === rx || dy === ry ? -28 : dx === -rx || dy === -ry ? 20 : 0;
        setPixel(buf, size, cx + dx, cy + dy, shade + warm + rim, shade + Math.round(warm * 0.5) + rim, shade - 4 + rim);
      }
    }
  }
}

function fillNeedles(buf: Uint8ClampedArray, size: number, seed: number, mossy: boolean): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const humus = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, seed);
      const med = tileableNoise2D((x / size) * 14, (y / size) * 14, 14, 14, seed + 13);
      const fine = hash2D(x, y, seed + 29);
      const mossPatch = mossy && humus > 0.62 ? 1 : 0;
      const mod = (med - 0.5) * 26 + (fine - 0.5) * 18;
      if (mossPatch) {
        setPixel(buf, size, x, y, 48 + mod * 0.6, 66 + mod, 32 + mod * 0.4);
      } else {
        setPixel(buf, size, x, y, 68 + (humus - 0.5) * 22 + mod, 54 + mod * 0.8, 34 + mod * 0.6);
      }
    }
  }
  const needles = Math.round(size * size * 0.058);
  for (let i = 0; i < needles; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 283) * size);
    const y = Math.floor(hash2D(i, 2, seed + 293) * size);
    const ang = hash2D(i, 3, seed + 307) * Math.PI * 2;
    const len = 3 + hash2D(i, 4, seed + 311) * 4.5;
    const kind = hash2D(i, 5, seed + 313);
    const r0 = kind < 0.35 ? 46 : kind < 0.72 ? 84 : 104;
    const g0 = kind < 0.35 ? 40 : kind < 0.72 ? 62 : 76;
    const b0 = kind < 0.35 ? 24 : kind < 0.72 ? 36 : 44;
    stampStroke(
      buf,
      size,
      x,
      y,
      Math.cos(ang) * len,
      Math.sin(ang) * len,
      Math.ceil(len),
      r0 - 10,
      g0 - 8,
      b0 - 6,
      r0 + 18,
      g0 + 12,
      b0 + 6,
      0.88,
    );
  }
  // Occasional small dark twigs
  const twigs = Math.round(size * 0.2);
  for (let i = 0; i < twigs; i++) {
    const x = Math.floor(hash2D(i, 1, seed + 317) * size);
    const y = Math.floor(hash2D(i, 2, seed + 331) * size);
    const ang = hash2D(i, 3, seed + 337) * Math.PI * 2;
    const len = 6 + hash2D(i, 4, seed + 347) * 8;
    stampStroke(buf, size, x, y, Math.cos(ang) * len, Math.sin(ang) * len, Math.ceil(len), 46, 36, 26, 78, 60, 42, 0.9);
  }
}

function fillLeafLitter(buf: Uint8ClampedArray, size: number, seed: number, darker: boolean): void {
  const baseR = darker ? 52 : 66;
  const baseG = darker ? 40 : 48;
  const baseB = darker ? 28 : 30;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const humus = tileableNoise2D((x / size) * 5, (y / size) * 5, 5, 5, seed);
      const med = tileableNoise2D((x / size) * 14, (y / size) * 14, 14, 14, seed + 17);
      const fine = hash2D(x, y, seed + 31);
      const mod = (humus - 0.5) * 26 + (med - 0.5) * 22 + (fine - 0.5) * 16;
      setPixel(buf, size, x, y, baseR + mod, baseG + mod * 0.85, baseB + mod * 0.65);
    }
  }
  const leaves = Math.round(size * 2.5);
  for (let i = 0; i < leaves; i++) {
    const cx = Math.floor(hash2D(i, 1, seed + 353) * size);
    const cy = Math.floor(hash2D(i, 2, seed + 359) * size);
    const ang = hash2D(i, 3, seed + 367) * Math.PI * 2;
    const len = 2 + hash2D(i, 4, seed + 373) * 3;
    const wid = 1.1 + hash2D(i, 5, seed + 379) * 1.6;
    const tone = hash2D(i, 6, seed + 383);
    // Russet, ochre, umber, faded olive leaves
    let lr = 104, lg = 72, lb = 42;
    if (tone < 0.25) { lr = 122; lg = 88; lb = 48; }
    else if (tone < 0.5) { lr = 102; lg = 58; lb = 38; }
    else if (tone < 0.78) { lr = 76; lg = 56; lb = 36; }
    else { lr = 88; lg = 92; lb = 46; }
    if (darker) { lr *= 0.82; lg *= 0.82; lb *= 0.82; }
    const cos = Math.cos(ang);
    const sin = Math.sin(ang);
    // Soft shadow under leaf
    stampDisc(buf, size, cx + 1, cy + 1, Math.max(1.2, wid), 34, 26, 18, 0.24);
    for (let u = -Math.ceil(len); u <= Math.ceil(len); u++) {
      const span = wid * (1 - Math.abs(u) / (len + 0.5));
      for (let v = -Math.ceil(span); v <= Math.ceil(span); v++) {
        const px = Math.round(cx + cos * u - sin * v);
        const py = Math.round(cy + sin * u + cos * v);
        const vein = Math.abs(v) < 0.35 ? -10 : u < 0 ? 10 : -4;
        blendPixel(buf, size, px, py, lr + vein, lg + vein * 0.8, lb + vein * 0.5, 0.92);
      }
    }
  }
}

/**
 * Generates a single seamless, Bayer-dithered EARTHY_TERRAIN_PALETTE RGBA tile buffer.
 * Defaults to 128x128 (never exceeds 128).
 */
export function generateDetailTileBuffer(
  kind: DetailTileKind,
  size = DETAIL_TILE_SIZE,
): Uint8ClampedArray {
  const safeSize = Math.min(Math.max(16, Math.round(size)), DETAIL_TILE_SIZE);
  const buf = new Uint8ClampedArray(safeSize * safeSize * 4);
  let ditherStrength = 0.42;
  let spread = 28;

  switch (kind) {
    case 'shortGrass':
      fillShortGrass(buf, safeSize, 1103);
      break;
    case 'tallGrass':
      fillTallGrass(buf, safeSize, 1201);
      break;
    case 'dryGrass':
      fillDryGrass(buf, safeSize, 1303);
      break;
    case 'clover':
      fillClover(buf, safeSize, 1409);
      ditherStrength = 0.36;
      spread = 22;
      break;
    case 'dirtPebbles':
      fillDirtPebbles(buf, safeSize, 1511, false);
      break;
    case 'dirtPebblesAlt':
      fillDirtPebbles(buf, safeSize, 1607, true);
      break;
    case 'moss':
      fillMoss(buf, safeSize, 1709);
      break;
    case 'rockyScree':
      fillRockyScree(buf, safeSize, 1811);
      ditherStrength = 0.48;
      spread = 32;
      break;
    case 'needles':
      fillNeedles(buf, safeSize, 1907, false);
      break;
    case 'needlesAlt':
      fillNeedles(buf, safeSize, 2003, true);
      break;
    case 'leafLitter':
      fillLeafLitter(buf, safeSize, 2111, false);
      break;
    case 'leafLitterAlt':
      fillLeafLitter(buf, safeSize, 2207, true);
      break;
  }

  ditherBufferToPalette(buf, safeSize, safeSize, EARTHY_TERRAIN_PALETTE, ditherStrength, spread);
  return buf;
}

/** Packs 4 equal square RGBA tiles into a 2x2 atlas (max 256x256). */
export function packAtlas2x2(
  tiles: readonly [Uint8ClampedArray, Uint8ClampedArray, Uint8ClampedArray, Uint8ClampedArray],
  tileSize = DETAIL_TILE_SIZE,
): Uint8ClampedArray {
  const atlasSize = tileSize * 2;
  const out = new Uint8ClampedArray(atlasSize * atlasSize * 4);
  const offsets: ReadonlyArray<[number, number]> = [
    [0, 0],
    [tileSize, 0],
    [0, tileSize],
    [tileSize, tileSize],
  ];
  for (let t = 0; t < 4; t++) {
    const src = tiles[t];
    const [ox, oy] = offsets[t];
    for (let y = 0; y < tileSize; y++) {
      const srcOff = y * tileSize * 4;
      const dstOff = ((oy + y) * atlasSize + ox) * 4;
      out.set(src.subarray(srcOff, srcOff + tileSize * 4), dstOff);
    }
  }
  return out;
}

function makeAtlasDataTexture(data: Uint8ClampedArray, size = DETAIL_ATLAS_SIZE): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

function srgbToLinear(c: number): number {
  const s = c / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

/** Computes average linear Rec.709 luminance of an RGBA sRGB tile buffer. */
export function computeTileLinearMeanLuma(buf: Uint8ClampedArray): number {
  const pixels = buf.length / 4;
  if (pixels === 0) return 0.1;
  let sum = 0;
  for (let i = 0; i < buf.length; i += 4) {
    sum +=
      0.2126 * srgbToLinear(buf[i]) +
      0.7152 * srgbToLinear(buf[i + 1]) +
      0.0722 * srgbToLinear(buf[i + 2]);
  }
  return Math.max(0.01, sum / pixels);
}

function buildAtlasFromKinds(
  kinds: readonly [DetailTileKind, DetailTileKind, DetailTileKind, DetailTileKind],
): { texture: THREE.DataTexture; meanLuma: THREE.Vector4 } {
  const tiles: [Uint8ClampedArray, Uint8ClampedArray, Uint8ClampedArray, Uint8ClampedArray] = [
    generateDetailTileBuffer(kinds[0], DETAIL_TILE_SIZE),
    generateDetailTileBuffer(kinds[1], DETAIL_TILE_SIZE),
    generateDetailTileBuffer(kinds[2], DETAIL_TILE_SIZE),
    generateDetailTileBuffer(kinds[3], DETAIL_TILE_SIZE),
  ];
  const meanLuma = new THREE.Vector4(
    computeTileLinearMeanLuma(tiles[0]),
    computeTileLinearMeanLuma(tiles[1]),
    computeTileLinearMeanLuma(tiles[2]),
    computeTileLinearMeanLuma(tiles[3]),
  );
  return {
    texture: makeAtlasDataTexture(packAtlas2x2(tiles, DETAIL_TILE_SIZE), DETAIL_ATLAS_SIZE),
    meanLuma,
  };
}

/** Creates the 3 packed 256x256 biome detail atlases with NearestFilter and zero mipmaps. */
export function createGroundDetailTextures(): GroundDetailTextureSet {
  const meadow = buildAtlasFromKinds(DETAIL_ATLAS_LAYOUT.meadowAtlas);
  const earth = buildAtlasFromKinds(DETAIL_ATLAS_LAYOUT.earthAtlas);
  const forest = buildAtlasFromKinds(DETAIL_ATLAS_LAYOUT.forestDetailAtlas);

  return {
    meadowAtlas: meadow.texture,
    earthAtlas: earth.texture,
    forestDetailAtlas: forest.texture,
    meadowMeanLuma: meadow.meanLuma,
    earthMeanLuma: earth.meanLuma,
    forestMeanLuma: forest.meanLuma,
    dispose: () => {
      meadow.texture.dispose();
      earth.texture.dispose();
      forest.texture.dispose();
    },
  };
}
