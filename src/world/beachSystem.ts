/**
 * Environment-aware procedural beach & shoreline classification and RGBA mask builder.
 * Picks sand, warm sand, arid sand, pebble, stone, mud, or ice/frost shores based on
 * regional biome, estimated temperature, elevation, slope, and water body type.
 * ZERO Three.js or DOM imports so it stays fast and unit-testable in Node.
 */

import type { RegionalBiomeId } from '../data/regionalBiome';
import type { WaterKind } from '../data/types';
import {
  computeWaterCarveDeltaIndexed,
  createWaterCarveIndex,
  evalAreaSurfaceY,
  pointInRingXZ,
  type WaterCarveBody,
  type WaterCarveIndex,
  type XZPt,
} from '../terrain/waterModel';

export const BEACH_TEX_SIZE = 256;

export type BeachType =
  | 'sand'
  | 'warm_sand'
  | 'arid_sand'
  | 'pebble'
  | 'stone'
  | 'mud'
  | 'ice';

export interface BeachProfile {
  type: BeachType;
  dryRgb: readonly [number, number, number];
  wetRgb: readonly [number, number, number];
  accentRgb: readonly [number, number, number];
  widthM: number;
  maxHeightAboveWaterM: number;
  grainStrength: number;
  wobbleM: number;
}

export interface BeachEnvInput {
  waterKind: WaterKind;
  regionalBiome: RegionalBiomeId;
  tempC: number;
  elevationM: number;
  slopeDeg: number;
  treeLineM: number;
}

/** Earthy PS1-calibrated shoreline palettes (sRGB 0..255). */
export const BEACH_PROFILES: Readonly<Record<BeachType, BeachProfile>> = {
  sand: {
    type: 'sand',
    dryRgb: [198, 180, 136],
    wetRgb: [122, 108, 78],
    accentRgb: [168, 150, 112],
    widthM: 38,
    maxHeightAboveWaterM: 8.0,
    grainStrength: 0.18,
    wobbleM: 4.5,
  },
  warm_sand: {
    type: 'warm_sand',
    dryRgb: [212, 190, 132],
    wetRgb: [136, 116, 76],
    accentRgb: [228, 208, 154],
    widthM: 42,
    maxHeightAboveWaterM: 8.5,
    grainStrength: 0.15,
    wobbleM: 4.8,
  },
  arid_sand: {
    type: 'arid_sand',
    dryRgb: [188, 162, 120],
    wetRgb: [120, 100, 72],
    accentRgb: [152, 128, 92],
    widthM: 36,
    maxHeightAboveWaterM: 7.5,
    grainStrength: 0.22,
    wobbleM: 4.0,
  },
  pebble: {
    type: 'pebble',
    dryRgb: [142, 134, 118],
    wetRgb: [76, 74, 68],
    accentRgb: [108, 102, 92],
    widthM: 34,
    maxHeightAboveWaterM: 7.5,
    grainStrength: 0.36,
    wobbleM: 4.2,
  },
  stone: {
    type: 'stone',
    dryRgb: [116, 112, 104],
    wetRgb: [64, 64, 62],
    accentRgb: [86, 84, 78],
    widthM: 28,
    maxHeightAboveWaterM: 8.5,
    grainStrength: 0.32,
    wobbleM: 3.4,
  },
  mud: {
    type: 'mud',
    dryRgb: [104, 90, 68],
    wetRgb: [58, 50, 38],
    accentRgb: [84, 76, 56],
    widthM: 26,
    maxHeightAboveWaterM: 4.8,
    grainStrength: 0.24,
    wobbleM: 3.8,
  },
  ice: {
    type: 'ice',
    dryRgb: [184, 194, 202],
    wetRgb: [108, 122, 134],
    accentRgb: [144, 156, 166],
    widthM: 30,
    maxHeightAboveWaterM: 6.8,
    grainStrength: 0.20,
    wobbleM: 4.0,
  },
};

/**
 * Estimates near-surface air temperature (deg C) from latitude and elevation,
 * with a mild optional seasonal offset (month 0=Jan..11=Dec).
 */
export function estimateTempC(lat: number, elevationM: number, month?: number): number {
  const absLat = Math.min(90, Math.abs(lat));
  const base = 29 - Math.pow(absLat / 90, 1.65) * 44 - Math.max(0, elevationM) * 0.0065;
  if (typeof month !== 'number' || !Number.isFinite(month)) {
    return base;
  }
  const hemi = lat >= 0 ? 1 : -1;
  // Peak summer around July (month 6), mild +/-1.5 deg C swing so open water coasts stay unfrozen
  const seasonCos = Math.cos(((month - 6) / 12) * Math.PI * 2);
  const seasonAmp = Math.min(1, absLat / 55) * 1.5;
  return base + hemi * seasonCos * seasonAmp;
}

/** Selects the most fitting beach/bank material for the local environment. */
export function classifyBeachEnvironment(input: BeachEnvInput): BeachType {
  const { waterKind, regionalBiome, tempC, elevationM, slopeDeg, treeLineM } = input;

  if (tempC <= -1.5 || regionalBiome === 'snow' || elevationM >= treeLineM * 0.92) {
    return 'ice';
  }
  if (slopeDeg >= 16) {
    return 'stone';
  }
  if (waterKind === 'wetland' || waterKind === 'drain' || waterKind === 'ditch') {
    return 'mud';
  }
  if (regionalBiome === 'arid') {
    return 'arid_sand';
  }
  if (waterKind === 'river' || waterKind === 'stream' || waterKind === 'canal') {
    if (elevationM >= 500 || regionalBiome === 'boreal' || tempC < 8) {
      return 'pebble';
    }
    if (tempC >= 18) {
      return 'sand';
    }
    return 'mud';
  }

  // Sea, lake, reservoir, basin, riverbank, imagery-derived water
  if (regionalBiome === 'boreal' || tempC < 8) {
    return slopeDeg >= 7 ? 'stone' : 'pebble';
  }
  if (slopeDeg >= 10) {
    return 'pebble';
  }
  if (tempC >= 20) {
    return 'warm_sand';
  }
  return 'sand';
}

function clamp01(t: number): number {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function smoothstep01(t: number): number {
  const c = clamp01(t);
  return c * c * (3 - 2 * c);
}

/** Fast deterministic hash in [0, 1). */
function hash2(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

/** Smooth value noise in [-1, 1] for organic shoreline wobble. */
function valueNoiseSigned(wx: number, wz: number, scaleM: number): number {
  const gx = wx / scaleM;
  const gz = wz / scaleM;
  const ix = Math.floor(gx);
  const iz = Math.floor(gz);
  const fx = gx - ix;
  const fz = gz - iz;
  const sx = fx * fx * (3 - 2 * fx);
  const sz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  const ab = a + (b - a) * sx;
  const cd = c + (d - c) * sx;
  return (ab + (cd - ab) * sz) * 2 - 1;
}

function distSqToSegment(px: number, pz: number, ax: number, az: number, bx: number, bz: number): number {
  const abx = bx - ax;
  const abz = bz - az;
  const lenSq = abx * abx + abz * abz;
  let t = 0;
  if (lenSq > 1e-8) {
    t = ((px - ax) * abx + (pz - az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (ax + abx * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dz * dz;
}

function minEdgeDistXZ(px: number, pz: number, ring: ReadonlyArray<XZPt>, maxDist: number): number {
  let best = maxDist * maxDist;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const sMinX = a.x < b.x ? a.x : b.x;
    const sMaxX = a.x > b.x ? a.x : b.x;
    if (px < sMinX - maxDist || px > sMaxX + maxDist) continue;
    const sMinZ = a.z < b.z ? a.z : b.z;
    const sMaxZ = a.z > b.z ? a.z : b.z;
    if (pz < sMinZ - maxDist || pz > sMaxZ + maxDist) continue;
    const dSq = distSqToSegment(px, pz, a.x, a.z, b.x, b.z);
    if (dSq < best) best = dSq;
  }
  return Math.sqrt(best);
}

function inferRiverWaterKind(halfWidthM: number): WaterKind {
  if (halfWidthM >= 4.5) return 'river';
  if (halfWidthM >= 2.0) return 'stream';
  return 'drain';
}

export interface BuildBeachTextureOptions {
  bodies: ReadonlyArray<WaterCarveBody>;
  minX: number;
  minZ: number;
  sizeM: number;
  sampleBaseH: (wx: number, wz: number) => number;
  sampleSlopeDeg: (wx: number, wz: number) => number;
  regionalBiome: RegionalBiomeId;
  latitude: number;
  treeLineM: number;
  month?: number;
  texSize?: number;
  carveIndex?: WaterCarveIndex;
}

/**
 * Generates a compact RGBA8 buffer (`texSize * texSize * 4`, sRGB colors + alpha mask)
 * describing shoreline beaches and bank transitions for a single terrain chunk.
 * Row 0 is north (`minZ`), matching `sampleWaterBedMask` and `flipY = false` upload flip.
 */
export function buildBeachTextureData(opts: BuildBeachTextureOptions): Uint8Array {
  const {
    bodies,
    minX,
    minZ,
    sizeM,
    sampleBaseH,
    sampleSlopeDeg,
    regionalBiome,
    latitude,
    treeLineM,
    month,
    texSize = BEACH_TEX_SIZE,
  } = opts;

  const out = new Uint8Array(texSize * texSize * 4);
  if (bodies.length === 0 || sizeM <= 0) return out;

  const maxSearchM = 52;
  const maxX = minX + sizeM;
  const maxZ = minZ + sizeM;
  const carveIdx = opts.carveIndex ?? createWaterCarveIndex(bodies, maxSearchM);

  if (carveIdx.maxX < minX || carveIdx.minX > maxX || carveIdx.maxZ < minZ || carveIdx.minZ > maxZ) {
    return out;
  }

  const globalList = carveIdx.grid.get(-1);
  const cellSizeM = carveIdx.cellSizeM;
  const sampleStep = Math.max(1, sizeM / texSize);

  const heightCache = new Float32Array(texSize * texSize);
  heightCache.fill(Number.NaN);
  const getH = (ix: number, iz: number): number => {
    const cx = ix < 0 ? 0 : ix >= texSize ? texSize - 1 : ix;
    const cz = iz < 0 ? 0 : iz >= texSize ? texSize - 1 : iz;
    const ci = cz * texSize + cx;
    let h = heightCache[ci];
    if (Number.isNaN(h)) {
      h = sampleBaseH(minX + ((cx + 0.5) / texSize) * sizeM, minZ + ((cz + 0.5) / texSize) * sizeM);
      heightCache[ci] = h;
    }
    return h;
  };
  const estimateSlope = (ix: number, iz: number): number => {
    if (texSize <= 2) {
      return sampleSlopeDeg(minX + ((ix + 0.5) / texSize) * sizeM, minZ + ((iz + 0.5) / texSize) * sizeM);
    }
    const hL = getH(ix - 1, iz);
    const hR = getH(ix + 1, iz);
    const hD = getH(ix, iz - 1);
    const hU = getH(ix, iz + 1);
    const dx = (hR - hL) / (2 * sampleStep);
    const dz = (hU - hD) / (2 * sampleStep);
    return Math.atan(Math.hypot(dx, dz)) * (180 / Math.PI);
  };

  for (let z = 0; z < texSize; z++) {
    const wz = minZ + ((z + 0.5) / texSize) * sizeM;
    const gz = Math.floor(wz / cellSizeM);
    for (let x = 0; x < texSize; x++) {
      const wx = minX + ((x + 0.5) / texSize) * sizeM;
      const gx = Math.floor(wx / cellSizeM);
      const localList = carveIdx.grid.get((gx + 32768) * 65536 + (gz + 32768));
      if (!globalList && !localList) continue;

      let bestAbs = maxSearchM;
      let bestSigned = maxSearchM;
      let bestWaterY = 0;
      let bestKind: WaterKind | null = null;

      const scanList = (list: WaterCarveBody[]) => {
        for (let i = 0; i < list.length; i++) {
          const body = list[i];
          if (body.kind === 'river') {
            const r = body.halfWidthM + bestAbs;
            const rMinX = (body.ax < body.bx ? body.ax : body.bx) - r;
            const rMaxX = (body.ax > body.bx ? body.ax : body.bx) + r;
            if (wx < rMinX || wx > rMaxX) continue;
            const rMinZ = (body.az < body.bz ? body.az : body.bz) - r;
            const rMaxZ = (body.az > body.bz ? body.az : body.bz) + r;
            if (wz < rMinZ || wz > rMaxZ) continue;

            const abx = body.bx - body.ax;
            const abz = body.bz - body.az;
            const lenSq = abx * abx + abz * abz;
            let t = 0;
            if (lenSq > 1e-6) {
              t = ((wx - body.ax) * abx + (wz - body.az) * abz) / lenSq;
              if (t < 0) t = 0;
              else if (t > 1) t = 1;
            }
            const cx = body.ax + abx * t;
            const cz = body.az + abz * t;
            const sd = Math.hypot(wx - cx, wz - cz) - body.halfWidthM;
            const ad = Math.abs(sd);
            if (ad < bestAbs) {
              bestAbs = ad;
              bestSigned = sd;
              bestWaterY = body.ay + (body.by - body.ay) * t;
              bestKind = inferRiverWaterKind(body.halfWidthM);
            }
          } else {
            if (
              wx < body.minX - bestAbs ||
              wx > body.maxX + bestAbs ||
              wz < body.minZ - bestAbs ||
              wz > body.maxZ + bestAbs
            ) {
              continue;
            }
            let edgeD = minEdgeDistXZ(wx, wz, body.outer, bestAbs);
            if (body.inners.length > 0) {
              for (let h = 0; h < body.inners.length; h++) {
                const hd = minEdgeDistXZ(wx, wz, body.inners[h], edgeD);
                if (hd < edgeD) edgeD = hd;
              }
            }
            if (edgeD >= bestAbs) continue;
            let inside = pointInRingXZ(wx, wz, body.outer);
            if (inside && body.inners.length > 0) {
              for (let h = 0; h < body.inners.length; h++) {
                if (pointInRingXZ(wx, wz, body.inners[h])) {
                  inside = false;
                  break;
                }
              }
            }
            const sd = inside ? -edgeD : edgeD;
            bestAbs = edgeD;
            bestSigned = sd;
            bestWaterY = evalAreaSurfaceY(body, wx, wz);
            bestKind = body.waterKind;
          }
        }
      };

      if (globalList) scanList(globalList);
      if (localList) scanList(localList);

      if (bestKind === null || bestSigned < -9.0) continue;

      const baseH = getH(x, z);
      const slopeDeg = estimateSlope(x, z);
      const tempC = estimateTempC(latitude, baseH, month);
      const beachType = classifyBeachEnvironment({
        waterKind: bestKind,
        regionalBiome,
        tempC,
        elevationM: baseH,
        slopeDeg,
        treeLineM,
      });
      const profile = BEACH_PROFILES[beachType];

      // Organic shoreline wobble so beach edge breaks up straight grid lines
      const wobble =
        valueNoiseSigned(wx, wz, 22) * profile.wobbleM +
        valueNoiseSigned(wx + 97, wz - 43, 9) * (profile.wobbleM * 0.35);
      const effDist = bestSigned + wobble;

      if (effDist > profile.widthM) continue;

      // Measure height above water using the CARVED surface so sloped coasts still get a beach & tree setback
      const carveDelta = computeWaterCarveDeltaIndexed(wx, wz, baseH, carveIdx);
      const effectiveH = baseH - carveDelta;
      const aboveWaterM = Math.max(0, effectiveH - bestWaterY);
      const maxH = profile.maxHeightAboveWaterM * 1.25;
      const heightFade = 1 - smoothstep01((aboveWaterM - maxH * 0.55) / (maxH * 0.65));
      if (heightFade <= 0.01) continue;

      let alpha: number;
      if (bestSigned <= 0) {
        // Shallow submerged shore stays painted and fades into dark deep bed
        alpha = 1 - smoothstep01((-bestSigned - 2.0) / 7.0);
      } else {
        const edgeStart = profile.widthM * 0.68;
        alpha = 1 - smoothstep01((effDist - edgeStart) / Math.max(1.0, profile.widthM - edgeStart));
      }
      alpha = Math.min(1, alpha * 1.15) * heightFade;
      if (alpha <= 0.01) continue;

      // Wetness peaks right at/below waterline and dries up smoothly across the swash zone
      const wetness = bestSigned <= 0
        ? 1.0
        : 1 - smoothstep01(bestSigned / Math.max(2.0, profile.widthM * 0.42));

      const speckle = (hash2(Math.floor(wx * 0.25), Math.floor(wz * 0.25)) - 0.5) * 2 * profile.grainStrength;
      const accentMix = clamp01(hash2(x + 17, z + 53) * 0.55);

      const dR = profile.dryRgb[0] + (profile.accentRgb[0] - profile.dryRgb[0]) * accentMix;
      const dG = profile.dryRgb[1] + (profile.accentRgb[1] - profile.dryRgb[1]) * accentMix;
      const dB = profile.dryRgb[2] + (profile.accentRgb[2] - profile.dryRgb[2]) * accentMix;

      let r = dR + (profile.wetRgb[0] - dR) * wetness;
      let g = dG + (profile.wetRgb[1] - dG) * wetness;
      let b = dB + (profile.wetRgb[2] - dB) * wetness;

      // Subtle muted olive reed/sedge patches along shallow mud banks
      if (beachType === 'mud' && bestSigned >= -0.8 && bestSigned <= 7.0) {
        const band = 1 - Math.abs(bestSigned - 2.2) / 5.0;
        const clump = valueNoiseSigned(wx + 31, wz - 17, 11) * 0.5 + 0.5;
        const reedMix = clamp01((clump - 0.38) * 1.9) * clamp01(band) * 0.58;
        if (reedMix > 0) {
          r += (82 - r) * reedMix;
          g += (96 - g) * reedMix;
          b += (54 - b) * reedMix;
        }
      }

      const shade = 1 + speckle;
      const off = (z * texSize + x) * 4;
      out[off] = Math.max(0, Math.min(255, Math.round(r * shade)));
      out[off + 1] = Math.max(0, Math.min(255, Math.round(g * shade)));
      out[off + 2] = Math.max(0, Math.min(255, Math.round(b * shade)));
      out[off + 3] = Math.max(0, Math.min(255, Math.round(alpha * 255)));
    }
  }

  return out;
}

/** Bilinearly samples the alpha coverage (0..1) of a chunk beach RGBA buffer at normalized chunk UV (u, v in [0,1]). */
export function sampleBeachBufferAlpha(
  buf: Uint8Array,
  size: number,
  u: number,
  v: number,
): number {
  if (size <= 0 || buf.length < size * size * 4) return 0;
  const cu = clamp01(u) * (size - 1);
  const cv = clamp01(v) * (size - 1);
  const x0 = Math.floor(cu);
  const z0 = Math.floor(cv);
  const x1 = Math.min(size - 1, x0 + 1);
  const z1 = Math.min(size - 1, z0 + 1);
  const fx = cu - x0;
  const fz = cv - z0;
  const a00 = buf[(z0 * size + x0) * 4 + 3];
  const a10 = buf[(z0 * size + x1) * 4 + 3];
  const a01 = buf[(z1 * size + x0) * 4 + 3];
  const a11 = buf[(z1 * size + x1) * 4 + 3];
  const top = a00 + (a10 - a00) * fx;
  const bot = a01 + (a11 - a01) * fx;
  return (top + (bot - top) * fz) / 255;
}
