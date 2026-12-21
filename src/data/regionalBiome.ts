/**
 * Pure regional biome classifier from a low-zoom (z9/z10) satellite tile + latitude prior.
 * Cached and shared by all z13 chunks under the same regional parent tile.
 * ZERO Three.js or DOM imports (fully unit-testable in Node).
 */

import { tileKey, tileToLatLon, type TileCoord } from '../core/geo';
import { clamp } from '../core/math';
import { fetchImageryTile } from './imagery';
import type { ImageDecoder, RgbaImage } from './types';

export type RegionalBiomeId = 'arid' | 'semi_arid' | 'temperate' | 'boreal' | 'snow';

export interface RegionalBiomeInfo {
  biome: RegionalBiomeId;
  meanR: number;
  meanG: number;
  meanB: number;
  meanSat: number;
  meanLum: number;
  greenFrac: number;
  sandFrac: number;
  aridity: number; // 0 (lush) .. 1 (hyper-arid)
  confidence: number; // 0..1 (lower when using latitude fallback)
  source: 'imagery' | 'latitude';
}

export const REGIONAL_BIOME_ZOOM = 10;

/** Computes the covering low-zoom parent tile coordinate shared by all chunks beneath it. */
export function regionalTileForChunk(tile: TileCoord, targetZoom = REGIONAL_BIOME_ZOOM): TileCoord {
  const z = Math.max(0, Math.min(tile.z, targetZoom));
  const shift = tile.z - z;
  return {
    z,
    x: tile.x >> shift,
    y: tile.y >> shift,
  };
}

/** Weak latitude prior used only when the regional imagery tile cannot be fetched or has no valid land pixels. */
export function fallbackRegionalBiomeFromLat(lat: number): RegionalBiomeInfo {
  const absLat = Math.abs(lat);
  let biome: RegionalBiomeId = 'temperate';
  let aridity = 0.25;
  if (absLat >= 68) {
    biome = 'snow';
    aridity = 0.6;
  } else if (absLat >= 54) {
    biome = 'boreal';
    aridity = 0.15;
  } else if (absLat >= 15 && absLat <= 34) {
    // Subtropical desert belt (weak prior — semi_arid avoids falsely wiping wet subtropics)
    biome = 'semi_arid';
    aridity = 0.62;
  } else {
    biome = 'temperate';
    aridity = 0.22;
  }
  return {
    biome,
    meanR: biome === 'snow' ? 185 : biome === 'semi_arid' ? 148 : 74,
    meanG: biome === 'snow' ? 188 : biome === 'semi_arid' ? 132 : 96,
    meanB: biome === 'snow' ? 192 : biome === 'semi_arid' ? 98 : 56,
    meanSat: biome === 'snow' ? 0.05 : 0.28,
    meanLum: biome === 'snow' ? 187 : biome === 'semi_arid' ? 133 : 85,
    greenFrac: biome === 'semi_arid' ? 0.12 : biome === 'snow' ? 0.02 : 0.55,
    sandFrac: biome === 'semi_arid' ? 0.45 : 0.05,
    aridity,
    confidence: 0.25,
    source: 'latitude',
  };
}

/**
 * Classifies a region from a low-zoom satellite tile's mean color, greenness, sand tone,
 * and texture, with latitude used as a weak prior.
 */
export function classifyRegionalBiome(img: RgbaImage | null, lat: number): RegionalBiomeInfo {
  if (!img || img.width <= 0 || img.height <= 0 || img.data.length < img.width * img.height * 4) {
    return fallbackRegionalBiomeFromLat(lat);
  }

  const d = img.data;
  const total = img.width * img.height;
  // Subsample up to ~4096 pixels for negligible CPU cost
  const step = Math.max(1, Math.floor(total / 4096));

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumSat = 0;
  let sumLum = 0;
  let greenHits = 0;
  let darkConiferHits = 0;
  let sandHits = 0;
  let snowHits = 0;
  let count = 0;

  for (let i = 0; i < total; i += step) {
    const o = i * 4;
    const r = d[o];
    const g = d[o + 1];
    const b = d[o + 2];
    const lum = r * 0.299 + g * 0.587 + b * 0.114;
    const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const sat = (maxC - minC) / Math.max(1, maxC);

    // Exclude clear blue water pixels (seas, large lakes) from land biome stats
    const isWater = b - r > 12 && b >= g - 4 && lum < 155;
    if (isWater) continue;
    // Exclude very bright flat cloud tops
    if (lum > 228 && sat < 0.09) continue;

    sumR += r;
    sumG += g;
    sumB += b;
    sumSat += sat;
    sumLum += lum;
    count++;

    const exg = 2 * g - r - b;
    if (g >= r * 0.96 && g >= b * 1.05 && exg > 8 && sat > 0.07) {
      greenHits++;
      if (lum < 86) darkConiferHits++;
    }
    if (r >= g - 2 && g >= b + 4 && (r - b) >= 16 && lum >= 92 && exg < 10) {
      sandHits++;
    }
    if (lum >= 168 && sat < 0.20) {
      snowHits++;
    }
  }

  if (count < 16) {
    return fallbackRegionalBiomeFromLat(lat);
  }

  const inv = 1 / count;
  const meanR = sumR * inv;
  const meanG = sumG * inv;
  const meanB = sumB * inv;
  const meanSat = sumSat * inv;
  const meanLum = sumLum * inv;
  const greenFrac = greenHits * inv;
  const darkGreenFrac = darkConiferHits * inv;
  const sandFrac = sandHits * inv;
  const snowFrac = snowHits * inv;
  const absLat = Math.abs(lat);

  // Weak latitude bias: +0.08 aridity in subtropical belt, -0.06 in temperate/equatorial
  const latAridBias = absLat >= 15 && absLat <= 35 ? 0.08 : absLat >= 45 ? -0.08 : -0.03;
  const rawWarmth = clamp((meanR - meanG + 6) / 28, 0, 1);
  const rawBrightness = clamp((meanLum - 82) / 90, 0, 1);
  const aridity = clamp(
    (1 - greenFrac * 1.55) * 0.50 + sandFrac * 0.35 + rawWarmth * 0.15 + rawBrightness * 0.10 + latAridBias,
    0,
    1,
  );

  let biome: RegionalBiomeId;
  if (snowFrac >= 0.45 && (meanLum >= 158 || absLat >= 55)) {
    biome = 'snow';
  } else if (
    (greenFrac < 0.16 && (sandFrac >= 0.30 || (meanR > meanG + 5 && meanLum >= 95))) ||
    (aridity >= 0.68 && greenFrac < 0.22)
  ) {
    biome = 'arid';
  } else if (
    (greenFrac < 0.34 && (sandFrac >= 0.16 || aridity >= 0.48)) ||
    (meanR >= meanG + 2 && greenFrac < 0.38)
  ) {
    biome = 'semi_arid';
  } else if (darkGreenFrac >= 0.28 || (absLat >= 52 && greenFrac >= 0.28 && meanLum < 92)) {
    biome = 'boreal';
  } else {
    biome = 'temperate';
  }

  return {
    biome,
    meanR,
    meanG,
    meanB,
    meanSat,
    meanLum,
    greenFrac,
    sandFrac,
    aridity,
    confidence: clamp(count / 256, 0.4, 1.0),
    source: 'imagery',
  };
}

/** Shared in-memory cache + inflight deduplication for low-zoom regional biome tiles. */
export class RegionalBiomeCache {
  private readonly resolved = new Map<string, RegionalBiomeInfo>();
  private readonly inflight = new Map<string, Promise<RegionalBiomeInfo>>();
  private readonly targetZoom: number;

  constructor(targetZoom = REGIONAL_BIOME_ZOOM) {
    this.targetZoom = targetZoom;
  }

  peekForChunk(tile: TileCoord): RegionalBiomeInfo | undefined {
    const rt = regionalTileForChunk(tile, this.targetZoom);
    return this.resolved.get(tileKey(rt.z, rt.x, rt.y));
  }

  getForChunk(tile: TileCoord, decoder: ImageDecoder, signal?: AbortSignal): Promise<RegionalBiomeInfo> {
    const rt = regionalTileForChunk(tile, this.targetZoom);
    const rk = tileKey(rt.z, rt.x, rt.y);
    const cached = this.resolved.get(rk);
    if (cached) return Promise.resolve(cached);

    const existing = this.inflight.get(rk);
    if (existing) return existing;

    const centerLat = tileToLatLon(rt.x + 0.5, rt.y + 0.5, rt.z).lat;
    const p = fetchImageryTile(rt, decoder, signal)
      .then((img) => {
        const info = classifyRegionalBiome(img, centerLat);
        this.resolved.set(rk, info);
        this.inflight.delete(rk);
        return info;
      })
      .catch(() => {
        this.inflight.delete(rk);
        const fb = fallbackRegionalBiomeFromLat(centerLat);
        // Do not permanently poison the cache on transient aborts; cache only non-aborted failures briefly
        if (!signal?.aborted) this.resolved.set(rk, fb);
        return fb;
      });
    this.inflight.set(rk, p);
    return p;
  }

  clear(): void {
    this.resolved.clear();
    this.inflight.clear();
  }
}
