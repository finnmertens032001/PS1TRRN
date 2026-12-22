/**
 * Bakes a single z13 tile into plain serializable TileData:
 * fetches DEM, imagery, and Overpass features (with graceful fallbacks),
 * runs naturalizeSatelliteBuffer, and computes the tile forest field.
 * ZERO Three.js or DOM imports (reuses existing src/data and src/world/forestField).
 */

import { tileKey, tileToLatLon, type TileCoord } from '../core/geo';
import { createFallbackDemTile, fetchDemTile } from '../data/elevation';
import { createFallbackImageryTile, fetchImageryTile } from '../data/imagery';
import { MASK_NATURAL, naturalizeSatelliteBuffer, type NaturalizeResult } from '../data/naturalize';
import type { OverpassBounds, OverpassClient } from '../data/overpass';
import {
  fallbackRegionalBiomeFromLat,
  type RegionalBiomeCache,
  type RegionalBiomeInfo,
} from '../data/regionalBiome';
import { stylizeSatelliteBuffer } from '../data/satStyle';
import type { DemTile, ImageDecoder, OsmChunkData, RgbaImage, TileKey } from '../data/types';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import { computeForestField } from '../world/forestField';
import type {
  BakeProgressPhase,
  TileData,
  TileFeatureList,
  TileForestMap,
  TileHeightmap,
} from './types';

export interface BakeTileOsmResult {
  data: OsmChunkData;
  source: 'network' | 'idb';
}

export interface BakeTileOptions {
  coord: TileCoord;
  gridX: number;
  gridY: number;
  decoder: ImageDecoder;
  overpassClient?: OverpassClient;
  /** Optional custom OSM loader (used by tests or throttled world wrappers). */
  fetchOsm?: (
    key: TileKey,
    bounds: OverpassBounds,
    priority: number,
    signal?: AbortSignal,
  ) => Promise<BakeTileOsmResult | OsmChunkData>;
  /** Skip Overpass fetch and immediately fall back to biome rules. */
  skipOsm?: boolean;
  skipOsmReason?: string;
  regionalBiome?: RegionalBiomeInfo;
  regionalBiomeCache?: RegionalBiomeCache;
  baseElevationFallbackM?: number;
  priority?: number;
  treeLineM?: number;
  enableNaturalize?: boolean;
  cloudStrength?: number;
  urbanStrength?: number;
  farmlandEnabled?: boolean;
  farmlandStrength?: number;
  /** Optional output size for PSX-stylized satellite texture (omitted if not requested). */
  stylizeOutSize?: number;
  satDitherStrength?: number;
  satDesaturate?: number;
  /** Compute compact forest density/species field from raw+naturalized imagery + OSM. */
  computeForest?: boolean;
  fallbackDemSize?: number;
  fallbackImagerySize?: number;
  demFetcher?: (tile: TileCoord, decoder: ImageDecoder, signal?: AbortSignal) => Promise<DemTile>;
  imageryFetcher?: (tile: TileCoord, decoder: ImageDecoder, signal?: AbortSignal) => Promise<RgbaImage>;
  /** Manual water mode: skip protecting/painting OSM water into imagery. */
  manualWaterMode?: boolean;
  signal?: AbortSignal;
  onPhase?: (phase: BakeProgressPhase) => void;
}

export function tileBoundsLatLon(tile: TileCoord): OverpassBounds {
  const nw = tileToLatLon(tile.x, tile.y, tile.z);
  const se = tileToLatLon(tile.x + 1, tile.y + 1, tile.z);
  return {
    north: nw.lat,
    west: nw.lon,
    south: se.lat,
    east: se.lon,
  };
}

export function emptyOsmChunkData(key: TileKey): OsmChunkData {
  return {
    key,
    roads: [],
    water: [],
    coastlines: [],
    buildings: [],
    areas: [],
    agricultural: [],
    railways: [],
    woodland: [],
  };
}

export function computeHeightMinMax(heights: Float32Array): { minM: number; maxM: number } {
  let minM = Infinity;
  let maxM = -Infinity;
  for (let i = 0; i < heights.length; i++) {
    const h = heights[i];
    if (!Number.isFinite(h)) continue;
    if (h < minM) minM = h;
    if (h > maxM) maxM = h;
  }
  if (!Number.isFinite(minM) || !Number.isFinite(maxM)) {
    return { minM: 0, maxM: 0 };
  }
  return { minM, maxM };
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
}

function isAbortError(err: unknown): boolean {
  return Boolean(err && typeof err === 'object' && (err as { name?: string }).name === 'AbortError');
}

function buildEmptyNaturalizeResult(
  raw: RgbaImage,
  regionalBiome: RegionalBiomeInfo,
): NaturalizeResult {
  const total = raw.width * raw.height;
  const mask = new Uint8Array(total);
  mask.fill(MASK_NATURAL);
  const waterMask = new Uint8Array(total);
  const biome =
    regionalBiome.biome === 'arid'
      ? 'sand'
      : regionalBiome.biome === 'snow'
        ? 'snow'
        : 'grass';
  return {
    image: { width: raw.width, height: raw.height, data: new Uint8ClampedArray(raw.data) },
    mask,
    waterMask,
    stats: {
      totalPixels: total,
      artificialPixels: 0,
      agriculturalPixels: 0,
      cloudPixels: 0,
      shadowPixels: 0,
      osmMaskPixels: 0,
      heuristicMaskPixels: 0,
      maskedRatio: 0,
      biome,
    },
  };
}

function toFeatureList(
  osm: OsmChunkData,
  source: TileFeatureList['source'],
  failedReason?: string,
): TileFeatureList {
  return {
    source,
    ...(failedReason ? { failedReason } : {}),
    roads: osm.roads,
    water: osm.water,
    coastlines: osm.coastlines ?? [],
    buildings: osm.buildings,
    areas: osm.areas ?? [],
    agricultural: osm.agricultural ?? [],
    railways: osm.railways ?? [],
    woodland: osm.woodland ?? [],
  };
}

function emptyForestMap(size = 128): TileForestMap {
  const len = size * size;
  return {
    size,
    density: new Uint8Array(len),
    species: new Uint8Array(len),
    heightScale: new Uint8Array(len),
    shrubDensity: new Uint8Array(len),
    coverage: 0,
  };
}

async function resolveOsm(
  key: TileKey,
  bounds: OverpassBounds,
  opts: BakeTileOptions,
): Promise<{ osm: OsmChunkData; source: TileFeatureList['source']; failedReason?: string }> {
  if (opts.skipOsm) {
    return {
      osm: emptyOsmChunkData(key),
      source: 'fallback-biome',
      failedReason: opts.skipOsmReason ?? 'Overpass skipped',
    };
  }
  const priority = opts.priority ?? 0;
  try {
    if (opts.fetchOsm) {
      const res = await opts.fetchOsm(key, bounds, priority, opts.signal);
      if ('data' in res && 'source' in res) {
        return { osm: res.data, source: res.source };
      }
      return { osm: res, source: 'network' };
    }
    if (opts.overpassClient) {
      const osm = await opts.overpassClient.requestChunk(key, bounds, priority);
      const status = opts.overpassClient.getStatus(key);
      const source = status?.source === 'idb' ? 'idb' : 'network';
      return { osm, source };
    }
    return {
      osm: emptyOsmChunkData(key),
      source: 'fallback-biome',
      failedReason: 'No Overpass client configured',
    };
  } catch (err) {
    if (isAbortError(err) || opts.signal?.aborted) throw err;
    const msg = err instanceof Error ? err.message : String(err);
    return {
      osm: emptyOsmChunkData(key),
      source: 'fallback-biome',
      failedReason: msg,
    };
  }
}

export async function bakeTile(opts: BakeTileOptions): Promise<TileData> {
  const { coord, gridX, gridY, decoder, signal, onPhase } = opts;
  throwIfAborted(signal);

  const key = tileKey(coord.z, coord.x, coord.y);
  const bounds = tileBoundsLatLon(coord);
  const centerLat = (bounds.north + bounds.south) * 0.5;
  const fallbackDemSize = opts.fallbackDemSize ?? 64;
  const fallbackImagerySize = opts.fallbackImagerySize ?? 256;
  const baseElev = opts.baseElevationFallbackM ?? 0;
  const treeLineM = opts.treeLineM ?? 1800;

  const demFetch = opts.demFetcher ?? fetchDemTile;
  const imgFetch = opts.imageryFetcher ?? fetchImageryTile;

  onPhase?.('dem');
  const demPromise: Promise<{ dem: DemTile; source: 'network' | 'fallback' }> = demFetch(
    coord,
    decoder,
    signal,
  )
    .then((dem) => ({ dem, source: (dem.isFallback ? 'fallback' : 'network') as 'network' | 'fallback' }))
    .catch((err) => {
      if (isAbortError(err) || signal?.aborted) throw err;
      return { dem: createFallbackDemTile(coord, fallbackDemSize, baseElev), source: 'fallback' as const };
    });

  onPhase?.('imagery');
  const imgPromise: Promise<{ img: RgbaImage; source: 'network' | 'fallback' }> = imgFetch(
    coord,
    decoder,
    signal,
  )
    .then((img) => ({ img, source: 'network' as const }))
    .catch((err) => {
      if (isAbortError(err) || signal?.aborted) throw err;
      return { img: createFallbackImageryTile(coord, fallbackImagerySize), source: 'fallback' as const };
    });

  const biomePromise: Promise<RegionalBiomeInfo> = opts.regionalBiome
    ? Promise.resolve(opts.regionalBiome)
    : opts.regionalBiomeCache
      ? opts.regionalBiomeCache.getForChunk(coord, decoder, signal)
      : Promise.resolve(fallbackRegionalBiomeFromLat(centerLat));

  onPhase?.('osm');
  const osmPromise = resolveOsm(key, bounds, opts);

  const [demRes, imgRes, regionalBiomeInfo, osmRes] = await Promise.all([
    demPromise,
    imgPromise,
    biomePromise,
    osmPromise,
  ]);
  throwIfAborted(signal);

  const { minM, maxM } = computeHeightMinMax(demRes.dem.heights);
  const heightmap: TileHeightmap = {
    width: demRes.dem.width,
    height: demRes.dem.height,
    heights: demRes.dem.heights,
    minM,
    maxM,
    isFallback: demRes.source === 'fallback',
  };

  onPhase?.('naturalize');
  const useOsmForNaturalize = osmRes.source !== 'fallback-biome';
  const natResult: NaturalizeResult =
    opts.enableNaturalize === false
      ? buildEmptyNaturalizeResult(imgRes.img, regionalBiomeInfo)
      : naturalizeSatelliteBuffer(imgRes.img, {
          tile: coord,
          osm: useOsmForNaturalize ? osmRes.osm : undefined,
          dem: demRes.dem,
          treeLineM,
          cloudStrength: opts.cloudStrength ?? 0.75,
          urbanStrength: opts.urbanStrength ?? 0.75,
          farmlandEnabled: opts.farmlandEnabled ?? true,
          farmlandStrength: opts.farmlandStrength ?? 0.8,
          regionalBiome: regionalBiomeInfo.biome,
          skipOsmWater: opts.manualWaterMode,
        });
  throwIfAborted(signal);

  const stylized = opts.stylizeOutSize
    ? stylizeSatelliteBuffer(
        natResult.image,
        opts.stylizeOutSize,
        EARTHY_TERRAIN_PALETTE,
        opts.satDitherStrength ?? 0.28,
        opts.satDesaturate ?? 0.14,
      )
    : undefined;

  let forest: TileForestMap;
  if (opts.computeForest === false) {
    forest = emptyForestMap();
  } else {
    onPhase?.('forest');
    const field = computeForestField({
      tile: coord,
      satActive: natResult.image,
      satRaw: imgRes.img,
      dem: demRes.dem,
      treeLineM,
      mask: natResult.mask,
      waterMask: natResult.waterMask,
      regionalBiome: regionalBiomeInfo.biome,
      osm: useOsmForNaturalize ? osmRes.osm : undefined,
      excludeRoads: true,
      excludeBuildings: true,
    });
    forest = {
      size: field.size,
      density: field.density,
      species: field.species,
      heightScale: field.heightScale,
      shrubDensity: field.shrubDensity,
      coverage: field.coverage,
    };
  }

  return {
    key,
    gridX,
    gridY,
    coord: { z: coord.z, x: coord.x, y: coord.y },
    bounds,
    heightmap,
    imagery: {
      width: natResult.image.width,
      height: natResult.image.height,
      naturalized: natResult.image,
      ...(stylized ? { stylized } : {}),
      isFallback: imgRes.source === 'fallback',
    },
    biomeMap: {
      width: natResult.image.width,
      height: natResult.image.height,
      mask: natResult.mask,
      primaryBiome: natResult.stats.biome,
      regionalBiome: regionalBiomeInfo.biome,
      naturalMedianLum: natResult.stats.naturalMedianLum,
      fillMeanLum: natResult.stats.fillMeanLum,
    },
    waterMask: {
      width: natResult.image.width,
      height: natResult.image.height,
      data: natResult.waterMask,
    },
    features: toFeatureList(osmRes.osm, osmRes.source, osmRes.failedReason),
    forest,
    naturalizeStats: natResult.stats,
    regionalBiomeInfo,
    sources: {
      dem: demRes.source,
      imagery: imgRes.source,
      osm: osmRes.source,
    },
  };
}
