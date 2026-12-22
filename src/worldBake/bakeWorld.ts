/**
 * Bakes a bounded 5x5 grid of z13 tiles (~17 km square) centered on lat/lon.
 * Handles center-outward ordering, throttled Overpass calls with retry + mirror
 * fallback (reusing OverpassClient), graceful fallback to biome rules, and
 * progress reporting.
 * ZERO Three.js imports.
 */

import { CONFIG, type AppConfig } from '../config';
import { createWorldOrigin, tileKey, type TileCoord, type WorldOrigin } from '../core/geo';
import { PriorityFetchQueue } from '../data/fetcher';
import { createBrowserImageDecoder } from '../data/imagery';
import { OverpassClient, type OverpassBounds } from '../data/overpass';
import { RegionalBiomeCache, type RegionalBiomeInfo } from '../data/regionalBiome';
import type { DemTile, ImageDecoder, OsmChunkData, RgbaImage, TileKey } from '../data/types';
import { bakeTile, type BakeTileOsmResult } from './bakeTile';
import { polishWorldWaterAndCoastlines } from './polishWorld';
import {
  WORLD_BAKE_VERSION,
  WORLD_GRID_SIZE,
  WORLD_ZOOM,
  type BakeProgress,
  type TileData,
  type WorldBoundsM,
  type WorldData,
  type WorldStats,
} from './types';

export interface GridTileSpec {
  gridX: number;
  gridY: number;
  coord: TileCoord;
  distFromCenter: number;
}

export interface WorldGridPlan {
  origin: WorldOrigin;
  tiles: GridTileSpec[];
  worldBounds: WorldBoundsM;
}

export interface BakeWorldOptions {
  lat: number;
  lon: number;
  gridSize?: number;
  zoom?: number;
  decoder?: ImageDecoder;
  config?: Partial<AppConfig>;
  overpassClient?: OverpassClient;
  overpassMirrors?: string[];
  overpassPauseMs?: number;
  overpassMaxConcurrency?: number;
  /** Optional custom OSM loader (used by tests). */
  fetchOsm?: (
    key: TileKey,
    bounds: OverpassBounds,
    priority: number,
    signal?: AbortSignal,
  ) => Promise<BakeTileOsmResult | OsmChunkData>;
  /** Concurrency for DEM/imagery tile downloads (Overpass is throttled separately). */
  tileConcurrency?: number;
  /** Stop hitting Overpass after this many consecutive tile failures and use biome rules. */
  overpassCircuitBreakerFailures?: number;
  stylizeOutSize?: number;
  computeForest?: boolean;
  demFetcher?: (tile: TileCoord, decoder: ImageDecoder, signal?: AbortSignal) => Promise<DemTile>;
  imageryFetcher?: (tile: TileCoord, decoder: ImageDecoder, signal?: AbortSignal) => Promise<RgbaImage>;
  /** Manual water mode: skip painting OSM water/coastlines/beach strips into baked imagery. */
  manualWaterMode?: boolean;
  onProgress?: (progress: BakeProgress) => void;
  signal?: AbortSignal;
}

export function buildWorldCacheKey(
  lat: number,
  lon: number,
  gridSize = WORLD_GRID_SIZE,
  zoom = WORLD_ZOOM,
): string {
  const latKey = lat.toFixed(5);
  const lonKey = lon.toFixed(5);
  return `v${WORLD_BAKE_VERSION}:z${zoom}:${gridSize}x${gridSize}:${latKey},${lonKey}`;
}

export function computeWorldTileGrid(
  lat: number,
  lon: number,
  gridSize = WORLD_GRID_SIZE,
  zoom = WORLD_ZOOM,
): WorldGridPlan {
  const size = Math.max(1, Math.round(gridSize));
  const origin = createWorldOrigin(lat, lon, zoom);
  const half = Math.floor(size / 2);
  const tiles: GridTileSpec[] = [];

  for (let gridY = 0; gridY < size; gridY++) {
    const dy = gridY - half;
    for (let gridX = 0; gridX < size; gridX++) {
      const dx = gridX - half;
      tiles.push({
        gridX,
        gridY,
        coord: {
          z: zoom,
          x: origin.originTileX + dx,
          y: origin.originTileY + dy,
        },
        distFromCenter: Math.hypot(dx, dy),
      });
    }
  }

  const minX = -half * origin.tileSizeM;
  const minZ = -half * origin.tileSizeM;
  const widthM = size * origin.tileSizeM;
  const depthM = size * origin.tileSizeM;

  return {
    origin,
    tiles,
    worldBounds: {
      minX,
      maxX: minX + widthM,
      minZ,
      maxZ: minZ + depthM,
      widthM,
      depthM,
    },
  };
}

export function computeWorldStats(tiles: ReadonlyArray<TileData>): WorldStats {
  let minElevationM = Infinity;
  let maxElevationM = -Infinity;
  let waterPixels = 0;
  let totalPixels = 0;
  let forestSum = 0;
  let osmTilesOk = 0;
  let osmTilesFallback = 0;
  let demFallbackTiles = 0;
  let imageryFallbackTiles = 0;

  const totalFeatures = {
    roads: 0,
    water: 0,
    coastlines: 0,
    buildings: 0,
    areas: 0,
    agricultural: 0,
    railways: 0,
    woodland: 0,
  };

  for (const t of tiles) {
    if (t.heightmap.minM < minElevationM) minElevationM = t.heightmap.minM;
    if (t.heightmap.maxM > maxElevationM) maxElevationM = t.heightmap.maxM;
    if (t.sources.dem === 'fallback') demFallbackTiles++;
    if (t.sources.imagery === 'fallback') imageryFallbackTiles++;
    if (t.sources.osm === 'fallback-biome') osmTilesFallback++;
    else osmTilesOk++;

    const wm = t.waterMask.data;
    totalPixels += wm.length;
    for (let i = 0; i < wm.length; i++) {
      if (wm[i]) waterPixels++;
    }
    forestSum += t.forest.coverage;

    totalFeatures.roads += t.features.roads.length;
    totalFeatures.water += t.features.water.length;
    totalFeatures.coastlines += t.features.coastlines.length;
    totalFeatures.buildings += t.features.buildings.length;
    totalFeatures.areas += t.features.areas.length;
    totalFeatures.agricultural += t.features.agricultural.length;
    totalFeatures.railways += t.features.railways.length;
    totalFeatures.woodland += t.features.woodland.length;
  }

  const count = Math.max(1, tiles.length);
  return {
    minElevationM: Number.isFinite(minElevationM) ? minElevationM : 0,
    maxElevationM: Number.isFinite(maxElevationM) ? maxElevationM : 0,
    waterRatio: totalPixels > 0 ? waterPixels / totalPixels : 0,
    forestRatio: forestSum / count,
    osmTilesOk,
    osmTilesFallback,
    demFallbackTiles,
    imageryFallbackTiles,
    totalFeatures,
  };
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
}

export async function bakeWorld(opts: BakeWorldOptions): Promise<WorldData> {
  const cfg = { ...CONFIG, ...opts.config };
  const gridSize = opts.gridSize ?? WORLD_GRID_SIZE;
  const zoom = opts.zoom ?? WORLD_ZOOM;
  const decoder = opts.decoder ?? createBrowserImageDecoder();
  const signal = opts.signal;
  const onProgress = opts.onProgress;

  throwIfAborted(signal);

  const plan = computeWorldTileGrid(opts.lat, opts.lon, gridSize, zoom);
  const totalTiles = plan.tiles.length;
  const cacheKey = buildWorldCacheKey(opts.lat, opts.lon, gridSize, zoom);

  // Bake center tile first so fallback DEM elevation has a real anchor if available
  const orderedSpecs = plan.tiles
    .slice()
    .sort((a, b) => a.distFromCenter - b.distFromCenter || a.gridY - b.gridY || a.gridX - b.gridX);

  const ownsOverpass = !opts.overpassClient && !opts.fetchOsm;
  const overpassClient =
    opts.fetchOsm
      ? undefined
      : (opts.overpassClient ??
        new OverpassClient(
          opts.overpassPauseMs ?? cfg.OVERPASS_PAUSE_MS,
          opts.overpassMirrors,
          opts.overpassMaxConcurrency ?? 1,
        ));

  const onAbort = () => {
    overpassClient?.clearPending();
    queue.clear();
  };
  const tileConcurrency = Math.max(1, opts.tileConcurrency ?? cfg.FETCH_CONCURRENCY);
  const queue = new PriorityFetchQueue(tileConcurrency);
  signal?.addEventListener('abort', onAbort, { once: true });

  const emitProgress = (
    completedTiles: number,
    phase: BakeProgress['phase'],
    message: string,
    activeTileKey?: TileKey,
  ) => {
    onProgress?.({
      completedTiles,
      totalTiles,
      activeTileKey,
      phase,
      fraction: totalTiles > 0 ? Math.min(1, completedTiles / totalTiles) : 1,
      message,
    });
  };

  emitProgress(0, 'init', `Preparing ${gridSize}x${gridSize} world (${totalTiles} tiles)...`);

  try {
    // Pre-fetch shared low-zoom regional biome parent tiles once
    const regionalCache = new RegionalBiomeCache();
    const regionalByTile = new Map<TileKey, RegionalBiomeInfo>();
    await Promise.all(
      orderedSpecs.map(async (spec) => {
        const key = tileKey(spec.coord.z, spec.coord.x, spec.coord.y);
        const info = await regionalCache.getForChunk(spec.coord, decoder, signal);
        regionalByTile.set(key, info);
      }),
    );
    throwIfAborted(signal);

    const results = new Array<TileData>(totalTiles);
    let completedTiles = 0;
    let baseElevationFallbackM = 0;
    let consecutiveOsmFailures = 0;
    const circuitLimit = opts.overpassCircuitBreakerFailures ?? 5;
    let overpassTripped = false;

    const runOne = async (spec: GridTileSpec, priorityIdx: number): Promise<TileData> => {
      const key = tileKey(spec.coord.z, spec.coord.x, spec.coord.y);
      const tile = await bakeTile({
        coord: spec.coord,
        gridX: spec.gridX,
        gridY: spec.gridY,
        decoder,
        overpassClient,
        fetchOsm: opts.fetchOsm,
        skipOsm: overpassTripped,
        skipOsmReason: overpassTripped ? 'Overpass circuit breaker open; biome rules used' : undefined,
        regionalBiome: regionalByTile.get(key),
        regionalBiomeCache: regionalCache,
        baseElevationFallbackM,
        priority: priorityIdx,
        treeLineM: cfg.TREE_LINE_M,
        enableNaturalize: cfg.ENABLE_NATURALIZE,
        cloudStrength: cfg.NATURALIZE_CLOUD_STRENGTH,
        urbanStrength: cfg.NATURALIZE_URBAN_STRENGTH,
        farmlandEnabled: cfg.ENABLE_NATURALIZE_FARMLAND,
        farmlandStrength: cfg.NATURALIZE_FARMLAND_STRENGTH,
        stylizeOutSize: opts.stylizeOutSize,
        satDitherStrength: cfg.SAT_DITHER_STRENGTH,
        satDesaturate: cfg.SAT_DESATURATE,
        computeForest: opts.computeForest ?? true,
        demFetcher: opts.demFetcher,
        imageryFetcher: opts.imageryFetcher,
        manualWaterMode: opts.manualWaterMode,
        signal,
        onPhase: (phase) => {
          emitProgress(
            completedTiles,
            phase,
            `Baking tile ${completedTiles + 1}/${totalTiles} (${phase})`,
            key,
          );
        },
      });

      if (tile.sources.osm === 'fallback-biome') {
        if (!overpassTripped) {
          consecutiveOsmFailures++;
          if (consecutiveOsmFailures >= circuitLimit) {
            overpassTripped = true;
            if (ownsOverpass) overpassClient?.clearPending();
          }
        }
      } else {
        consecutiveOsmFailures = 0;
      }

      const rowMajorIdx = spec.gridY * gridSize + spec.gridX;
      results[rowMajorIdx] = tile;
      completedTiles++;
      const suffix = tile.sources.osm === 'fallback-biome' ? ' [biome fallback]' : '';
      emitProgress(
        completedTiles,
        completedTiles >= totalTiles ? 'done' : 'naturalize',
        `Baked ${completedTiles}/${totalTiles} tiles${suffix}`,
        key,
      );
      return tile;
    };

    // Bake center tile first to establish a real fallback elevation anchor
    const centerSpec = orderedSpecs[0];
    const centerTile = await runOne(centerSpec, 0);
    if (centerTile.sources.dem === 'network') {
      baseElevationFallbackM = (centerTile.heightmap.minM + centerTile.heightmap.maxM) * 0.5;
    }

    // Bake remaining 24 tiles through PriorityFetchQueue (nearest-first)
    const rest = orderedSpecs.slice(1);
    await Promise.all(
      rest.map((spec, i) => {
        const key = `bake:${tileKey(spec.coord.z, spec.coord.x, spec.coord.y)}`;
        return queue.enqueue(
          key,
          spec.distFromCenter,
          () => runOne(spec, i + 1),
          0,
        );
      }),
    );

    const worldData: WorldData = {
      version: WORLD_BAKE_VERSION,
      cacheKey,
      center: { lat: opts.lat, lon: opts.lon },
      zoom,
      gridSize,
      origin: plan.origin,
      worldBounds: plan.worldBounds,
      createdAt: Date.now(),
      tiles: results,
      stats: computeWorldStats(results),
    };
    polishWorldWaterAndCoastlines(worldData, { manualWaterMode: opts.manualWaterMode });
    worldData.stats = computeWorldStats(results);
    emitProgress(totalTiles, 'done', `World baked (${totalTiles} tiles).`);
    return worldData;
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (ownsOverpass) {
      overpassClient?.clearPending();
    }
    queue.clear();
  }
}
