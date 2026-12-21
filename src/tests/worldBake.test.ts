import { describe, expect, it } from 'vitest';
import { tileKey, type TileCoord } from '../core/geo';
import type { DemTile, ImageDecoder, OsmChunkData, RgbaImage } from '../data/types';
import { bakeTile, computeHeightMinMax, tileBoundsLatLon } from '../worldBake/bakeTile';
import { bakeWorld, buildWorldCacheKey, computeWorldTileGrid } from '../worldBake/bakeWorld';
import type { BakeProgress } from '../worldBake/types';

function makeSyntheticImage(size = 32, r = 70, g = 105, b = 45): RgbaImage {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const isWaterStrip = y < Math.floor(size / 4);
      data[i] = isWaterStrip ? 30 : r + (x % 5);
      data[i + 1] = isWaterStrip ? 60 : g + (y % 5);
      data[i + 2] = isWaterStrip ? 140 : b;
      data[i + 3] = 255;
    }
  }
  return { width: size, height: size, data };
}

function makeSyntheticDem(tile: TileCoord, size = 16, baseM = 400): DemTile {
  const heights = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      heights[y * size + x] = baseM + x * 2 + y * 3;
    }
  }
  return {
    key: tileKey(tile.z, tile.x, tile.y),
    x: tile.x,
    y: tile.y,
    z: tile.z,
    width: size,
    height: size,
    heights,
  };
}

function makeNoopDecoder(): ImageDecoder {
  const img = makeSyntheticImage(32);
  return {
    decodeImage: async () => img,
    decodeUrl: async () => img,
  };
}

describe('worldBake', () => {
  it('computes a centered 5x5 grid of z13 tiles (~17 km square)', () => {
    const plan = computeWorldTileGrid(46.6535098, 25.0293113, 5, 13);
    expect(plan.tiles).toHaveLength(25);
    expect(plan.worldBounds.widthM).toBeGreaterThan(15000);
    expect(plan.worldBounds.widthM).toBeLessThan(19000);
    expect(plan.worldBounds.depthM).toBeCloseTo(plan.worldBounds.widthM, 3);
    const center = plan.tiles.find((t) => t.gridX === 2 && t.gridY === 2)!;
    expect(center.coord.x).toBe(plan.origin.originTileX);
    expect(center.coord.y).toBe(plan.origin.originTileY);
    expect(center.distFromCenter).toBe(0);
  });

  it('builds stable cache keys keyed by rounded lat/lon and grid size', () => {
    const k1 = buildWorldCacheKey(46.6535098, 25.0293113, 5, 13);
    const k2 = buildWorldCacheKey(46.6535112, 25.0293108, 5, 13);
    const k3 = buildWorldCacheKey(46.6535098, 25.0293113, 3, 13);
    const k4 = buildWorldCacheKey(47.0, 25.0293113, 5, 13);
    expect(k1).toBe(k2);
    expect(k1).not.toBe(k3);
    expect(k1).not.toBe(k4);
  });

  it('computes tile lat/lon bounds and elevation min/max', () => {
    const b = tileBoundsLatLon({ z: 13, x: 4665, y: 2900 });
    expect(b.north).toBeGreaterThan(b.south);
    expect(b.east).toBeGreaterThan(b.west);
    expect(computeHeightMinMax(new Float32Array([120, 45, 310, 88]))).toEqual({
      minM: 45,
      maxM: 310,
    });
  });

  it('bakes a single tile into plain serializable TileData with OSM features', async () => {
    const coord: TileCoord = { z: 13, x: 4665, y: 2900 };
    const osm: OsmChunkData = {
      key: tileKey(coord.z, coord.x, coord.y),
      roads: [{ id: 1, kind: 'track', points: [{ lat: 46.65, lon: 25.02 }, { lat: 46.66, lon: 25.03 }] }],
      water: [],
      buildings: [],
    };
    const tile = await bakeTile({
      coord,
      gridX: 2,
      gridY: 2,
      decoder: makeNoopDecoder(),
      demFetcher: async (c) => makeSyntheticDem(c, 16, 650),
      imageryFetcher: async () => makeSyntheticImage(32),
      fetchOsm: async () => ({ data: osm, source: 'network' }),
      stylizeOutSize: 32,
    });

    expect(tile.key).toBe('13/4665/2900');
    expect(tile.sources).toEqual({ dem: 'network', imagery: 'network', osm: 'network' });
    expect(tile.heightmap.minM).toBe(650);
    expect(tile.heightmap.maxM).toBeGreaterThan(650);
    expect(tile.imagery.naturalized.width).toBe(32);
    expect(tile.imagery.stylized?.width).toBe(32);
    expect(tile.biomeMap.mask.length).toBe(32 * 32);
    expect(tile.waterMask.data.length).toBe(32 * 32);
    expect(tile.features.roads).toHaveLength(1);
    expect(tile.forest.size).toBe(128);
    expect(typeof tile.forest.coverage).toBe('number');
  });

  it('gracefully falls back to biome rules when Overpass/DEM/imagery fail', async () => {
    const tile = await bakeTile({
      coord: { z: 13, x: 4665, y: 2900 },
      gridX: 0,
      gridY: 0,
      decoder: makeNoopDecoder(),
      baseElevationFallbackM: 500,
      fallbackDemSize: 8,
      fallbackImagerySize: 16,
      demFetcher: async () => {
        throw new Error('DEM offline');
      },
      imageryFetcher: async () => {
        throw new Error('Imagery offline');
      },
      fetchOsm: async () => {
        throw new Error('Overpass 504');
      },
    });

    expect(tile.sources).toEqual({
      dem: 'fallback',
      imagery: 'fallback',
      osm: 'fallback-biome',
    });
    expect(tile.features.source).toBe('fallback-biome');
    expect(tile.features.failedReason).toContain('Overpass 504');
    expect(tile.heightmap.isFallback).toBe(true);
    expect(tile.heightmap.width).toBe(8);
    expect(tile.imagery.width).toBe(16);
    expect(tile.imagery.isFallback).toBe(true);
  });

  it('bakes all 25 tiles with progress callbacks and opens Overpass circuit breaker on repeated failure', async () => {
    const progressEvents: BakeProgress[] = [];
    let osmAttempts = 0;

    const world = await bakeWorld({
      lat: 46.6535098,
      lon: 25.0293113,
      gridSize: 5,
      zoom: 13,
      decoder: makeNoopDecoder(),
      tileConcurrency: 4,
      overpassCircuitBreakerFailures: 3,
      demFetcher: async (c) => makeSyntheticDem(c, 8, 500 + (c.x % 3) * 10),
      imageryFetcher: async () => makeSyntheticImage(16),
      fetchOsm: async () => {
        osmAttempts++;
        throw new Error('Overpass down');
      },
      onProgress: (p) => progressEvents.push(p),
    });

    expect(world.tiles).toHaveLength(25);
    expect(world.stats.osmTilesFallback).toBe(25);
    expect(world.stats.osmTilesOk).toBe(0);
    expect(osmAttempts).toBeLessThan(25);
    expect(world.stats.minElevationM).toBeGreaterThanOrEqual(500);
    expect(world.stats.maxElevationM).toBeGreaterThan(world.stats.minElevationM);
    expect(world.stats.waterRatio).toBe(0);

    const last = progressEvents[progressEvents.length - 1];
    expect(last.phase).toBe('done');
    expect(last.completedTiles).toBe(25);
    expect(last.fraction).toBe(1);

    // Row-major ordering check
    for (let gy = 0; gy < 5; gy++) {
      for (let gx = 0; gx < 5; gx++) {
        const t = world.tiles[gy * 5 + gx];
        expect(t.gridX).toBe(gx);
        expect(t.gridY).toBe(gy);
      }
    }
  });
});
