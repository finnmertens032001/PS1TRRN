import { describe, expect, it } from 'vitest';
import { createWorldOrigin, worldToLatLon } from '../core/geo';
import {
  extractOsmSuggestions,
  floodFillWaterMask,
  guessLineWaterKind,
  guessPolygonWaterKind,
  runMagicWand,
  type RgbaBuffer,
} from '../waterEditor/smartSelect';
import { WORLD_BAKE_VERSION, type TileData, type WorldData } from '../worldBake/types';

function makeWaterWorld(): WorldData {
  const center = { lat: 47.0, lon: -122.0 };
  const origin = { ...createWorldOrigin(center.lat, center.lon, 13), tileSizeM: 1000 };
  const worldBounds = {
    minX: -1000,
    maxX: 1000,
    minZ: -1000,
    maxZ: 1000,
    widthM: 2000,
    depthM: 2000,
  };
  const makeTile = (gx: number, gy: number, withOsm: boolean): TileData => ({
    key: `${gx},${gy}`,
    gridX: gx,
    gridY: gy,
    coord: { z: 13, x: gx, y: gy },
    bounds: { south: 46.9, north: 47.1, west: -122.1, east: -121.9 },
    heightmap: { width: 8, height: 8, heights: new Float32Array(64).fill(12), minM: 12, maxM: 12, isFallback: false },
    imagery: {
      width: 8,
      height: 8,
      naturalized: { width: 8, height: 8, data: new Uint8ClampedArray(64 * 4) },
      isFallback: false,
    },
    biomeMap: {
      width: 8,
      height: 8,
      mask: new Uint8Array(64),
      primaryBiome: 'grass',
      regionalBiome: 'temperate',
    },
    waterMask: { width: 8, height: 8, data: new Uint8Array(64) },
    features: {
      source: 'network',
      roads: [],
      water: withOsm
        ? [
            {
              id: 1,
              kind: 'lake',
              isArea: true,
              points: [
                worldToLatLon(-200, -200, origin),
                worldToLatLon(200, -200, origin),
                worldToLatLon(200, 200, origin),
                worldToLatLon(-200, 200, origin),
              ],
              source: 'osm',
            },
            {
              id: 2,
              kind: 'river',
              isArea: false,
              points: [
                worldToLatLon(300, -400, origin),
                worldToLatLon(300, 400, origin),
              ],
              widthM: 18,
              source: 'osm',
            },
          ]
        : [],
      coastlines: [],
      buildings: [],
      areas: [],
      agricultural: [],
      railways: [],
      woodland: [],
    },
    forest: {
      size: 4,
      density: new Uint8Array(16),
      species: new Uint8Array(16),
      heightScale: new Uint8Array(16),
      shrubDensity: new Uint8Array(16),
      coverage: 0,
    },
    naturalizeStats: {
      totalPixels: 64,
      artificialPixels: 0,
      agriculturalPixels: 0,
      cloudPixels: 0,
      shadowPixels: 0,
      osmMaskPixels: 0,
      heuristicMaskPixels: 0,
      maskedRatio: 0,
      biome: 'grass',
      naturalMedianLum: 100,
      fillMeanLum: 100,
    },
    regionalBiomeInfo: {
      biome: 'temperate',
      meanR: 90,
      meanG: 112,
      meanB: 72,
      meanSat: 0.35,
      meanLum: 100,
      greenFrac: 0.7,
      sandFrac: 0.05,
      aridity: 0.3,
      confidence: 1,
      source: 'latitude',
    },
    sources: { dem: 'network', imagery: 'network', osm: 'network' },
  });

  const tiles = [makeTile(0, 0, true), makeTile(1, 0, false), makeTile(0, 1, false), makeTile(1, 1, false)];
  return {
    version: WORLD_BAKE_VERSION,
    cacheKey: 'wand-test',
    center,
    zoom: 13,
    gridSize: 2,
    origin,
    worldBounds,
    createdAt: 0,
    tiles,
    stats: {
      minElevationM: 12,
      maxElevationM: 12,
      waterRatio: 0,
      forestRatio: 0,
      osmTilesOk: 4,
      osmTilesFallback: 0,
      demFallbackTiles: 0,
      imageryFallbackTiles: 0,
      totalFeatures: { roads: 0, water: 2, coastlines: 0, buildings: 0, areas: 0, agricultural: 0, railways: 0, woodland: 0 },
    },
  };
}

function makeLakeImageWithIsland(size = 80): RgbaBuffer {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = x - size / 2;
      const dy = y - size / 2;
      const d = Math.hypot(dx, dy);
      const isLake = d <= size * 0.34;
      const isIsland = d <= size * 0.10;
      const o = (y * size + x) * 4;
      if (isLake && !isIsland) {
        // Blue water crossing the center tile seam at x = size / 2
        data[o] = 28;
        data[o + 1] = 68;
        data[o + 2] = 104;
      } else {
        // Green land
        data[o] = 74;
        data[o + 1] = 112;
        data[o + 2] = 56;
      }
      data[o + 3] = 255;
    }
  }
  return { width: size, height: size, data };
}

describe('waterEditor Phase 3', () => {
  it('flood-fills seamlessly across tile borders and stops at land color edges', () => {
    const img = makeLakeImageWithIsland(80);
    // Seed on west side of tile boundary (x=26, y=40), should flood across x=40 to east side
    const fill = floodFillWaterMask(img, 26, 40, 20);
    expect(fill.touchesBorder).toBe(false);
    expect(fill.minX).toBeLessThan(20);
    expect(fill.maxX).toBeGreaterThan(55); // crossed center seam!
    // Island center stays excluded
    expect(fill.mask[40 * 80 + 40]).toBe(0);
  });

  it('runMagicWand extracts a smoothed editable polygon with island holes', () => {
    const world = makeWaterWorld();
    const img = makeLakeImageWithIsland(80);
    const result = runMagicWand(img, world, 0.32, 0.5, { tolerance: 20, smoothIterations: 2 });
    expect(result).not.toBeNull();
    expect(result!.shape.tool).toBe('polygon');
    expect(result!.shape.outer.length).toBeGreaterThanOrEqual(8);
    expect(result!.shape.holes.length).toBeGreaterThanOrEqual(1);
    expect(result!.shape.kind).toBe('lake');
  });

  it('guesses polygon and line water kinds accurately', () => {
    const bounds = { minX: -1500, maxX: 1500, minZ: -1500, maxZ: 1500, widthM: 3000, depthM: 3000 };
    expect(
      guessPolygonWaterKind(
        [
          { x: -1500, z: -1500 },
          { x: 1000, z: -1500 },
          { x: 1000, z: 1500 },
          { x: -1500, z: 1500 },
        ],
        bounds,
        0,
      ),
    ).toBe('ocean');
    expect(
      guessPolygonWaterKind(
        [
          { x: -1500, z: -500 },
          { x: -500, z: -500 },
          { x: -500, z: 500 },
          { x: -1500, z: 500 },
        ],
        bounds,
        0,
      ),
    ).toBe('sea');
    expect(
      guessPolygonWaterKind(
        [
          { x: 0, z: 0 },
          { x: 100, z: 0 },
          { x: 100, z: 100 },
          { x: 0, z: 100 },
        ],
        bounds,
        40,
      ),
    ).toBe('pond');
    expect(
      guessPolygonWaterKind(
        [
          { x: -40, z: -600 },
          { x: 40, z: -600 },
          { x: 40, z: 600 },
          { x: -40, z: 600 },
        ],
        bounds,
        25,
      ),
    ).toBe('wide_river');

    expect(guessLineWaterKind('canal', 15)).toBe('canal');
    expect(guessLineWaterKind('stream', 5)).toBe('stream');
    expect(guessLineWaterKind('river', 28)).toBe('river');
  });

  it('extracts OSM suggestions without mutating the source world', () => {
    const world = makeWaterWorld();
    const origCount = world.tiles[0].features.water.length;
    const suggestions = extractOsmSuggestions(world);
    expect(suggestions.length).toBe(2);
    expect(suggestions.some((s) => s.shape.tool === 'polygon')).toBe(true);
    expect(suggestions.some((s) => s.shape.tool === 'line')).toBe(true);
    expect(world.tiles[0].features.water.length).toBe(origCount);
  });
});
