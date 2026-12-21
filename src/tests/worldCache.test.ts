import { describe, expect, it } from 'vitest';
import { tileKey, type TileCoord } from '../core/geo';
import type { DemTile, ImageDecoder, RgbaImage } from '../data/types';
import {
  createMemoryWorldCache,
  loadOrBakeWorld,
} from '../worldCache/worldCache';

function makeImg(size = 16): RgbaImage {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    data[i * 4] = 65;
    data[i * 4 + 1] = 100;
    data[i * 4 + 2] = 42;
    data[i * 4 + 3] = 255;
  }
  return { width: size, height: size, data };
}

function makeDem(tile: TileCoord, size = 8): DemTile {
  return {
    key: tileKey(tile.z, tile.x, tile.y),
    x: tile.x,
    y: tile.y,
    z: tile.z,
    width: size,
    height: size,
    heights: new Float32Array(size * size).fill(350),
  };
}

function makeDecoder(onCall: () => void): ImageDecoder {
  const img = makeImg(16);
  return {
    decodeImage: async () => {
      onCall();
      return img;
    },
    decodeUrl: async () => {
      onCall();
      return img;
    },
  };
}

describe('worldCache', () => {
  it('skips all network calls on second load of same coordinates and grid size', async () => {
    const store = createMemoryWorldCache();
    let demCalls = 0;
    let imgCalls = 0;
    let osmCalls = 0;
    let decoderCalls = 0;

    const baseOpts = {
      lat: 46.6535098,
      lon: 25.0293113,
      gridSize: 3,
      zoom: 13,
      cacheStore: store,
      decoder: makeDecoder(() => decoderCalls++),
      demFetcher: async (tile: TileCoord) => {
        demCalls++;
        return makeDem(tile);
      },
      imageryFetcher: async () => {
        imgCalls++;
        return makeImg(16);
      },
      fetchOsm: async (key: string) => {
        osmCalls++;
        return {
          key,
          roads: [],
          water: [],
          buildings: [],
        };
      },
    };

    const first = await loadOrBakeWorld(baseOpts);
    expect(first.fromCache).toBe(false);
    expect(demCalls).toBe(9);
    expect(imgCalls).toBe(9);
    expect(osmCalls).toBe(9);

    // Reset counters and reload exact same coordinates
    demCalls = 0;
    imgCalls = 0;
    osmCalls = 0;
    decoderCalls = 0;

    const second = await loadOrBakeWorld(baseOpts);
    expect(second.fromCache).toBe(true);
    expect(second.cacheKey).toBe(first.cacheKey);
    expect(demCalls).toBe(0);
    expect(imgCalls).toBe(0);
    expect(osmCalls).toBe(0);
    expect(decoderCalls).toBe(0);
    expect(second.world.tiles).toHaveLength(9);

    // Different grid size must miss cache
    const differentSize = await loadOrBakeWorld({
      ...baseOpts,
      gridSize: 1,
    });
    expect(differentSize.fromCache).toBe(false);
    expect(demCalls).toBe(1);
    expect(imgCalls).toBe(1);
    expect(osmCalls).toBe(1);
  });

  it('re-bakes and overwrites cache when forceRebake is true', async () => {
    const store = createMemoryWorldCache();
    let demCalls = 0;
    const opts = {
      lat: 45.12345,
      lon: 24.54321,
      gridSize: 1,
      zoom: 13,
      cacheStore: store,
      decoder: makeDecoder(() => {}),
      demFetcher: async (tile: TileCoord) => {
        demCalls++;
        return makeDem(tile);
      },
      imageryFetcher: async () => makeImg(16),
      fetchOsm: async (key: string) => ({ key, roads: [], water: [], buildings: [] }),
    };

    await loadOrBakeWorld(opts);
    expect(demCalls).toBe(1);
    const hit = await loadOrBakeWorld(opts);
    expect(hit.fromCache).toBe(true);
    expect(demCalls).toBe(1);

    const forced = await loadOrBakeWorld({ ...opts, forceRebake: true });
    expect(forced.fromCache).toBe(false);
    expect(demCalls).toBe(2);
  });
});
