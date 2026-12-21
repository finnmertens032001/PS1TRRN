import { describe, expect, it } from 'vitest';
import {
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_NONE,
  type ForestSample,
  type ForestSpeciesCode,
} from '../world/forestField';
import type { WorldData } from '../worldBake/types';
import { sampleCellTriangleHeight, sampleWorldHeight, sliceWorldIntoCells } from '../worldCells/cellSlicer';
import {
  FAR_GRID_SPACING_M,
  FAR_INST_STRIDE,
  FAR_MAX_INSTANCES,
  FAR_SUBCELL_M,
  FAR_TOTAL_MAX_INSTANCES,
  FarSubCellCache,
  MID_POOL_MAX_INSTANCES,
  MID_POOL_SPACING_M,
  MID_POOL_SUBCELL_M,
  XFAR_GRID_SPACING_M,
  XFAR_MAX_INSTANCES,
  XFAR_SUBCELL_M,
  generateFarSubCellInstances,
} from '../worldCells/farForest';

function makeForestSampler(density: number, species: ForestSpeciesCode, heightM = 20) {
  return (_wx: number, _wz: number): ForestSample => ({
    density,
    species,
    heightM,
    shrubDensity: 0.25,
  });
}

describe('farForest generation', () => {
  it('is deterministic and independent of call order or player position', () => {
    const sampleAt = (wx: number, wz: number): ForestSample => ({
      density: Math.sin(wx * 0.01) * 0.4 + 0.55,
      species: (Math.floor(wx / 64) + Math.floor(wz / 64)) % 2 === 0 ? SPECIES_CONIFER : SPECIES_BROADLEAF,
      heightM: 18 + Math.cos(wz * 0.02) * 5,
      shrubDensity: 0.2,
    });
    const heightAt = (wx: number, wz: number) => 500 + wx * 0.02 - wz * 0.01;

    const a = generateFarSubCellInstances({
      band: 'far',
      sx: 12,
      sz: -7,
      cellSizeM: FAR_SUBCELL_M,
      originX: -8000 + 12 * FAR_SUBCELL_M,
      originZ: -8000 - 7 * FAR_SUBCELL_M,
      spacingM: FAR_GRID_SPACING_M,
      sampleAt,
      heightAt,
    });

    // Generate unrelated sub-cells in between to simulate player moving across the world
    generateFarSubCellInstances({
      band: 'mid',
      sx: 8,
      sz: 9,
      cellSizeM: MID_POOL_SUBCELL_M,
      originX: -8000 + 8 * MID_POOL_SUBCELL_M,
      originZ: -8000 + 9 * MID_POOL_SUBCELL_M,
      spacingM: MID_POOL_SPACING_M,
      sampleAt,
      heightAt,
    });

    const b = generateFarSubCellInstances({
      band: 'far',
      sx: 12,
      sz: -7,
      cellSizeM: FAR_SUBCELL_M,
      originX: -8000 + 12 * FAR_SUBCELL_M,
      originZ: -8000 - 7 * FAR_SUBCELL_M,
      spacingM: FAR_GRID_SPACING_M,
      sampleAt,
      heightAt,
    });

    expect(a.length).toBeGreaterThan(0);
    expect(a.length % FAR_INST_STRIDE).toBe(0);
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it('keeps every generated instance strictly inside its sub-cell bounds across MID/FAR/XFAR', () => {
    const sampleAt = makeForestSampler(0.95, SPECIES_CONIFER, 24);
    const heightAt = () => 720;

    for (const [band, cellSizeM, spacingM] of [
      ['mid', MID_POOL_SUBCELL_M, MID_POOL_SPACING_M],
      ['far', FAR_SUBCELL_M, FAR_GRID_SPACING_M],
      ['xfar', XFAR_SUBCELL_M, XFAR_GRID_SPACING_M],
    ] as const) {
      const originX = -4096;
      const originZ = 2048;
      const packed = generateFarSubCellInstances({
        band,
        sx: 5,
        sz: 9,
        cellSizeM,
        originX,
        originZ,
        spacingM,
        sampleAt,
        heightAt,
      });

      expect(packed.length).toBeGreaterThan(0);
      for (let i = 0; i < packed.length; i += FAR_INST_STRIDE) {
        const wx = packed[i];
        const y = packed[i + 1];
        const wz = packed[i + 2];
        const w = packed[i + 3];
        const h = packed[i + 4];
        const sp = packed[i + 5];
        const yaw = packed[i + 6];
        expect(wx).toBeGreaterThanOrEqual(originX);
        expect(wx).toBeLessThan(originX + cellSizeM);
        expect(wz).toBeGreaterThanOrEqual(originZ);
        expect(wz).toBeLessThan(originZ + cellSizeM);
        expect(y).toBe(720);
        expect(w).toBeGreaterThan(spacingM);
        expect(h).toBeGreaterThan(0);
        expect(sp === 0 || sp === 1).toBe(true);
        expect(yaw).toBeGreaterThanOrEqual(0);
        expect(yaw).toBeLessThanOrEqual(Math.PI);
      }
    }
  });

  it('respects forest exclusions (SPECIES_NONE, low density, null height)', () => {
    const none = generateFarSubCellInstances({
      band: 'mid',
      sx: 0,
      sz: 0,
      cellSizeM: MID_POOL_SUBCELL_M,
      originX: 0,
      originZ: 0,
      spacingM: MID_POOL_SPACING_M,
      sampleAt: makeForestSampler(0.95, SPECIES_NONE),
      heightAt: () => 500,
    });
    expect(none.length).toBe(0);

    const sparse = generateFarSubCellInstances({
      band: 'far',
      sx: 0,
      sz: 0,
      cellSizeM: FAR_SUBCELL_M,
      originX: 0,
      originZ: 0,
      spacingM: FAR_GRID_SPACING_M,
      sampleAt: makeForestSampler(0.05, SPECIES_CONIFER),
      heightAt: () => 500,
    });
    expect(sparse.length).toBe(0);

    const missingH = generateFarSubCellInstances({
      band: 'xfar',
      sx: 0,
      sz: 0,
      cellSizeM: XFAR_SUBCELL_M,
      originX: 0,
      originZ: 0,
      spacingM: XFAR_GRID_SPACING_M,
      sampleAt: makeForestSampler(0.9, SPECIES_BROADLEAF),
      heightAt: () => null,
    });
    expect(missingH.length).toBe(0);
  });

  it('enforces the 25k combined 3-band pool cap constants and LRU eviction', () => {
    expect(MID_POOL_MAX_INSTANCES + FAR_MAX_INSTANCES + XFAR_MAX_INSTANCES).toBe(FAR_TOTAL_MAX_INSTANCES);
    expect(FAR_TOTAL_MAX_INSTANCES).toBeLessThanOrEqual(25_000);

    const cache = new FarSubCellCache(8);
    for (let i = 0; i < 8; i++) {
      cache.set(`k${i}`, new Float32Array([i]));
    }
    expect(cache.size).toBe(8);

    expect(cache.get('k0')?.[0]).toBe(0);
    cache.set('k8', new Float32Array([8]));
    expect(cache.size).toBe(8);
    expect(cache.get('k0')?.[0]).toBe(0);
    expect(cache.get('k1')).toBeUndefined();
    expect(cache.get('k8')?.[0]).toBe(8);
  });

  it('emits snowy species groups (2=snowConifer, 3=snowBroad) when isSnowyAt is true', () => {
    const packedConifer = generateFarSubCellInstances({
      band: 'mid',
      sx: 3,
      sz: 4,
      cellSizeM: MID_POOL_SUBCELL_M,
      originX: 0,
      originZ: 0,
      spacingM: MID_POOL_SPACING_M,
      sampleAt: makeForestSampler(0.95, SPECIES_CONIFER, 20),
      heightAt: () => 400,
      isSnowyAt: () => true,
    });
    expect(packedConifer.length).toBeGreaterThan(0);
    for (let i = 0; i < packedConifer.length; i += FAR_INST_STRIDE) {
      expect(packedConifer[i + 5]).toBe(2);
    }

    const packedBroad = generateFarSubCellInstances({
      band: 'far',
      sx: 2,
      sz: 5,
      cellSizeM: FAR_SUBCELL_M,
      originX: 0,
      originZ: 0,
      spacingM: FAR_GRID_SPACING_M,
      sampleAt: makeForestSampler(0.95, SPECIES_BROADLEAF, 20),
      heightAt: () => 400,
      isSnowyAt: (wx) => wx >= 128,
    });
    expect(packedBroad.length).toBeGreaterThan(0);
    for (let i = 0; i < packedBroad.length; i += FAR_INST_STRIDE) {
      const wx = packedBroad[i];
      expect(packedBroad[i + 5]).toBe(wx >= 128 ? 3 : 1);
    }
  });
});

function makeRidgeWorld(): WorldData {
  // Single 256 m tile with a sharp north-south convex ridge peaking at x=0.5 (100 m high)
  const w = 9;
  const h = 9;
  const heights = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      const dist = Math.abs(u - 0.5);
      heights[y * w + x] = Math.max(0, 100 - dist * 200);
    }
  }
  const tile = {
    key: '13/0/0' as const,
    coord: { z: 13, x: 0, y: 0 },
    bounds: { west: 0, south: 0, east: 1, north: 1 },
    heightmap: { width: w, height: h, heights, minM: 0, maxM: 100, isFallback: false },
    imagery: { width: 1, height: 1, data: new Uint8ClampedArray(4), isFallback: true },
    forest: {
      size: 1,
      density: new Uint8Array([0]),
      species: new Uint8Array([0]),
      heightScale: new Uint8Array([0]),
      shrubDensity: new Uint8Array([0]),
      coverage: 0,
    },
    waterMask: { width: 1, height: 1, data: new Uint8Array([0]) },
    biomeMap: { regionalBiome: 'snow' as const, width: 1, height: 1, data: new Uint8Array([0]) },
    roads: [],
    buildings: [],
  } as unknown as WorldData['tiles'][number];

  return {
    version: 1,
    center: { lat: 73.6, lon: -28.2 },
    gridSize: 1,
    origin: { z: 13, x: 0, y: 0, tileSizeM: 256 },
    worldBounds: { minX: 0, maxX: 256, minZ: 0, maxZ: 256, widthM: 256, depthM: 256 },
    stats: { minElevationM: 0, maxElevationM: 100 },
    tiles: [tile],
  } as unknown as WorldData;
}

describe('sampleCellTriangleHeight', () => {
  it('matches rendered cell vertices and sits below smooth DEM peak on coarse convex ridges', () => {
    const world = makeRidgeWorld();
    const grid = sliceWorldIntoCells(world, 256);

    // At a grid vertex (x=0, z=0), triangle height equals exact DEM sample
    const vSmooth = sampleWorldHeight(world, 0, 0, 1);
    const vTri = sampleCellTriangleHeight(world, grid, 0, 0, 4, 1);
    expect(vTri).toBeCloseTo(vSmooth!, 5);

    // On a coarse 2-segment mesh (vertices at x=0, 128, 256), the peak at x=128 matches;
    // on a 3-segment mesh (vertices at x=0, 85.3, 170.7, 256), the flat triangle cuts beneath the ridge peak!
    const peakSmooth = sampleWorldHeight(world, 128, 128, 1)!;
    const peakCoarse = sampleCellTriangleHeight(world, grid, 128, 128, 3, 1)!;
    expect(peakCoarse).toBeLessThan(peakSmooth);

    // Outside world bounds returns null
    expect(sampleCellTriangleHeight(world, grid, -10, 10, 16, 1)).toBeNull();
    expect(sampleCellTriangleHeight(world, grid, 300, 10, 16, 1)).toBeNull();
  });
});
