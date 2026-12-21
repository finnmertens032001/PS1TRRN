import { describe, expect, it } from 'vitest';
import { tileKey, type TileCoord } from '../core/geo';
import type { DemTile, ImageDecoder, RgbaImage } from '../data/types';
import { bakeWorld } from '../worldBake/bakeWorld';
import {
  chooseCellLod,
  clampToWorldBorder,
  computeBorderFogFade,
  distanceToWorldBorder,
  sampleWorldHeight,
  sliceWorldIntoCells,
} from '../worldCells/cellSlicer';
import { DEFAULT_CELL_LOD_CONFIG } from '../worldCells/types';
import { generateCellInstances, SPECIES_CONIFER } from '../world/forestField';
import {
  MID_DENSITY_SCALE,
  MID_MAX_INSTANCES,
  MID_SUBCELL_M,
  NEAR_DENSITY_SCALE,
  NEAR_MAX_INSTANCES,
  NEAR_SUBCELL_M,
} from '../worldCells/cellVegetation';

function makeImg(size = 16): RgbaImage {
  const data = new Uint8ClampedArray(size * size * 4).fill(90);
  for (let i = 0; i < size * size; i++) data[i * 4 + 3] = 255;
  return { width: size, height: size, data };
}

function makeDem(tile: TileCoord, size = 8): DemTile {
  const heights = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      heights[y * size + x] = 200 + x * 4 + y * 2;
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

function makeDecoder(): ImageDecoder {
  const img = makeImg(16);
  return { decodeImage: async () => img, decodeUrl: async () => img };
}

describe('worldCells slicer & border handling', () => {
  it('slices a 5x5 world into ~256 m cells with accurate border flags and continuous heights', async () => {
    const world = await bakeWorld({
      lat: 46.6535098,
      lon: 25.0293113,
      gridSize: 5,
      zoom: 13,
      decoder: makeDecoder(),
      demFetcher: async (t) => makeDem(t, 8),
      imageryFetcher: async () => makeImg(16),
      fetchOsm: async (key) => ({ key, roads: [], water: [], buildings: [] }),
      overpassCircuitBreakerFailures: 1,
      computeForest: false,
    });

    const grid = sliceWorldIntoCells(world, 256);
    expect(grid.cellSizeM).toBeGreaterThan(200);
    expect(grid.cellSizeM).toBeLessThan(310);
    expect(grid.cells.length).toBe(grid.totalCols * grid.totalRows);

    const nw = grid.cells[0];
    expect(nw.isBorderCell).toBe(true);
    expect(nw.borderEdges.north).toBe(true);
    expect(nw.borderEdges.west).toBe(true);
    expect(nw.borderEdges.south).toBe(false);
    expect(nw.borderEdges.east).toBe(false);

    const mid = grid.cells[Math.floor(grid.totalRows / 2) * grid.totalCols + Math.floor(grid.totalCols / 2)];
    expect(mid.isBorderCell).toBe(false);

    const hCenter = sampleWorldHeight(world, mid.centerX, mid.centerZ);
    expect(hCenter).not.toBeNull();
    expect(hCenter!).toBeGreaterThan(199);

    const hOutside = sampleWorldHeight(world, world.worldBounds.maxX + 50, 0);
    expect(hOutside).toBeNull();
  });

  it('applies LOD hysteresis and clamps player strictly inside hard world border', () => {
    const cfg = DEFAULT_CELL_LOD_CONFIG;
    expect(chooseCellLod(300, null, cfg)).toBe(0);
    expect(chooseCellLod(1100, null, cfg)).toBe(1);
    expect(chooseCellLod(2200, null, cfg)).toBe(2);
    expect(chooseCellLod(cfg.maxDrawM + 50, null, cfg)).toBeNull();
    // Hysteresis keeps LOD 0 slightly beyond lod0MaxM
    expect(chooseCellLod(cfg.lod0MaxM + 50, 0, cfg)).toBe(0);
    expect(chooseCellLod(cfg.lod0MaxM + cfg.hysteresisM + 20, 0, cfg)).toBe(1);

    const bounds = { minX: -1000, maxX: 1000, minZ: -1000, maxZ: 1000, widthM: 2000, depthM: 2000 };
    expect(clampToWorldBorder(1200, -1500, bounds, 10)).toEqual({ x: 990, z: -990, clamped: true });
    expect(clampToWorldBorder(0, 0, bounds, 10)).toEqual({ x: 0, z: 0, clamped: false });
    expect(distanceToWorldBorder(950, 0, bounds)).toBe(50);
    expect(computeBorderFogFade(0, 0, bounds, 400)).toBe(0);
    expect(computeBorderFogFade(999, 0, bounds, 400)).toBeGreaterThan(0.99);
  });

  it('places bounded-world instances inside 64m near and 128m mid sub-cell bounds', async () => {
    const world = await bakeWorld({
      lat: 46.6535098,
      lon: 25.0293113,
      gridSize: 5,
      zoom: 13,
      decoder: makeDecoder(),
      demFetcher: async (t) => makeDem(t, 8),
      imageryFetcher: async () => makeImg(16),
      fetchOsm: async (key) => ({ key, roads: [], water: [], buildings: [] }),
      overpassCircuitBreakerFailures: 1,
      computeForest: false,
    });

    const wb = world.worldBounds;
    expect(wb.minX).toBeLessThan(0);
    expect(wb.minZ).toBeLessThan(0);

    const sampleAt = () => ({
      density: 0.95,
      species: SPECIES_CONIFER as typeof SPECIES_CONIFER,
      heightM: 18,
      shrubDensity: 0.4,
    });

    const nearSx = 5;
    const nearSz = 7;
    const nearOriginX = wb.minX + nearSx * NEAR_SUBCELL_M;
    const nearOriginZ = wb.minZ + nearSz * NEAR_SUBCELL_M;
    const nearInst = generateCellInstances({
      cellX: nearSx,
      cellZ: nearSz,
      cellSizeM: NEAR_SUBCELL_M,
      originX: nearOriginX,
      originZ: nearOriginZ,
      band: 'near',
      densityScale: NEAR_DENSITY_SCALE,
      maxInstances: NEAR_MAX_INSTANCES,
      sampleAt,
    });
    expect(nearInst.length).toBeGreaterThan(0);
    for (const inst of nearInst) {
      expect(inst.wx).toBeGreaterThanOrEqual(nearOriginX);
      expect(inst.wx).toBeLessThanOrEqual(nearOriginX + NEAR_SUBCELL_M);
      expect(inst.wz).toBeGreaterThanOrEqual(nearOriginZ);
      expect(inst.wz).toBeLessThanOrEqual(nearOriginZ + NEAR_SUBCELL_M);
    }

    const midSx = 3;
    const midSz = 4;
    const midOriginX = wb.minX + midSx * MID_SUBCELL_M;
    const midOriginZ = wb.minZ + midSz * MID_SUBCELL_M;
    const midInst = generateCellInstances({
      cellX: midSx,
      cellZ: midSz,
      cellSizeM: MID_SUBCELL_M,
      originX: midOriginX,
      originZ: midOriginZ,
      band: 'mid',
      densityScale: MID_DENSITY_SCALE,
      maxInstances: MID_MAX_INSTANCES,
      sampleAt,
    });
    expect(midInst.length).toBeGreaterThan(0);
    expect(midInst.length).toBeLessThanOrEqual(81);
    for (const inst of midInst) {
      expect(inst.wx).toBeGreaterThanOrEqual(midOriginX);
      expect(inst.wx).toBeLessThanOrEqual(midOriginX + MID_SUBCELL_M);
      expect(inst.wz).toBeGreaterThanOrEqual(midOriginZ);
      expect(inst.wz).toBeLessThanOrEqual(midOriginZ + MID_SUBCELL_M);
    }
  });
});
