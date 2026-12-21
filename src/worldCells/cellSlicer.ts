/**
 * Pure slicer & spatial query helpers turning a baked WorldData (5x5 z13 tiles)
 * into ~256 m cells with continuous cross-tile heights, LOD selection with
 * hysteresis, and hard border clamping / fog fade math.
 * ZERO Three.js imports (fully unit-testable in Node).
 */

import { clamp } from '../core/math';
import { sampleDemContinuous } from '../data/elevation';
import type { DemTile } from '../data/types';
import type { TileData, WorldBoundsM, WorldData } from '../worldBake/types';
import {
  DEFAULT_CELL_SIZE_M,
  type CellGrid,
  type CellLod,
  type CellLodConfig,
  type CellSpec,
} from './types';

function asDemTile(tile: TileData): DemTile {
  return {
    key: tile.key,
    x: tile.coord.x,
    y: tile.coord.y,
    z: tile.coord.z,
    width: tile.heightmap.width,
    height: tile.heightmap.height,
    heights: tile.heightmap.heights,
    isFallback: tile.heightmap.isFallback,
  };
}

function getTileAtGrid(world: WorldData, gx: number, gy: number): TileData | undefined {
  if (gx < 0 || gy < 0 || gx >= world.gridSize || gy >= world.gridSize) return undefined;
  return world.tiles[gy * world.gridSize + gx];
}

/**
 * Continuous world-space height query across tile seams.
 * Returns null strictly outside the bounded world.
 */
export function sampleWorldHeight(
  world: WorldData,
  wx: number,
  wz: number,
  reliefScale = 1,
  carveFn?: (wx: number, wz: number, baseH: number) => number,
): number | null {
  const b = world.worldBounds;
  if (wx < b.minX || wx > b.maxX || wz < b.minZ || wz > b.maxZ) return null;

  const tileSizeM = world.origin.tileSizeM;
  const fx = (wx - b.minX) / tileSizeM;
  const fz = (wz - b.minZ) / tileSizeM;
  const gx = clamp(Math.floor(fx), 0, world.gridSize - 1);
  const gy = clamp(Math.floor(fz), 0, world.gridSize - 1);
  const tile = getTileAtGrid(world, gx, gy);
  if (!tile) return null;

  const u = clamp(fx - gx, 0, 1);
  const v = clamp(fz - gy, 0, 1);
  const h = sampleDemContinuous(asDemTile(tile), u, v, (dx, dy) => {
    const n = getTileAtGrid(world, gx + dx, gy + dy);
    return n ? asDemTile(n) : undefined;
  });
  const base = h * reliefScale;
  return carveFn ? base - carveFn(wx, wz, base) : base;
}

/** Finite-difference surface normal (unit vector) in world space. */
export function sampleWorldNormal(
  world: WorldData,
  wx: number,
  wz: number,
  reliefScale = 1,
  stepM = 8,
  carveFn?: (wx: number, wz: number, baseH: number) => number,
): { nx: number; ny: number; nz: number } {
  const hL = sampleWorldHeight(world, Math.max(world.worldBounds.minX, wx - stepM), wz, reliefScale, carveFn);
  const hR = sampleWorldHeight(world, Math.min(world.worldBounds.maxX, wx + stepM), wz, reliefScale, carveFn);
  const hU = sampleWorldHeight(world, wx, Math.max(world.worldBounds.minZ, wz - stepM), reliefScale, carveFn);
  const hD = sampleWorldHeight(world, wx, Math.min(world.worldBounds.maxZ, wz + stepM), reliefScale, carveFn);
  const hc = sampleWorldHeight(world, wx, wz, reliefScale, carveFn) ?? 0;
  const dx = ((hR ?? hc) - (hL ?? hc)) / (2 * stepM);
  const dz = ((hD ?? hc) - (hU ?? hc)) / (2 * stepM);
  const invLen = 1 / Math.max(1e-6, Math.hypot(-dx, 1, -dz));
  return { nx: -dx * invLen, ny: invLen, nz: -dz * invLen };
}

/**
 * Exact height of the flat-triangulated terrain mesh rendered by buildCellGeometry
 * for a given cell LOD subdivision count. Matches the exact (a,c,b) / (b,c,d) winding
 * so trees, bushes, and clumps never float above simplified convex ridges.
 */
export function sampleCellTriangleHeight(
  world: WorldData,
  grid: CellGrid,
  wx: number,
  wz: number,
  segments: number,
  reliefScale = 1,
  carveFn?: (wx: number, wz: number, baseH: number) => number,
): number | null {
  const wb = grid.worldBounds;
  if (wx < wb.minX || wx > wb.maxX || wz < wb.minZ || wz > wb.maxZ) return null;

  const seg = Math.max(1, Math.round(segments));
  const cellSizeM = grid.cellSizeM;
  const cx = clamp(Math.floor((wx - wb.minX) / cellSizeM), 0, grid.totalCols - 1);
  const cz = clamp(Math.floor((wz - wb.minZ) / cellSizeM), 0, grid.totalRows - 1);
  const cellMinX = wb.minX + cx * cellSizeM;
  const cellMinZ = wb.minZ + cz * cellSizeM;

  const quadSize = cellSizeM / seg;
  const lx = clamp((wx - cellMinX) / quadSize, 0, seg);
  const lz = clamp((wz - cellMinZ) / quadSize, 0, seg);
  const ix = Math.min(seg - 1, Math.floor(lx));
  const iz = Math.min(seg - 1, Math.floor(lz));
  const u = lx - ix;
  const v = lz - iz;

  const x0 = cellMinX + ix * quadSize;
  const z0 = cellMinZ + iz * quadSize;
  const x1 = x0 + quadSize;
  const z1 = z0 + quadSize;

  const hA = sampleWorldHeight(world, x0, z0, reliefScale, carveFn) ?? 0;
  const hB = sampleWorldHeight(world, x1, z0, reliefScale, carveFn) ?? 0;
  const hC = sampleWorldHeight(world, x0, z1, reliefScale, carveFn) ?? 0;
  const hD = sampleWorldHeight(world, x1, z1, reliefScale, carveFn) ?? 0;

  if (u + v <= 1) {
    return hA + u * (hB - hA) + v * (hC - hA);
  }
  return hD + (1 - u) * (hC - hD) + (1 - v) * (hB - hD);
}

/** Slices every z13 tile in a baked WorldData into an evenly spaced grid of ~256 m cells. */
export function sliceWorldIntoCells(
  world: WorldData,
  targetCellSizeM = DEFAULT_CELL_SIZE_M,
): CellGrid {
  const tileSizeM = world.origin.tileSizeM;
  const cellsPerTile = Math.max(1, Math.round(tileSizeM / Math.max(64, targetCellSizeM)));
  const cellSizeM = tileSizeM / cellsPerTile;
  const totalCols = world.gridSize * cellsPerTile;
  const totalRows = world.gridSize * cellsPerTile;
  const cells: CellSpec[] = [];
  const wb = world.worldBounds;

  for (let cz = 0; cz < totalRows; cz++) {
    const tileGridY = Math.floor(cz / cellsPerTile);
    const localZ = cz - tileGridY * cellsPerTile;
    const v0 = localZ / cellsPerTile;
    const v1 = (localZ + 1) / cellsPerTile;
    const minZ = wb.minZ + cz * cellSizeM;
    const maxZ = minZ + cellSizeM;

    for (let cx = 0; cx < totalCols; cx++) {
      const tileGridX = Math.floor(cx / cellsPerTile);
      const localX = cx - tileGridX * cellsPerTile;
      const tileIndex = tileGridY * world.gridSize + tileGridX;
      const tile = world.tiles[tileIndex];
      const u0 = localX / cellsPerTile;
      const u1 = (localX + 1) / cellsPerTile;
      const minX = wb.minX + cx * cellSizeM;
      const maxX = minX + cellSizeM;

      // Sample a 3x3 height grid inside this cell for a tight frustum bounding sphere
      let minY = Infinity;
      let maxY = -Infinity;
      const dem = asDemTile(tile);
      const lookup = (dx: number, dy: number) => {
        const n = getTileAtGrid(world, tileGridX + dx, tileGridY + dy);
        return n ? asDemTile(n) : undefined;
      };
      for (let sy = 0; sy <= 2; sy++) {
        const sv = v0 + (v1 - v0) * (sy * 0.5);
        for (let sx = 0; sx <= 2; sx++) {
          const su = u0 + (u1 - u0) * (sx * 0.5);
          const h = sampleDemContinuous(dem, su, sv, lookup);
          if (h < minY) minY = h;
          if (h > maxY) maxY = h;
        }
      }
      if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
        minY = tile.heightmap.minM;
        maxY = tile.heightmap.maxM;
      }

      const halfH = Math.max(4, (maxY - minY) * 0.5);
      const boundingRadius = Math.hypot(cellSizeM * 0.5, cellSizeM * 0.5, halfH);

      const borderEdges = {
        north: cz === 0,
        south: cz === totalRows - 1,
        west: cx === 0,
        east: cx === totalCols - 1,
      };
      const isBorderCell =
        borderEdges.north || borderEdges.south || borderEdges.west || borderEdges.east;

      cells.push({
        index: cz * totalCols + cx,
        cx,
        cz,
        tileIndex,
        tileKey: tile.key,
        tileGridX,
        tileGridY,
        minX,
        maxX,
        minZ,
        maxZ,
        centerX: (minX + maxX) * 0.5,
        centerZ: (minZ + maxZ) * 0.5,
        sizeM: cellSizeM,
        u0,
        u1,
        v0,
        v1,
        minY,
        maxY,
        boundingRadius,
        isBorderCell,
        borderEdges,
      });
    }
  }

  return {
    cellsPerTile,
    totalCols,
    totalRows,
    cellSizeM,
    worldBounds: wb,
    cells,
  };
}

/** Chooses LOD 0/1/2 (or null if beyond maxDrawM) with hysteresis deadband. */
export function chooseCellLod(
  distM: number,
  prevLod: CellLod | null,
  cfg: CellLodConfig,
): CellLod | null {
  const h = cfg.hysteresisM;
  if (prevLod === null) {
    if (distM > cfg.maxDrawM) return null;
    if (distM <= cfg.lod0MaxM) return 0;
    if (distM <= cfg.lod1MaxM) return 1;
    return 2;
  }
  if (distM > cfg.maxDrawM + h) return null;
  if (prevLod === 0) {
    if (distM <= cfg.lod0MaxM + h) return 0;
    return distM <= cfg.lod1MaxM + h ? 1 : 2;
  }
  if (prevLod === 1) {
    if (distM < cfg.lod0MaxM - h) return 0;
    if (distM <= cfg.lod1MaxM + h) return 1;
    return 2;
  }
  // prevLod === 2
  if (distM < cfg.lod0MaxM - h) return 0;
  if (distM < cfg.lod1MaxM - h) return 1;
  return 2;
}

/** Hard invisible wall clamping the player inside the bounded world rectangle. */
export function clampToWorldBorder(
  wx: number,
  wz: number,
  bounds: WorldBoundsM,
  marginM = 12,
): { x: number; z: number; clamped: boolean } {
  const minX = bounds.minX + marginM;
  const maxX = bounds.maxX - marginM;
  const minZ = bounds.minZ + marginM;
  const maxZ = bounds.maxZ - marginM;
  const x = clamp(wx, minX, maxX);
  const z = clamp(wz, minZ, maxZ);
  return { x, z, clamped: x !== wx || z !== wz };
}

/** Shortest horizontal distance (m) from (wx, wz) to any edge of the bounded world. */
export function distanceToWorldBorder(wx: number, wz: number, bounds: WorldBoundsM): number {
  const dx = Math.min(wx - bounds.minX, bounds.maxX - wx);
  const dz = Math.min(wz - bounds.minZ, bounds.maxZ - wz);
  return Math.max(0, Math.min(dx, dz));
}

/** Returns 0 in interior, ramping smoothly to 1 right against the world border. */
export function computeBorderFogFade(
  wx: number,
  wz: number,
  bounds: WorldBoundsM,
  fadeWidthM: number,
): number {
  if (fadeWidthM <= 1) return 0;
  const dist = distanceToWorldBorder(wx, wz, bounds);
  if (dist >= fadeWidthM) return 0;
  const t = 1 - dist / fadeWidthM;
  return t * t;
}
