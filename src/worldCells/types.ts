/**
 * Pure types and defaults for bounded-world ~256 m cell slicing, LOD, and border handling.
 * ZERO Three.js imports.
 */

import type { TileKey } from '../data/types';
import type { WorldBoundsM } from '../worldBake/types';

export const DEFAULT_CELL_SIZE_M = 256;

export type CellLod = 0 | 1 | 2;

export interface CellLodConfig {
  /** Distance (m) below which a cell renders at LOD 0 (highest detail). */
  lod0MaxM: number;
  /** Distance (m) below which a cell renders at LOD 1 (medium detail). */
  lod1MaxM: number;
  /** Maximum distance (m) beyond which cells are culled into fog. */
  maxDrawM: number;
  /** Hysteresis deadband (m) to prevent LOD flapping. */
  hysteresisM: number;
  /** Subdivisions per cell edge for LOD 0, LOD 1, LOD 2. */
  segments: [number, number, number];
  /** Radius (m) around player where per-cell hi-res imagery is active. */
  hiResRadiusM: number;
  /** Radius (m) around player where near-band individual tree batches render. */
  vegNearRadiusM: number;
  /** Radius (m) around player where mid-band clump batches render. */
  vegMidRadiusM: number;
  /** Width (m) of the fade-into-fog band approaching the hard world border. */
  borderFogFadeM: number;
  /** Safety margin (m) keeping the player inside the invisible border wall. */
  borderWallMarginM: number;
}

export const DEFAULT_CELL_LOD_CONFIG: CellLodConfig = {
  lod0MaxM: 750,
  lod1MaxM: 1850,
  maxDrawM: 2950,
  hysteresisM: 110,
  segments: [16, 8, 4],
  hiResRadiusM: 950,
  vegNearRadiusM: 260,
  vegMidRadiusM: 600,
  borderFogFadeM: 480,
  borderWallMarginM: 12,
};

export interface CellBorderEdges {
  north: boolean;
  south: boolean;
  west: boolean;
  east: boolean;
}

export interface CellSpec {
  index: number;
  cx: number;
  cz: number;
  tileIndex: number;
  tileKey: TileKey;
  tileGridX: number;
  tileGridY: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  centerX: number;
  centerZ: number;
  sizeM: number;
  /** Normalized UV sub-rect within the parent TileData imagery/height/forest grids. */
  u0: number;
  u1: number;
  v0: number;
  v1: number;
  minY: number;
  maxY: number;
  boundingRadius: number;
  isBorderCell: boolean;
  borderEdges: CellBorderEdges;
}

export interface CellGrid {
  cellsPerTile: number;
  totalCols: number;
  totalRows: number;
  cellSizeM: number;
  worldBounds: WorldBoundsM;
  cells: CellSpec[];
}

export interface CellWorldStats {
  totalCells: number;
  visibleCells: number;
  lod0Cells: number;
  lod1Cells: number;
  lod2Cells: number;
  hiResCells: number;
  vegCells: number;
  vegInstances: number;
  farVegInstances: number;
  triangles: number;
  drawCalls: number;
  borderFadeFactor: number;
}
