/**
 * Plain serializable types for bounded 5x5 z13 world baking.
 * ZERO Three.js or DOM imports (safe for Web Workers & IndexedDB structured clone).
 */

import type { LatLon, TileCoord, WorldOrigin } from '../core/geo';
import type { NaturalizeStats } from '../data/naturalize';
import type { OverpassBounds } from '../data/overpass';
import type { RegionalBiomeId, RegionalBiomeInfo } from '../data/regionalBiome';
import type {
  AgriculturalAreaFeature,
  ArtificialAreaFeature,
  BuildingFeature,
  CoastlineFeature,
  RailwayFeature,
  RgbaImage,
  RoadFeature,
  TileKey,
  WaterFeature,
  WoodlandFeature,
} from '../data/types';
import type { GroundBiomeId } from '../textures/groundData';

export const WORLD_BAKE_VERSION = 5;
export const WORLD_ZOOM = 13;
export const WORLD_GRID_SIZE = 5;

export interface TileHeightmap {
  width: number;
  height: number;
  heights: Float32Array;
  minM: number;
  maxM: number;
  isFallback: boolean;
}

export interface TileImageryData {
  width: number;
  height: number;
  /** Naturalized RGBA imagery (rewilded cities/roads/farmland/clouds). */
  naturalized: RgbaImage;
  /** Optional PSX-stylized RGBA imagery (when stylizeOutSize was requested). */
  stylized?: RgbaImage;
  isFallback: boolean;
}

export interface TileBiomeMap {
  width: number;
  height: number;
  /** Per-pixel naturalize mask (MASK_NATURAL / ARTIFICIAL / CLOUD / CLOUD_SHADOW / AGRICULTURAL). */
  mask: Uint8Array;
  primaryBiome: GroundBiomeId;
  regionalBiome: RegionalBiomeId;
  naturalMedianLum?: number;
  fillMeanLum?: number;
}

export interface TileWaterMask {
  width: number;
  height: number;
  /** 1 = water (OSM water or DEM-gated imagery water), 0 = land. */
  data: Uint8Array;
}

export interface TileFeatureList {
  source: 'network' | 'idb' | 'fallback-biome';
  failedReason?: string;
  roads: RoadFeature[];
  water: WaterFeature[];
  coastlines: CoastlineFeature[];
  buildings: BuildingFeature[];
  areas: ArtificialAreaFeature[];
  agricultural: AgriculturalAreaFeature[];
  railways: RailwayFeature[];
  woodland: WoodlandFeature[];
}

export interface TileForestMap {
  size: number;
  /** 0..255 canopy density likelihood */
  density: Uint8Array;
  /** SPECIES_* code */
  species: Uint8Array;
  /** 0..255 encoded target tree height */
  heightScale: Uint8Array;
  /** 0..255 undergrowth / shrub / edge density */
  shrubDensity: Uint8Array;
  /** Average forest coverage 0..1 */
  coverage: number;
}

export interface TileSources {
  dem: 'network' | 'fallback';
  imagery: 'network' | 'fallback';
  osm: 'network' | 'idb' | 'fallback-biome';
}

export interface TileData {
  key: TileKey;
  gridX: number;
  gridY: number;
  coord: TileCoord;
  bounds: OverpassBounds;
  heightmap: TileHeightmap;
  imagery: TileImageryData;
  biomeMap: TileBiomeMap;
  waterMask: TileWaterMask;
  features: TileFeatureList;
  forest: TileForestMap;
  naturalizeStats: NaturalizeStats;
  regionalBiomeInfo: RegionalBiomeInfo;
  sources: TileSources;
}

export interface WorldBoundsM {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  widthM: number;
  depthM: number;
}

export interface WorldStats {
  minElevationM: number;
  maxElevationM: number;
  waterRatio: number;
  forestRatio: number;
  osmTilesOk: number;
  osmTilesFallback: number;
  demFallbackTiles: number;
  imageryFallbackTiles: number;
  totalFeatures: {
    roads: number;
    water: number;
    coastlines: number;
    buildings: number;
    areas: number;
    agricultural: number;
    railways: number;
    woodland: number;
  };
}

export interface WorldData {
  version: number;
  cacheKey: string;
  center: LatLon;
  zoom: number;
  gridSize: number;
  origin: WorldOrigin;
  worldBounds: WorldBoundsM;
  createdAt: number;
  /** Row-major array of gridSize * gridSize tiles (gridY * gridSize + gridX). */
  tiles: TileData[];
  stats: WorldStats;
}

export type BakeProgressPhase =
  | 'init'
  | 'dem'
  | 'imagery'
  | 'osm'
  | 'naturalize'
  | 'forest'
  | 'done';

export interface BakeProgress {
  completedTiles: number;
  totalTiles: number;
  activeTileKey?: TileKey;
  phase: BakeProgressPhase;
  fraction: number;
  message: string;
}
