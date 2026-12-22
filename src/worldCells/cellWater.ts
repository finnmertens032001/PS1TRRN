/**
 * Pure bounded-world water resolver built strictly on known major OSM water bodies:
 * - Oceans, seas, bays (global deduplicated OSM coastlines & bay polygons)
 * - Known lakes, ponds, reservoirs, basins, and riverbanks (>= 1200 m^2)
 * - Major permanent rivers and canals (excluding streams, creeks, drains, ditches,
 *   wetlands, intermittent channels, and any waterway overlapping a road centerline)
 * ZERO satellite-color guessing and ZERO Three.js imports (unit-testable in Node).
 */

import { clamp } from '../core/math';
import {
  analyzeWaterPolygon,
  buildAreaCarveBody,
  buildRiverCarveBodies,
  computeChannelDepthM,
  computePolygonSignature,
  createWaterCarveIndex,
  WorldWaterRegistry,
  type ResolvedWaterArea,
  type ResolvedWaterRiver,
  type WaterCarveBody,
  type WaterCarveIndex,
  type XZPt,
} from '../terrain/waterModel';
import { collectKnownOsmWater } from '../worldBake/polishWorld';
import type { WorldData } from '../worldBake/types';
import { sampleWorldHeight } from './cellSlicer';

export interface TileResolvedWater {
  key: string;
  tileIndex: number;
  areas: ResolvedWaterArea[];
  rivers: ResolvedWaterRiver[];
  samplePreCarveH: (wx: number, wz: number) => number | null;
}

export interface WaterWarning {
  shapeId: string;
  code: 'deep_cut' | 'high_inland_sea' | 'self_intersection';
  message: string;
  maxCutM?: number;
  minElevM?: number;
}

export interface ResolvedWorldWater {
  tiles: TileResolvedWater[];
  carveIndex: WaterCarveIndex | null;
  carveBodies: WaterCarveBody[];
  totalAreas: number;
  totalRivers: number;
  totalCarveBodies: number;
  rejectedImagery: number;
  rejectedRoadOverlap: number;
  warnings?: WaterWarning[];
}

export interface ResolveWorldWaterOptions {
  enableAreaCarving?: boolean;
  enableRiverCarving?: boolean;
  riverMaxBelowGroundM?: number;
  riverCarveDepthM?: number;
}

/** Fast lookup into a baked world's tile.waterMask at world coordinates (wx, wz). */
export function sampleWorldWaterMask(world: WorldData, wx: number, wz: number): boolean {
  const b = world.worldBounds;
  if (wx < b.minX || wx > b.maxX || wz < b.minZ || wz > b.maxZ) return false;
  const tileSizeM = world.origin.tileSizeM;
  const fx = (wx - b.minX) / tileSizeM;
  const fz = (wz - b.minZ) / tileSizeM;
  const gx = clamp(Math.floor(fx), 0, world.gridSize - 1);
  const gy = clamp(Math.floor(fz), 0, world.gridSize - 1);
  const tile = world.tiles[gy * world.gridSize + gx];
  const wm = tile?.waterMask;
  if (!wm || wm.width <= 0 || wm.height <= 0 || wm.data.length < wm.width * wm.height) return false;
  const px = clamp(Math.floor((fx - gx) * wm.width), 0, wm.width - 1);
  const py = clamp(Math.floor((fz - gy) * wm.height), 0, wm.height - 1);
  return wm.data[py * wm.width + px] > 0;
}

/**
 * Chaikin corner-cutting smoothing for closed polygon rings (eliminates sharp
 * staircase corners while preserving winding and closure).
 */
export function smoothRingChaikin(ring: ReadonlyArray<XZPt>, iterations = 2): XZPt[] {
  if (ring.length < 3 || iterations <= 0) return ring.slice();
  const isClosed =
    ring.length >= 4 &&
    Math.hypot(ring[0].x - ring[ring.length - 1].x, ring[0].z - ring[ring.length - 1].z) < 0.05;
  let pts: XZPt[] = isClosed ? ring.slice(0, -1) : ring.slice();
  if (pts.length < 3) return ring.slice();

  for (let it = 0; it < iterations; it++) {
    const n = pts.length;
    const next: XZPt[] = new Array(n * 2);
    for (let i = 0; i < n; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      next[i * 2] = { x: a.x * 0.75 + b.x * 0.25, z: a.z * 0.75 + b.z * 0.25 };
      next[i * 2 + 1] = { x: a.x * 0.25 + b.x * 0.75, z: a.z * 0.25 + b.z * 0.75 };
    }
    pts = next;
  }
  pts.push({ x: pts[0].x, z: pts[0].z });
  return pts;
}

function ringCentroid(ring: ReadonlyArray<XZPt>): XZPt {
  const n =
    ring.length >= 4 &&
    Math.hypot(ring[0].x - ring[ring.length - 1].x, ring[0].z - ring[ring.length - 1].z) < 0.05
      ? ring.length - 1
      : ring.length;
  if (n === 0) return { x: 0, z: 0 };
  let sx = 0;
  let sz = 0;
  for (let i = 0; i < n; i++) {
    sx += ring[i].x;
    sz += ring[i].z;
  }
  return { x: sx / n, z: sz / n };
}

function tileIndexForWorldPoint(world: WorldData, wx: number, wz: number): number {
  const b = world.worldBounds;
  const ts = world.origin.tileSizeM;
  const gx = clamp(Math.floor((wx - b.minX) / ts), 0, world.gridSize - 1);
  const gy = clamp(Math.floor((wz - b.minZ) / ts), 0, world.gridSize - 1);
  return clamp(gy * world.gridSize + gx, 0, Math.max(0, world.tiles.length - 1));
}

/**
 * Resolves water meshes STRICTLY from known major OSM waters (oceans, seas, bays,
 * lakes, ponds, reservoirs, riverbanks, major rivers, and canals). Never creates
 * unpredictable water meshes from unsure satellite image patches.
 */
export function resolveWorldWater(
  world: WorldData,
  reliefScale = 1,
  opts: ResolveWorldWaterOptions = {},
): ResolvedWorldWater {
  const enableAreaCarving = opts.enableAreaCarving ?? true;
  const enableRiverCarving = opts.enableRiverCarving ?? true;
  const riverMaxBelowGroundM = opts.riverMaxBelowGroundM ?? 6.0;
  const riverCarveDepthM = opts.riverCarveDepthM ?? 2.6;

  const registry = new WorldWaterRegistry();
  const sampleHNull = (wx: number, wz: number): number | null =>
    sampleWorldHeight(world, wx, wz, reliefScale);

  const tiles: TileResolvedWater[] = world.tiles.map((tile, ti) => ({
    key: tile.key,
    tileIndex: ti,
    areas: [],
    rivers: [],
    samplePreCarveH: sampleHNull,
  }));

  const allCarveBodies: WaterCarveBody[] = [];
  let totalAreas = 0;
  let totalRivers = 0;

  const pushArea = (area: ResolvedWaterArea, carveOpts?: { steep?: boolean }): void => {
    const c = ringCentroid(area.outer);
    const ti = tileIndexForWorldPoint(world, c.x, c.z);
    tiles[ti].areas.push(area);
    totalAreas++;
    if (enableAreaCarving) {
      allCarveBodies.push(buildAreaCarveBody(area, carveOpts));
    }
  };

  const pushRiver = (river: ResolvedWaterRiver): void => {
    const mid = river.pts[Math.floor(river.pts.length / 2)];
    const ti = tileIndexForWorldPoint(world, mid.x, mid.z);
    tiles[ti].rivers.push(river);
    totalRivers++;
    if (enableRiverCarving) {
      allCarveBodies.push(...buildRiverCarveBodies(river));
    }
  };

  const known = collectKnownOsmWater(world);

  // 1. Known major area waters (oceans, seas, bays, lakes, ponds, reservoirs, riverbanks)
  for (const a of known.areas) {
    let effectiveKind = a.kind;
    if (effectiveKind === 'sea') {
      const check = analyzeWaterPolygon(a.outer, sampleHNull, { kind: 'lake', inners: a.inners });
      if (!check.pending && check.medianShoreY > 4 * Math.max(1, reliefScale)) {
        effectiveKind = 'lake';
      }
    }

    if (effectiveKind === 'sea') {
      const waterY = registry.resolveLakeLevel(a.id, 'sea', [0]);
      pushArea({ id: a.id, kind: 'sea', waterY, outer: a.outer, inners: a.inners });
      continue;
    }

    const analysis = analyzeWaterPolygon(a.outer, sampleHNull, { kind: effectiveKind, inners: a.inners });
    if (analysis.pending) continue;

    const sig = computePolygonSignature(a.outer);
    const waterY = registry.resolveLakeLevel(a.id, effectiveKind, [], {
      sig,
      coverage: analysis.coverage,
      precomputedLevel: analysis.level,
    });
    pushArea(
      { id: a.id, kind: effectiveKind, waterY, outer: a.outer, inners: a.inners },
      { steep: analysis.steep },
    );
  }

  // 2. Known major permanent rivers & canals (road-overlap already rejected by collectKnownOsmWater)
  for (const r of known.rivers) {
    const prof = registry.resolveRiverProfile(
      r.id,
      r.pts,
      sampleHNull,
      r.halfWidthM,
      { maxBelowGroundCapM: riverMaxBelowGroundM },
    );
    if (prof.pending || prof.coverage < 0.5 || prof.pts.length < 2) continue;
    const depthM = Math.min(riverCarveDepthM * 1.15, computeChannelDepthM(r.halfWidthM * 2));
    pushRiver({
      id: r.id,
      kind: r.kind,
      pts: prof.pts,
      ys: prof.ys,
      halfWidthM: r.halfWidthM,
      depthM,
    });
  }

  const carveIndex = allCarveBodies.length > 0 ? createWaterCarveIndex(allCarveBodies, 128) : null;
  return {
    tiles,
    carveIndex,
    carveBodies: allCarveBodies,
    totalAreas,
    totalRivers,
    totalCarveBodies: allCarveBodies.length,
    rejectedImagery: 0,
    rejectedRoadOverlap: known.rejectedRoadOverlap,
  };
}
