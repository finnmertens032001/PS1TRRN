/**
 * Pure post-bake geological known-water & shoreline polish pass across all 5x5 tiles.
 * - Rebuilds every tile's waterMask STRICTLY from known major OSM waters:
 *   oceans/seas/bays (coastlines), lakes/ponds/reservoirs/riverbanks (>= 1200 m^2),
 *   and permanent major rivers/canals (skipping streams/ditches/drains/wetlands and
 *   any waterway overlapping a road centerline).
 * - Smooths known water RGB to a clean uniform coastal-to-deep gradient, erasing
 *   ships, ferries, white wakes, foam, buoys, harbor glare, and z13 tile seams.
 * - Smooths unsure shoreline pixels into seamless biome-aware beaches, and replaces
 *   unsure inland blue/dark water patches or white glare specks with biome-aware land.
 * - Clears baked forest/shrub density strictly on known water pixels.
 * ZERO Three.js or DOM imports (unit-testable in Node).
 */

import { clamp } from '../core/math';
import type { RegionalBiomeId } from '../data/regionalBiome';
import type { CoastlineFeature, RoadFeature, WaterFeature, WaterKind } from '../data/types';
import {
  buildSeaPolygonsFromOsmCoastlines,
  defaultWaterWidthM,
  hashTileKey,
  ringLatLonToXZ,
  signedAreaXZ,
  type TileWorldBounds,
  type XZPt,
} from '../terrain/waterModel';
import { SPECIES_NONE } from '../world/forestField';
import type { TileData, WorldData } from './types';

export const MIN_KNOWN_POND_AREA_M2 = 1200;

export interface RoadSegmentXZ {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface KnownOsmWaterSet {
  areas: Array<{ id: number; kind: WaterKind; outer: XZPt[]; inners: XZPt[][] }>;
  rivers: Array<{ id: number; kind: WaterKind; pts: XZPt[]; halfWidthM: number }>;
  rejectedRoadOverlap: number;
  rejectedSmallAreas: number;
}

export function isKnownMajorAreaWater(kind: WaterKind, outer: ReadonlyArray<XZPt>): boolean {
  if (kind === 'sea' || kind === 'reservoir' || kind === 'basin' || kind === 'riverbank') {
    return outer.length >= 4;
  }
  if (kind === 'lake') {
    return outer.length >= 4 && Math.abs(signedAreaXZ(outer)) >= MIN_KNOWN_POND_AREA_M2;
  }
  return false;
}

export function isKnownMajorLinearWaterway(kind: WaterKind): boolean {
  return kind === 'river' || kind === 'canal';
}

function buildRoadSegments(roads: Iterable<RoadFeature>, world: WorldData): RoadSegmentXZ[] {
  const segs: RoadSegmentXZ[] = [];
  for (const r of roads) {
    if (r.points.length < 2) continue;
    const pts = ringLatLonToXZ(r.points, world.origin);
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      segs.push({
        ax: a.x,
        az: a.z,
        bx: b.x,
        bz: b.z,
        minX: a.x < b.x ? a.x : b.x,
        maxX: a.x > b.x ? a.x : b.x,
        minZ: a.z < b.z ? a.z : b.z,
        maxZ: a.z > b.z ? a.z : b.z,
      });
    }
  }
  return segs;
}

function distSqToSeg(px: number, pz: number, s: RoadSegmentXZ): number {
  const abx = s.bx - s.ax;
  const abz = s.bz - s.az;
  const lenSq = abx * abx + abz * abz;
  let t = 0;
  if (lenSq > 1e-6) {
    t = ((px - s.ax) * abx + (pz - s.az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (s.ax + abx * t);
  const dz = pz - (s.az + abz * t);
  return dx * dx + dz * dz;
}

/** Rejects mis-tagged linear waterways running directly along a road centerline. */
export function isRiverOverlappingRoad(
  pts: ReadonlyArray<XZPt>,
  roadSegs: ReadonlyArray<RoadSegmentXZ>,
  maxDistM = 12,
): boolean {
  if (pts.length < 2 || roadSegs.length === 0) return false;
  const maxDistSq = maxDistM * maxDistM;
  const sampleCount = Math.min(24, pts.length);
  const step = Math.max(1, (pts.length - 1) / Math.max(1, sampleCount - 1));
  let hits = 0;
  let total = 0;
  for (let i = 0; i < sampleCount; i++) {
    const idx = Math.min(pts.length - 1, Math.round(i * step));
    const p = pts[idx];
    total++;
    for (let s = 0; s < roadSegs.length; s++) {
      const seg = roadSegs[s];
      if (
        p.x < seg.minX - maxDistM ||
        p.x > seg.maxX + maxDistM ||
        p.z < seg.minZ - maxDistM ||
        p.z > seg.maxZ + maxDistM
      ) {
        continue;
      }
      if (distSqToSeg(p.x, p.z, seg) <= maxDistSq) {
        hits++;
        break;
      }
    }
  }
  return total > 0 && hits / total >= 0.4;
}

/** Collects and deduplicates all known major OSM water bodies & coastlines across a baked world. */
export function collectKnownOsmWater(world: WorldData): KnownOsmWaterSet {
  const waterById = new Map<number, WaterFeature>();
  const coastlinesById = new Map<number, CoastlineFeature>();
  const roadsById = new Map<number, RoadFeature>();

  for (const tile of world.tiles) {
    const feats = tile.features;
    if (!feats) continue;
    if (feats.water) {
      for (const w of feats.water) {
        const prev = waterById.get(w.id);
        if (!prev || w.points.length > prev.points.length) waterById.set(w.id, w);
      }
    }
    if (feats.coastlines) {
      for (const c of feats.coastlines) {
        const prev = coastlinesById.get(c.id);
        if (!prev || c.points.length > prev.points.length) coastlinesById.set(c.id, c);
      }
    }
    if (feats.roads) {
      for (const r of feats.roads) {
        if (!roadsById.has(r.id)) roadsById.set(r.id, r);
      }
    }
  }

  const roadSegs = buildRoadSegments(roadsById.values(), world);
  const areas: KnownOsmWaterSet['areas'] = [];
  const rivers: KnownOsmWaterSet['rivers'] = [];
  let rejectedRoadOverlap = 0;
  let rejectedSmallAreas = 0;

  for (const w of waterById.values()) {
    if (w.isArea && w.points.length >= 4) {
      const outer = ringLatLonToXZ(w.points, world.origin);
      if (!isKnownMajorAreaWater(w.kind, outer)) {
        rejectedSmallAreas++;
        continue;
      }
      const inners = (w.innerPolygons ?? []).map((r) => ringLatLonToXZ(r, world.origin));
      areas.push({ id: w.id, kind: w.kind, outer, inners });
    } else if (!w.isArea && w.points.length >= 2) {
      if (!isKnownMajorLinearWaterway(w.kind)) continue;
      const pts = ringLatLonToXZ(w.points, world.origin);
      if (isRiverOverlappingRoad(pts, roadSegs)) {
        rejectedRoadOverlap++;
        continue;
      }
      const widthM = defaultWaterWidthM(w.kind, w.widthM);
      rivers.push({ id: w.id, kind: w.kind, pts, halfWidthM: widthM * 0.5 });
    }
  }

  if (coastlinesById.size > 0) {
    const wb = world.worldBounds;
    const globalBounds: TileWorldBounds = {
      minX: wb.minX,
      minZ: wb.minZ,
      maxX: wb.maxX,
      maxZ: wb.maxZ,
    };
    const sea = buildSeaPolygonsFromOsmCoastlines(
      Array.from(coastlinesById.values()),
      globalBounds,
      world.origin,
      hashTileKey('world-coastlines'),
    );
    for (let i = 0; i < sea.worldPolys.length; i++) {
      const sp = sea.worldPolys[i];
      const f = sea.features[i];
      areas.push({ id: f.id, kind: 'sea', outer: sp.outer, inners: sp.inners });
    }
  }

  return { areas, rivers, rejectedRoadOverlap, rejectedSmallAreas };
}

function sampleDemElev(tile: TileData, u: number, v: number): number {
  const hm = tile.heightmap;
  if (!hm || hm.width <= 0 || hm.height <= 0 || hm.heights.length === 0) return 0;
  const x = clamp(u, 0, 1) * (hm.width - 1);
  const y = clamp(v, 0, 1) * (hm.height - 1);
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(hm.width - 1, x0 + 1);
  const y1 = Math.min(hm.height - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  const h00 = hm.heights[y0 * hm.width + x0];
  const h10 = hm.heights[y0 * hm.width + x1];
  const h01 = hm.heights[y1 * hm.width + x0];
  const h11 = hm.heights[y1 * hm.width + x1];
  return (h00 + (h10 - h00) * fx) * (1 - fy) + (h01 + (h11 - h01) * fx) * fy;
}

function beachRgbForBiome(biome: RegionalBiomeId): readonly [number, number, number] {
  if (biome === 'snow') return [176, 188, 198];
  if (biome === 'arid') return [186, 162, 122];
  if (biome === 'boreal') return [142, 134, 118];
  return [190, 172, 130];
}

function defaultLandRgbForBiome(biome: RegionalBiomeId): readonly [number, number, number] {
  if (biome === 'snow') return [192, 200, 208];
  if (biome === 'arid') return [164, 140, 102];
  if (biome === 'semi_arid') return [134, 122, 86];
  if (biome === 'boreal') return [66, 84, 56];
  return [74, 96, 56];
}

function rasterizePolygonScanline(
  mask: Uint8Array,
  gw: number,
  gh: number,
  bounds: TileWorldBounds,
  outer: ReadonlyArray<XZPt>,
  inners: ReadonlyArray<ReadonlyArray<XZPt>>,
): void {
  const spanX = bounds.maxX - bounds.minX;
  const spanZ = bounds.maxZ - bounds.minZ;
  if (spanX <= 0 || spanZ <= 0 || outer.length < 3) return;

  const toPx = (ring: ReadonlyArray<XZPt>) =>
    ring.map((p) => ({
      x: ((p.x - bounds.minX) / spanX) * gw,
      y: ((p.z - bounds.minZ) / spanZ) * gh,
    }));

  const rings = [toPx(outer), ...inners.filter((h) => h.length >= 3).map(toPx)];
  let minY = gh - 1;
  let maxY = 0;
  for (const p of rings[0]) {
    if (p.y < minY) minY = Math.floor(p.y);
    if (p.y > maxY) maxY = Math.ceil(p.y);
  }
  minY = clamp(minY, 0, gh - 1);
  maxY = clamp(maxY, 0, gh - 1);

  const xs: number[] = [];
  for (let y = minY; y <= maxY; y++) {
    const sy = y + 0.5;
    xs.length = 0;
    for (let r = 0; r < rings.length; r++) {
      const poly = rings[r];
      const n = poly.length;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = poly[i].y;
        const yj = poly[j].y;
        if ((yi > sy) !== (yj > sy)) {
          const xi = poly[i].x;
          const xj = poly[j].x;
          xs.push(xi + ((sy - yi) * (xj - xi)) / (yj - yi));
        }
      }
    }
    xs.sort((a, b) => a - b);
    const row = y * gw;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = clamp(Math.floor(xs[k] + 0.5), 0, gw - 1);
      const x1 = clamp(Math.floor(xs[k + 1] - 0.5), 0, gw - 1);
      for (let x = x0; x <= x1; x++) mask[row + x] = 1;
    }
  }
}

function rasterizeRiverRibbon(
  mask: Uint8Array,
  gw: number,
  gh: number,
  bounds: TileWorldBounds,
  pts: ReadonlyArray<XZPt>,
  halfWidthM: number,
): void {
  const spanX = bounds.maxX - bounds.minX;
  const spanZ = bounds.maxZ - bounds.minZ;
  if (spanX <= 0 || spanZ <= 0 || pts.length < 2) return;
  const pxPerM = gw / spanX;
  const rPx = Math.max(1, Math.ceil(halfWidthM * pxPerM));
  const r2 = rPx * rPx;

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const len = Math.hypot(b.x - a.x, b.z - a.z);
    const steps = Math.max(1, Math.ceil((len * pxPerM) / Math.max(0.75, rPx * 0.5)));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const wx = a.x + (b.x - a.x) * t;
      const wz = a.z + (b.z - a.z) * t;
      const cx = Math.floor(((wx - bounds.minX) / spanX) * gw);
      const cz = Math.floor(((wz - bounds.minZ) / spanZ) * gh);
      for (let dy = -rPx; dy <= rPx; dy++) {
        const py = cz + dy;
        if (py < 0 || py >= gh) continue;
        for (let dx = -rPx; dx <= rPx; dx++) {
          if (dx * dx + dy * dy > r2) continue;
          const px = cx + dx;
          if (px < 0 || px >= gw) continue;
          mask[py * gw + px] = 1;
        }
      }
    }
  }
}

function smoothImageBuffer(
  img: { width: number; height: number; data: Uint8ClampedArray },
  cur: Uint8Array,
  shoreDist: Uint8Array,
  landDist: Uint8Array,
  elev: Float32Array,
  tileRes: number,
  gx: number,
  gy: number,
  gw: number,
  biome: RegionalBiomeId,
): void {
  const w = img.width;
  const h = img.height;
  const d = img.data;
  const isSnowBiome = biome === 'snow';
  const beach = beachRgbForBiome(biome);

  // Estimate tile's natural land color (ignoring water, bright glare, and blue patches)
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let cnt = 0;
  for (let py = 0; py < h; py += 2) {
    const gpy = Math.min(tileRes - 1, Math.floor((py * tileRes) / h));
    const gRow = (gy * tileRes + gpy) * gw + gx * tileRes;
    for (let px = 0; px < w; px += 2) {
      const gpx = Math.min(tileRes - 1, Math.floor((px * tileRes) / w));
      if (cur[gRow + gpx] === 1) continue;
      const o = (py * w + px) * 4;
      const r = d[o];
      const g = d[o + 1];
      const b = d[o + 2];
      const lum = r * 0.299 + g * 0.587 + b * 0.114;
      if (b - r > 10 || lum < 36 || (!isSnowBiome && lum > 205)) continue;
      sumR += r;
      sumG += g;
      sumB += b;
      cnt++;
    }
  }
  const fallbackLand = defaultLandRgbForBiome(biome);
  const landR = cnt >= 16 ? sumR / cnt : fallbackLand[0];
  const landG = cnt >= 16 ? sumG / cnt : fallbackLand[1];
  const landB = cnt >= 16 ? sumB / cnt : fallbackLand[2];

  for (let py = 0; py < h; py++) {
    const gpy = Math.min(tileRes - 1, Math.floor((py * tileRes) / h));
    const gRow = (gy * tileRes + gpy) * gw + gx * tileRes;
    for (let px = 0; px < w; px++) {
      const gpx = Math.min(tileRes - 1, Math.floor((px * tileRes) / w));
      const gIdx = gRow + gpx;
      const o = (py * w + px) * 4;
      const r = d[o];
      const g = d[o + 1];
      const b = d[o + 2];

      if (cur[gIdx] === 1) {
        // Known water: wipe out ships, ferries, foam streaks, wakes, buoys & tile seams
        const dNorm = clamp(shoreDist[gIdx] / 5, 0, 1);
        const targetR = 46 * (1 - dNorm) + 20 * dNorm;
        const targetG = 86 * (1 - dNorm) + 52 * dNorm;
        const targetB = 98 * (1 - dNorm) + 78 * dNorm;
        const blend = 0.92;
        d[o] = Math.round(r * (1 - blend) + targetR * blend);
        d[o + 1] = Math.round(g * (1 - blend) + targetG * blend);
        d[o + 2] = Math.round(b * (1 - blend) + targetB * blend);
        continue;
      }

      const lum = r * 0.299 + g * 0.587 + b * 0.114;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const isWhiteGlare = !isSnowBiome && elev[gIdx] < 1400 && lum > 205 && sat < 0.15;
      const isBluePatch = b - r > 12 && b >= g - 4 && lum < 155;
      const isDarkPatch = lum < 38 && b >= r - 2 && elev[gIdx] < 1800;

      if (landDist[gIdx] <= 3) {
        // Unsure shoreline / harbor / foam edge -> smooth seamless biome-aware beach
        const isFoamOrDock = isWhiteGlare || isBluePatch || isDarkPatch || (b - r >= 6 && lum < 140);
        if (isFoamOrDock) {
          const wFade = 1 - (landDist[gIdx] - 1) * 0.22;
          const blend = clamp(0.75 * wFade, 0.35, 0.85);
          d[o] = Math.round(r * (1 - blend) + beach[0] * blend);
          d[o + 1] = Math.round(g * (1 - blend) + beach[1] * blend);
          d[o + 2] = Math.round(b * (1 - blend) + beach[2] * blend);
        }
      } else if (isBluePatch || isDarkPatch || isWhiteGlare) {
        // Unsure inland water color patch or glare speck -> biome-aware land
        const grain = (((px * 73 + py * 131) & 15) - 7.5) * 0.9;
        const blend = isWhiteGlare ? 0.88 : 0.78;
        d[o] = clamp(Math.round(r * (1 - blend) + (landR + grain) * blend), 0, 255);
        d[o + 1] = clamp(Math.round(g * (1 - blend) + (landG + grain) * blend), 0, 255);
        d[o + 2] = clamp(Math.round(b * (1 - blend) + (landB + grain * 0.7) * blend), 0, 255);
      }
    }
  }
}

/**
 * Rebuilds tile water masks strictly from known major OSM waters, smooths ships/foam/
 * harbors inside known water, replaces unsure shoreline pixels with seamless beaches,
 * and replaces unsure inland water patches with biome-aware land.
 */
export function polishWorldWaterAndCoastlines(
  world: WorldData,
  opts?: { manualWaterMode?: boolean },
): void {
  const gs = world.gridSize;
  const tiles = world.tiles;
  if (gs <= 0 || tiles.length === 0) return;

  if (opts?.manualWaterMode) {
    // Manual water mode: never paint OSM water/coastlines/beach strips into baked ground textures.
    // Clear stale OSM water masks so land stays clean for the user's manual shapes.
    for (const tile of tiles) {
      if (!tile) continue;
      tile.waterMask.data.fill(0);
    }
    if (world.stats) {
      world.stats.waterRatio = 0;
    }
    return;
  }

  const firstWm = tiles[0]?.waterMask;
  if (!firstWm || firstWm.width <= 0 || firstWm.height <= 0) return;

  const tileRes = Math.min(64, firstWm.width);
  const gw = gs * tileRes;
  const gh = gs * tileRes;
  const total = gw * gh;

  let cur = new Uint8Array(total);
  let next = new Uint8Array(total);
  const elev = new Float32Array(total);

  for (let gy = 0; gy < gs; gy++) {
    for (let gx = 0; gx < gs; gx++) {
      const tile = tiles[gy * gs + gx];
      if (!tile) continue;
      for (let py = 0; py < tileRes; py++) {
        const v = (py + 0.5) / tileRes;
        const gRow = (gy * tileRes + py) * gw + gx * tileRes;
        for (let px = 0; px < tileRes; px++) {
          const u = (px + 0.5) / tileRes;
          elev[gRow + px] = sampleDemElev(tile, u, v);
        }
      }
    }
  }

  // 1. Rebuild waterMask strictly from known major OSM waters (zero satellite color guesses!)
  const wb = world.worldBounds;
  const globalBounds: TileWorldBounds = {
    minX: wb.minX,
    minZ: wb.minZ,
    maxX: wb.maxX,
    maxZ: wb.maxZ,
  };
  const known = collectKnownOsmWater(world);
  for (const a of known.areas) {
    rasterizePolygonScanline(cur, gw, gh, globalBounds, a.outer, a.inners);
  }
  for (const r of known.rivers) {
    rasterizeRiverRibbon(cur, gw, gh, globalBounds, r.pts, r.halfWidthM);
  }

  // 2. Gentle majority smoothing pass across tile seams so coastlines stay organic
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let sum = 0;
      let cnt = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= gh) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= gw) continue;
          const weight = dx === 0 && dy === 0 ? 2 : 1;
          sum += cur[ny * gw + nx] * weight;
          cnt += weight;
        }
      }
      next[y * gw + x] = sum * 2 >= cnt ? 1 : 0;
    }
  }
  [cur, next] = [next, cur];

  // 3. BFS distances: shoreDist (inside water from land) & landDist (outside water from water)
  const shoreDist = new Uint8Array(total);
  const landDist = new Uint8Array(total);
  shoreDist.fill(255);
  landDist.fill(255);
  const dq = new Int32Array(total);
  let dHead = 0;
  let dTail = 0;
  for (let i = 0; i < total; i++) {
    if (cur[i] === 0) {
      shoreDist[i] = 0;
      dq[dTail++] = i;
    }
  }
  while (dHead < dTail) {
    const idx = dq[dHead++];
    const nd = shoreDist[idx] + 1;
    if (nd > 6) continue;
    const py = Math.floor(idx / gw);
    const px = idx - py * gw;
    if (px > 0 && shoreDist[idx - 1] > nd) { shoreDist[idx - 1] = nd; dq[dTail++] = idx - 1; }
    if (px + 1 < gw && shoreDist[idx + 1] > nd) { shoreDist[idx + 1] = nd; dq[dTail++] = idx + 1; }
    if (py > 0 && shoreDist[idx - gw] > nd) { shoreDist[idx - gw] = nd; dq[dTail++] = idx - gw; }
    if (py + 1 < gh && shoreDist[idx + gw] > nd) { shoreDist[idx + gw] = nd; dq[dTail++] = idx + gw; }
  }

  dHead = 0;
  dTail = 0;
  for (let i = 0; i < total; i++) {
    if (cur[i] === 1) {
      landDist[i] = 0;
      dq[dTail++] = i;
    }
  }
  while (dHead < dTail) {
    const idx = dq[dHead++];
    const nd = landDist[idx] + 1;
    if (nd > 4) continue;
    const py = Math.floor(idx / gw);
    const px = idx - py * gw;
    if (px > 0 && landDist[idx - 1] > nd) { landDist[idx - 1] = nd; dq[dTail++] = idx - 1; }
    if (px + 1 < gw && landDist[idx + 1] > nd) { landDist[idx + 1] = nd; dq[dTail++] = idx + 1; }
    if (py > 0 && landDist[idx - gw] > nd) { landDist[idx - gw] = nd; dq[dTail++] = idx - gw; }
    if (py + 1 < gh && landDist[idx + gw] > nd) { landDist[idx + gw] = nd; dq[dTail++] = idx + gw; }
  }

  // 4. Write clean known waterMask, smooth imagery, clear forest on water, & refresh stats
  let totalWaterPx = 0;
  let totalMaskPx = 0;
  let sumForestCov = 0;
  let forestTiles = 0;

  for (let gy = 0; gy < gs; gy++) {
    for (let gx = 0; gx < gs; gx++) {
      const tile = tiles[gy * gs + gx];
      if (!tile) continue;
      const wm = tile.waterMask;
      const fm = tile.forest;
      const biome = tile.biomeMap.regionalBiome;

      for (let py = 0; py < wm.height; py++) {
        const gpy = Math.min(tileRes - 1, Math.floor((py * tileRes) / wm.height));
        const gRow = (gy * tileRes + gpy) * gw + gx * tileRes;
        for (let px = 0; px < wm.width; px++) {
          const gpx = Math.min(tileRes - 1, Math.floor((px * tileRes) / wm.width));
          const isW = cur[gRow + gpx] === 1;
          wm.data[py * wm.width + px] = isW ? 1 : 0;
          if (isW) totalWaterPx++;
          totalMaskPx++;
        }
      }

      smoothImageBuffer(tile.imagery.naturalized, cur, shoreDist, landDist, elev, tileRes, gx, gy, gw, biome);
      if (tile.imagery.stylized) {
        smoothImageBuffer(tile.imagery.stylized, cur, shoreDist, landDist, elev, tileRes, gx, gy, gw, biome);
      }

      if (fm && fm.size > 0 && fm.density.length === fm.size * fm.size) {
        let sumD = 0;
        for (let fy = 0; fy < fm.size; fy++) {
          const gpy = Math.min(tileRes - 1, Math.floor((fy * tileRes) / fm.size));
          const gRow = (gy * tileRes + gpy) * gw + gx * tileRes;
          for (let fx = 0; fx < fm.size; fx++) {
            const gpx = Math.min(tileRes - 1, Math.floor((fx * tileRes) / fm.size));
            const fi = fy * fm.size + fx;
            if (cur[gRow + gpx] === 1) {
              fm.density[fi] = 0;
              fm.shrubDensity[fi] = 0;
              fm.species[fi] = SPECIES_NONE;
            }
            sumD += fm.density[fi];
          }
        }
        fm.coverage = sumD / (fm.size * fm.size * 255);
        sumForestCov += fm.coverage;
        forestTiles++;
      }
    }
  }

  if (world.stats) {
    world.stats.waterRatio = totalMaskPx > 0 ? totalWaterPx / totalMaskPx : 0;
    if (forestTiles > 0) world.stats.forestRatio = sumForestCov / forestTiles;
  }
}
