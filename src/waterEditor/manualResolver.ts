/**
 * Phase 2 Pure Manual Water Resolver:
 * Converts a WaterEditorDocument (lat/lon shapes) + WorldData DEM into:
 * - Exact area polygons (lake, pond, sea, ocean, wide_river) with holes
 * - Strictly monotonic rivers/canals/streams honoring reverseFlow
 * - River-to-lake/sea endpoint snapping and trimming (no overlapping surfaces or seams)
 * - Natural shallow-edge, deep-center bed carving index with smooth banks
 * - Exact shared-vertex triangulated water geometry builder (zero silent drops!)
 * ZERO DOM dependencies so it stays fast and unit-testable in Node.
 */

import * as THREE from 'three';
import { latLonToWorld } from '../core/geo';
import { clamp } from '../core/math';
import type { WaterKind } from '../data/types';
import {
  buildAreaCarveBody,
  buildRiverCarveBodies,
  computeChannelDepthM,
  createWaterCarveIndex,
  evalAreaSurfaceY,
  isotonicNonIncreasing,
  MANUAL_DEEP_CUT_WARN_M,
  MANUAL_MAX_RAISE_M,
  medianFilter5,
  pointInRingXZ,
  signedAreaXZ,
  type ResolvedWaterArea,
  type ResolvedWaterRiver,
  type WaterCarveBody,
  type WaterSlopeProfile,
  type XZPt,
} from '../terrain/waterModel';
import type { WorldBoundsM, WorldData } from '../worldBake/types';
import type { ResolvedWorldWater, TileResolvedWater, WaterWarning } from '../worldCells/cellWater';
import { sampleWorldHeight } from '../worldCells/cellSlicer';
import {
  isLineShape,
  isPolygonShape,
  type ManualPolygonWaterKind,
  type ManualWaterKind,
  type WaterEditorDocument,
} from './types';

/** Shared world-space texture scale across lakes, seas, oceans, and rivers. */
export const WATER_WORLD_UV_SCALE = 0.035;

/** Max vertices per individual GPU water mesh batch before splitting into another mesh. */
export const MAX_VERTS_PER_WATER_MESH = 60_000;

export function manualKindToWaterKind(kind: ManualWaterKind): WaterKind {
  switch (kind) {
    case 'sea':
    case 'ocean':
      return 'sea';
    case 'wide_river':
      return 'riverbank';
    case 'lake':
    case 'pond':
      return 'lake';
    case 'canal':
      return 'canal';
    case 'stream':
      return 'stream';
    case 'river':
    default:
      return 'river';
  }
}

export function isSeaLikeManualKind(kind: ManualPolygonWaterKind): boolean {
  return kind === 'sea' || kind === 'ocean';
}

function stableNumericId(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 1 + ((h >>> 0) % 1_000_000_000);
}

function stripClosingDup(ring: ReadonlyArray<XZPt>, eps = 0.05): XZPt[] {
  const out = ring.slice();
  while (out.length >= 2) {
    const f = out[0];
    const l = out[out.length - 1];
    if (Math.hypot(f.x - l.x, f.z - l.z) <= eps) out.pop();
    else break;
  }
  return out;
}

function removeConsecutiveDuplicates(pts: ReadonlyArray<XZPt>, eps = 0.05): XZPt[] {
  const out: XZPt[] = [];
  for (const p of pts) {
    if (out.length === 0 || Math.hypot(p.x - out[out.length - 1].x, p.z - out[out.length - 1].z) > eps) {
      out.push(p);
    }
  }
  return out;
}

/**
 * Snap sea/ocean vertices near the world border cleanly to the exact map edge so
 * seas continue seamlessly all the way to the edge with zero thin land gap.
 */
function snapRingToWorldEdgeIfSea(ring: XZPt[], b: WorldBoundsM, snapM = 90): XZPt[] {
  return ring.map((p) => ({
    x:
      Math.abs(p.x - b.minX) <= snapM
        ? b.minX
        : Math.abs(p.x - b.maxX) <= snapM
          ? b.maxX
          : p.x,
    z:
      Math.abs(p.z - b.minZ) <= snapM
        ? b.minZ
        : Math.abs(p.z - b.maxZ) <= snapM
          ? b.maxZ
          : p.z,
  }));
}

function bboxOfRing(ring: ReadonlyArray<XZPt>) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of ring) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.z < minZ) minZ = p.z;
    if (p.z > maxZ) maxZ = p.z;
  }
  return { minX, maxX, minZ, maxZ };
}

function ringCentroid(ring: ReadonlyArray<XZPt>): XZPt {
  if (ring.length === 0) return { x: 0, z: 0 };
  let sx = 0;
  let sz = 0;
  for (const p of ring) {
    sx += p.x;
    sz += p.z;
  }
  return { x: sx / ring.length, z: sz / ring.length };
}

function tileIndexForPoint(world: WorldData, wx: number, wz: number): number {
  const b = world.worldBounds;
  const ts = world.origin.tileSizeM;
  const gx = clamp(Math.floor((wx - b.minX) / ts), 0, world.gridSize - 1);
  const gy = clamp(Math.floor((wz - b.minZ) / ts), 0, world.gridSize - 1);
  return clamp(gy * world.gridSize + gx, 0, Math.max(0, world.tiles.length - 1));
}

/**
 * Samples elevation stats (min, median, max) across a polygon's full shoreline perimeter
 * AND interior grid (excluding holes/islands).
 */
export function sampleAreaElevationStats(
  outer: ReadonlyArray<XZPt>,
  inners: ReadonlyArray<ReadonlyArray<XZPt>>,
  sampleH: (wx: number, wz: number) => number | null,
): { min: number; median: number; max: number; samples: number[] } | null {
  const ring = stripClosingDup(outer);
  if (ring.length === 0) return null;

  const samples: number[] = [];
  const stepM = 24;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const len = Math.hypot(b.x - a.x, b.z - a.z);
    const nSub = Math.max(1, Math.min(28, Math.ceil(len / stepM)));
    for (let s = 0; s < nSub; s++) {
      const t = s / nSub;
      const h = sampleH(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t);
      if (h !== null && Number.isFinite(h)) samples.push(h);
    }
  }

  // Also sample interior across the full polygon width
  const bb = bboxOfRing(ring);
  const w = Math.max(1, bb.maxX - bb.minX);
  const d = Math.max(1, bb.maxZ - bb.minZ);
  const gridN = clamp(Math.ceil(Math.max(w, d) / 60), 5, 16);
  for (let iz = 1; iz < gridN; iz++) {
    const wz = bb.minZ + (iz / gridN) * d;
    for (let ix = 1; ix < gridN; ix++) {
      const wx = bb.minX + (ix / gridN) * w;
      if (!pointInRingXZ(wx, wz, ring)) continue;
      if (inners.some((h) => pointInRingXZ(wx, wz, h))) continue;
      const h = sampleH(wx, wz);
      if (h !== null && Number.isFinite(h)) samples.push(h);
    }
  }

  if (samples.length === 0) return null;
  samples.sort((a, b) => a - b);
  return {
    min: samples[0],
    median: samples[Math.floor((samples.length - 1) * 0.5)],
    max: samples[samples.length - 1],
    samples,
  };
}

/**
 * Picks a flat water level from the LOWEST ground across the full shoreline and interior width,
 * recessed by `recessM` (default 0.5 m) so water always sits IN the landscape, never on a ridge.
 */
export function computeLowShoreLakeLevel(
  outer: ReadonlyArray<XZPt>,
  sampleH: (wx: number, wz: number) => number | null,
  percentile = 0,
  recessM = 0.5,
  inners: ReadonlyArray<ReadonlyArray<XZPt>> = [],
): number {
  const stats = sampleAreaElevationStats(outer, inners, sampleH);
  if (!stats) return 0;
  const idx = clamp(Math.floor((stats.samples.length - 1) * clamp(percentile, 0, 1)), 0, stats.samples.length - 1);
  return stats.samples[idx] - recessM;
}

/**
 * Computes the principal elongated axis of a polygon via vertex covariance (PCA).
 * Oriented downhill along the DEM when elevations are provided (flipped if reverseFlow).
 */
export function computeWideRiverAxis(
  outer: ReadonlyArray<XZPt>,
  sampleH?: (wx: number, wz: number) => number | null,
  reverseFlow = false,
): { originX: number; originZ: number; dirX: number; dirZ: number; sMin: number; sMax: number } {
  const ring = stripClosingDup(outer);
  if (ring.length < 3) {
    return { originX: 0, originZ: 0, dirX: 1, dirZ: 0, sMin: 0, sMax: 1 };
  }
  let cx = 0;
  let cz = 0;
  for (const p of ring) {
    cx += p.x;
    cz += p.z;
  }
  cx /= ring.length;
  cz /= ring.length;

  let cxx = 0;
  let cxz = 0;
  let czz = 0;
  for (const p of ring) {
    const dx = p.x - cx;
    const dz = p.z - cz;
    cxx += dx * dx;
    cxz += dx * dz;
    czz += dz * dz;
  }

  // Largest eigenvector of 2x2 symmetric covariance matrix
  const trace = cxx + czz;
  const diff = cxx - czz;
  const disc = Math.sqrt(diff * diff + 4 * cxz * cxz);
  const lambda1 = (trace + disc) * 0.5;
  let dirX = 1;
  let dirZ = 0;
  if (Math.abs(cxz) > 1e-6) {
    dirX = lambda1 - czz;
    dirZ = cxz;
  } else if (czz > cxx) {
    dirX = 0;
    dirZ = 1;
  }
  const len = Math.hypot(dirX, dirZ) || 1;
  dirX /= len;
  dirZ /= len;

  // Orient naturally downhill from higher end -> lower end using DEM
  if (sampleH) {
    let sMin = Infinity;
    let sMax = -Infinity;
    for (const p of ring) {
      const s = (p.x - cx) * dirX + (p.z - cz) * dirZ;
      if (s < sMin) sMin = s;
      if (s > sMax) sMax = s;
    }
    const span = sMax - sMin;
    const sampleEndMean = (frac: number): number | null => {
      const sTarget = sMin + span * frac;
      const vals: number[] = [];
      for (const p of ring) {
        const s = (p.x - cx) * dirX + (p.z - cz) * dirZ;
        if (Math.abs(s - sTarget) <= Math.max(40, span * 0.22)) {
          const h = sampleH(p.x, p.z);
          if (h !== null && Number.isFinite(h)) vals.push(h);
        }
      }
      if (vals.length === 0) {
        const h = sampleH(cx + dirX * sTarget, cz + dirZ * sTarget);
        return h !== null && Number.isFinite(h) ? h : null;
      }
      vals.sort((a, b) => a - b);
      return vals[Math.floor(vals.length * 0.35)];
    };
    const hStart = sampleEndMean(0.1);
    const hEnd = sampleEndMean(0.9);
    if (hStart !== null && hEnd !== null && hEnd > hStart) {
      dirX = -dirX;
      dirZ = -dirZ;
    }
  }

  if (reverseFlow) {
    dirX = -dirX;
    dirZ = -dirZ;
  }

  let sMin = Infinity;
  let sMax = -Infinity;
  for (const p of ring) {
    const s = (p.x - cx) * dirX + (p.z - cz) * dirZ;
    if (s < sMin) sMin = s;
    if (s > sMax) sMax = s;
  }
  return { originX: cx, originZ: cz, dirX, dirZ, sMin, sMax };
}

/**
 * Computes a strictly non-increasing valley-following slope profile for a wide_river polygon.
 * Samples low-percentile DEM elevations along cross-sections perpendicular to the flow axis
 * so valley hillsides never pull the river surface upward.
 */
export function computeWideRiverSlopeProfile(
  outer: ReadonlyArray<XZPt>,
  inners: ReadonlyArray<ReadonlyArray<XZPt>>,
  sampleH: (wx: number, wz: number) => number | null,
  reverseFlow = false,
): WaterSlopeProfile {
  const axis = computeWideRiverAxis(outer, sampleH, reverseFlow);
  const { originX, originZ, dirX, dirZ, sMin, sMax } = axis;
  const perpX = -dirZ;
  const perpZ = dirX;
  const span = Math.max(1, sMax - sMin);
  const stations = clamp(Math.ceil(span / 45), 6, 48);

  let pMin = Infinity;
  let pMax = -Infinity;
  for (const p of outer) {
    const t = (p.x - originX) * perpX + (p.z - originZ) * perpZ;
    if (t < pMin) pMin = t;
    if (t > pMax) pMax = t;
  }
  const crossSpan = Math.max(1, pMax - pMin);
  const crossSamples = clamp(Math.ceil(crossSpan / 28), 7, 19);

  const raw: Array<number | null> = new Array(stations).fill(null);
  for (let i = 0; i < stations; i++) {
    const s = sMin + (i / (stations - 1)) * span;
    const vals: number[] = [];
    for (let j = 0; j < crossSamples; j++) {
      const t = pMin + ((j + 0.5) / crossSamples) * crossSpan;
      const wx = originX + dirX * s + perpX * t;
      const wz = originZ + dirZ * s + perpZ * t;
      if (!pointInRingXZ(wx, wz, outer)) continue;
      if (inners.some((h) => pointInRingXZ(wx, wz, h))) continue;
      const h = sampleH(wx, wz);
      if (h !== null && Number.isFinite(h)) vals.push(h);
    }
    // Include perimeter vertices near station s so shoreline lows are always honored
    for (const p of outer) {
      const ps = (p.x - originX) * dirX + (p.z - originZ) * dirZ;
      if (Math.abs(ps - s) <= Math.max(25, (span / stations) * 0.65)) {
        const h = sampleH(p.x, p.z);
        if (h !== null && Number.isFinite(h)) vals.push(h);
      }
    }
    if (vals.length > 0) {
      let minH = vals[0];
      for (let k = 1; k < vals.length; k++) {
        if (vals[k] < minH) minH = vals[k];
      }
      // Lowest ground across full width and shoreline, minus 0.5 m (never sits on a ridge)
      raw[i] = minH - 0.5;
    }
  }

  // Fill any empty stations by linear interpolation from neighbors
  let lastValid = -1;
  const filled: number[] = new Array(stations).fill(0);
  for (let i = 0; i < stations; i++) {
    if (raw[i] !== null) {
      filled[i] = raw[i]!;
      if (lastValid < 0) {
        for (let k = 0; k < i; k++) filled[k] = raw[i]!;
      } else if (i - lastValid > 1) {
        const a = filled[lastValid];
        const b = filled[i];
        for (let k = lastValid + 1; k < i; k++) {
          filled[k] = a + ((b - a) * (k - lastValid)) / (i - lastValid);
        }
      }
      lastValid = i;
    }
  }
  if (lastValid >= 0 && lastValid < stations - 1) {
    for (let k = lastValid + 1; k < stations; k++) filled[k] = filled[lastValid];
  }

  // Downward-safe smoothing: median never lifts a station above its local low ground
  const med = stations >= 5 ? medianFilter5(filled).map((m, i) => Math.min(m, filled[i])) : filled.slice();
  const ys = isotonicNonIncreasing(med);
  // Strictly clamp every station <= its lowest sampled ground and non-increasing downstream
  for (let i = 0; i < ys.length; i++) {
    if (ys[i] > filled[i]) ys[i] = filled[i];
    if (i > 0 && ys[i] > ys[i - 1]) ys[i] = ys[i - 1];
  }

  return { originX, originZ, dirX, dirZ, sMin, sMax, ys };
}

/** Measures the maximum terrain height above water along a polygon perimeter & interior sample grid. */
function measureMaxExcessAboveSurface(
  outer: ReadonlyArray<XZPt>,
  surfaceYAt: (wx: number, wz: number) => number,
  sampleH: (wx: number, wz: number) => number | null,
  inners: ReadonlyArray<ReadonlyArray<XZPt>> = [],
): number {
  let maxExcess = 0;
  for (let i = 0; i < outer.length; i++) {
    const a = outer[i];
    const b = outer[(i + 1) % outer.length];
    const len = Math.hypot(b.x - a.x, b.z - a.z);
    const nSub = Math.max(1, Math.min(12, Math.ceil(len / 40)));
    for (let s = 0; s < nSub; s++) {
      const t = s / nSub;
      const wx = a.x + (b.x - a.x) * t;
      const wz = a.z + (b.z - a.z) * t;
      const h = sampleH(wx, wz);
      if (h === null || !Number.isFinite(h)) continue;
      const ex = h - surfaceYAt(wx, wz);
      if (ex > maxExcess) maxExcess = ex;
    }
  }
  const bb = bboxOfRing(outer);
  const w = Math.max(1, bb.maxX - bb.minX);
  const d = Math.max(1, bb.maxZ - bb.minZ);
  const gridN = 8;
  for (let iz = 1; iz < gridN; iz++) {
    const wz = bb.minZ + (iz / gridN) * d;
    for (let ix = 1; ix < gridN; ix++) {
      const wx = bb.minX + (ix / gridN) * w;
      if (!pointInRingXZ(wx, wz, outer)) continue;
      if (inners.some((h) => pointInRingXZ(wx, wz, h))) continue;
      const h = sampleH(wx, wz);
      if (h === null || !Number.isFinite(h)) continue;
      const ex = h - surfaceYAt(wx, wz);
      if (ex > maxExcess) maxExcess = ex;
    }
  }
  return maxExcess;
}

/** Detects non-adjacent segment intersections inside a polygon ring or open polyline. */
export function detectSelfIntersections(ptsRaw: ReadonlyArray<XZPt>, closed: boolean): boolean {
  const pts = closed ? stripClosingDup(ptsRaw, 0.25) : ptsRaw;
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  if (segCount < 4) return false;
  for (let i = 0; i < segCount; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    for (let j = i + 2; j < segCount; j++) {
      if (closed && i === 0 && j === segCount - 1) continue;
      const c = pts[j];
      const d = pts[(j + 1) % n];
      const t = segmentIntersectionT(a.x, a.z, b.x, b.z, c.x, c.z, d.x, d.z);
      if (t !== null && t > 1e-4 && t < 1 - 1e-4) return true;
    }
  }
  return false;
}

/**
 * Relaxes sharp bends in a river polyline where local turning radius is smaller than `widthM`,
 * preserving endpoints so sweeping curves never fold or pinch ribbon edges.
 */
export function relaxTightRiverBends(
  ptsRaw: ReadonlyArray<XZPt>,
  widthM: number,
  maxIters = 12,
): XZPt[] {
  const pts = ptsRaw.map((p) => ({ x: p.x, z: p.z }));
  const n = pts.length;
  if (n < 3 || widthM <= 0) return pts;
  const minRadius = Math.max(2, widthM * 1.15);

  for (let iter = 0; iter < maxIters; iter++) {
    let relaxed = false;
    const next = pts.map((p) => ({ x: p.x, z: p.z }));
    for (let i = 1; i < n - 1; i++) {
      const a = pts[i - 1];
      const b = pts[i];
      const c = pts[i + 1];
      const abx = b.x - a.x;
      const abz = b.z - a.z;
      const bcx = c.x - b.x;
      const bcz = c.z - b.z;
      const len1 = Math.hypot(abx, abz);
      const len2 = Math.hypot(bcx, bcz);
      if (len1 < 1e-3 || len2 < 1e-3) continue;
      const dot = clamp((abx * bcx + abz * bcz) / (len1 * len2), -1, 1);
      const turn = Math.acos(dot);
      if (turn < 0.05) continue;
      const radius = (0.5 * (len1 + len2)) / turn;
      if (radius < minRadius) {
        const strength = clamp((1 - radius / minRadius) * 0.55 + 0.15, 0.15, 0.55);
        const midX = (a.x + c.x) * 0.5;
        const midZ = (a.z + c.z) * 0.5;
        next[i].x = b.x + (midX - b.x) * strength;
        next[i].z = b.z + (midZ - b.z) * strength;
        relaxed = true;
      }
    }
    for (let i = 1; i < n - 1; i++) {
      pts[i].x = next[i].x;
      pts[i].z = next[i].z;
    }
    if (!relaxed) break;
  }
  return pts;
}

/** Evaluates one centripetal Catmull-Rom point (alpha = 0.5) on span [p1, p2]. */
function evalCentripetalCR(
  p0: XZPt,
  p1: XZPt,
  p2: XZPt,
  p3: XZPt,
  u: number,
): XZPt {
  const alpha = 0.5;
  const distPow = (a: XZPt, b: XZPt) => Math.max(1e-3, Math.pow(Math.hypot(b.x - a.x, b.z - a.z), alpha));
  const t0 = 0;
  const t1 = t0 + distPow(p0, p1);
  const t2 = t1 + distPow(p1, p2);
  const t3 = t2 + distPow(p2, p3);
  const t = t1 + (t2 - t1) * u;

  const mixPt = (a: XZPt, b: XZPt, ta: number, tb: number, tv: number): XZPt => {
    const denom = Math.max(1e-6, tb - ta);
    const wa = (tb - tv) / denom;
    const wb = (tv - ta) / denom;
    return { x: a.x * wa + b.x * wb, z: a.z * wa + b.z * wb };
  };

  const A1 = mixPt(p0, p1, t0, t1, t);
  const A2 = mixPt(p1, p2, t1, t2, t);
  const A3 = mixPt(p2, p3, t2, t3, t);
  const B1 = mixPt(A1, A2, t0, t2, t);
  const B2 = mixPt(A2, A3, t1, t3, t);
  return mixPt(B1, B2, t1, t2, t);
}

/** Arc-length resamples a polyline so consecutive points are evenly spaced (~stepM). */
function resampleArcLength(pts: ReadonlyArray<XZPt>, stepM: number, closed: boolean): XZPt[] {
  const n = pts.length;
  if (n < 2) return pts.slice();
  const count = closed ? n : n - 1;
  const cum: number[] = [0];
  let total = 0;
  for (let i = 0; i < count; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    total += Math.hypot(b.x - a.x, b.z - a.z);
    cum.push(total);
  }
  if (total < 1e-3) return pts.slice();
  const numSegs = Math.max(closed ? 3 : 1, Math.round(total / stepM));
  const targetStep = total / numSegs;
  const out: XZPt[] = [];
  const limit = closed ? numSegs : numSegs + 1;
  let segIdx = 0;
  for (let k = 0; k < limit; k++) {
    const dist = Math.min(total, k * targetStep);
    while (segIdx < count - 1 && cum[segIdx + 1] < dist) segIdx++;
    const d0 = cum[segIdx];
    const d1 = cum[segIdx + 1];
    const u = d1 - d0 > 1e-6 ? (dist - d0) / (d1 - d0) : 0;
    const a = pts[segIdx];
    const b = pts[(segIdx + 1) % n];
    out.push({ x: a.x + (b.x - a.x) * u, z: a.z + (b.z - a.z) * u });
  }
  return out;
}

/**
 * Smooths an open polyline (river, canal, stream) with a centripetal Catmull-Rom spline
 * (alpha = 0.5, zero overshoot/cusps) arc-length resampled every `spacingM` (default 5 m).
 */
export function smoothOpenCatmullRom(
  ptsRaw: ReadonlyArray<XZPt>,
  spacingM = 5,
  maxPoints = 520,
): XZPt[] {
  const pts = removeConsecutiveDuplicates(ptsRaw, 0.25);
  const n = pts.length;
  if (n < 2) return pts;
  let totalLen = 0;
  for (let i = 1; i < n; i++) totalLen += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z);
  const stepM = Math.max(spacingM, totalLen / Math.max(2, maxPoints - 1));

  if (n === 2) {
    return resampleArcLength(pts, stepM, false);
  }

  const dense: XZPt[] = [{ x: pts[0].x, z: pts[0].z }];
  for (let i = 0; i < n - 1; i++) {
    const p1 = pts[i];
    const p2 = pts[i + 1];
    // Extrapolated ghost endpoints keep entry/exit tangent straight and natural
    const p0 = i > 0 ? pts[i - 1] : { x: p1.x * 2 - p2.x, z: p1.z * 2 - p2.z };
    const p3 = i + 2 < n ? pts[i + 2] : { x: p2.x * 2 - p1.x, z: p2.z * 2 - p1.z };
    const segLen = Math.hypot(p2.x - p1.x, p2.z - p1.z);
    const sub = Math.max(4, Math.ceil(segLen / Math.min(2.5, stepM * 0.5)));
    for (let s = 1; s <= sub; s++) {
      dense.push(evalCentripetalCR(p0, p1, p2, p3, s / sub));
    }
  }
  return resampleArcLength(dense, stepM, false);
}

/**
 * Smooths a closed polygon ring (lake, pond, island hole, sea, wide_river) with a
 * centripetal Catmull-Rom spline arc-length resampled every `spacingM` (default 5 m).
 * Long straight edges receive subtle shoulder anchors so corners round smoothly without
 * ballooning far outside the drawn outline; `pinnedMask` preserves exact border corners.
 */
export function smoothClosedCatmullRom(
  ringRaw: ReadonlyArray<XZPt>,
  spacingM = 5,
  maxPoints = 320,
  pinnedMask?: ReadonlyArray<boolean>,
): XZPt[] {
  const base = stripClosingDup(removeConsecutiveDuplicates(ringRaw, 0.25), 0.25);
  const bn = base.length;
  if (bn < 3) return base;

  // Insert corner-shoulder anchors on long edges (> 80 m) so Catmull-Rom rounds corners
  // cleanly without bowing a 600 m straight shoreline outward by tens of metres.
  const ring: XZPt[] = [];
  const pins: boolean[] = [];
  const shoulderM = 22;
  for (let i = 0; i < bn; i++) {
    const a = base[i];
    const b = base[(i + 1) % bn];
    const pinA = pinnedMask?.[i] ?? false;
    const pinB = pinnedMask?.[(i + 1) % bn] ?? false;
    ring.push(a);
    pins.push(pinA);
    const len = Math.hypot(b.x - a.x, b.z - a.z);
    if (len > 80 && !(pinA && pinB)) {
      const f1 = Math.min(0.25, shoulderM / len);
      const f2 = 1 - f1;
      ring.push({ x: a.x + (b.x - a.x) * f1, z: a.z + (b.z - a.z) * f1 });
      pins.push(false);
      if (len > 140) {
        ring.push({ x: (a.x + b.x) * 0.5, z: (a.z + b.z) * 0.5 });
        pins.push(false);
      }
      ring.push({ x: a.x + (b.x - a.x) * f2, z: a.z + (b.z - a.z) * f2 });
      pins.push(false);
    }
  }

  const n = ring.length;
  let perim = 0;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    perim += Math.hypot(b.x - a.x, b.z - a.z);
  }
  const stepM = Math.max(spacingM, perim / Math.max(n, maxPoints));
  const out: XZPt[] = [];

  for (let i = 0; i < n; i++) {
    const p1 = ring[i];
    const p2 = ring[(i + 1) % n];
    const pin1 = pins[i];
    const pin2 = pins[(i + 1) % n];
    const segLen = Math.hypot(p2.x - p1.x, p2.z - p1.z);
    const sub = Math.max(2, Math.ceil(segLen / stepM));
    if (pin1 && pin2) {
      // Straight world-border sea edge: keep exact straight segment
      for (let s = 0; s < sub; s++) {
        const u = s / sub;
        out.push({ x: p1.x + (p2.x - p1.x) * u, z: p1.z + (p2.z - p1.z) * u });
      }
      continue;
    }
    const p0 = pin1 ? { x: p1.x * 2 - p2.x, z: p1.z * 2 - p2.z } : ring[(i - 1 + n) % n];
    const p3 = pin2 ? { x: p2.x * 2 - p1.x, z: p2.z * 2 - p1.z } : ring[(i + 2) % n];
    for (let s = 0; s < sub; s++) {
      out.push(evalCentripetalCR(p0, p1, p2, p3, s / sub));
    }
  }
  // If any world-border pins are present, preserve exact corner positions without drifting off edge
  if (pins.some(Boolean)) return out;
  return resampleArcLength(out, stepM, true);
}

function pointInsideArea(wx: number, wz: number, area: ResolvedWaterArea): boolean {
  if (!pointInRingXZ(wx, wz, area.outer)) return false;
  for (const h of area.inners) {
    if (pointInRingXZ(wx, wz, h)) return false;
  }
  return true;
}

function segmentIntersectionT(
  ax: number,
  az: number,
  bx: number,
  bz: number,
  cx: number,
  cz: number,
  dx: number,
  dz: number,
): number | null {
  const rX = bx - ax;
  const rZ = bz - az;
  const sX = dx - cx;
  const sZ = dz - cz;
  const denom = rX * sZ - rZ * sX;
  if (Math.abs(denom) < 1e-8) return null;
  const qpx = cx - ax;
  const qpz = cz - az;
  const t = (qpx * sZ - qpz * sX) / denom;
  const u = (qpx * rZ - qpz * rX) / denom;
  if (t >= 0 && t <= 1 && u >= 0 && u <= 1) return t;
  return null;
}

function firstRingIntersectionT(a: XZPt, b: XZPt, area: ResolvedWaterArea): number | null {
  let best: number | null = null;
  const checkRing = (ring: ReadonlyArray<XZPt>) => {
    for (let i = 0; i < ring.length; i++) {
      const c = ring[i];
      const d = ring[(i + 1) % ring.length];
      const t = segmentIntersectionT(a.x, a.z, b.x, b.z, c.x, c.z, d.x, d.z);
      if (t !== null && (best === null || t < best)) best = t;
    }
  };
  checkRing(area.outer);
  for (const h of area.inners) checkRing(h);
  return best;
}

function lastRingIntersectionT(a: XZPt, b: XZPt, area: ResolvedWaterArea): number | null {
  let best: number | null = null;
  const checkRing = (ring: ReadonlyArray<XZPt>) => {
    for (let i = 0; i < ring.length; i++) {
      const c = ring[i];
      const d = ring[(i + 1) % ring.length];
      const t = segmentIntersectionT(a.x, a.z, b.x, b.z, c.x, c.z, d.x, d.z);
      if (t !== null && (best === null || t > best)) best = t;
    }
  };
  checkRing(area.outer);
  for (const h of area.inners) checkRing(h);
  return best;
}

interface TrimmedRiver {
  pts: XZPt[];
  startArea: ResolvedWaterArea | null;
  endArea: ResolvedWaterArea | null;
}

/**
 * Trims a directed river centerline where it enters or exits an area water polygon
 * so river ribbons join lakes/seas right at the shoreline with zero overlap.
 */
function trimRiverAgainstAreas(
  rawPts: XZPt[],
  areas: ReadonlyArray<ResolvedWaterArea>,
): TrimmedRiver {
  if (rawPts.length < 2 || areas.length === 0) {
    return { pts: rawPts, startArea: null, endArea: null };
  }

  let pts = rawPts.slice();
  let startArea: ResolvedWaterArea | null = null;
  let endArea: ResolvedWaterArea | null = null;

  // Trim downstream end at the FIRST shoreline where the river enters any area
  // (catches rivers crossing straight onto an island hole or opposite bank too).
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    let bestT: number | null = null;
    let bestArea: ResolvedWaterArea | null = null;
    for (const ar of areas) {
      if (pointInsideArea(a.x, a.z, ar)) continue;
      const t = firstRingIntersectionT(a, b, ar);
      if (t !== null && (bestT === null || t < bestT)) {
        bestT = t;
        bestArea = ar;
      } else if (t === null && pointInsideArea(b.x, b.z, ar) && bestT === null) {
        bestT = 0.5;
        bestArea = ar;
      }
    }
    if (bestArea && bestT !== null) {
      const mouth: XZPt = { x: a.x + (b.x - a.x) * bestT, z: a.z + (b.z - a.z) * bestT };
      pts = [...pts.slice(0, i + 1), mouth];
      endArea = bestArea;
      break;
    }
  }

  // Trim upstream start if river leaves an area (e.g., outlet from a lake)
  for (let i = pts.length - 2; i >= 0; i--) {
    const a = pts[i];
    const b = pts[i + 1];
    let bestT: number | null = null;
    let bestArea: ResolvedWaterArea | null = null;
    for (const ar of areas) {
      if (pointInsideArea(b.x, b.z, ar)) continue;
      if (pointInsideArea(a.x, a.z, ar)) {
        const t = lastRingIntersectionT(a, b, ar) ?? 0.5;
        if (bestT === null || t > bestT) {
          bestT = t;
          bestArea = ar;
        }
      }
    }
    if (bestArea && bestT !== null) {
      const outlet: XZPt = { x: a.x + (b.x - a.x) * bestT, z: a.z + (b.z - a.z) * bestT };
      pts = [outlet, ...pts.slice(i + 1)];
      startArea = bestArea;
      break;
    }
  }

  // Fallback: check proximity of endpoints to nearby area polygons (within 40m)
  if (!startArea && pts.length >= 2) {
    const p0 = pts[0];
    startArea = findAreaNearPoint(p0.x, p0.z, areas, 35);
  }
  if (!endArea && pts.length >= 2) {
    const pn = pts[pts.length - 1];
    endArea = findAreaNearPoint(pn.x, pn.z, areas, 35);
  }

  return { pts, startArea, endArea };
}

function distSqPointToRing(px: number, pz: number, ring: ReadonlyArray<XZPt>): number {
  let best = Infinity;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const abx = b.x - a.x;
    const abz = b.z - a.z;
    const lenSq = abx * abx + abz * abz;
    const t = lenSq > 1e-8 ? clamp(((px - a.x) * abx + (pz - a.z) * abz) / lenSq, 0, 1) : 0;
    const dx = px - (a.x + abx * t);
    const dz = pz - (a.z + abz * t);
    const d2 = dx * dx + dz * dz;
    if (d2 < best) best = d2;
  }
  return best;
}

function findAreaNearPoint(
  wx: number,
  wz: number,
  areas: ReadonlyArray<ResolvedWaterArea>,
  maxDistM: number,
): ResolvedWaterArea | null {
  const maxD2 = maxDistM * maxDistM;
  let best: ResolvedWaterArea | null = null;
  let bestD2 = maxD2;
  for (const ar of areas) {
    if (pointInsideArea(wx, wz, ar)) return ar;
    const d2 = distSqPointToRing(wx, wz, ar.outer);
    if (d2 < bestD2) {
      bestD2 = d2;
      best = ar;
    }
  }
  return best;
}

/**
 * Strictly non-increasing river elevation profile from pts[0] (upstream) to pts[n-1] (downstream).
 * Samples the FULL river width at every station and picks the LOWEST ground minus 0.5 m.
 * NEVER rises downstream and NEVER lifts a river to meet a higher lake/river.
 */
export function computeManualRiverProfile(
  pts: ReadonlyArray<XZPt>,
  sampleH: (wx: number, wz: number) => number | null,
  startAnchorY?: number,
  endAnchorY?: number,
  halfWidthM = 0,
): number[] {
  const n = pts.length;
  if (n === 0) return [];
  const raw = pts.map((p, i) => {
    const vals: number[] = [];
    const hCenter = sampleH(p.x, p.z);
    if (hCenter !== null && Number.isFinite(hCenter)) vals.push(hCenter);
    if (halfWidthM > 0.5 && n >= 2) {
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(n - 1, i + 1)];
      const dx = next.x - prev.x;
      const dz = next.z - prev.z;
      const len = Math.max(1e-4, Math.hypot(dx, dz));
      const nx = -dz / len;
      const nz = dx / len;
      for (const frac of [-1, -0.5, 0.5, 1]) {
        const h = sampleH(p.x + nx * halfWidthM * frac, p.z + nz * halfWidthM * frac);
        if (h !== null && Number.isFinite(h)) vals.push(h);
      }
    }
    if (vals.length === 0) return 0;
    let minH = vals[0];
    for (let k = 1; k < vals.length; k++) {
      if (vals[k] < minH) minH = vals[k];
    }
    return minH;
  });

  // Always recess 0.5 m below lowest ground across full width (never lift above valley floor)
  const recessed = raw.map((h) => h - 0.5);
  const lowSmooth =
    n >= 3 ? medianFilter5(recessed).map((m, i) => Math.min(m, recessed[i])) : recessed.slice();

  // Only allow anchors that LOWER the river — NEVER lift a river to meet a higher lake/river!
  if (startAnchorY !== undefined && Number.isFinite(startAnchorY) && startAnchorY < lowSmooth[0]) {
    lowSmooth[0] = startAnchorY;
  }
  if (endAnchorY !== undefined && Number.isFinite(endAnchorY) && endAnchorY < lowSmooth[n - 1]) {
    lowSmooth[n - 1] = endAnchorY;
  }

  // Fit monotonically non-increasing via isotonic regression
  const ys = isotonicNonIncreasing(lowSmooth);

  // Strict downward-only guarantee: <= recessed low ground AND non-increasing downstream
  for (let i = 0; i < n; i++) {
    if (ys[i] > recessed[i]) ys[i] = recessed[i];
    if (i > 0 && ys[i] > ys[i - 1]) ys[i] = ys[i - 1];
  }
  if (endAnchorY !== undefined && Number.isFinite(endAnchorY) && endAnchorY < ys[n - 1]) {
    ys[n - 1] = endAnchorY;
  }
  return ys;
}

/**
 * Ensures consistent outer/hole winding for manual area polygons so Three.js
 * triangulation & pointInRing tests behave identically regardless of draw direction.
 */
function normalizePolygonRings(outerRaw: XZPt[], holesRaw: XZPt[][]): { outer: XZPt[]; inners: XZPt[][] } {
  const outer = stripClosingDup(removeConsecutiveDuplicates(outerRaw, 0.25), 0.25);
  if (outer.length >= 3 && signedAreaXZ(outer) < 0) outer.reverse();

  const inners: XZPt[][] = [];
  for (const hr of holesRaw) {
    const h = stripClosingDup(removeConsecutiveDuplicates(hr, 0.25), 0.25);
    if (h.length < 3) continue;
    if (signedAreaXZ(h) > 0) h.reverse();
    inners.push(h);
  }
  return { outer, inners };
}

function areasOverlap(a: ResolvedWaterArea, b: ResolvedWaterArea): boolean {
  const ba = bboxOfRing(a.outer);
  const bb = bboxOfRing(b.outer);
  if (ba.maxX < bb.minX || ba.minX > bb.maxX || ba.maxZ < bb.minZ || ba.minZ > bb.maxZ) return false;
  if (a.outer.some((p) => pointInsideArea(p.x, p.z, b))) return true;
  if (b.outer.some((p) => pointInsideArea(p.x, p.z, a))) return true;
  for (let i = 0; i < a.outer.length; i++) {
    const p1 = a.outer[i];
    const p2 = a.outer[(i + 1) % a.outer.length];
    if (firstRingIntersectionT(p1, p2, b) !== null) return true;
  }
  return false;
}

function lowerAreaDownTo(area: ResolvedWaterArea, targetY: number): void {
  if (area.kind === 'sea') return; // Sea level stays at 0.0
  if (area.slopeProfile) {
    const sp = area.slopeProfile;
    let changed = false;
    for (let i = 0; i < sp.ys.length; i++) {
      if (sp.ys[i] > targetY) {
        sp.ys[i] = targetY;
        changed = true;
      }
      if (i > 0 && sp.ys[i] > sp.ys[i - 1]) sp.ys[i] = sp.ys[i - 1];
    }
    if (changed) area.waterY = sp.ys[Math.floor(sp.ys.length * 0.5)];
  } else if (area.waterY > targetY) {
    area.waterY = targetY;
  }
}

/**
 * Resolves water strictly from a manual WaterEditorDocument.
 * ZERO OSM, coastline, imagery water, or tile.waterMask usage!
 */
export function resolveManualWorldWater(
  world: WorldData,
  doc: WaterEditorDocument | null | undefined,
  reliefScale = 1,
): ResolvedWorldWater {
  const sampleHNull = (wx: number, wz: number): number | null =>
    sampleWorldHeight(world, wx, wz, reliefScale);

  const tiles: TileResolvedWater[] = world.tiles.map((tile, ti) => ({
    key: tile.key,
    tileIndex: ti,
    areas: [],
    rivers: [],
    samplePreCarveH: sampleHNull,
  }));

  if (!doc || doc.shapes.length === 0) {
    return {
      tiles,
      carveIndex: null,
      carveBodies: [],
      totalAreas: 0,
      totalRivers: 0,
      totalCarveBodies: 0,
      rejectedImagery: 0,
      rejectedRoadOverlap: 0,
      warnings: [],
    };
  }

  const warnings: WaterWarning[] = [];

  interface PendingArea {
    shapeId: string;
    manualKind: ManualPolygonWaterKind;
    isSea: boolean;
    area: ResolvedWaterArea;
    tileIdx: number;
    maxDepth: number;
  }
  interface PendingRiver {
    shapeId: string;
    manualKind: string;
    river: ResolvedWaterRiver;
    startArea: ResolvedWaterArea | null;
    endArea: ResolvedWaterArea | null;
    tileIdx: number;
    widthM: number;
  }

  const pendingAreas: PendingArea[] = [];
  const allAreas: ResolvedWaterArea[] = [];
  const pendingRivers: PendingRiver[] = [];
  const allCarveBodies: WaterCarveBody[] = [];

  // 1. Resolve manual area polygons first so rivers can snap/trim cleanly to them
  for (const shape of doc.shapes) {
    if (!isPolygonShape(shape)) continue;
    let outerXZ = shape.outer.map((p) => latLonToWorld(p.lat, p.lon, world.origin));
    const holesXZ = shape.holes.map((h) => h.map((p) => latLonToWorld(p.lat, p.lon, world.origin)));

    if (detectSelfIntersections(outerXZ, true)) {
      warnings.push({
        shapeId: shape.id,
        code: 'self_intersection',
        message: `${shape.kind} outline crosses itself; drag crossing points apart for cleanest mesh.`,
      });
    }

    const isSea = isSeaLikeManualKind(shape.kind);
    if (isSea) {
      outerXZ = snapRingToWorldEdgeIfSea(outerXZ, world.worldBounds, 90);
    }

    const { outer: rawOuter, inners: rawInners } = normalizePolygonRings(outerXZ, holesXZ);
    if (rawOuter.length < 3) continue;

    // Smooth polygon outline & islands with centripetal Catmull-Rom (4-6 m spacing).
    // Preserve exact corners on world-border edges for seas/oceans.
    const wb = world.worldBounds;
    const pinnedOuter = isSea
      ? rawOuter.map(
          (p) =>
            Math.abs(p.x - wb.minX) < 1 ||
            Math.abs(p.x - wb.maxX) < 1 ||
            Math.abs(p.z - wb.minZ) < 1 ||
            Math.abs(p.z - wb.maxZ) < 1,
        )
      : undefined;
    const outer = smoothClosedCatmullRom(rawOuter, 5, 320, pinnedOuter);
    const inners = rawInners.map((h) => smoothClosedCatmullRom(h, 5, 180));
    if (outer.length < 3) continue;

    const waterKind = manualKindToWaterKind(shape.kind);
    const elevStats = sampleAreaElevationStats(outer, inners, sampleHNull);

    if (isSea && elevStats && (elevStats.min > 6.0 || elevStats.median > 10.0)) {
      warnings.push({
        shapeId: shape.id,
        code: 'high_inland_sea',
        minElevM: elevStats.min,
        message: `${shape.kind} sits on high inland ground (min ${Math.round(elevStats.min)} m). Consider changing it to lake or pond.`,
      });
    }

    const slopeProfile =
      shape.kind === 'wide_river'
        ? computeWideRiverSlopeProfile(outer, inners, sampleHNull, Boolean(shape.reverseFlow))
        : undefined;
    const waterY = isSea
      ? 0.0
      : slopeProfile
        ? slopeProfile.ys[Math.floor(slopeProfile.ys.length * 0.5)]
        : computeLowShoreLakeLevel(outer, sampleHNull, 0, 0.5, inners);

    const area: ResolvedWaterArea = {
      id: stableNumericId(shape.id),
      kind: waterKind,
      waterY,
      ...(slopeProfile ? { slopeProfile } : {}),
      outer,
      inners,
    };

    const c = ringCentroid(outer);
    const ti = tileIndexForPoint(world, c.x, c.z);
    const bb = bboxOfRing(outer);
    const span = Math.hypot(bb.maxX - bb.minX, bb.maxZ - bb.minZ);
    const maxDepth =
      shape.kind === 'pond'
        ? 2.8
        : isSea
          ? 10.0
          : shape.kind === 'wide_river'
            ? Math.max(3.6, Math.min(6.0, 3.0 + span * 0.008))
            : Math.max(4.5, Math.min(8.0, 3.8 + span * 0.012));

    allAreas.push(area);
    pendingAreas.push({ shapeId: shape.id, manualKind: shape.kind, isSea, area, tileIdx: ti, maxDepth });
  }

  // 2. Downward-only propagation between overlapping area shapes (never raise a lower lake!)
  for (let pass = 0; pass < Math.min(4, pendingAreas.length); pass++) {
    let loweredAny = false;
    for (let i = 0; i < pendingAreas.length; i++) {
      for (let j = i + 1; j < pendingAreas.length; j++) {
        const A = pendingAreas[i].area;
        const B = pendingAreas[j].area;
        if (!areasOverlap(A, B)) continue;
        const minY = Math.min(A.waterY, B.waterY);
        if (A.kind !== 'sea' && A.waterY > minY + 1e-4) {
          lowerAreaDownTo(A, minY);
          loweredAny = true;
        }
        if (B.kind !== 'sea' && B.waterY > minY + 1e-4) {
          lowerAreaDownTo(B, minY);
          loweredAny = true;
        }
      }
    }
    if (!loweredAny) break;
  }

  // 3. Resolve manual rivers, canals & streams (relaxed bends, trimmed at lakes/seas, downward-only!)
  for (const shape of doc.shapes) {
    if (!isLineShape(shape)) continue;
    let rawPts = shape.points.map((p) => latLonToWorld(p.lat, p.lon, world.origin));
    if (shape.reverseFlow) rawPts.reverse();
    rawPts = removeConsecutiveDuplicates(rawPts, 0.5);
    if (rawPts.length < 2) continue;

    if (detectSelfIntersections(rawPts, false)) {
      warnings.push({
        shapeId: shape.id,
        code: 'self_intersection',
        message: `${shape.kind} line crosses itself; pull crossing points apart to avoid overlap.`,
      });
    }

    const widthM = Math.max(1.5, shape.widthM);
    const halfWidthM = widthM * 0.5;
    // Relax tight bends where turning radius < river width before Catmull-Rom smoothing
    const relaxedPts = relaxTightRiverBends(rawPts, widthM, 12);
    const smoothed = smoothOpenCatmullRom(relaxedPts, 5, 520);
    const trimmed = trimRiverAgainstAreas(smoothed, allAreas);
    if (trimmed.pts.length < 2) continue;

    const resampled = trimmed.pts;
    const startAnchorY = trimmed.startArea
      ? evalAreaSurfaceY(trimmed.startArea, resampled[0].x, resampled[0].z)
      : undefined;
    const endAnchorY = trimmed.endArea
      ? evalAreaSurfaceY(
          trimmed.endArea,
          resampled[resampled.length - 1].x,
          resampled[resampled.length - 1].z,
        )
      : undefined;

    // Never lift river to meet a higher area! Lower the higher body below.
    const ys = computeManualRiverProfile(resampled, sampleHNull, startAnchorY, endAnchorY, halfWidthM);
    const depthM = Math.max(2.1, computeChannelDepthM(widthM));

    const river: ResolvedWaterRiver = {
      id: stableNumericId(shape.id),
      kind: manualKindToWaterKind(shape.kind),
      pts: resampled,
      ys,
      halfWidthM,
      depthM,
    };
    const mid = resampled[Math.floor(resampled.length / 2)];
    const ti = tileIndexForPoint(world, mid.x, mid.z);
    pendingRivers.push({
      shapeId: shape.id,
      manualKind: shape.kind,
      river,
      startArea: trimmed.startArea,
      endArea: trimmed.endArea,
      tileIdx: ti,
      widthM,
    });
  }

  // 4. Downward-only river <-> area & river <-> river confluence lowering
  const lowerRiverDownstream = (r: ResolvedWaterRiver, startIdx: number, targetY: number) => {
    for (let k = Math.max(0, startIdx); k < r.ys.length; k++) {
      if (r.ys[k] > targetY) r.ys[k] = targetY;
      if (k > 0 && r.ys[k] > r.ys[k - 1]) r.ys[k] = r.ys[k - 1];
    }
  };

  for (let pass = 0; pass < 3; pass++) {
    // River <-> Area junctions (lower whichever one is higher; never lift a river!)
    for (const pr of pendingRivers) {
      const r = pr.river;
      if (pr.startArea) {
        const aY = evalAreaSurfaceY(pr.startArea, r.pts[0].x, r.pts[0].z);
        if (pr.startArea.kind !== 'sea' && aY > r.ys[0] + 1e-4) {
          lowerAreaDownTo(pr.startArea, r.ys[0]);
        } else if (r.ys[0] > aY + 1e-4) {
          lowerRiverDownstream(r, 0, aY);
        }
      }
      if (pr.endArea) {
        const last = r.pts.length - 1;
        const aY = evalAreaSurfaceY(pr.endArea, r.pts[last].x, r.pts[last].z);
        if (pr.endArea.kind !== 'sea' && aY > r.ys[last] + 1e-4) {
          lowerAreaDownTo(pr.endArea, r.ys[last]);
        } else if (r.ys[last] > aY + 1e-4) {
          r.ys[last] = aY;
        }
      }
    }

    // River <-> River confluences: find closest crossing/contact and lower the higher one
    for (let i = 0; i < pendingRivers.length; i++) {
      for (let j = i + 1; j < pendingRivers.length; j++) {
        const A = pendingRivers[i].river;
        const B = pendingRivers[j].river;
        const touchDist = (A.halfWidthM + B.halfWidthM) * 1.05;
        const touchSq = touchDist * touchDist;
        let hitA = -1;
        let hitB = -1;
        let bestSq = touchSq;
        for (let ia = 0; ia < A.pts.length; ia++) {
          const pa = A.pts[ia];
          for (let ib = 0; ib < B.pts.length; ib++) {
            const pb = B.pts[ib];
            const dx = pa.x - pb.x;
            const dz = pa.z - pb.z;
            const d2 = dx * dx + dz * dz;
            if (d2 < bestSq) {
              bestSq = d2;
              hitA = ia;
              hitB = ib;
            }
          }
        }
        if (hitA >= 0 && hitB >= 0) {
          const jY = Math.min(A.ys[hitA], B.ys[hitB]);
          lowerRiverDownstream(A, hitA, jY);
          lowerRiverDownstream(B, hitB, jY);
        }
      }
    }
  }

  // 5. Commit final resolved areas, carve bodies (with valley-widened deep cuts & 0.5 m max raise), and warnings
  let totalAreas = 0;
  let totalRivers = 0;
  for (const pa of pendingAreas) {
    const { shapeId, manualKind, isSea, area, tileIdx, maxDepth } = pa;
    tiles[tileIdx].areas.push(area);
    totalAreas++;

    const maxExcess = measureMaxExcessAboveSurface(
      area.outer,
      (wx, wz) => evalAreaSurfaceY(area, wx, wz),
      sampleHNull,
      area.inners,
    );
    if (maxExcess > MANUAL_DEEP_CUT_WARN_M) {
      warnings.push({
        shapeId,
        code: 'deep_cut',
        maxCutM: maxExcess,
        message: `${manualKind} needs a ${Math.round(maxExcess)} m cut (widening banks into a valley).`,
      });
    }

    const body = buildAreaCarveBody(area, { maxCutM: 1e6 });
    body.maxDepthM = maxDepth;
    body.maxCutM = 1e6;
    body.uncapped = true;
    body.allowRaise = true;
    body.maxRaiseM = MANUAL_MAX_RAISE_M;
    if (isSea) body.openWorldBounds = world.worldBounds;
    body.slopeProfile = area.slopeProfile;
    const bankSlope = maxExcess > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
    body.bankFalloffM = clamp(Math.max(48, maxExcess / bankSlope), 48, 460);
    allCarveBodies.push(body);
  }

  for (const pr of pendingRivers) {
    const { shapeId, manualKind, river, tileIdx } = pr;
    tiles[tileIdx].rivers.push(river);
    totalRivers++;

    let maxRiverExcess = 0;
    for (let i = 0; i < river.pts.length; i++) {
      const p = river.pts[i];
      const h = sampleHNull(p.x, p.z);
      if (h !== null && Number.isFinite(h)) {
        const ex = h - river.ys[i];
        if (ex > maxRiverExcess) maxRiverExcess = ex;
      }
    }
    if (maxRiverExcess > MANUAL_DEEP_CUT_WARN_M) {
      warnings.push({
        shapeId,
        code: 'deep_cut',
        maxCutM: maxRiverExcess,
        message: `${manualKind} needs a ${Math.round(maxRiverExcess)} m cut (widening banks into a valley).`,
      });
    }

    const riverBodies = buildRiverCarveBodies(river);
    const bankSlope = maxRiverExcess > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
    const targetBankW = clamp(Math.max(36, maxRiverExcess / bankSlope), 36, 420);
    for (const rb of riverBodies) {
      rb.waterKind = river.kind;
      rb.halfWidthM = river.halfWidthM;
      rb.bankOuterM = Math.max(rb.bankOuterM, rb.halfWidthM + targetBankW);
      rb.uncapped = true;
      rb.allowRaise = true;
      rb.maxRaiseM = MANUAL_MAX_RAISE_M;
      allCarveBodies.push(rb);
    }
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
    rejectedRoadOverlap: 0,
    warnings,
  };
}

/** Convenience helper so the Water Editor UI shows live warnings before clicking Generate. */
export function analyzeWaterDocWarnings(
  world: WorldData,
  doc: WaterEditorDocument | null | undefined,
  reliefScale = 1,
): WaterWarning[] {
  return resolveManualWorldWater(world, doc, reliefScale).warnings ?? [];
}

export interface ExactWaterMeshData {
  pos: Float32Array;
  uv: Float32Array;
  shore: Float32Array;
  flow: Float32Array;
  idx: Uint32Array;
}

/**
 * Triangulates an exact manual water polygon (with holes) with ZERO vertex caps,
 * ZERO dropped triangles, shared vertices, naturally large open-water triangles,
 * and uniform world-meter UVs.
 */
export function buildExactAreaMeshData(area: ResolvedWaterArea): ExactWaterMeshData {
  const outer = stripClosingDup(removeConsecutiveDuplicates(area.outer, 0.25), 0.25);
  if (outer.length < 3) {
    return {
      pos: new Float32Array(0),
      uv: new Float32Array(0),
      shore: new Float32Array(0),
      flow: new Float32Array(0),
      idx: new Uint32Array(0),
    };
  }
  const outerV2 = outer.map((p) => new THREE.Vector2(p.x, p.z));
  const holeV2s: THREE.Vector2[][] = [];
  for (const hr of area.inners) {
    const clean = stripClosingDup(removeConsecutiveDuplicates(hr, 0.25), 0.25);
    if (clean.length >= 3) holeV2s.push(clean.map((p) => new THREE.Vector2(p.x, p.z)));
  }

  const tris = THREE.ShapeUtils.triangulateShape(outerV2, holeV2s);
  if (tris.length === 0) {
    return {
      pos: new Float32Array(0),
      uv: new Float32Array(0),
      shore: new Float32Array(0),
      flow: new Float32Array(0),
      idx: new Uint32Array(0),
    };
  }

  const allV2: THREE.Vector2[] = [...outerV2];
  for (const hv of holeV2s) allV2.push(...hv);

  // For sloped wide_river polygons, clip triangles along cross-river planes so the
  // water surface smoothly bends down the valley while keeping exact outlines & holes.
  if (area.slopeProfile) {
    const sp = area.slopeProfile;
    const perpX = -sp.dirZ;
    const perpZ = sp.dirX;
    const clipPolyHalfPlane = (poly: XZPt[], sVal: number, keepGreater: boolean): XZPt[] => {
      const out: XZPt[] = [];
      const n = poly.length;
      if (n === 0) return out;
      const distOf = (p: XZPt) => (p.x - sp.originX) * sp.dirX + (p.z - sp.originZ) * sp.dirZ - sVal;
      for (let i = 0; i < n; i++) {
        const a = poly[i];
        const b = poly[(i + 1) % n];
        const da = keepGreater ? distOf(a) : -distOf(a);
        const db = keepGreater ? distOf(b) : -distOf(b);
        const inA = da >= -1e-6;
        const inB = db >= -1e-6;
        if (inA && inB) {
          out.push(b);
        } else if (inA && !inB) {
          const t = da / (da - db);
          out.push({ x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t });
        } else if (!inA && inB) {
          const t = da / (da - db);
          out.push({ x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t });
          out.push(b);
        }
      }
      return out;
    };

    const span = Math.max(1, sp.sMax - sp.sMin);
    const numStrips = Math.max(2, sp.ys.length - 1);
    const vMap = new Map<string, number>();
    const posList: number[] = [];
    const uvList: number[] = [];
    const shoreList: number[] = [];
    const flowList: number[] = [];
    const idxList: number[] = [];
    const getVert = (x: number, z: number): number => {
      const key = `${Math.round(x * 100)},${Math.round(z * 100)}`;
      const existing = vMap.get(key);
      if (existing !== undefined) return existing;
      const id = posList.length / 3;
      vMap.set(key, id);
      const y = evalAreaSurfaceY(area, x, z);
      const along = (x - sp.originX) * sp.dirX + (z - sp.originZ) * sp.dirZ;
      const across = (x - sp.originX) * perpX + (z - sp.originZ) * perpZ;
      posList.push(x, y, z);
      uvList.push(across * WATER_WORLD_UV_SCALE, along * WATER_WORLD_UV_SCALE);
      shoreList.push(0.55);
      flowList.push(1.0);
      return id;
    };

    for (let t = 0; t < tris.length; t++) {
      const [t0, t1, t2] = tris[t];
      const baseTri: XZPt[] = [
        { x: allV2[t0].x, z: allV2[t0].y },
        { x: allV2[t2].x, z: allV2[t2].y },
        { x: allV2[t1].x, z: allV2[t1].y },
      ];
      let triMinS = Infinity;
      let triMaxS = -Infinity;
      for (const p of baseTri) {
        const s = (p.x - sp.originX) * sp.dirX + (p.z - sp.originZ) * sp.dirZ;
        if (s < triMinS) triMinS = s;
        if (s > triMaxS) triMaxS = s;
      }
      const k0 = clamp(Math.floor(((triMinS - sp.sMin) / span) * numStrips), 0, numStrips - 1);
      const k1 = clamp(Math.floor(((triMaxS - sp.sMin) / span) * numStrips), 0, numStrips - 1);
      if (k0 === k1) {
        idxList.push(
          getVert(baseTri[0].x, baseTri[0].z),
          getVert(baseTri[1].x, baseTri[1].z),
          getVert(baseTri[2].x, baseTri[2].z),
        );
        continue;
      }
      for (let k = k0; k <= k1; k++) {
        const sLo = sp.sMin + (k / numStrips) * span;
        const sHi = sp.sMin + ((k + 1) / numStrips) * span;
        let poly = k === k0 ? baseTri : clipPolyHalfPlane(baseTri, sLo, true);
        if (k < k1 && poly.length >= 3) poly = clipPolyHalfPlane(poly, sHi, false);
        if (poly.length < 3) continue;
        const v0 = getVert(poly[0].x, poly[0].z);
        for (let i = 1; i < poly.length - 1; i++) {
          idxList.push(v0, getVert(poly[i].x, poly[i].z), getVert(poly[i + 1].x, poly[i + 1].z));
        }
      }
    }

    return {
      pos: new Float32Array(posList),
      uv: new Float32Array(uvList),
      shore: new Float32Array(shoreList),
      flow: new Float32Array(flowList),
      idx: new Uint32Array(idxList),
    };
  }

  const vertCount = allV2.length;
  const pos = new Float32Array(vertCount * 3);
  const uv = new Float32Array(vertCount * 2);
  const shore = new Float32Array(vertCount);
  const flow = new Float32Array(vertCount);
  const idx = new Uint32Array(tris.length * 3);

  const y = area.waterY;
  for (let i = 0; i < vertCount; i++) {
    const p = allV2[i];
    pos[i * 3] = p.x;
    pos[i * 3 + 1] = y;
    pos[i * 3 + 2] = p.y;
    uv[i * 2] = p.x * WATER_WORLD_UV_SCALE;
    uv[i * 2 + 1] = p.y * WATER_WORLD_UV_SCALE;
    // Keep solid >= 0.45 so zero open-water Bayer discard holes ever appear
    shore[i] = 0.55;
    flow[i] = 0.0;
  }

  // Flip winding so +Y faces upward in Three.js XZ plane
  for (let i = 0; i < tris.length; i++) {
    const [t0, t1, t2] = tris[i];
    idx[i * 3] = t0;
    idx[i * 3 + 1] = t2;
    idx[i * 3 + 2] = t1;
  }

  return { pos, uv, shore, flow, idx };
}

/**
 * Builds an exact river ribbon mesh with world-meter UV scale matching lakes/seas
 * so river texture scrolls downstream along V with zero stretching or seams.
 */
export function buildExactRiverMeshData(river: ResolvedWaterRiver): ExactWaterMeshData {
  const n = river.pts.length;
  if (n < 2) {
    return {
      pos: new Float32Array(0),
      uv: new Float32Array(0),
      shore: new Float32Array(0),
      flow: new Float32Array(0),
      idx: new Uint32Array(0),
    };
  }

  const vertCount = n * 3;
  const pos = new Float32Array(vertCount * 3);
  const uv = new Float32Array(vertCount * 2);
  const shore = new Float32Array(vertCount);
  const flow = new Float32Array(vertCount);
  const idx = new Uint32Array((n - 1) * 12);

  // Tuck ribbon edge slightly into the bank (scaled down for narrow streams so width stays accurate)
  const tuckM = Math.min(1.5, Math.max(0.45, river.halfWidthM * 0.45));
  const halfW = river.halfWidthM + tuckM;
  const flowVal = river.kind === 'stream' ? 1.25 : river.kind === 'canal' ? 0.65 : 1.0;
  let dist = 0;

  // Compute unit normals & clamp inner bank offset on tight bends so ribbon triangles never pinch/invert
  const normalsX = new Float32Array(n);
  const normalsZ = new Float32Array(n);
  const leftOff = new Float32Array(n);
  const rightOff = new Float32Array(n);
  leftOff.fill(halfW);
  rightOff.fill(halfW);

  for (let i = 0; i < n; i++) {
    const prev = river.pts[Math.max(0, i - 1)];
    const next = river.pts[Math.min(n - 1, i + 1)];
    const dx = next.x - prev.x;
    const dz = next.z - prev.z;
    const len = Math.max(1e-4, Math.hypot(dx, dz));
    normalsX[i] = -dz / len;
    normalsZ[i] = dx / len;
  }

  for (let i = 1; i < n - 1; i++) {
    const a = river.pts[i - 1];
    const b = river.pts[i];
    const c = river.pts[i + 1];
    const abx = b.x - a.x;
    const abz = b.z - a.z;
    const bcx = c.x - b.x;
    const bcz = c.z - b.z;
    const len1 = Math.hypot(abx, abz);
    const len2 = Math.hypot(bcx, bcz);
    if (len1 < 1e-3 || len2 < 1e-3) continue;
    const cross = (abx * bcz - abz * bcx) / (len1 * len2);
    const dot = clamp((abx * bcx + abz * bcz) / (len1 * len2), -1, 1);
    const turnAngle = Math.acos(dot);
    if (turnAngle > 0.015) {
      const approxRadius = (0.5 * (len1 + len2)) / turnAngle;
      const safeInner = Math.max(0.25, Math.min(halfW, approxRadius * 0.72));
      if (cross > 0) rightOff[i] = Math.min(rightOff[i], safeInner);
      else leftOff[i] = Math.min(leftOff[i], safeInner);
    }
  }
  // Propagate bank-width taper gently along neighboring stations and clamp any remaining fold-back
  const lSmooth = new Float32Array(leftOff);
  const rSmooth = new Float32Array(rightOff);
  const checkAndTaper = (offs: Float32Array, sign: number) => {
    for (let iter = 0; iter < 8; iter++) {
      let changed = false;
      for (let i = 0; i < n - 1; i++) {
        const a = river.pts[i];
        const b = river.pts[i + 1];
        const fx = b.x - a.x;
        const fz = b.z - a.z;
        const segLen = Math.hypot(fx, fz);
        if (segLen < 1e-4) continue;
        const lax = a.x + sign * normalsX[i] * offs[i];
        const laz = a.z + sign * normalsZ[i] * offs[i];
        const lbx = b.x + sign * normalsX[i + 1] * offs[i + 1];
        const lbz = b.z + sign * normalsZ[i + 1] * offs[i + 1];
        const proj = ((lbx - lax) * fx + (lbz - laz) * fz) / segLen;
        if (proj < segLen * 0.15) {
          offs[i] = Math.max(0.25, offs[i] * 0.65);
          offs[i + 1] = Math.max(0.25, offs[i + 1] * 0.65);
          changed = true;
        }
      }
      if (!changed) break;
    }
  };
  checkAndTaper(lSmooth, -1);
  checkAndTaper(rSmooth, 1);

  for (let i = 0; i < n; i++) {
    const ux = normalsX[i];
    const uz = normalsZ[i];
    const lW = lSmooth[i];
    const rW = rSmooth[i];
    if (i > 0) dist += Math.hypot(river.pts[i].x - river.pts[i - 1].x, river.pts[i].z - river.pts[i - 1].z);

    const vCoord = dist * WATER_WORLD_UV_SCALE;
    const y = river.ys[i];
    const p = river.pts[i];

    const v0 = i * 3;
    // Left bank
    pos[v0 * 3] = p.x - ux * lW;
    pos[v0 * 3 + 1] = y;
    pos[v0 * 3 + 2] = p.z - uz * lW;
    uv[v0 * 2] = -lW * WATER_WORLD_UV_SCALE;
    uv[v0 * 2 + 1] = vCoord;
    shore[v0] = 0.28;
    flow[v0] = flowVal;

    // Center
    const v1 = v0 + 1;
    pos[v1 * 3] = p.x;
    pos[v1 * 3 + 1] = y;
    pos[v1 * 3 + 2] = p.z;
    uv[v1 * 2] = 0;
    uv[v1 * 2 + 1] = vCoord;
    shore[v1] = 1.0;
    flow[v1] = flowVal;

    // Right bank
    const v2 = v0 + 2;
    pos[v2 * 3] = p.x + ux * rW;
    pos[v2 * 3 + 1] = y;
    pos[v2 * 3 + 2] = p.z + uz * rW;
    uv[v2 * 2] = rW * WATER_WORLD_UV_SCALE;
    uv[v2 * 2 + 1] = vCoord;
    shore[v2] = 0.28;
    flow[v2] = flowVal;
  }

  let io = 0;
  for (let i = 0; i < n - 1; i++) {
    const r0 = i * 3;
    const r1 = r0 + 3;
    idx[io++] = r0;
    idx[io++] = r0 + 1;
    idx[io++] = r1;
    idx[io++] = r1;
    idx[io++] = r0 + 1;
    idx[io++] = r1 + 1;

    idx[io++] = r0 + 1;
    idx[io++] = r0 + 2;
    idx[io++] = r1 + 1;
    idx[io++] = r1 + 1;
    idx[io++] = r0 + 2;
    idx[io++] = r1 + 2;
  }

  return { pos, uv, shore, flow, idx };
}

/** Splits arbitrary mesh buffers into batches <= maxVertsPerBatch without dropping any triangle. */
export function splitWaterBuffersIntoBatches(
  buffers: ReadonlyArray<ExactWaterMeshData>,
  maxVertsPerBatch = MAX_VERTS_PER_WATER_MESH,
): ExactWaterMeshData[] {
  const batches: ExactWaterMeshData[] = [];
  let curPos: number[] = [];
  let curUv: number[] = [];
  let curShore: number[] = [];
  let curFlow: number[] = [];
  let curIdx: number[] = [];
  let curVerts = 0;

  const flush = () => {
    if (curIdx.length === 0) return;
    batches.push({
      pos: new Float32Array(curPos),
      uv: new Float32Array(curUv),
      shore: new Float32Array(curShore),
      flow: new Float32Array(curFlow),
      idx: new Uint32Array(curIdx),
    });
    curPos = [];
    curUv = [];
    curShore = [];
    curFlow = [];
    curIdx = [];
    curVerts = 0;
  };

  for (const b of buffers) {
    const bv = b.pos.length / 3;
    if (bv === 0 || b.idx.length === 0) continue;

    if (bv <= maxVertsPerBatch) {
      if (curVerts > 0 && curVerts + bv > maxVertsPerBatch) flush();
      const base = curVerts;
      for (let i = 0; i < b.pos.length; i++) curPos.push(b.pos[i]);
      for (let i = 0; i < b.uv.length; i++) curUv.push(b.uv[i]);
      for (let i = 0; i < b.shore.length; i++) curShore.push(b.shore[i]);
      for (let i = 0; i < b.flow.length; i++) curFlow.push(b.flow[i]);
      for (let i = 0; i < b.idx.length; i++) curIdx.push(base + b.idx[i]);
      curVerts += bv;
    } else {
      // Single huge body exceeds maxVertsPerBatch: split triangle-by-triangle with local vertex remapping
      flush();
      const remap = new Map<number, number>();
      for (let i = 0; i < b.idx.length; i += 3) {
        if (curVerts + 3 > maxVertsPerBatch) {
          flush();
          remap.clear();
        }
        for (let k = 0; k < 3; k++) {
          const orig = b.idx[i + k];
          let mapped = remap.get(orig);
          if (mapped === undefined) {
            mapped = curVerts++;
            remap.set(orig, mapped);
            curPos.push(b.pos[orig * 3], b.pos[orig * 3 + 1], b.pos[orig * 3 + 2]);
            curUv.push(b.uv[orig * 2], b.uv[orig * 2 + 1]);
            curShore.push(b.shore[orig]);
            curFlow.push(b.flow[orig]);
          }
          curIdx.push(mapped);
        }
      }
      flush();
    }
  }

  flush();
  return batches;
}
