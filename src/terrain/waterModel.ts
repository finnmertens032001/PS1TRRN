/**
 * Pure water geometry, hydrology, coastline-to-sea polygonization, imagery water
 * mask vectorization, world-space level registry, and terrain carving model.
 * ZERO Three.js or DOM imports so it stays fast and unit-testable.
 */

import { latLonToWorld, type LatLon, type TileCoord, type WorldOrigin } from '../core/geo';
import type { CoastlineFeature, WaterFeature, WaterKind } from '../data/types';

export interface XZPt {
  x: number;
  z: number;
}

export interface TileWorldBounds {
  minX: number;
  minZ: number;
  maxX: number;
  maxZ: number;
}

export function defaultWaterWidthM(kind: WaterKind, osmWidthM?: number): number {
  if (typeof osmWidthM === 'number' && Number.isFinite(osmWidthM) && osmWidthM > 0) {
    return Math.max(2, Math.min(240, osmWidthM));
  }
  switch (kind) {
    case 'river':
      return 18;
    case 'canal':
      return 12;
    case 'stream':
      return 5.5;
    case 'drain':
    case 'ditch':
      return 3.0;
    default:
      return 14;
  }
}

export function computeChannelDepthM(widthM: number): number {
  // ~1.3 m for tiny streams, ~3.4 m for 18 m rivers, capped at 6 m for huge rivers
  return Math.max(1.2, Math.min(6.0, 1.0 + Math.sqrt(Math.max(1, widthM)) * 0.52));
}

export function isAreaWaterKind(kind: WaterKind): boolean {
  return (
    kind === 'lake' ||
    kind === 'riverbank' ||
    kind === 'wetland' ||
    kind === 'reservoir' ||
    kind === 'basin' ||
    kind === 'sea' ||
    kind === 'imagery'
  );
}

/** Perpendicular distance squared from p to segment a->b. */
function distSqToSegment(px: number, pz: number, ax: number, az: number, bx: number, bz: number): number {
  const abx = bx - ax;
  const abz = bz - az;
  const lenSq = abx * abx + abz * abz;
  let t = 0;
  if (lenSq > 1e-8) {
    t = ((px - ax) * abx + (pz - az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (ax + abx * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dz * dz;
}

/** Iterative Douglas-Peucker simplification with hard maximum point cap. */
export function simplifyPolyline(
  pts: ReadonlyArray<XZPt>,
  toleranceM: number,
  maxPts = 256,
): XZPt[] {
  const n = pts.length;
  if (n <= 2) return pts.slice();
  const isClosed =
    n >= 4 &&
    Math.hypot(pts[0].x - pts[n - 1].x, pts[0].z - pts[n - 1].z) < 0.25;

  const runDp = (tol: number): XZPt[] => {
    const tolSq = tol * tol;
    const keep = new Uint8Array(n);
    keep[0] = 1;
    keep[n - 1] = 1;
    const stack: Array<[number, number]> = [[0, n - 1]];
    while (stack.length > 0) {
      const [s, e] = stack.pop()!;
      if (e - s <= 1) continue;
      const a = pts[s];
      const b = pts[e];
      let maxD = -1;
      let maxIdx = -1;
      for (let i = s + 1; i < e; i++) {
        const d = distSqToSegment(pts[i].x, pts[i].z, a.x, a.z, b.x, b.z);
        if (d > maxD) {
          maxD = d;
          maxIdx = i;
        }
      }
      if (maxD > tolSq && maxIdx > s) {
        keep[maxIdx] = 1;
        stack.push([s, maxIdx], [maxIdx, e]);
      }
    }
    const out: XZPt[] = [];
    for (let i = 0; i < n; i++) {
      if (keep[i]) out.push(pts[i]);
    }
    return out;
  };

  let tol = Math.max(0.1, toleranceM);
  let out = runDp(tol);
  let iter = 0;
  while (out.length > maxPts && iter < 6) {
    tol *= 1.8;
    out = runDp(tol);
    iter++;
  }
  if (out.length > maxPts) {
    const sampled: XZPt[] = [];
    const stride = (out.length - 1) / (maxPts - 1);
    for (let i = 0; i < maxPts - 1; i++) {
      sampled.push(out[Math.floor(i * stride)]);
    }
    sampled.push(out[out.length - 1]);
    out = sampled;
  }
  if (isClosed && out.length >= 3) {
    const f = out[0];
    const l = out[out.length - 1];
    if (Math.hypot(f.x - l.x, f.z - l.z) > 0.25) out.push({ x: f.x, z: f.z });
  }
  return out;
}

/** Signed polygon area in map XZ space (+x east, +z south). Positive = clockwise (water inside for OSM). */
export function signedAreaXZ(ring: ReadonlyArray<XZPt>): number {
  let a = 0;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const p = ring[i];
    const q = ring[(i + 1) % n];
    a += p.x * q.z - q.x * p.z;
  }
  return a * 0.5;
}

export function pointInRingXZ(px: number, pz: number, ring: ReadonlyArray<XZPt>): boolean {
  let inside = false;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = ring[i].x;
    const zi = ring[i].z;
    const xj = ring[j].x;
    const zj = ring[j].z;
    if ((zi > pz) !== (zj > pz) && px < ((xj - xi) * (pz - zi)) / (zj - zi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function pointOnBounds(p: XZPt, b: TileWorldBounds, eps = 1e-3): boolean {
  return (
    Math.abs(p.x - b.minX) <= eps ||
    Math.abs(p.x - b.maxX) <= eps ||
    Math.abs(p.z - b.minZ) <= eps ||
    Math.abs(p.z - b.maxZ) <= eps
  );
}

/** Clockwise perimeter parameter in [0, 2*(W+H)) matching right-hand interior in XZ map space. */
function perimeterParam(p: XZPt, b: TileWorldBounds): number {
  const w = b.maxX - b.minX;
  const h = b.maxZ - b.minZ;
  const dN = Math.abs(p.z - b.minZ);
  const dE = Math.abs(p.x - b.maxX);
  const dS = Math.abs(p.z - b.maxZ);
  const dW = Math.abs(p.x - b.minX);
  const m = Math.min(dN, dE, dS, dW);
  if (m === dN) return Math.max(0, Math.min(w, p.x - b.minX));
  if (m === dE) return w + Math.max(0, Math.min(h, p.z - b.minZ));
  if (m === dS) return w + h + Math.max(0, Math.min(w, b.maxX - p.x));
  return 2 * w + h + Math.max(0, Math.min(h, b.maxZ - p.z));
}

function cornerAtParam(param: number, b: TileWorldBounds): XZPt {
  const w = b.maxX - b.minX;
  const h = b.maxZ - b.minZ;
  const perim = 2 * (w + h);
  const p = ((param % perim) + perim) % perim;
  if (p < w) return { x: b.minX + p, z: b.minZ };
  if (p < w + h) return { x: b.maxX, z: b.minZ + (p - w) };
  if (p < 2 * w + h) return { x: b.maxX - (p - w - h), z: b.maxZ };
  return { x: b.minX, z: b.maxZ - (p - 2 * w - h) };
}

function clipSegmentToBounds(
  a: XZPt,
  b: XZPt,
  bounds: TileWorldBounds,
): [XZPt, XZPt] | null {
  const dx = b.x - a.x;
  const dz = b.z - a.z;
  let t0 = 0;
  let t1 = 1;
  const clip = (p: number, q: number): boolean => {
    if (Math.abs(p) < 1e-12) return q >= 0;
    const r = q / p;
    if (p < 0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (
    !clip(-dx, a.x - bounds.minX) ||
    !clip(dx, bounds.maxX - a.x) ||
    !clip(-dz, a.z - bounds.minZ) ||
    !clip(dz, bounds.maxZ - a.z)
  ) {
    return null;
  }
  const snap = (x: number, z: number): XZPt => ({
    x: Math.abs(x - bounds.minX) < 1e-3 ? bounds.minX : Math.abs(x - bounds.maxX) < 1e-3 ? bounds.maxX : x,
    z: Math.abs(z - bounds.minZ) < 1e-3 ? bounds.minZ : Math.abs(z - bounds.maxZ) < 1e-3 ? bounds.maxZ : z,
  });
  return [snap(a.x + dx * t0, a.z + dz * t0), snap(a.x + dx * t1, a.z + dz * t1)];
}

/** Stitches directed coastline polylines (do NOT reverse, preserves land-left/water-right!). */
function stitchDirectedLines(lines: XZPt[][]): XZPt[][] {
  const pool = lines.filter((l) => l.length >= 2).map((l) => l.slice());
  const out: XZPt[][] = [];
  const near = (a: XZPt, b: XZPt) => Math.hypot(a.x - b.x, a.z - b.z) < 0.75;

  while (pool.length > 0) {
    const cur = pool.shift()!;
    let extended = true;
    while (extended) {
      extended = false;
      const tail = cur[cur.length - 1];
      const head = cur[0];
      if (cur.length >= 4 && near(head, tail)) break;
      for (let i = 0; i < pool.length; i++) {
        const seg = pool[i];
        if (near(tail, seg[0])) {
          cur.push(...seg.slice(1));
          pool.splice(i, 1);
          extended = true;
          break;
        }
        if (near(head, seg[seg.length - 1])) {
          cur.unshift(...seg.slice(0, -1));
          pool.splice(i, 1);
          extended = true;
          break;
        }
      }
    }
    out.push(cur);
  }
  return out;
}

export interface SeaPolygonXZ {
  outer: XZPt[];
  inners: XZPt[][];
}

/**
 * Builds closed sea polygons inside `bounds` from directed OSM coastlines.
 * OSM convention: LAND is on the LEFT of the directed way, WATER (sea) is on the RIGHT.
 */
export function buildSeaPolygonsFromCoastlinesXZ(
  coastlines: ReadonlyArray<ReadonlyArray<XZPt>>,
  bounds: TileWorldBounds,
): SeaPolygonXZ[] {
  if (coastlines.length === 0) return [];
  const w = bounds.maxX - bounds.minX;
  const h = bounds.maxZ - bounds.minZ;
  const perim = 2 * (w + h);
  if (perim <= 0) return [];

  const clippedChains: XZPt[][] = [];
  for (const line of coastlines) {
    let cur: XZPt[] = [];
    for (let i = 0; i < line.length - 1; i++) {
      const seg = clipSegmentToBounds(line[i], line[i + 1], bounds);
      if (!seg) {
        if (cur.length >= 2) clippedChains.push(cur);
        cur = [];
        continue;
      }
      const [s, e] = seg;
      if (cur.length === 0) {
        cur.push(s, e);
      } else {
        const last = cur[cur.length - 1];
        if (Math.hypot(last.x - s.x, last.z - s.z) < 0.75) {
          cur.push(e);
        } else {
          if (cur.length >= 2) clippedChains.push(cur);
          cur = [s, e];
        }
      }
    }
    if (cur.length >= 2) clippedChains.push(cur);
  }

  const stitched = stitchDirectedLines(clippedChains);
  const openChains: Array<{ pts: XZPt[]; pStart: number; pEnd: number }> = [];
  const closedWaterRings: XZPt[][] = [];
  const closedLandIslands: XZPt[][] = [];

  for (const c of stitched) {
    if (c.length < 2) continue;
    const isClosed =
      c.length >= 4 && Math.hypot(c[0].x - c[c.length - 1].x, c[0].z - c[c.length - 1].z) < 0.75;
    if (isClosed) {
      const area = signedAreaXZ(c);
      if (Math.abs(area) < 4) continue;
      if (area > 0) closedWaterRings.push(c); // clockwise => water inside
      else closedLandIslands.push(c); // counter-clockwise => island (land inside)
    } else if (pointOnBounds(c[0], bounds, 1.0) && pointOnBounds(c[c.length - 1], bounds, 1.0)) {
      openChains.push({
        pts: c,
        pStart: perimeterParam(c[0], bounds),
        pEnd: perimeterParam(c[c.length - 1], bounds),
      });
    }
  }

  const outers: XZPt[][] = [...closedWaterRings];

  if (openChains.length > 0) {
    const used = new Uint8Array(openChains.length);
    const cornerParams = [0, w, w + h, 2 * w + h];
    const appendBoundaryArc = (ring: XZPt[], fromP: number, toP: number) => {
      const dist = ((toP - fromP) % perim + perim) % perim;
      const steps: number[] = [];
      for (const cp of cornerParams) {
        const d = ((cp - fromP) % perim + perim) % perim;
        if (d > 1e-3 && d < dist - 1e-3) steps.push(d);
      }
      steps.sort((a, b) => a - b);
      for (const d of steps) ring.push(cornerAtParam(fromP + d, bounds));
    };

    for (let startIdx = 0; startIdx < openChains.length; startIdx++) {
      if (used[startIdx]) continue;
      const ring: XZPt[] = [];
      let curIdx = startIdx;
      for (let guard = 0; guard <= openChains.length; guard++) {
        used[curIdx] = 1;
        const ch = openChains[curIdx];
        if (ring.length === 0) ring.push(...ch.pts);
        else ring.push(...ch.pts);
        // Walk clockwise along tile boundary from pEnd to nearest next openChain's pStart
        let bestIdx = -1;
        let bestDist = Infinity;
        for (let j = 0; j < openChains.length; j++) {
          if (j !== startIdx && used[j]) continue;
          const d = ((openChains[j].pStart - ch.pEnd) % perim + perim) % perim;
          if (d < bestDist) {
            bestDist = d;
            bestIdx = j;
          }
        }
        if (bestIdx < 0) break;
        appendBoundaryArc(ring, ch.pEnd, openChains[bestIdx].pStart);
        if (bestIdx === startIdx) break;
        curIdx = bestIdx;
      }
      if (ring.length >= 3) {
        ring.push({ x: ring[0].x, z: ring[0].z });
        if (signedAreaXZ(ring) > 2) outers.push(ring);
      }
    }
  } else if (closedLandIslands.length > 0 && closedWaterRings.length === 0) {
    // Only islands inside tile => entire tile is sea surrounding the islands
    outers.push([
      { x: bounds.minX, z: bounds.minZ },
      { x: bounds.maxX, z: bounds.minZ },
      { x: bounds.maxX, z: bounds.maxZ },
      { x: bounds.minX, z: bounds.maxZ },
      { x: bounds.minX, z: bounds.minZ },
    ]);
  }

  return outers.map((outer) => {
    const inners = closedLandIslands.filter((isl) => pointInRingXZ(isl[0].x, isl[0].z, outer));
    return { outer, inners };
  });
}

export function buildSeaPolygonsFromOsmCoastlines(
  coastlines: ReadonlyArray<CoastlineFeature>,
  bounds: TileWorldBounds,
  origin: WorldOrigin,
  tileKeyHash: number,
): { features: WaterFeature[]; worldPolys: SeaPolygonXZ[] } {
  const xzLines = coastlines.map((c) => c.points.map((p) => latLonToWorld(p.lat, p.lon, origin)));
  const polys = buildSeaPolygonsFromCoastlinesXZ(xzLines, bounds);
  const features: WaterFeature[] = polys.map((poly, i) => ({
    id: -1_000_000 - tileKeyHash * 16 - i,
    kind: 'sea',
    isArea: true,
    source: 'coastline',
    points: [],
  }));
  return { features, worldPolys: polys };
}

/**
 * Marching-squares vectorization of a binary imagery water mask into simplified closed polygons.
 * Excludes cells already covered by `osmWaterMask`. Enforces `maxVertices` total cap per chunk.
 */
export function vectorizeWaterMaskXZ(
  waterMask: Uint8Array,
  maskW: number,
  maskH: number,
  bounds: TileWorldBounds,
  osmWaterMask?: Uint8Array | null,
  gridRes = 40,
  maxVertices = 900,
): XZPt[][] {
  if (maskW <= 0 || maskH <= 0 || waterMask.length < maskW * maskH) return [];
  const g = Math.max(12, Math.min(64, gridRes));
  const field = new Uint8Array((g + 1) * (g + 1));

  // Sample mask onto (g+1)x(g+1) grid; mark 1 if imagery water and NOT already OSM water
  let waterCount = 0;
  for (let gz = 0; gz <= g; gz++) {
    const v = Math.min(maskH - 1, Math.floor((gz / g) * (maskH - 1)));
    for (let gx = 0; gx <= g; gx++) {
      const u = Math.min(maskW - 1, Math.floor((gx / g) * (maskW - 1)));
      const idx = v * maskW + u;
      // Ignore border ring slightly to guarantee closed contours inside tile bounds
      if (gx === 0 || gx === g || gz === 0 || gz === g) {
        field[gz * (g + 1) + gx] = 0;
        continue;
      }
      const isWater = waterMask[idx] > 0;
      const isOsm = osmWaterMask ? osmWaterMask[idx] > 0 : false;
      if (isWater && !isOsm) {
        // Also require tiny 3x3 majority so single stray dark pixels never spawn water meshes
        let nb = 0;
        for (let dz = -1; dz <= 1; dz++) {
          const nv = Math.max(0, Math.min(maskH - 1, v + dz));
          for (let dx = -1; dx <= 1; dx++) {
            const nu = Math.max(0, Math.min(maskW - 1, u + dx));
            if (waterMask[nv * maskW + nu] > 0) nb++;
          }
        }
        if (nb >= 5) {
          field[gz * (g + 1) + gx] = 1;
          waterCount++;
        }
      }
    }
  }
  if (waterCount < 4) return [];

  const cellW = (bounds.maxX - bounds.minX) / g;
  const cellH = (bounds.maxZ - bounds.minZ) / g;

  // Build directed contour segments (water kept on the RIGHT)
  const segments: Array<[XZPt, XZPt]> = [];
  const edgePt = (cx: number, cz: number, edge: number): XZPt => {
    const x0 = bounds.minX + cx * cellW;
    const z0 = bounds.minZ + cz * cellH;
    // 0=top(N), 1=right(E), 2=bottom(S), 3=left(W)
    if (edge === 0) return { x: x0 + cellW * 0.5, z: z0 };
    if (edge === 1) return { x: x0 + cellW, z: z0 + cellH * 0.5 };
    if (edge === 2) return { x: x0 + cellW * 0.5, z: z0 + cellH };
    return { x: x0, z: z0 + cellH * 0.5 };
  };

  // Standard MS lookup: bit0=TL(NW), bit1=TR(NE), bit2=BR(SE), bit3=BL(SW)
  // Oriented so bit=1 (water) lies on the RIGHT side of segment a -> b in XZ map space (+X east, +Z south).
  const MS_TABLE: ReadonlyArray<ReadonlyArray<[number, number]>> = [
    [],               // 0
    [[0, 3]],         // 1: TL (N->W, NW is right)
    [[1, 0]],         // 2: TR (E->N, NE is right)
    [[1, 3]],         // 3: TL,TR (E->W, N is right)
    [[2, 1]],         // 4: BR (S->E, SE is right)
    [[0, 3], [2, 1]], // 5: TL,BR
    [[2, 0]],         // 6: TR,BR (S->N, E is right)
    [[2, 3]],         // 7: TL,TR,BR (S->W, NE/BR is right)
    [[3, 2]],         // 8: BL (W->S, SW is right)
    [[0, 2]],         // 9: TL,BL (N->S, W is right)
    [[1, 0], [3, 2]], // 10: TR,BL
    [[1, 2]],         // 11: TL,TR,BL (E->S, NW/BL is right)
    [[3, 1]],         // 12: BR,BL (W->E, S is right)
    [[0, 1]],         // 13: TL,BR,BL (N->E, SW/TL is right)
    [[3, 0]],         // 14: TR,BR,BL (W->N, SE/TR is right)
    [],               // 15
  ];

  const stride = g + 1;
  for (let cz = 0; cz < g; cz++) {
    for (let cx = 0; cx < g; cx++) {
      const tl = field[cz * stride + cx];
      const tr = field[cz * stride + cx + 1];
      const br = field[(cz + 1) * stride + cx + 1];
      const bl = field[(cz + 1) * stride + cx];
      const code = tl | (tr << 1) | (br << 2) | (bl << 3);
      const pairs = MS_TABLE[code];
      for (const [e0, e1] of pairs) {
        segments.push([edgePt(cx, cz, e0), edgePt(cx, cz, e1)]);
      }
    }
  }
  if (segments.length === 0) return [];

  // Chain segments using quantized vertex keys
  const keyOf = (p: XZPt) => `${Math.round(p.x * 10)},${Math.round(p.z * 10)}`;
  const byStart = new Map<string, number[]>();
  for (let i = 0; i < segments.length; i++) {
    const k = keyOf(segments[i][0]);
    const list = byStart.get(k);
    if (list) list.push(i);
    else byStart.set(k, [i]);
  }

  const used = new Uint8Array(segments.length);
  const rawPolys: Array<{ ring: XZPt[]; area: number }> = [];
  const minAreaM2 = cellW * cellH * 2.5;

  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const ring: XZPt[] = [segments[i][0], segments[i][1]];
    const startKey = keyOf(segments[i][0]);
    let curKey = keyOf(segments[i][1]);
    let guard = 0;
    while (curKey !== startKey && guard++ < segments.length + 2) {
      const cands = byStart.get(curKey);
      if (!cands) break;
      let nextIdx = -1;
      for (const c of cands) {
        if (!used[c]) {
          nextIdx = c;
          break;
        }
      }
      if (nextIdx < 0) break;
      used[nextIdx] = 1;
      ring.push(segments[nextIdx][1]);
      curKey = keyOf(segments[nextIdx][1]);
    }
    if (ring.length >= 4 && curKey === startKey) {
      const area = signedAreaXZ(ring);
      if (area > minAreaM2) {
        rawPolys.push({ ring, area });
      }
    }
  }

  // Largest water bodies first, simplify & cap total vertices
  rawPolys.sort((a, b) => b.area - a.area);
  const out: XZPt[][] = [];
  let usedVerts = 0;
  const tolM = Math.max(8, cellW * 0.28);
  for (const p of rawPolys) {
    const remaining = maxVertices - usedVerts;
    if (remaining < 8) break;
    const simp = simplifyPolyline(p.ring, tolM, Math.min(180, remaining));
    if (simp.length >= 4) {
      out.push(simp);
      usedVerts += simp.length;
    }
  }
  return out;
}

/** Ensures a 1D river profile is monotonically non-increasing from index 0 to n-1. */
export function enforceMonotonicProfile(heights: ReadonlyArray<number>): number[] {
  const n = heights.length;
  if (n === 0) return [];
  const out = new Array<number>(n);
  let cur = heights[0];
  out[0] = cur;
  for (let i = 1; i < n; i++) {
    if (heights[i] < cur) cur = heights[i];
    out[i] = cur;
  }
  return out;
}

export type WaterPolygonReason =
  | 'ok'
  | 'steep'
  | 'pending'
  | 'empty_ring'
  | 'low_coverage'
  | 'high_shore_spread'
  | 'high_interior_slope';

export interface AnalyzeWaterPolygonOptions {
  kind: WaterKind;
  inners?: ReadonlyArray<ReadonlyArray<XZPt>>;
  shoreSamples?: number;
  interiorGrid?: number;
  slopeStepM?: number;
}

export interface WaterPolygonAnalysis {
  level: number;
  shoreSpreadM: number;
  interiorSlopeDeg: number;
  coverage: number;
  valid: boolean;
  steep: boolean;
  pending: boolean;
  reason: WaterPolygonReason;
  medianShoreY: number;
}

function medianOfSorted(sorted: ReadonlyArray<number>): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

function percentileOfSorted(sorted: ReadonlyArray<number>, p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const idx = Math.max(0, Math.min(n - 1, Math.floor((n - 1) * p)));
  return sorted[idx];
}

/**
 * Computes a geometry signature for cache invalidation (quantized bbox + vertex count + rounded area).
 */
export function computePolygonSignature(ring: ReadonlyArray<XZPt>): string {
  if (ring.length === 0) return 'empty';
  const bb = bboxOfRing(ring);
  const absArea = Math.abs(signedAreaXZ(ring));
  const q = (v: number) => Math.round(v / 8);
  const qArea = Math.round(absArea / 100);
  return `${q(bb.minX)}:${q(bb.maxX)}:${q(bb.minZ)}:${q(bb.maxZ)}|v:${ring.length}|a:${qArea}`;
}

/**
 * Generates a stable negative ID for an imagery water polygon from tile key plus
 * quantized centroid (~16 m) and log-quantized area (~10%), surviving re-vectorizations.
 */
export function computeStableImageryWaterId(key: string, ring: ReadonlyArray<XZPt>): number {
  let sumX = 0;
  let sumZ = 0;
  const n = ring.length;
  if (n > 0) {
    for (let i = 0; i < n; i++) {
      sumX += ring[i].x;
      sumZ += ring[i].z;
    }
  }
  const cx = n > 0 ? sumX / n : 0;
  const cz = n > 0 ? sumZ / n : 0;
  const qcx = Math.round(cx / 16);
  const qcz = Math.round(cz / 16);
  const absArea = Math.abs(signedAreaXZ(ring));
  const qArea = Math.round(Math.log10(Math.max(1, absArea)) / Math.log10(1.1));
  const sig = `${key}|${qcx},${qcz}|${qArea}`;
  let h = 2166136261;
  for (let i = 0; i < sig.length; i++) {
    h ^= sig.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  // Keep strictly below -2_000_000 and within safe signed 32-bit int range
  return -2_000_000 - ((h >>> 0) % 1_000_000_000);
}

/**
 * Validates a water polygon against pre-carve terrain heights before meshing/carving.
 * `sampleH` returns `number | null` (null when outside loaded DEM chunks).
 */
export function analyzeWaterPolygon(
  ring: ReadonlyArray<XZPt>,
  sampleH: (wx: number, wz: number) => number | null,
  opts: AnalyzeWaterPolygonOptions,
): WaterPolygonAnalysis {
  if (opts.kind === 'sea') {
    return {
      level: 0,
      shoreSpreadM: 0,
      interiorSlopeDeg: 0,
      coverage: 1,
      valid: true,
      steep: false,
      pending: false,
      reason: 'ok',
      medianShoreY: 0,
    };
  }
  if (ring.length < 3) {
    return {
      level: 0,
      shoreSpreadM: 0,
      interiorSlopeDeg: 0,
      coverage: 0,
      valid: false,
      steep: false,
      pending: false,
      reason: 'empty_ring',
      medianShoreY: 0,
    };
  }

  const bb = bboxOfRing(ring);
  const span = Math.hypot(bb.maxX - bb.minX, bb.maxZ - bb.minZ);
  const shoreTarget = Math.max(8, opts.shoreSamples ?? 40);
  const shoreStep = Math.max(1, ring.length / shoreTarget);
  const shoreValid: number[] = [];
  let totalSamples = 0;
  let loadedSamples = 0;

  for (let i = 0; i < ring.length; i += shoreStep) {
    const p = ring[Math.min(ring.length - 1, Math.floor(i))];
    totalSamples++;
    const h = sampleH(p.x, p.z);
    if (h !== null && Number.isFinite(h)) {
      loadedSamples++;
      shoreValid.push(h);
    }
  }

  // Coarse interior grid (~8x8) to check slope inside the polygon
  const gridN = Math.max(2, opts.interiorGrid ?? 8);
  const bw = bb.maxX - bb.minX;
  const bh = bb.maxZ - bb.minZ;
  const slopeStep = opts.slopeStepM ?? Math.max(4, Math.min(20, span * 0.04));
  let slopeSumDeg = 0;
  let slopeCount = 0;
  const inners = opts.inners ?? [];

  for (let gz = 0; gz < gridN; gz++) {
    const pz = bb.minZ + ((gz + 0.5) / gridN) * bh;
    for (let gx = 0; gx < gridN; gx++) {
      const px = bb.minX + ((gx + 0.5) / gridN) * bw;
      if (!pointInRingXZ(px, pz, ring)) continue;
      let inHole = false;
      for (let hi = 0; hi < inners.length; hi++) {
        if (pointInRingXZ(px, pz, inners[hi])) {
          inHole = true;
          break;
        }
      }
      if (inHole) continue;

      totalSamples++;
      const hc = sampleH(px, pz);
      if (hc === null || !Number.isFinite(hc)) continue;
      loadedSamples++;

      const hL = sampleH(px - slopeStep, pz);
      const hR = sampleH(px + slopeStep, pz);
      const hD = sampleH(px, pz - slopeStep);
      const hU = sampleH(px, pz + slopeStep);
      if (
        hL !== null && Number.isFinite(hL) &&
        hR !== null && Number.isFinite(hR) &&
        hD !== null && Number.isFinite(hD) &&
        hU !== null && Number.isFinite(hU)
      ) {
        const dzdx = (hR - hL) / (2 * slopeStep);
        const dzdz = (hU - hD) / (2 * slopeStep);
        slopeSumDeg += Math.atan(Math.hypot(dzdx, dzdz)) * (180 / Math.PI);
        slopeCount++;
      }
    }
  }

  shoreValid.sort((a, b) => a - b);
  const medianShoreY = medianOfSorted(shoreValid);
  const level = medianShoreY - 0.15;
  const shoreSpreadM = shoreValid.length >= 2
    ? percentileOfSorted(shoreValid, 0.9) - percentileOfSorted(shoreValid, 0.1)
    : 0;
  const interiorSlopeDeg = slopeCount > 0 ? slopeSumDeg / slopeCount : 0;
  const coverage = totalSamples > 0 ? loadedSamples / totalSamples : 0;

  if (opts.kind === 'imagery') {
    if (coverage < 0.9 || shoreValid.length === 0) {
      return {
        level,
        shoreSpreadM,
        interiorSlopeDeg,
        coverage,
        valid: false,
        steep: false,
        pending: true,
        reason: 'low_coverage',
        medianShoreY,
      };
    }
    if (shoreSpreadM > 3 + 0.02 * span) {
      return {
        level,
        shoreSpreadM,
        interiorSlopeDeg,
        coverage,
        valid: false,
        steep: true,
        pending: false,
        reason: 'high_shore_spread',
        medianShoreY,
      };
    }
    if (interiorSlopeDeg > 5) {
      return {
        level,
        shoreSpreadM,
        interiorSlopeDeg,
        coverage,
        valid: false,
        steep: true,
        pending: false,
        reason: 'high_interior_slope',
        medianShoreY,
      };
    }
    return {
      level,
      shoreSpreadM,
      interiorSlopeDeg,
      coverage,
      valid: true,
      steep: false,
      pending: false,
      reason: 'ok',
      medianShoreY,
    };
  }

  // Trusted OSM water shapes: pending if coverage < 0.7, steep (capped carve) if high shore spread
  if (coverage < 0.7 || shoreValid.length === 0) {
    return {
      level,
      shoreSpreadM,
      interiorSlopeDeg,
      coverage,
      valid: false,
      steep: false,
      pending: true,
      reason: 'pending',
      medianShoreY,
    };
  }
  const steep = shoreSpreadM > 4 + 0.03 * span;
  return {
    level,
    shoreSpreadM,
    interiorSlopeDeg,
    coverage,
    valid: true,
    steep,
    pending: false,
    reason: steep ? 'steep' : 'ok',
    medianShoreY,
  };
}

export const AREA_WATER_CONFORM_TUNING = {
  /** Base grid cell spacing (m) for terrain-conforming area water. */
  GRID_CELL_M: 14,
  /** Maximum grid resolution per axis per polygon so huge lakes stay fast. */
  MAX_GRID_AXIS: 48,
  /** Small elevation slack (m) above water level when keeping wet/shore cells. */
  SHORE_EPS_M: 0.25,
  /** Maximum overhang (m) allowed on exposed edges before clipping/lowering. */
  MAX_HANG_M: 0.5,
  /** Shore spread (m) above which large riverbank/wetland polygons are sliced. */
  SLICE_SPREAD_THRESHOLD_M: 3.0,
  /** Cell size (m) for slicing sloped riverbank/wetland polygons. */
  SLICE_CELL_M: 128,
  /** Maximum step (m) allowed between adjacent monotonic downstream slices. */
  SLICE_MAX_STEP_M: 1.0,
  /** Maximum allowed river water level above lowest bank ground (m). */
  RIVER_MAX_BANK_HANG_M: 0.5,
} as const;

export interface SpillLevelResult {
  level: number;
  spilled: boolean;
  contained: boolean;
}

export interface ConformingAreaMeshOptions {
  cellSizeM?: number;
  maxGridAxis?: number;
  epsM?: number;
  maxHangM?: number;
  maxVerts?: number;
  sliceSpreadThresholdM?: number;
  sliceCellM?: number;
  sliceMaxStepM?: number;
}

export interface ConformingWaterMesh {
  pos: Float32Array;
  uv: Float32Array;
  shore: Float32Array;
  idx: Uint32Array;
  level: number;
  spilled: boolean;
  contained: boolean;
  sliced: boolean;
  sliceCount: number;
  /** True when the area is flat enough (and unspilled) that polygon triangulation is unchanged. */
  isFlat: boolean;
}

interface GridNodeState {
  x: number;
  z: number;
  demH: number;
  inPoly: boolean;
  level: number;
  val: number;
  shore: number;
}

/**
 * Checks whether a polygon can hold water at `level` without leaking out an open boundary edge
 * onto terrain dropping more than `maxHangM` below `level`. Uses 4-connected flood-fill from
 * the lowest interior node(s).
 */
function doesLevelSpill(
  nx: number,
  nz: number,
  inPoly: Uint8Array,
  demH: Float32Array,
  outsideDropMask: Uint8Array,
  level: number,
  maxHangM: number,
  queue: Int32Array,
  visited: Uint8Array,
  x0: number,
  z0: number,
  cellM: number,
  sampleH: (wx: number, wz: number) => number | null,
): boolean {
  const total = nx * nz;
  visited.fill(0);
  let head = 0;
  let tail = 0;
  let minH = Infinity;
  for (let i = 0; i < total; i++) {
    if (!inPoly[i]) continue;
    const h = demH[i];
    if (Number.isFinite(h) && h < minH) minH = h;
  }
  if (!Number.isFinite(minH) || minH > level) return false;

  // Seed all interior nodes at/below level (captures disconnected sub-basins inside one polygon)
  for (let i = 0; i < total; i++) {
    if (!inPoly[i]) continue;
    const h = demH[i];
    if (Number.isFinite(h) && h <= level) {
      visited[i] = 1;
      queue[tail++] = i;
    }
  }

  while (head < tail) {
    const idx = queue[head++];
    if (outsideDropMask[idx]) {
      const gz = Math.floor(idx / nx);
      const gx = idx - gz * nx;
      const px = x0 + gx * cellM;
      const pz = z0 + gz * cellM;
      // Check adjacent outside nodes and exact edge midpoints for a real drop > maxHangM
      const dirs: ReadonlyArray<[number, number]> = [[-1, 0], [1, 0], [0, -1], [0, 1]];
      for (let d = 0; d < 4; d++) {
        const ngx = gx + dirs[d][0];
        const ngz = gz + dirs[d][1];
        if (ngx < 0 || ngx >= nx || ngz < 0 || ngz >= nz) continue;
        const nIdx = ngz * nx + ngx;
        if (inPoly[nIdx]) continue;
        const nh = demH[nIdx];
        if (Number.isFinite(nh) && nh < level - maxHangM) return true;
        const midH = sampleH(px + dirs[d][0] * cellM * 0.5, pz + dirs[d][1] * cellM * 0.5);
        if (midH !== null && Number.isFinite(midH) && midH < level - maxHangM) return true;
      }
    }
    const gz = Math.floor(idx / nx);
    const gx = idx - gz * nx;
    if (gx > 0) {
      const n = idx - 1;
      if (inPoly[n] && !visited[n] && Number.isFinite(demH[n]) && demH[n] <= level) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (gx + 1 < nx) {
      const n = idx + 1;
      if (inPoly[n] && !visited[n] && Number.isFinite(demH[n]) && demH[n] <= level) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (gz > 0) {
      const n = idx - nx;
      if (inPoly[n] && !visited[n] && Number.isFinite(demH[n]) && demH[n] <= level) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (gz + 1 < nz) {
      const n = idx + nx;
      if (inPoly[n] && !visited[n] && Number.isFinite(demH[n]) && demH[n] <= level) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
  }
  return false;
}

/**
 * Finds the highest water level <= `initialLevel` that cannot spill out of the polygon
 * onto lower exterior terrain (within `maxHangM` overhang tolerance).
 */
export function findAreaSpillLevel(
  outer: ReadonlyArray<XZPt>,
  inners: ReadonlyArray<ReadonlyArray<XZPt>>,
  initialLevel: number,
  sampleH: (wx: number, wz: number) => number | null,
  opts?: { cellSizeM?: number; maxGridAxis?: number; maxHangM?: number },
): SpillLevelResult {
  if (outer.length < 3) return { level: initialLevel, spilled: false, contained: false };
  const bb = bboxOfRing(outer);
  const bw = Math.max(1, bb.maxX - bb.minX);
  const bh = Math.max(1, bb.maxZ - bb.minZ);
  const maxAxis = Math.max(6, opts?.maxGridAxis ?? AREA_WATER_CONFORM_TUNING.MAX_GRID_AXIS);
  const baseCell = Math.max(4, opts?.cellSizeM ?? AREA_WATER_CONFORM_TUNING.GRID_CELL_M);
  const cellM = Math.max(baseCell, Math.max(bw, bh) / Math.max(4, maxAxis - 2));
  const maxHangM = opts?.maxHangM ?? AREA_WATER_CONFORM_TUNING.MAX_HANG_M;

  const x0 = bb.minX - cellM;
  const z0 = bb.minZ - cellM;
  const nx = Math.max(4, Math.ceil((bw + cellM * 2) / cellM) + 1);
  const nz = Math.max(4, Math.ceil((bh + cellM * 2) / cellM) + 1);
  const total = nx * nz;

  const inPoly = new Uint8Array(total);
  const demH = new Float32Array(total);
  demH.fill(NaN);
  let minInteriorH = Infinity;
  let interiorCount = 0;

  for (let gz = 0; gz < nz; gz++) {
    const wz = z0 + gz * cellM;
    for (let gx = 0; gx < nx; gx++) {
      const wx = x0 + gx * cellM;
      const idx = gz * nx + gx;
      const h = sampleH(wx, wz);
      if (h !== null && Number.isFinite(h)) demH[idx] = h;
      let inside = pointInRingXZ(wx, wz, outer);
      if (inside && inners.length > 0) {
        for (let hi = 0; hi < inners.length; hi++) {
          if (pointInRingXZ(wx, wz, inners[hi])) {
            inside = false;
            break;
          }
        }
      }
      if (inside) {
        inPoly[idx] = 1;
        interiorCount++;
        if (Number.isFinite(demH[idx]) && demH[idx] < minInteriorH) minInteriorH = demH[idx];
      }
    }
  }

  if (interiorCount === 0 || !Number.isFinite(minInteriorH)) {
    return { level: initialLevel, spilled: false, contained: false };
  }

  const outsideDropMask = new Uint8Array(total);
  for (let gz = 0; gz < nz; gz++) {
    for (let gx = 0; gx < nx; gx++) {
      const idx = gz * nx + gx;
      if (!inPoly[idx]) continue;
      if (
        (gx > 0 && !inPoly[idx - 1]) ||
        (gx + 1 < nx && !inPoly[idx + 1]) ||
        (gz > 0 && !inPoly[idx - nx]) ||
        (gz + 1 < nz && !inPoly[idx + nx])
      ) {
        outsideDropMask[idx] = 1;
      }
    }
  }

  const queue = new Int32Array(total);
  const visited = new Uint8Array(total);

  if (!doesLevelSpill(nx, nz, inPoly, demH, outsideDropMask, initialLevel, maxHangM, queue, visited, x0, z0, cellM, sampleH)) {
    return { level: initialLevel, spilled: false, contained: true };
  }

  const loStart = Math.min(minInteriorH - maxHangM, initialLevel);
  if (doesLevelSpill(nx, nz, inPoly, demH, outsideDropMask, minInteriorH, maxHangM, queue, visited, x0, z0, cellM, sampleH)) {
    return { level: minInteriorH, spilled: true, contained: false };
  }

  let lo = loStart;
  let hi = initialLevel;
  for (let iter = 0; iter < 16; iter++) {
    const mid = (lo + hi) * 0.5;
    if (doesLevelSpill(nx, nz, inPoly, demH, outsideDropMask, mid, maxHangM, queue, visited, x0, z0, cellM, sampleH)) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return { level: lo, spilled: true, contained: true };
}

/**
 * Builds a terrain-conforming water surface mesh inside an area polygon using a pre-carve
 * DEM grid (~12-16 m), spill pour-level clamping, optional 128 m monotonic slicing for sloped
 * riverbanks/wetlands, and exact triangle-level contour clipping (crack-free marching simplex).
 */
export function buildConformingAreaMeshXZ(
  area: ResolvedWaterArea,
  sampleH: (wx: number, wz: number) => number | null,
  opts: ConformingAreaMeshOptions = {},
): ConformingWaterMesh {
  const empty: ConformingWaterMesh = {
    pos: new Float32Array(0),
    uv: new Float32Array(0),
    shore: new Float32Array(0),
    idx: new Uint32Array(0),
    level: area.waterY,
    spilled: false,
    contained: false,
    sliced: false,
    sliceCount: 1,
    isFlat: false,
  };
  if (area.outer.length < 3) return empty;
  if (area.kind === 'sea') {
    return { ...empty, level: 0, contained: true, isFlat: true };
  }

  const bb = bboxOfRing(area.outer);
  const bw = Math.max(1, bb.maxX - bb.minX);
  const bh = Math.max(1, bb.maxZ - bb.minZ);
  const epsM = opts.epsM ?? AREA_WATER_CONFORM_TUNING.SHORE_EPS_M;
  const maxHangM = opts.maxHangM ?? AREA_WATER_CONFORM_TUNING.MAX_HANG_M;
  const maxVerts = Math.max(64, opts.maxVerts ?? 3200);
  const baseCell = Math.max(4, opts.cellSizeM ?? AREA_WATER_CONFORM_TUNING.GRID_CELL_M);
  const maxAxis = Math.max(6, Math.min(opts.maxGridAxis ?? AREA_WATER_CONFORM_TUNING.MAX_GRID_AXIS, Math.floor(Math.sqrt(maxVerts * 0.85))));
  const cellM = Math.max(baseCell, Math.max(bw, bh) / Math.max(4, maxAxis - 2));

  const x0 = bb.minX - cellM;
  const z0 = bb.minZ - cellM;
  const nx = Math.max(4, Math.ceil((bw + cellM * 2) / cellM) + 1);
  const nz = Math.max(4, Math.ceil((bh + cellM * 2) / cellM) + 1);
  const total = nx * nz;

  const inPoly = new Uint8Array(total);
  const demH = new Float32Array(total);
  demH.fill(NaN);
  let minIntH = Infinity;
  let maxIntH = -Infinity;
  let minBndH = Infinity;
  let maxBndH = -Infinity;
  let intCount = 0;

  for (let gz = 0; gz < nz; gz++) {
    const wz = z0 + gz * cellM;
    for (let gx = 0; gx < nx; gx++) {
      const wx = x0 + gx * cellM;
      const idx = gz * nx + gx;
      const h = sampleH(wx, wz);
      if (h !== null && Number.isFinite(h)) demH[idx] = h;
      let inside = pointInRingXZ(wx, wz, area.outer);
      if (inside && area.inners.length > 0) {
        for (let hi = 0; hi < area.inners.length; hi++) {
          if (pointInRingXZ(wx, wz, area.inners[hi])) {
            inside = false;
            break;
          }
        }
      }
      if (inside) {
        inPoly[idx] = 1;
        intCount++;
        if (Number.isFinite(demH[idx])) {
          if (demH[idx] < minIntH) minIntH = demH[idx];
          if (demH[idx] > maxIntH) maxIntH = demH[idx];
        }
      }
    }
  }

  if (intCount === 0 || !Number.isFinite(minIntH)) return empty;

  // Identify boundary interior nodes and check exterior drops
  const outsideDropMask = new Uint8Array(total);
  let maxOutsideDrop = 0;
  for (let gz = 0; gz < nz; gz++) {
    const wz = z0 + gz * cellM;
    for (let gx = 0; gx < nx; gx++) {
      const wx = x0 + gx * cellM;
      const idx = gz * nx + gx;
      if (!inPoly[idx]) continue;
      let isBnd = false;
      const dirs: ReadonlyArray<[number, number]> = [[-1, 0], [1, 0], [0, -1], [0, 1]];
      for (let d = 0; d < 4; d++) {
        const ngx = gx + dirs[d][0];
        const ngz = gz + dirs[d][1];
        if (ngx < 0 || ngx >= nx || ngz < 0 || ngz >= nz) continue;
        const nIdx = ngz * nx + ngx;
        if (!inPoly[nIdx]) {
          isBnd = true;
          const nh = demH[nIdx];
          if (Number.isFinite(nh)) {
            const drop = area.waterY - nh;
            if (drop > maxOutsideDrop) maxOutsideDrop = drop;
          }
          const midH = sampleH(wx + dirs[d][0] * cellM * 0.5, wz + dirs[d][1] * cellM * 0.5);
          if (midH !== null && Number.isFinite(midH)) {
            const mDrop = area.waterY - midH;
            if (mDrop > maxOutsideDrop) maxOutsideDrop = mDrop;
          }
        }
      }
      if (isBnd) {
        outsideDropMask[idx] = 1;
        if (Number.isFinite(demH[idx])) {
          if (demH[idx] < minBndH) minBndH = demH[idx];
          if (demH[idx] > maxBndH) maxBndH = demH[idx];
        }
      }
    }
  }

  const shoreSpread = Number.isFinite(minBndH) && Number.isFinite(maxBndH) ? maxBndH - minBndH : maxIntH - minIntH;
  const interiorRelief = maxIntH - minIntH;

  // Flat areas with no exterior drop keep exact polygon triangulation unchanged
  if (interiorRelief <= 0.5 && maxOutsideDrop <= maxHangM) {
    return { ...empty, level: area.waterY, contained: true, isFlat: true };
  }

  // Decide whether to slice a sloped riverbank or wetland into monotonic ~128 m cells
  const sliceThreshold = opts.sliceSpreadThresholdM ?? AREA_WATER_CONFORM_TUNING.SLICE_SPREAD_THRESHOLD_M;
  const canSlice = (area.kind === 'riverbank' || area.kind === 'wetland') && shoreSpread > sliceThreshold;
  const nodeLevel = new Float32Array(total);
  let finalLevel = area.waterY;
  let spilled = false;
  let contained = true;
  let sliced = false;
  let sliceCount = 1;

  if (canSlice) {
    const sliceCellM = opts.sliceCellM ?? AREA_WATER_CONFORM_TUNING.SLICE_CELL_M;
    const maxStepM = opts.sliceMaxStepM ?? AREA_WATER_CONFORM_TUNING.SLICE_MAX_STEP_M;
    const sliceBuckets = new Map<string, { sx: number; sz: number; hs: number[]; minEdgeH: number; level: number }>();

    for (let gz = 0; gz < nz; gz++) {
      const wz = z0 + gz * cellM;
      for (let gx = 0; gx < nx; gx++) {
        const wx = x0 + gx * cellM;
        const idx = gz * nx + gx;
        if (!inPoly[idx] || !Number.isFinite(demH[idx])) continue;
        const sx = Math.floor(wx / sliceCellM);
        const sz = Math.floor(wz / sliceCellM);
        const sk = `${sx},${sz}`;
        let bucket = sliceBuckets.get(sk);
        if (!bucket) {
          bucket = { sx, sz, hs: [], minEdgeH: Infinity, level: 0 };
          sliceBuckets.set(sk, bucket);
        }
        bucket.hs.push(demH[idx]);
        if (outsideDropMask[idx]) {
          // Check adjacent outside drop for this slice
          const dirs: ReadonlyArray<[number, number]> = [[-1, 0], [1, 0], [0, -1], [0, 1]];
          for (let d = 0; d < 4; d++) {
            const ngx = gx + dirs[d][0];
            const ngz = gz + dirs[d][1];
            if (ngx < 0 || ngx >= nx || ngz < 0 || ngz >= nz) continue;
            const nIdx = ngz * nx + ngx;
            if (!inPoly[nIdx] && Number.isFinite(demH[nIdx]) && demH[nIdx] < bucket.minEdgeH) {
              bucket.minEdgeH = demH[nIdx];
            }
          }
        }
      }
    }

    if (sliceBuckets.size > 1) {
      sliced = true;
      sliceCount = sliceBuckets.size;
      for (const b of sliceBuckets.values()) {
        b.hs.sort((a, c) => a - c);
        let lvl = medianOfSorted(b.hs) - 0.15;
        if (Number.isFinite(b.minEdgeH) && lvl > b.minEdgeH + maxHangM * 0.8) {
          lvl = b.minEdgeH + maxHangM * 0.8;
          spilled = true;
        }
        b.level = lvl;
      }
      // Monotonic downstream relaxation: pull upper slice down so step to any adjacent slice <= maxStepM
      for (let iter = 0; iter < Math.min(64, sliceBuckets.size * 2); iter++) {
        let changed = false;
        for (const b of sliceBuckets.values()) {
          const nbs = [`${b.sx - 1},${b.sz}`, `${b.sx + 1},${b.sz}`, `${b.sx},${b.sz - 1}`, `${b.sx},${b.sz + 1}`];
          for (const nk of nbs) {
            const nb = sliceBuckets.get(nk);
            if (!nb) continue;
            if (b.level > nb.level + maxStepM) {
              b.level = nb.level + maxStepM;
              changed = true;
            }
          }
        }
        if (!changed) break;
      }

      let lvlSum = 0;
      let lvlCnt = 0;
      for (let gz = 0; gz < nz; gz++) {
        const wz = z0 + gz * cellM;
        for (let gx = 0; gx < nx; gx++) {
          const wx = x0 + gx * cellM;
          const idx = gz * nx + gx;
          const sx = Math.floor(wx / sliceCellM);
          const sz = Math.floor(wz / sliceCellM);
          const own = sliceBuckets.get(`${sx},${sz}`);
          // Smoothly blend with nearby slice centers so adjacent cells have zero step cracks
          let wSum = 0;
          let vSum = 0;
          for (let dz = -1; dz <= 1; dz++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nb = sliceBuckets.get(`${sx + dx},${sz + dz}`);
              if (!nb) continue;
              const cx = (nb.sx + 0.5) * sliceCellM;
              const cz = (nb.sz + 0.5) * sliceCellM;
              const distSq = (wx - cx) * (wx - cx) + (wz - cz) * (wz - cz);
              const w = 1 / (distSq + sliceCellM * sliceCellM * 0.25);
              wSum += w;
              vSum += nb.level * w;
            }
          }
          const blended = wSum > 0 ? vSum / wSum : (own?.level ?? area.waterY);
          nodeLevel[idx] = blended;
          if (inPoly[idx]) {
            lvlSum += blended;
            lvlCnt++;
          }
        }
      }
      finalLevel = lvlCnt > 0 ? lvlSum / lvlCnt : area.waterY;
    }
  }

  if (!sliced) {
    const queue = new Int32Array(total);
    const visited = new Uint8Array(total);
    const spill = doesLevelSpill(
      nx, nz, inPoly, demH, outsideDropMask, area.waterY, maxHangM, queue, visited, x0, z0, cellM, sampleH,
    );
    if (spill) {
      spilled = true;
      if (doesLevelSpill(nx, nz, inPoly, demH, outsideDropMask, minIntH, maxHangM, queue, visited, x0, z0, cellM, sampleH)) {
        contained = false;
        return { ...empty, level: minIntH, spilled: true, contained: false };
      }
      let lo = Math.min(minIntH - maxHangM, area.waterY);
      let hi = area.waterY;
      for (let iter = 0; iter < 16; iter++) {
        const mid = (lo + hi) * 0.5;
        if (doesLevelSpill(nx, nz, inPoly, demH, outsideDropMask, mid, maxHangM, queue, visited, x0, z0, cellM, sampleH)) {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      finalLevel = lo;
    }
    nodeLevel.fill(finalLevel);
  }

  // Build per-node state for exact triangle clipping against (level + eps) - demH >= 0
  const nodes: GridNodeState[] = new Array(total);
  for (let gz = 0; gz < nz; gz++) {
    const wz = z0 + gz * cellM;
    for (let gx = 0; gx < nx; gx++) {
      const wx = x0 + gx * cellM;
      const idx = gz * nx + gx;
      const h = demH[idx];
      const lvl = nodeLevel[idx];
      const inside = inPoly[idx] === 1;
      const validH = Number.isFinite(h);
      const val = inside && validH ? (lvl + epsM) - h : -1;
      let shore = 0.28;
      if (outsideDropMask[idx]) {
        shore = 0.14;
      } else if (validH && inside) {
        const depth = lvl - h;
        shore = depth <= 0.15 ? 0.12 : 0.28;
      }
      nodes[idx] = { x: wx, z: wz, demH: h, inPoly: inside, level: lvl, val, shore };
    }
  }

  const pos: number[] = [];
  const uv: number[] = [];
  const shoreArr: number[] = [];
  const idxOut: number[] = [];

  const isVertexHanging = (x: number, y: number, z: number, onEdge: boolean): boolean => {
    if (!onEdge) return false;
    const h = sampleH(x, z);
    return h !== null && Number.isFinite(h) && y - h > maxHangM + 1e-3;
  };

  const emitTri = (
    a: { x: number; y: number; z: number; shore: number; edge: boolean },
    b: { x: number; y: number; z: number; shore: number; edge: boolean },
    c: { x: number; y: number; z: number; shore: number; edge: boolean },
  ) => {
    if (pos.length / 3 + 3 > maxVerts) return;
    if (
      isVertexHanging(a.x, a.y, a.z, a.edge) ||
      isVertexHanging(b.x, b.y, b.z, b.edge) ||
      isVertexHanging(c.x, c.y, c.z, c.edge)
    ) {
      return;
    }
    const base = pos.length / 3;
    pos.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
    uv.push(a.x * 0.035, a.z * 0.035, b.x * 0.035, b.z * 0.035, c.x * 0.035, c.z * 0.035);
    shoreArr.push(a.shore, b.shore, c.shore);
    // Winding verified for +Y upward normal in Three.js XZ (+X east, +Z south)
    idxOut.push(base, base + 1, base + 2);
  };

  const interp = (a: GridNodeState, b: GridNodeState) => {
    const denom = a.val - b.val;
    const t = Math.abs(denom) > 1e-6 ? Math.max(0, Math.min(1, a.val / denom)) : 0.5;
    return {
      x: a.x + (b.x - a.x) * t,
      y: a.level + (b.level - a.level) * t,
      z: a.z + (b.z - a.z) * t,
      shore: 0.04,
      edge: true,
    };
  };

  const asVert = (n: GridNodeState) => ({
    x: n.x,
    y: n.level,
    z: n.z,
    shore: n.shore,
    edge: !n.inPoly || n.shore < 0.16,
  });

  const clipTri = (a: GridNodeState, b: GridNodeState, c: GridNodeState) => {
    if (!a.inPoly && !b.inPoly && !c.inPoly) return;
    const ia = a.val >= 0;
    const ib = b.val >= 0;
    const ic = c.val >= 0;
    const cnt = (ia ? 1 : 0) + (ib ? 1 : 0) + (ic ? 1 : 0);
    if (cnt === 0) return;
    if (cnt === 3) {
      emitTri(asVert(a), asVert(b), asVert(c));
      return;
    }
    if (cnt === 1) {
      // Rotate so `in0` is the lone wet vertex while preserving +Y winding
      const [v0, v1, v2] = ia ? [a, b, c] : ib ? [b, c, a] : [c, a, b];
      emitTri(asVert(v0), interp(v0, v1), interp(v0, v2));
      return;
    }
    // cnt === 2: rotate so `out0` is the lone dry vertex while preserving +Y winding
    const [vOut, v1, v2] = !ia ? [a, b, c] : !ib ? [b, c, a] : [c, a, b];
    const p1 = interp(v1, vOut);
    const p2 = interp(v2, vOut);
    emitTri(asVert(v1), asVert(v2), p2);
    emitTri(asVert(v1), p2, p1);
  };

  for (let gz = 0; gz < nz - 1; gz++) {
    for (let gx = 0; gx < nx - 1; gx++) {
      const i00 = gz * nx + gx;
      const i10 = i00 + 1;
      const i01 = i00 + nx;
      const i11 = i01 + 1;
      // +Y upward winding in XZ: (0,0) -> (0,1) -> (1,1) and (0,0) -> (1,1) -> (1,0)
      clipTri(nodes[i00], nodes[i01], nodes[i11]);
      clipTri(nodes[i00], nodes[i11], nodes[i10]);
      if (pos.length / 3 >= maxVerts) break;
    }
    if (pos.length / 3 >= maxVerts) break;
  }

  return {
    pos: new Float32Array(pos),
    uv: new Float32Array(uv),
    shore: new Float32Array(shoreArr),
    idx: new Uint32Array(idxOut),
    level: finalLevel,
    spilled,
    contained,
    sliced,
    sliceCount,
    isFlat: false,
  };
}

/**
 * Resolves and caches world-space water levels keyed by feature ID + geometry signature
 * so rivers and lakes stay continuous across chunk borders without retaining stale bad levels.
 */
export interface ResolveLakeLevelOptions {
  sig?: string;
  coverage?: number;
  precomputedLevel?: number;
}

export interface ResolveRiverProfileOptions {
  /** Upper cap (m) overriding default max of 6 m for how far below centre ground water may sit. */
  maxBelowGroundCapM?: number;
}

export interface RiverProfileResult {
  pts: XZPt[];
  ys: number[];
  pending: boolean;
  coverage: number;
  clampedCount: number;
  maxCutM: number;
  sig: string;
}

/** Max allowed distance (m) river water may sit below local centre DEM height. */
export function defaultRiverMaxBelowGroundM(halfWidthM: number, capM = 6): number {
  return Math.min(Math.max(0.5, capM), 2.5 + 0.05 * Math.max(0, halfWidthM));
}

/** Computes a geometry+width+coverage signature for river profile cache validation. */
export function computeRiverSignature(
  worldPts: ReadonlyArray<XZPt>,
  halfWidthM: number,
  complete: boolean,
): string {
  const n = worldPts.length;
  if (n === 0) return 'empty';
  const q = (v: number) => Math.round(v / 8);
  const p0 = worldPts[0];
  const pm = worldPts[Math.floor(n / 2)];
  const p1 = worldPts[n - 1];
  const qw = Math.round(Math.max(0, halfWidthM) * 2);
  return `n:${n}|${q(p0.x)},${q(p0.z)}|${q(pm.x)},${q(pm.z)}|${q(p1.x)},${q(p1.z)}|w:${qw}|${complete ? 'c' : 'p'}`;
}

/** Window-5 median filter over a 1D elevation array with edge clamping (zero slope bias at endpoints). */
export function medianFilter5(values: ReadonlyArray<number>): number[] {
  const n = values.length;
  const out = new Array<number>(n);
  const win = new Array<number>(5);
  for (let i = 0; i < n; i++) {
    for (let k = -2; k <= 2; k++) {
      const idx = i + k < 0 ? 0 : i + k >= n ? n - 1 : i + k;
      win[k + 2] = values[idx];
    }
    win.sort((a, b) => a - b);
    out[i] = win[2];
  }
  return out;
}

/**
 * Fits a monotonically non-increasing profile via Pool Adjacent Violators (isotonic regression).
 * Unlike a running minimum, a single low outlier only pulls its local pool rather than the entire river.
 */
export function isotonicNonIncreasing(values: ReadonlyArray<number>): number[] {
  const n = values.length;
  if (n === 0) return [];
  // Pool blocks: each stores weighted sum, count, start index, end index (inclusive)
  const sums: number[] = [];
  const counts: number[] = [];
  const starts: number[] = [];
  const ends: number[] = [];

  for (let i = 0; i < n; i++) {
    sums.push(values[i]);
    counts.push(1);
    starts.push(i);
    ends.push(i);
    while (sums.length >= 2) {
      const k = sums.length - 1;
      const prevMean = sums[k - 1] / counts[k - 1];
      const curMean = sums[k] / counts[k];
      // For non-increasing: prevMean >= curMean; if violated (prevMean < curMean), pool them
      if (prevMean < curMean) {
        sums[k - 1] += sums[k];
        counts[k - 1] += counts[k];
        ends[k - 1] = ends[k];
        sums.pop();
        counts.pop();
        starts.pop();
        ends.pop();
      } else {
        break;
      }
    }
  }

  const out = new Array<number>(n);
  for (let b = 0; b < sums.length; b++) {
    const mean = sums[b] / counts[b];
    for (let i = starts[b]; i <= ends[b]; i++) {
      out[i] = mean;
    }
  }
  return out;
}

/** Maximum vertical cut allowed for a river channel (m): depthM + 1.0, hard-capped at 7 m. */
export function maxRiverCutM(depthM: number): number {
  return Math.min(7.0, Math.max(0, depthM) + 1.0);
}

/** Bank transition width (m) guaranteeing a gentle valley slope (<= 12 deg) for natural riverbeds. */
export function computeRiverBankOuterM(halfWidthM: number, depthM: number): number {
  const cutMax = maxRiverCutM(depthM);
  const minTransition = cutMax / Math.tan((12 * Math.PI) / 180); // ~4.70 * cutMax
  return Math.max(0.5, halfWidthM) + Math.max(24, halfWidthM * 1.8, minTransition);
}

export class WorldWaterRegistry {
  private readonly lakeLevels = new Map<number, { level: number; sig: string }>();
  private readonly riverProfiles = new Map<number, RiverProfileResult>();

  clear(): void {
    this.lakeLevels.clear();
    this.riverProfiles.clear();
  }

  resolveLakeLevel(
    id: number,
    kind: WaterKind,
    shoreHeights: ReadonlyArray<number>,
    opts: ResolveLakeLevelOptions = {},
  ): number {
    if (kind === 'sea') {
      this.lakeLevels.set(id, { level: 0.0, sig: 'sea' });
      return 0.0;
    }
    const sig = opts.sig ?? '';
    const coverage = opts.coverage ?? 1.0;
    const cached = this.lakeLevels.get(id);
    if (cached && (sig === '' || cached.sig === sig)) {
      return cached.level;
    }

    let level = opts.precomputedLevel;
    if (level === undefined) {
      if (shoreHeights.length === 0) {
        level = 0;
      } else {
        const sorted = shoreHeights.slice().sort((a, b) => a - b);
        level = medianOfSorted(sorted) - 0.15;
      }
    }

    // Only cache when coverage is complete; otherwise return transient estimate without poisoning cache
    if (coverage >= 0.999) {
      this.lakeLevels.set(id, { level, sig });
    } else if (cached && sig !== '' && cached.sig !== sig) {
      this.lakeLevels.delete(id);
    }
    return level;
  }

  getLakeLevel(id: number): number | undefined {
    return this.lakeLevels.get(id)?.level;
  }

  resolveRiverProfile(
    id: number,
    worldPts: ReadonlyArray<XZPt>,
    sampleTerrain: (wx: number, wz: number) => number | null,
    halfWidthM = 0,
    opts: ResolveRiverProfileOptions = {},
  ): RiverProfileResult {
    const n = worldPts.length;
    if (n === 0) {
      return { pts: [], ys: [], pending: false, coverage: 0, clampedCount: 0, maxCutM: 0, sig: 'empty' };
    }

    const completeSig = computeRiverSignature(worldPts, halfWidthM, true);
    const cached = this.riverProfiles.get(id);
    if (cached && cached.sig === completeSig) {
      return cached;
    }

    // Sample nullable centre heights (no fabricated fallback constant!)
    const rawCenter: Array<number | null> = new Array(n);
    let validCount = 0;
    for (let i = 0; i < n; i++) {
      const h = sampleTerrain(worldPts[i].x, worldPts[i].z);
      if (h !== null && Number.isFinite(h)) {
        rawCenter[i] = h;
        validCount++;
      } else {
        rawCenter[i] = null;
      }
    }

    const coverage = validCount / n;
    if (coverage < 0.7 || validCount === 0) {
      if (cached) this.riverProfiles.delete(id);
      return {
        pts: worldPts.slice(),
        ys: [],
        pending: true,
        coverage,
        clampedCount: 0,
        maxCutM: 0,
        sig: computeRiverSignature(worldPts, halfWidthM, false),
      };
    }

    // Compute cumulative arc length for gap interpolation and flow-direction regression
    const cumS = new Float64Array(n);
    for (let i = 1; i < n; i++) {
      cumS[i] = cumS[i - 1] + Math.hypot(worldPts[i].x - worldPts[i - 1].x, worldPts[i].z - worldPts[i - 1].z);
    }

    // Fill missing gaps by linear interpolation between nearest valid neighbours
    const hs = new Array<number>(n);
    let firstValid = -1;
    let lastValid = -1;
    for (let i = 0; i < n; i++) {
      if (rawCenter[i] !== null) {
        if (firstValid < 0) firstValid = i;
        lastValid = i;
      }
    }
    for (let i = 0; i < firstValid; i++) hs[i] = rawCenter[firstValid]!;
    for (let i = lastValid + 1; i < n; i++) hs[i] = rawCenter[lastValid]!;
    let prevValid = firstValid;
    for (let i = firstValid; i <= lastValid; i++) {
      if (rawCenter[i] !== null) {
        hs[i] = rawCenter[i]!;
        if (i - prevValid > 1) {
          const s0 = cumS[prevValid];
          const s1 = cumS[i];
          const span = Math.max(1e-6, s1 - s0);
          const h0 = rawCenter[prevValid]!;
          const h1 = rawCenter[i]!;
          for (let j = prevValid + 1; j < i; j++) {
            const t = (cumS[j] - s0) / span;
            hs[j] = h0 + (h1 - h0) * t;
          }
        }
        prevValid = i;
      }
    }

    let pts = worldPts.slice();
    let orderedHs = hs;

    // Choose flow direction via OLS regression of DEM elevation vs cumulative arc length along the whole way
    if (n >= 2) {
      let sumS = 0;
      let sumH = 0;
      for (let i = 0; i < n; i++) {
        sumS += cumS[i];
        sumH += orderedHs[i];
      }
      const meanS = sumS / n;
      const meanH = sumH / n;
      let cov = 0;
      let varS = 0;
      for (let i = 0; i < n; i++) {
        const ds = cumS[i] - meanS;
        cov += ds * (orderedHs[i] - meanH);
        varS += ds * ds;
      }
      let slope = varS > 1e-6 ? cov / varS : 0;
      // Tie-breaker for near-flat ways: compare total downhill vs uphill step sums
      if (Math.abs(slope) < 1e-4) {
        let down = 0;
        let up = 0;
        for (let i = 1; i < n; i++) {
          const d = orderedHs[i] - orderedHs[i - 1];
          if (d < 0) down -= d;
          else up += d;
        }
        slope = up - down;
      }
      if (slope > 0) {
        pts = pts.slice().reverse();
        orderedHs = orderedHs.slice().reverse();
      }
    }

    // 1. Median-filter centre heights (window 5) to reject isolated low/high outliers
    const med = medianFilter5(orderedHs);
    const recessed = med.map((h) => h - 0.35);

    // 2. Fit a non-increasing profile downstream via isotonic regression (Pool Adjacent Violators)
    const iso = isotonicNonIncreasing(recessed);

    // 3. Clamp each point so water is never more than RIVER_MAX_BELOW_GROUND_M below local centre ground
    const maxBelow = defaultRiverMaxBelowGroundM(halfWidthM, opts.maxBelowGroundCapM ?? 6);
    const ys = new Array<number>(n);
    let clampedCount = 0;
    for (let i = 0; i < n; i++) {
      const floorY = orderedHs[i] - maxBelow;
      if (iso[i] < floorY) {
        ys[i] = floorY;
        clampedCount++;
      } else {
        ys[i] = iso[i];
      }
    }

    const isComplete = coverage >= 0.999;
    const sig = computeRiverSignature(worldPts, halfWidthM, isComplete);
    const result: RiverProfileResult = {
      pts,
      ys,
      pending: false,
      coverage,
      clampedCount,
      maxCutM: 0,
      sig,
    };

    // Only cache complete profiles so partial estimates never stick permanently
    if (isComplete) {
      this.riverProfiles.set(id, result);
    } else if (cached && cached.sig !== sig) {
      this.riverProfiles.delete(id);
    }
    return result;
  }
}

export interface WaterSlopeProfile {
  originX: number;
  originZ: number;
  dirX: number;
  dirZ: number;
  sMin: number;
  sMax: number;
  /** Strictly non-increasing surface elevations evenly spaced from sMin (upstream) to sMax (downstream). */
  ys: number[];
}

export function evalAreaSurfaceY(
  area: { waterY: number; slopeProfile?: WaterSlopeProfile },
  wx: number,
  wz: number,
): number {
  const sp = area.slopeProfile;
  if (!sp || sp.ys.length === 0) return area.waterY;
  if (sp.ys.length === 1 || sp.sMax <= sp.sMin + 1e-6) return sp.ys[0];
  const s = (wx - sp.originX) * sp.dirX + (wz - sp.originZ) * sp.dirZ;
  const t = Math.max(0, Math.min(1, (s - sp.sMin) / (sp.sMax - sp.sMin)));
  const f = t * (sp.ys.length - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(sp.ys.length - 1, i0 + 1);
  return sp.ys[i0] + (sp.ys[i1] - sp.ys[i0]) * (f - i0);
}

/** Rim edge offset above waterY so water mesh edges tuck cleanly under the bank. */
export const MANUAL_RIM_EDGE_OFFSET_M = 0.08;
/** Strict cap on how far manual water carving may raise low ground (only to close tiny gaps). */
export const MANUAL_MAX_RAISE_M = 0.5;
/** Cut depth above which banks widen into a valley and the editor shows a warning. */
export const MANUAL_DEEP_CUT_WARN_M = 8.0;

export interface RiverCarveBody {
  kind: 'river';
  id: number;
  waterKind?: WaterKind;
  ax: number;
  az: number;
  ay: number;
  bx: number;
  bz: number;
  by: number;
  halfWidthM: number;
  bankOuterM: number;
  depthM: number;
  /** Manual water mode: never cap cut depth or fade out inside the channel. */
  uncapped?: boolean;
  /** Manual water mode: allow raising low ground slightly (strictly capped by maxRaiseM). */
  allowRaise?: boolean;
  /** Maximum meters terrain may be raised to close tiny gaps (defaults to MANUAL_MAX_RAISE_M). */
  maxRaiseM?: number;
}

export interface AreaCarveBody {
  kind: 'area';
  id: number;
  waterKind: WaterKind;
  waterY: number;
  maxDepthM: number;
  maxCutM: number;
  bankFalloffM: number;
  steep?: boolean;
  /** Manual water mode: never cap cut depth or fade out inside the water shape. */
  uncapped?: boolean;
  /** Manual water mode: allow raising low ground slightly (strictly capped by maxRaiseM). */
  allowRaise?: boolean;
  /** Maximum meters terrain may be raised to close tiny gaps (defaults to MANUAL_MAX_RAISE_M). */
  maxRaiseM?: number;
  /** Optional world bounds along which sea/ocean edges remain open (no raised dike at map edge). */
  openWorldBounds?: { minX: number; maxX: number; minZ: number; maxZ: number };
  /** Optional valley-following downstream slope profile (for wide_river polygons). */
  slopeProfile?: WaterSlopeProfile;
  outer: XZPt[];
  inners: XZPt[][];
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export type WaterCarveBody = RiverCarveBody | AreaCarveBody;

export interface ResolvedWaterArea {
  id: number;
  kind: WaterKind;
  waterY: number;
  slopeProfile?: WaterSlopeProfile;
  outer: XZPt[];
  inners: XZPt[][];
}

export interface ResolvedWaterRiver {
  id: number;
  kind: WaterKind;
  pts: XZPt[];
  ys: number[];
  halfWidthM: number;
  depthM: number;
}

function bboxOfRing(ring: ReadonlyArray<XZPt>): { minX: number; maxX: number; minZ: number; maxZ: number } {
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

function minEdgeDistXZ(px: number, pz: number, ring: ReadonlyArray<XZPt>, maxDist = Infinity): number {
  let best = maxDist === Infinity ? Infinity : maxDist * maxDist;
  const pad = maxDist;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    if (pad < Infinity) {
      const sMinX = a.x < b.x ? a.x : b.x;
      const sMaxX = a.x > b.x ? a.x : b.x;
      if (px < sMinX - pad || px > sMaxX + pad) continue;
      const sMinZ = a.z < b.z ? a.z : b.z;
      const sMaxZ = a.z > b.z ? a.z : b.z;
      if (pz < sMinZ - pad || pz > sMaxZ + pad) continue;
    }
    const dSq = distSqToSegment(px, pz, a.x, a.z, b.x, b.z);
    if (dSq < best) best = dSq;
  }
  return Math.sqrt(best);
}

/** Smoothstep [0,1] -> [0,1]. */
function smoothstep01(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return c * c * (3 - 2 * c);
}

const CARVE_CELL_M = 64;

export interface WaterCarveIndex {
  readonly bodies: ReadonlyArray<WaterCarveBody>;
  readonly cellSizeM: number;
  readonly minX: number;
  readonly maxX: number;
  readonly minZ: number;
  readonly maxZ: number;
  readonly grid: Map<number, WaterCarveBody[]>;
}

function packCellKey(gx: number, gz: number): number {
  return (gx + 32768) * 65536 + (gz + 32768);
}

function fieldHash2(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function fieldNoiseSigned(wx: number, wz: number, scaleM: number): number {
  const gx = wx / scaleM;
  const gz = wz / scaleM;
  const ix = Math.floor(gx);
  const iz = Math.floor(gz);
  const fx = gx - ix;
  const fz = gz - iz;
  const sx = fx * fx * (3 - 2 * fx);
  const sz = fz * fz * (3 - 2 * fz);
  const a = fieldHash2(ix, iz);
  const b = fieldHash2(ix + 1, iz);
  const c = fieldHash2(ix, iz + 1);
  const d = fieldHash2(ix + 1, iz + 1);
  const ab = a + (b - a) * sx;
  const cd = c + (d - c) * sx;
  return (ab + (cd - ab) * sz) * 2 - 1;
}

/** Deterministic world-space multiplier (~0.65..1.45) so beach widths vary naturally. */
export function beachWidthNoiseFactor(wx: number, wz: number): number {
  const n1 = fieldNoiseSigned(wx + 19.3, wz - 41.7, 52);
  const n2 = fieldNoiseSigned(wx - 73.1, wz + 28.4, 21);
  return Math.max(0.65, Math.min(1.45, 1.0 + n1 * 0.32 + n2 * 0.14));
}

export interface WaterFieldSample {
  /** Signed distance to nearest shoreline in metres (< 0 inside water, > 0 on land). */
  signedDistM: number;
  /** Water surface elevation at the nearest shoreline / interior point. */
  surfaceY: number;
  /** Classified water kind of the governing body. */
  waterKind: WaterKind;
  /** Governing carve body. */
  body: WaterCarveBody;
  /** Nominal center/basin depth of the governing body. */
  depthM: number;
  /** Organic beach width factor (0.55..1.45) shared across beaches & shore styling. */
  beachWidthFactor: number;
  /** Bank blend width outside the shoreline (metres). */
  bankWidthM: number;
}

function inferRiverKindFromHalfWidth(halfWidthM: number): WaterKind {
  if (halfWidthM >= 4.5) return 'river';
  if (halfWidthM >= 2.0) return 'stream';
  return 'drain';
}

/**
 * Shared shoreline query used identically by carving, beach generation, and vegetation exclusion.
 * Returns null if no water body lies within `maxSearchM` of (wx, wz).
 */
export function evalWaterFieldAt(
  wx: number,
  wz: number,
  index: WaterCarveIndex,
  maxSearchM = 72,
): WaterFieldSample | null {
  if (
    index.bodies.length === 0 ||
    wx < index.minX - maxSearchM ||
    wx > index.maxX + maxSearchM ||
    wz < index.minZ - maxSearchM ||
    wz > index.maxZ + maxSearchM
  ) {
    return null;
  }

  let bestAbs = maxSearchM;
  let bestSigned = maxSearchM;
  let bestWaterY = 0;
  let bestKind: WaterKind | null = null;
  let bestBody: WaterCarveBody | null = null;
  let bestDepth = 0;
  let bestBankW = 0;

  const scan = (list: ReadonlyArray<WaterCarveBody>) => {
    for (let i = 0; i < list.length; i++) {
      const body = list[i];
      if (body.kind === 'river') {
        const r = body.halfWidthM + bestAbs;
        const rMinX = (body.ax < body.bx ? body.ax : body.bx) - r;
        const rMaxX = (body.ax > body.bx ? body.ax : body.bx) + r;
        if (wx < rMinX || wx > rMaxX) continue;
        const rMinZ = (body.az < body.bz ? body.az : body.bz) - r;
        const rMaxZ = (body.az > body.bz ? body.az : body.bz) + r;
        if (wz < rMinZ || wz > rMaxZ) continue;

        const abx = body.bx - body.ax;
        const abz = body.bz - body.az;
        const lenSq = abx * abx + abz * abz;
        let t = 0;
        if (lenSq > 1e-6) {
          t = ((wx - body.ax) * abx + (wz - body.az) * abz) / lenSq;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
        }
        const cx = body.ax + abx * t;
        const cz = body.az + abz * t;
        const sd = Math.hypot(wx - cx, wz - cz) - body.halfWidthM;
        const ad = Math.abs(sd);
        if (ad < bestAbs) {
          bestAbs = ad;
          bestSigned = sd;
          bestWaterY = body.ay + (body.by - body.ay) * t;
          bestKind = body.waterKind ?? inferRiverKindFromHalfWidth(body.halfWidthM);
          bestBody = body;
          bestDepth = body.depthM;
          bestBankW = Math.max(1, body.bankOuterM - body.halfWidthM);
        }
      } else {
        if (
          wx < body.minX - bestAbs ||
          wx > body.maxX + bestAbs ||
          wz < body.minZ - bestAbs ||
          wz > body.maxZ + bestAbs
        ) {
          continue;
        }
        let edgeD = minEdgeDistXZ(wx, wz, body.outer, bestAbs);
        if (body.inners.length > 0) {
          for (let h = 0; h < body.inners.length; h++) {
            const hd = minEdgeDistXZ(wx, wz, body.inners[h], edgeD);
            if (hd < edgeD) edgeD = hd;
          }
        }
        if (edgeD >= bestAbs) continue;
        let inside = pointInRingXZ(wx, wz, body.outer);
        if (inside && body.inners.length > 0) {
          for (let h = 0; h < body.inners.length; h++) {
            if (pointInRingXZ(wx, wz, body.inners[h])) {
              inside = false;
              break;
            }
          }
        }
        bestAbs = edgeD;
        bestSigned = inside ? -edgeD : edgeD;
        bestWaterY = evalAreaSurfaceY(body, wx, wz);
        bestKind = body.waterKind;
        bestBody = body;
        bestDepth = body.maxDepthM;
        bestBankW = body.bankFalloffM;
      }
    }
  };

  const globalList = index.grid.get(-1);
  if (globalList) scan(globalList);
  const localList = index.grid.get(
    packCellKey(Math.floor(wx / index.cellSizeM), Math.floor(wz / index.cellSizeM)),
  );
  if (localList) scan(localList);

  if (!bestBody || !bestKind) return null;
  return {
    signedDistM: bestSigned,
    surfaceY: bestWaterY,
    waterKind: bestKind,
    body: bestBody,
    depthM: bestDepth,
    beachWidthFactor: beachWidthNoiseFactor(wx, wz),
    bankWidthM: bestBankW,
  };
}

/** Builds a lightweight spatial grid index over water carve bodies for O(1) per-vertex queries. */
export function createWaterCarveIndex(
  bodies: ReadonlyArray<WaterCarveBody>,
  extraPadM = 0,
  cellSizeM = CARVE_CELL_M,
): WaterCarveIndex {
  const grid = new Map<number, WaterCarveBody[]>();
  let gMinX = Infinity;
  let gMaxX = -Infinity;
  let gMinZ = Infinity;
  let gMaxZ = -Infinity;

  for (let i = 0; i < bodies.length; i++) {
    const body = bodies[i];
    let minX: number;
    let maxX: number;
    let minZ: number;
    let maxZ: number;
    if (body.kind === 'river') {
      const r = body.bankOuterM + extraPadM;
      minX = Math.min(body.ax, body.bx) - r;
      maxX = Math.max(body.ax, body.bx) + r;
      minZ = Math.min(body.az, body.bz) - r;
      maxZ = Math.max(body.az, body.bz) + r;
    } else {
      const r = body.bankFalloffM + extraPadM;
      minX = body.minX - r;
      maxX = body.maxX + r;
      minZ = body.minZ - r;
      maxZ = body.maxZ + r;
    }
    if (minX < gMinX) gMinX = minX;
    if (maxX > gMaxX) gMaxX = maxX;
    if (minZ < gMinZ) gMinZ = minZ;
    if (maxZ > gMaxZ) gMaxZ = maxZ;

    const x0 = Math.floor(minX / cellSizeM);
    const x1 = Math.floor(maxX / cellSizeM);
    const z0 = Math.floor(minZ / cellSizeM);
    const z1 = Math.floor(maxZ / cellSizeM);
    // Avoid exploding huge sea polygons into thousands of tiny cells by capping bucket spans
    if ((x1 - x0 + 1) * (z1 - z0 + 1) > 4096) {
      // Fallback: mark body into global search list via key -1
      let globalList = grid.get(-1);
      if (!globalList) {
        globalList = [];
        grid.set(-1, globalList);
      }
      globalList.push(body);
      continue;
    }
    for (let gz = z0; gz <= z1; gz++) {
      for (let gx = x0; gx <= x1; gx++) {
        const k = packCellKey(gx, gz);
        let list = grid.get(k);
        if (!list) {
          list = [];
          grid.set(k, list);
        }
        list.push(body);
      }
    }
  }

  return { bodies, cellSizeM, minX: gMinX, maxX: gMaxX, minZ: gMinZ, maxZ: gMaxZ, grid };
}

interface CarveEvalState {
  loweredTarget: number;
  raisedTarget: number;
  insideAnyWater: boolean;
}

function isNearOpenBorder(
  wx: number,
  wz: number,
  b?: { minX: number; maxX: number; minZ: number; maxZ: number },
  epsM = 18,
): boolean {
  if (!b) return false;
  return (
    Math.abs(wx - b.minX) <= epsM ||
    Math.abs(wx - b.maxX) <= epsM ||
    Math.abs(wz - b.minZ) <= epsM ||
    Math.abs(wz - b.maxZ) <= epsM
  );
}

function evalCarveAgainstList(
  wx: number,
  wz: number,
  baseH: number,
  bodies: ReadonlyArray<WaterCarveBody>,
  state: CarveEvalState,
): void {
  for (let i = 0; i < bodies.length; i++) {
    const body = bodies[i];
    if (body.kind === 'river') {
      const r = body.bankOuterM;
      const rMinX = (body.ax < body.bx ? body.ax : body.bx) - r;
      const rMaxX = (body.ax > body.bx ? body.ax : body.bx) + r;
      if (wx < rMinX || wx > rMaxX) continue;
      const rMinZ = (body.az < body.bz ? body.az : body.bz) - r;
      const rMaxZ = (body.az > body.bz ? body.az : body.bz) + r;
      if (wz < rMinZ || wz > rMaxZ) continue;

      const abx = body.bx - body.ax;
      const abz = body.bz - body.az;
      const lenSq = abx * abx + abz * abz;
      let t = 0;
      if (lenSq > 1e-6) {
        t = ((wx - body.ax) * abx + (wz - body.az) * abz) / lenSq;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
      }
      const cx = body.ax + abx * t;
      const cz = body.az + abz * t;
      const d = Math.hypot(wx - cx, wz - cz);
      if (d >= body.bankOuterM) continue;

      const waterY = body.ay + (body.by - body.ay) * t;
      if (body.uncapped) {
        const edgeBedDepth = Math.max(0.75, body.depthM * 0.45);
        const centerDepth = Math.max(2.35, body.depthM * 1.15);
        const maxRaise = body.maxRaiseM ?? MANUAL_MAX_RAISE_M;
        const rimEdgeY = waterY + MANUAL_RIM_EDGE_OFFSET_M;
        const rimCrestY = waterY + Math.min(0.42, maxRaise);
        if (d <= body.halfWidthM) {
          state.insideAnyWater = true;
          const rNorm = d / Math.max(0.5, body.halfWidthM);
          const bedDepth = edgeBedDepth + (centerDepth - edgeBedDepth) * (1 - rNorm * rNorm);
          const distFromRim = body.halfWidthM - d;
          const rimSlopeW = Math.min(2.6, Math.max(0.6, body.halfWidthM * 0.32));
          let riverTarget: number;
          if (body.allowRaise && distFromRim < rimSlopeW) {
            const u = distFromRim / Math.max(0.25, rimSlopeW);
            riverTarget = rimEdgeY + (waterY - bedDepth - rimEdgeY) * smoothstep01(u);
          } else {
            riverTarget = waterY - bedDepth;
          }
          if (riverTarget < baseH && riverTarget < state.loweredTarget) {
            state.loweredTarget = riverTarget;
          }
        } else {
          const distOut = d - body.halfWidthM;
          const maxBankW = Math.max(1, body.bankOuterM - body.halfWidthM);
          if (body.allowRaise) {
            const crestDist = Math.min(maxBankW * 0.35, 10.0);
            // Lower high ground gently down to the shoreline rim (natural valley bank; widen when deep cut > 8 m)
            if (baseH > rimEdgeY) {
              const above = baseH - waterY;
              const targetSlope = above > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
              const effCutW = Math.min(maxBankW, Math.max(Math.min(maxBankW, 26), above / targetSlope));
              if (distOut < effCutW) {
                const u = distOut / Math.max(0.5, effCutW);
                const cutTarget = rimEdgeY + (baseH - rimEdgeY) * smoothstep01(u);
                if (cutTarget < baseH && cutTarget < state.loweredTarget) {
                  state.loweredTarget = cutTarget;
                }
              }
            }
            // Raise low ground STRICTLY <= maxRaiseM (0.5 m) only to close tiny shoreline gaps
            if (baseH < rimCrestY) {
              let neededY: number;
              if (distOut <= crestDist) {
                const u = distOut / Math.max(0.5, crestDist);
                neededY = rimEdgeY + (rimCrestY - rimEdgeY) * smoothstep01(u);
              } else {
                const below = rimCrestY - baseH;
                const backSlopeW = Math.min(
                  Math.max(1, maxBankW - crestDist),
                  Math.max(18, below / 0.10),
                );
                const dBack = distOut - crestDist;
                if (dBack < backSlopeW) {
                  const u = dBack / Math.max(0.5, backSlopeW);
                  neededY = rimCrestY + (baseH - rimCrestY) * smoothstep01(u);
                } else {
                  neededY = baseH;
                }
              }
              const cappedY = Math.min(neededY, baseH + maxRaise);
              if (cappedY > baseH && cappedY > state.raisedTarget) {
                state.raisedTarget = cappedY;
              }
            }
          } else {
            const aboveRiver = Math.max(0, baseH - waterY);
            const targetSlope = aboveRiver > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
            const effBankW = Math.min(maxBankW, Math.max(Math.min(maxBankW, 24), aboveRiver / targetSlope));
            if (distOut >= effBankW) continue;
            const u = distOut / Math.max(0.5, effBankW);
            const edgeBed = waterY - edgeBedDepth;
            const riverTarget = edgeBed + (baseH - edgeBed) * smoothstep01(u);
            if (riverTarget < baseH && riverTarget < state.loweredTarget) {
              state.loweredTarget = riverTarget;
            }
          }
        }
        continue;
      }

      let riverTarget: number;
      if (d <= body.halfWidthM) {
        const rNorm = d / Math.max(0.5, body.halfWidthM);
        const depth = body.depthM * (0.45 + 0.55 * (1 - rNorm * rNorm));
        riverTarget = waterY - depth;
      } else {
        const u = (d - body.halfWidthM) / Math.max(0.5, body.bankOuterM - body.halfWidthM);
        const edgeBed = waterY - body.depthM * 0.45;
        riverTarget = edgeBed + (baseH - edgeBed) * smoothstep01(u);
      }
      // Cap total terrain lowered per point to depthM + 1.0 (max 7 m) and gently fade
      // out where a river runs far below a steep hillside so banks never shear into cliffs.
      const rawCut = baseH - riverTarget;
      if (rawCut <= 0) continue;
      let cappedCut = Math.min(rawCut, maxRiverCutM(body.depthM));
      const aboveRiver = baseH - waterY;
      if (aboveRiver > 0 && d > body.halfWidthM) {
        const bankU = (d - body.halfWidthM) / Math.max(1, body.bankOuterM - body.halfWidthM);
        const fade = 1 - smoothstep01(Math.max(0, aboveRiver - body.depthM * 0.8) / Math.max(4, maxRiverCutM(body.depthM) * 2.2));
        cappedCut *= Math.max(fade, (1 - smoothstep01(bankU)) * 0.35);
      }
      if (cappedCut <= 0) continue;
      const cappedTarget = baseH - cappedCut;
      if (cappedTarget < state.loweredTarget) state.loweredTarget = cappedTarget;
    } else {
      const pad = body.bankFalloffM;
      if (
        wx < body.minX - pad ||
        wx > body.maxX + pad ||
        wz < body.minZ - pad ||
        wz > body.maxZ + pad
      ) {
        continue;
      }
      const effWaterY = evalAreaSurfaceY(body, wx, wz);
      // Skip only when this body can neither lower below loweredTarget nor raise a low shore bank
      if (!body.allowRaise && effWaterY - body.maxDepthM >= state.loweredTarget) continue;

      let inside = pointInRingXZ(wx, wz, body.outer);
      if (inside && body.inners.length > 0) {
        for (let h = 0; h < body.inners.length; h++) {
          if (pointInRingXZ(wx, wz, body.inners[h])) {
            inside = false;
            break;
          }
        }
      }
      // Only need edge distance up to bankFalloffM outside, or maxBowlDist inside
      const maxEdgeNeed = inside
        ? Math.max(1, (body.maxDepthM - 0.25) / 0.045 + 1)
        : body.bankFalloffM;
      let edgeD = minEdgeDistXZ(wx, wz, body.outer, maxEdgeNeed);
      if (body.inners.length > 0) {
        for (let h = 0; h < body.inners.length; h++) {
          const hd = minEdgeDistXZ(wx, wz, body.inners[h], Math.min(maxEdgeNeed, edgeD));
          if (hd < edgeD) edgeD = hd;
        }
      }

      if (body.uncapped) {
        const maxRaise = body.maxRaiseM ?? MANUAL_MAX_RAISE_M;
        const rimEdgeY = effWaterY + MANUAL_RIM_EDGE_OFFSET_M;
        const rimCrestY = effWaterY + Math.min(0.45, maxRaise);
        if (body.allowRaise && edgeD <= 0.15) {
          // Exact polygon boundary vertex (immune to ray-casting tie-breaking on corners):
          // embed right inside the shoreline rim so no water edge hangs above ground.
          const openSeaEdge = isNearOpenBorder(wx, wz, body.openWorldBounds, 18);
          if (!openSeaEdge) {
            if (baseH > rimEdgeY && rimEdgeY < state.loweredTarget) {
              state.loweredTarget = rimEdgeY;
            } else if (baseH < rimEdgeY) {
              const cappedY = Math.min(rimEdgeY, baseH + maxRaise);
              if (cappedY > state.raisedTarget) state.raisedTarget = cappedY;
            }
            continue;
          }
        }
        if (inside) {
          state.insideAnyWater = true;
          const bowlDepth = Math.min(body.maxDepthM, 0.55 + edgeD * 0.068);
          const rimW = 2.6;
          const areaTarget =
            body.allowRaise && edgeD < rimW && !isNearOpenBorder(wx, wz, body.openWorldBounds, 18)
              ? rimEdgeY + (effWaterY - bowlDepth - rimEdgeY) * smoothstep01(edgeD / rimW)
              : effWaterY - bowlDepth;
          if (areaTarget < baseH && areaTarget < state.loweredTarget) {
            state.loweredTarget = areaTarget;
          }
        } else if (body.allowRaise) {
          const openSeaEdge = isNearOpenBorder(wx, wz, body.openWorldBounds, 18);
          const crestDist = Math.min(body.bankFalloffM * 0.30, 10.0);

          // Lower high ground gently down to the shoreline rim (widen into valley when cut > 8 m)
          if (baseH > rimEdgeY && edgeD < body.bankFalloffM) {
            const above = Math.max(0, baseH - effWaterY);
            const targetSlope = above > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
            const effCutBank = Math.min(
              body.bankFalloffM,
              Math.max(Math.min(body.bankFalloffM, 30), above / targetSlope),
            );
            if (edgeD < effCutBank) {
              const u = edgeD / Math.max(1, effCutBank);
              const cutTarget = rimEdgeY + (baseH - rimEdgeY) * smoothstep01(u);
              if (cutTarget < baseH && cutTarget < state.loweredTarget) {
                state.loweredTarget = cutTarget;
              }
            }
          }

          // Raise low inland ground (and islands/holes) STRICTLY <= maxRaiseM (0.5 m) to close tiny gaps
          if (!openSeaEdge && baseH < rimCrestY && edgeD < body.bankFalloffM) {
            let neededY: number;
            if (edgeD <= crestDist) {
              const u = edgeD / Math.max(0.5, crestDist);
              neededY = rimEdgeY + (rimCrestY - rimEdgeY) * smoothstep01(u);
            } else {
              const below = rimCrestY - baseH;
              const backSlopeW = Math.min(
                Math.max(1, body.bankFalloffM - crestDist),
                Math.max(20, below / 0.10),
              );
              const dBack = edgeD - crestDist;
              if (dBack < backSlopeW) {
                const u = dBack / Math.max(0.5, backSlopeW);
                neededY = rimCrestY + (baseH - rimCrestY) * smoothstep01(u);
              } else {
                neededY = baseH;
              }
            }
            const cappedY = Math.min(neededY, baseH + maxRaise);
            if (cappedY > baseH && cappedY > state.raisedTarget) {
              state.raisedTarget = cappedY;
            }
          }
        } else {
          const aboveWater = Math.max(0, baseH - effWaterY);
          const targetSlope = aboveWater > MANUAL_DEEP_CUT_WARN_M ? 0.14 : 0.18;
          const effBank = Math.min(
            body.bankFalloffM,
            Math.max(Math.min(body.bankFalloffM, 30), aboveWater / targetSlope),
          );
          if (edgeD >= effBank) continue;
          const u = edgeD / Math.max(1, effBank);
          const shoreBed = effWaterY - 0.55;
          const areaTarget = shoreBed + (baseH - shoreBed) * smoothstep01(u);
          if (areaTarget < baseH && areaTarget < state.loweredTarget) {
            state.loweredTarget = areaTarget;
          }
        }
        continue;
      }

      let areaTarget: number;
      if (inside) {
        const bowlDepth = Math.min(body.maxDepthM, 0.25 + edgeD * 0.045);
        areaTarget = effWaterY - bowlDepth;
      } else if (edgeD < body.bankFalloffM) {
        const u = edgeD / Math.max(1, body.bankFalloffM);
        const shoreBed = effWaterY - 0.30;
        areaTarget = shoreBed + (baseH - shoreBed) * smoothstep01(u);
      } else {
        continue;
      }
      // Smoothly cap terrain cut and softly fade out over a wide elevation band so
      // shorelines always slope organically into beaches without vertical cliff cuts.
      const rawCut = baseH - areaTarget;
      if (rawCut <= 0) continue;
      let cut = Math.min(rawCut, body.maxCutM);
      const aboveWater = baseH - effWaterY;
      if (aboveWater > 0) {
        const fadeStart = body.maxCutM * 0.20;
        const fadeEnd = body.maxCutM * 1.45;
        if (aboveWater >= fadeEnd) {
          cut = 0;
        } else if (aboveWater > fadeStart) {
          const ft = (aboveWater - fadeStart) / Math.max(0.1, fadeEnd - fadeStart);
          cut *= 1 - smoothstep01(ft);
        }
      }
      if (cut <= 0) continue;
      const cappedTarget = baseH - cut;
      if (cappedTarget < state.loweredTarget) state.loweredTarget = cappedTarget;
    }
  }
}

function finalizeCarveDelta(baseH: number, state: CarveEvalState): number {
  if (state.insideAnyWater) {
    // Inside water, bed carving always wins over any nearby bank raise (no dammed mouths)
    return baseH > state.loweredTarget ? baseH - state.loweredTarget : 0;
  }
  const lowerAmt = baseH > state.loweredTarget ? baseH - state.loweredTarget : 0;
  const raiseAmt = state.raisedTarget > baseH ? state.raisedTarget - baseH : 0;
  // Positive = lower terrain, negative = raise terrain
  return lowerAmt - raiseAmt;
}

/** Fast O(1)-bucketed carve delta query using a prebuilt WaterCarveIndex. */
export function computeWaterCarveDeltaIndexed(
  wx: number,
  wz: number,
  baseH: number,
  index: WaterCarveIndex,
): number {
  if (
    index.bodies.length === 0 ||
    wx < index.minX ||
    wx > index.maxX ||
    wz < index.minZ ||
    wz > index.maxZ
  ) {
    return 0;
  }
  const state: CarveEvalState = {
    loweredTarget: baseH,
    raisedTarget: baseH,
    insideAnyWater: false,
  };
  const globalList = index.grid.get(-1);
  if (globalList) {
    evalCarveAgainstList(wx, wz, baseH, globalList, state);
  }
  const bucket = index.grid.get(
    packCellKey(Math.floor(wx / index.cellSizeM), Math.floor(wz / index.cellSizeM)),
  );
  if (bucket) {
    evalCarveAgainstList(wx, wz, baseH, bucket, state);
  }
  return finalizeCarveDelta(baseH, state);
}

/**
 * Computes how many meters to LOWER terrain (or negative to RAISE low shore banks in manual mode)
 * at (wx, wz) given pre-carve `baseH`.
 */
export function computeWaterCarveDelta(
  wx: number,
  wz: number,
  baseH: number,
  bodies: ReadonlyArray<WaterCarveBody>,
): number {
  if (bodies.length === 0) return 0;
  const state: CarveEvalState = {
    loweredTarget: baseH,
    raisedTarget: baseH,
    insideAnyWater: false,
  };
  evalCarveAgainstList(wx, wz, baseH, bodies, state);
  return finalizeCarveDelta(baseH, state);
}

export function defaultAreaMaxCutM(kind: WaterKind): number {
  switch (kind) {
    case 'sea':
      return 6.0;
    case 'wetland':
      return 1.5;
    case 'reservoir':
    case 'basin':
      return 8.0;
    default:
      return 5.0;
  }
}

export function buildAreaCarveBody(
  area: ResolvedWaterArea,
  opts?: { steep?: boolean; maxCutM?: number },
): AreaCarveBody {
  const bb = bboxOfRing(area.outer);
  const span = Math.hypot(bb.maxX - bb.minX, bb.maxZ - bb.minZ);
  const steep = opts?.steep ?? false;
  const baseMaxDepthM =
    area.kind === 'sea'
      ? 6.0
      : area.kind === 'wetland'
        ? 1.4
        : Math.max(1.8, Math.min(5.5, 1.5 + span * 0.015));
  const maxDepthM = steep ? Math.min(baseMaxDepthM, 1.8) : baseMaxDepthM;
  const baseMaxCutM = opts?.maxCutM ?? defaultAreaMaxCutM(area.kind);
  const maxCutM = steep ? Math.min(baseMaxCutM, 2.5) : baseMaxCutM;
  const baseBankFalloffM =
    area.kind === 'sea'
      ? 58
      : area.kind === 'wetland'
        ? 24
        : Math.max(30, Math.min(64, 24 + span * 0.06));
  // Ensure bank slope stays gentle (<= ~12 deg) so terrain never triggers cliff walls on shorelines
  const minSlopeFalloffM = Math.min(72, (maxCutM * 1.5) / 0.22);
  const bankFalloffM = Math.max(baseBankFalloffM, minSlopeFalloffM);
  return {
    kind: 'area',
    id: area.id,
    waterKind: area.kind,
    waterY: area.waterY,
    maxDepthM,
    maxCutM,
    bankFalloffM,
    steep,
    outer: area.outer,
    inners: area.inners,
    ...bb,
  };
}

export function buildRiverCarveBodies(river: ResolvedWaterRiver): RiverCarveBody[] {
  const out: RiverCarveBody[] = [];
  const bankOuterM = computeRiverBankOuterM(river.halfWidthM, river.depthM);
  for (let i = 0; i < river.pts.length - 1; i++) {
    out.push({
      kind: 'river',
      id: river.id,
      ax: river.pts[i].x,
      az: river.pts[i].z,
      ay: river.ys[i],
      bx: river.pts[i + 1].x,
      bz: river.pts[i + 1].z,
      by: river.ys[i + 1],
      halfWidthM: river.halfWidthM,
      bankOuterM,
      depthM: river.depthM,
    });
  }
  return out;
}

/**
 * Generates a compact R8 texture buffer (0 = dry, 1..255 = carved/submerged bed intensity)
 * for darkening underwater terrain beds & blending baked satellite water pixels.
 */
export function sampleWaterBedMask(
  bodies: ReadonlyArray<WaterCarveBody>,
  minX: number,
  minZ: number,
  sizeM: number,
  sampleBaseH: (wx: number, wz: number) => number,
  maskSize = 64,
  preIndex?: WaterCarveIndex,
): Uint8Array {
  const out = new Uint8Array(maskSize * maskSize);
  if (bodies.length === 0) return out;
  const idx = preIndex ?? createWaterCarveIndex(bodies);
  if (
    idx.maxX < minX ||
    idx.minX > minX + sizeM ||
    idx.maxZ < minZ ||
    idx.minZ > minZ + sizeM
  ) {
    return out;
  }
  for (let z = 0; z < maskSize; z++) {
    const wz = minZ + ((z + 0.5) / maskSize) * sizeM;
    for (let x = 0; x < maskSize; x++) {
      const wx = minX + ((x + 0.5) / maskSize) * sizeM;
      const baseH = sampleBaseH(wx, wz);
      const delta = computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);
      if (delta > 0.08) {
        out[z * maskSize + x] = Math.min(255, Math.round((delta / 4.0) * 255));
      }
    }
  }
  return out;
}

/** Converts an OSM LatLon polygon ring into XZ points. */
export function ringLatLonToXZ(ring: ReadonlyArray<LatLon>, origin: WorldOrigin): XZPt[] {
  return ring.map((p) => latLonToWorld(p.lat, p.lon, origin));
}

export function tileWorldBounds(tile: TileCoord, origin: WorldOrigin, tileBoundsFn: (t: TileCoord) => { north: number; south: number; west: number; east: number }): TileWorldBounds {
  const b = tileBoundsFn(tile);
  const nw = latLonToWorld(b.north, b.west, origin);
  const se = latLonToWorld(b.south, b.east, origin);
  return { minX: nw.x, minZ: nw.z, maxX: se.x, maxZ: se.z };
}

export function hashTileKey(key: string): number {
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) % 65536;
}
