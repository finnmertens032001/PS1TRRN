/**
 * Phase 3 Smart Selection (pure, zero DOM/Three.js):
 * - Cross-tile magic wand flood fill on a stitched satellite RGBA buffer
 * - Outer contour + interior island/hole extraction via marching squares
 * - Chaikin + Douglas-Peucker smoothing into an editable lat/lon PolygonWaterShape
 * - Automatic water-type guessing (sea/ocean, lake, pond, wide_river, river, canal, stream)
 * - OSM water suggestion extractor (strictly suggestions — never auto-generated!)
 */

import { worldToLatLon, type LatLon } from '../core/geo';
import { clamp } from '../core/math';
import { signedAreaXZ, simplifyPolyline, type XZPt } from '../terrain/waterModel';
import { collectKnownOsmWater } from '../worldBake/polishWorld';
import type { WorldBoundsM, WorldData } from '../worldBake/types';
import { smoothRingChaikin } from '../worldCells/cellWater';
import {
  approxPolygonAreaM2,
  createShapeId,
  DEFAULT_LINE_WIDTH_M,
  type ManualLineWaterKind,
  type ManualPolygonWaterKind,
  type ManualWaterShape,
  type PolygonWaterShape,
} from './types';

export interface RgbaBuffer {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array;
}

export interface MagicWandOptions {
  /** Color distance tolerance (0..100, mapped to perceptual weighted RGB distance). */
  tolerance: number;
  /** Smoothing iterations (Chaikin passes, default 2). */
  smoothIterations?: number;
  /** Simplification tolerance in meters (default 14). */
  simplifyTolM?: number;
  /** Max pixel count guard so clicking land/sky never stalls the browser (default 220_000). */
  maxPixels?: number;
}

export interface MagicWandResult {
  shape: PolygonWaterShape;
  pixelCount: number;
  mask: Uint8Array;
  maskWidth: number;
  maskHeight: number;
  touchesBorder: boolean;
}

function ringBBox(ring: ReadonlyArray<XZPt>) {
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

/**
 * Guesses a sensible manual polygon water kind from area, shape elongation,
 * border contact, and optional DEM median elevation.
 */
export function guessPolygonWaterKind(
  outerXZ: ReadonlyArray<XZPt>,
  bounds: WorldBoundsM,
  medianElevM?: number | null,
): ManualPolygonWaterKind {
  const bb = ringBBox(outerXZ);
  const bw = Math.max(1, bb.maxX - bb.minX);
  const bh = Math.max(1, bb.maxZ - bb.minZ);
  const area = Math.abs(signedAreaXZ(outerXZ));
  const edgeEps = 60;
  const touchesEdge =
    bb.minX <= bounds.minX + edgeEps ||
    bb.maxX >= bounds.maxX - edgeEps ||
    bb.minZ <= bounds.minZ + edgeEps ||
    bb.maxZ >= bounds.maxZ - edgeEps;

  const isLow = medianElevM === null || medianElevM === undefined || medianElevM <= 6;
  if (touchesEdge && isLow && area >= 200_000) {
    return area >= 4_000_000 ? 'ocean' : 'sea';
  }

  // Elongated narrow polygon -> wide river
  let perim = 0;
  for (let i = 0; i < outerXZ.length; i++) {
    const a = outerXZ[i];
    const b = outerXZ[(i + 1) % outerXZ.length];
    perim += Math.hypot(b.x - a.x, b.z - a.z);
  }
  const compactness = perim > 1e-3 ? (4 * Math.PI * area) / (perim * perim) : 1;
  const aspect = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
  if (compactness < 0.2 && aspect > 2.6 && area >= 35_000) {
    return 'wide_river';
  }

  if (area < 35_000) return 'pond';
  return 'lake';
}

export function guessLineWaterKind(osmKind: string, widthM: number): ManualLineWaterKind {
  if (osmKind === 'canal') return 'canal';
  if (osmKind === 'stream' || widthM <= 9) return 'stream';
  return 'river';
}

/**
 * Flood fills pixels similar to the seed pixel across the full stitched RGBA buffer
 * (cross-tile seams are seamless because it operates directly on the stitched mosaic).
 */
export function floodFillWaterMask(
  img: RgbaBuffer,
  seedX: number,
  seedY: number,
  tolerance: number,
  maxPixels = 260_000,
): { mask: Uint8Array; pixelCount: number; touchesBorder: boolean; minX: number; minY: number; maxX: number; maxY: number } {
  const { width: w, height: h, data } = img;
  const sx = clamp(Math.floor(seedX), 0, w - 1);
  const sy = clamp(Math.floor(seedY), 0, h - 1);
  const mask = new Uint8Array(w * h);

  // Use tiny 3x3 average at seed to avoid landing on a single noisy JPEG pixel
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let sc = 0;
  for (let dy = -1; dy <= 1; dy++) {
    const ny = clamp(sy + dy, 0, h - 1);
    for (let dx = -1; dx <= 1; dx++) {
      const nx = clamp(sx + dx, 0, w - 1);
      const o = (ny * w + nx) * 4;
      sr += data[o];
      sg += data[o + 1];
      sb += data[o + 2];
      sc++;
    }
  }
  sr /= sc;
  sg /= sc;
  sb /= sc;

  // Perceptual weighted Euclidean distance threshold (tolerance 0..100 -> ~8..135)
  const maxDist = Math.max(4, tolerance * 1.45);
  const maxDistSq = maxDist * maxDist;

  // Weighted RGB distance (slightly emphasizes blue/green water hue separation)
  const colorOk = (idx: number): boolean => {
    const o = idx * 4;
    const dr = data[o] - sr;
    const dg = data[o + 1] - sg;
    const db = data[o + 2] - sb;
    const d2 = dr * dr * 0.30 + dg * dg * 0.40 + db * db * 0.50;
    return d2 <= maxDistSq;
  };

  const queue = new Int32Array(Math.min(w * h, maxPixels + 16));
  let head = 0;
  let tail = 0;
  const startIdx = sy * w + sx;
  mask[startIdx] = 1;
  queue[tail++] = startIdx;

  let touchesBorder = false;
  let minX = sx;
  let maxX = sx;
  let minY = sy;
  let maxY = sy;

  while (head < tail && tail < maxPixels) {
    const idx = queue[head++];
    const x = idx % w;
    const y = (idx - x) / w;
    if (x === 0 || x === w - 1 || y === 0 || y === h - 1) touchesBorder = true;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;

    if (x > 0) {
      const n = idx - 1;
      if (!mask[n] && colorOk(n)) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (x + 1 < w) {
      const n = idx + 1;
      if (!mask[n] && colorOk(n)) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y > 0) {
      const n = idx - w;
      if (!mask[n] && colorOk(n)) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y + 1 < h) {
      const n = idx + w;
      if (!mask[n] && colorOk(n)) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
  }

  return { mask, pixelCount: tail, touchesBorder, minX, minY, maxX, maxY };
}

/** Traces outer & hole contours from a binary mask using marching squares in world XZ coordinates. */
function traceMaskContoursXZ(
  mask: Uint8Array,
  w: number,
  h: number,
  minPxX: number,
  minPxY: number,
  maxPxX: number,
  maxPxY: number,
  bounds: WorldBoundsM,
): { outers: XZPt[][]; holes: XZPt[][] } {
  const x0 = Math.max(0, minPxX - 1);
  const y0 = Math.max(0, minPxY - 1);
  const x1 = Math.min(w - 1, maxPxX + 1);
  const y1 = Math.min(h - 1, maxPxY + 1);
  const cellW = bounds.widthM / w;
  const cellH = bounds.depthM / h;

  const sample = (px: number, py: number): number => {
    if (px < 0 || px >= w || py < 0 || py >= h) return 0;
    return mask[py * w + px] ? 1 : 0;
  };

  const edgePt = (cx: number, cy: number, edge: number): XZPt => {
    const wx = bounds.minX + (cx + 0.5) * cellW;
    const wz = bounds.minZ + (cy + 0.5) * cellH;
    // 0=N, 1=E, 2=S, 3=W
    if (edge === 0) return { x: wx + cellW * 0.5, z: wz };
    if (edge === 1) return { x: wx + cellW, z: wz + cellH * 0.5 };
    if (edge === 2) return { x: wx + cellW * 0.5, z: wz + cellH };
    return { x: wx, z: wz + cellH * 0.5 };
  };

  const MS_TABLE: ReadonlyArray<ReadonlyArray<[number, number]>> = [
    [],
    [[0, 3]],
    [[1, 0]],
    [[1, 3]],
    [[2, 1]],
    [[0, 3], [2, 1]],
    [[2, 0]],
    [[2, 3]],
    [[3, 2]],
    [[0, 2]],
    [[1, 0], [3, 2]],
    [[1, 2]],
    [[3, 1]],
    [[0, 1]],
    [[3, 0]],
    [],
  ];

  const segments: Array<[XZPt, XZPt]> = [];
  for (let cy = y0 - 1; cy <= y1; cy++) {
    for (let cx = x0 - 1; cx <= x1; cx++) {
      const tl = sample(cx, cy);
      const tr = sample(cx + 1, cy);
      const br = sample(cx + 1, cy + 1);
      const bl = sample(cx, cy + 1);
      const code = tl | (tr << 1) | (br << 2) | (bl << 3);
      const pairs = MS_TABLE[code];
      for (const [e0, e1] of pairs) {
        segments.push([edgePt(cx, cy, e0), edgePt(cx, cy, e1)]);
      }
    }
  }

  const keyOf = (p: XZPt) => `${Math.round(p.x * 4)},${Math.round(p.z * 4)}`;
  const byStart = new Map<string, number[]>();
  for (let i = 0; i < segments.length; i++) {
    const k = keyOf(segments[i][0]);
    const list = byStart.get(k);
    if (list) list.push(i);
    else byStart.set(k, [i]);
  }

  const used = new Uint8Array(segments.length);
  const outers: Array<{ ring: XZPt[]; area: number }> = [];
  const holes: Array<{ ring: XZPt[]; area: number }> = [];
  const minHoleArea = cellW * cellH * 6;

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
      if (area > 0) outers.push({ ring, area });
      else if (Math.abs(area) >= minHoleArea) holes.push({ ring, area: Math.abs(area) });
    }
  }

  outers.sort((a, b) => b.area - a.area);
  holes.sort((a, b) => b.area - a.area);
  return {
    outers: outers.map((o) => o.ring),
    holes: holes.map((ho) => ho.ring),
  };
}

function stripClosingDup(ring: XZPt[]): XZPt[] {
  const out = ring.slice();
  if (
    out.length >= 4 &&
    Math.hypot(out[0].x - out[out.length - 1].x, out[0].z - out[out.length - 1].z) < 0.5
  ) {
    out.pop();
  }
  return out;
}

/**
 * Runs Magic Wand flood fill + contour extraction + smoothing + water-kind guess
 * starting at normalized map coordinates (u, v in [0, 1]).
 */
export function runMagicWand(
  img: RgbaBuffer,
  world: WorldData,
  u: number,
  v: number,
  opts: MagicWandOptions,
): MagicWandResult | null {
  const sx = clamp(Math.floor(u * img.width), 0, img.width - 1);
  const sy = clamp(Math.floor(v * img.height), 0, img.height - 1);
  const fill = floodFillWaterMask(img, sx, sy, opts.tolerance, opts.maxPixels ?? 260_000);
  if (fill.pixelCount < 6) return null;

  const contours = traceMaskContoursXZ(
    fill.mask,
    img.width,
    img.height,
    fill.minX,
    fill.minY,
    fill.maxX,
    fill.maxY,
    world.worldBounds,
  );
  if (contours.outers.length === 0) return null;

  const smoothIt = opts.smoothIterations ?? 2;
  const simpTol = opts.simplifyTolM ?? Math.max(10, (world.worldBounds.widthM / img.width) * 1.15);

  const smoothOuter = simplifyPolyline(smoothRingChaikin(contours.outers[0], smoothIt), simpTol, 260);
  const outerXZ = stripClosingDup(smoothOuter);
  if (outerXZ.length < 3) return null;

  const holeXZs: XZPt[][] = [];
  for (const h of contours.holes.slice(0, 12)) {
    const sh = stripClosingDup(simplifyPolyline(smoothRingChaikin(h, Math.min(1, smoothIt)), simpTol, 96));
    if (sh.length >= 3) holeXZs.push(sh);
  }

  const kind = guessPolygonWaterKind(outerXZ, world.worldBounds, null);
  const toLL = (p: XZPt): LatLon => worldToLatLon(p.x, p.z, world.origin);
  const shape: PolygonWaterShape = {
    id: createShapeId('wand'),
    tool: 'polygon',
    kind,
    outer: outerXZ.map(toLL),
    holes: holeXZs.map((h) => h.map(toLL)),
  };

  return {
    shape,
    pixelCount: fill.pixelCount,
    mask: fill.mask,
    maskWidth: img.width,
    maskHeight: img.height,
    touchesBorder: fill.touchesBorder,
  };
}

export interface OsmWaterSuggestion {
  id: string;
  label: string;
  shape: ManualWaterShape;
}

/**
 * Extracts faint OSM water suggestions from the baked world WITHOUT turning them
 * into active water. Users can click any suggestion to accept it into their manual doc.
 */
export function extractOsmSuggestions(world: WorldData): OsmWaterSuggestion[] {
  const known = collectKnownOsmWater(world);
  const out: OsmWaterSuggestion[] = [];
  const toLL = (p: XZPt): LatLon => worldToLatLon(p.x, p.z, world.origin);

  for (const a of known.areas) {
    const outerXZ = stripClosingDup(simplifyPolyline(a.outer, 12, 180));
    if (outerXZ.length < 3) continue;
    const outerLL = outerXZ.map(toLL);
    const holesLL = a.inners
      .map((h) => stripClosingDup(simplifyPolyline(h, 12, 80)))
      .filter((h) => h.length >= 3)
      .map((h) => h.map(toLL));

    const kind: ManualPolygonWaterKind =
      a.kind === 'sea'
        ? approxPolygonAreaM2(outerLL) >= 4_000_000
          ? 'ocean'
          : 'sea'
        : a.kind === 'riverbank'
          ? 'wide_river'
          : guessPolygonWaterKind(outerXZ, world.worldBounds, null);

    out.push({
      id: `osm_a_${a.id}`,
      label: `OSM ${kind}`,
      shape: {
        id: createShapeId('osm'),
        tool: 'polygon',
        kind,
        outer: outerLL,
        holes: holesLL,
      },
    });
  }

  for (const r of known.rivers) {
    const ptsXZ = simplifyPolyline(r.pts, 14, 160);
    if (ptsXZ.length < 2) continue;
    const widthM = clamp(Math.round(r.halfWidthM * 2), 2, 200);
    const kind = guessLineWaterKind(r.kind, widthM);
    out.push({
      id: `osm_r_${r.id}`,
      label: `OSM ${kind}`,
      shape: {
        id: createShapeId('osm'),
        tool: 'line',
        kind,
        points: ptsXZ.map(toLL),
        widthM: widthM || DEFAULT_LINE_WIDTH_M[kind],
      },
    });
  }

  return out;
}
