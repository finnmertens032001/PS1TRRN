/**
 * Serializable data model for manual Water Editor shapes stored in lat/lon.
 * ZERO DOM or Three.js imports so it stays unit-testable in Node.
 */

import type { LatLon } from '../core/geo';
import type { WorldData } from '../worldBake/types';

export type ManualPolygonWaterKind = 'lake' | 'pond' | 'sea' | 'ocean' | 'wide_river';
export type ManualLineWaterKind = 'river' | 'canal' | 'stream';
export type ManualWaterKind = ManualPolygonWaterKind | ManualLineWaterKind;

export const POLYGON_WATER_KINDS: readonly ManualPolygonWaterKind[] = [
  'lake',
  'pond',
  'sea',
  'ocean',
  'wide_river',
];

export const LINE_WATER_KINDS: readonly ManualLineWaterKind[] = [
  'river',
  'canal',
  'stream',
];

export const DEFAULT_LINE_WIDTH_M: Readonly<Record<ManualLineWaterKind, number>> = {
  river: 24,
  canal: 14,
  stream: 6,
};

export const WATER_KIND_LABELS: Readonly<Record<ManualWaterKind, string>> = {
  lake: 'Lake',
  pond: 'Pond',
  sea: 'Sea',
  ocean: 'Ocean',
  wide_river: 'Wide river',
  river: 'River',
  canal: 'Canal',
  stream: 'Stream',
};

export const WATER_KIND_COLORS: Readonly<
  Record<ManualWaterKind, { fill: string; stroke: string }>
> = {
  lake: { fill: 'rgba(56, 132, 186, 0.44)', stroke: '#6cb8eb' },
  pond: { fill: 'rgba(66, 152, 168, 0.48)', stroke: '#7cd0de' },
  sea: { fill: 'rgba(30, 88, 152, 0.48)', stroke: '#5096e0' },
  ocean: { fill: 'rgba(22, 66, 128, 0.52)', stroke: '#4482cc' },
  wide_river: { fill: 'rgba(48, 128, 168, 0.46)', stroke: '#68c0e4' },
  river: { fill: 'rgba(54, 140, 184, 0.52)', stroke: '#76c8f2' },
  canal: { fill: 'rgba(72, 148, 156, 0.52)', stroke: '#86d6de' },
  stream: { fill: 'rgba(84, 164, 198, 0.56)', stroke: '#9cdcf8' },
};

export interface PolygonWaterShape {
  id: string;
  name?: string;
  tool: 'polygon';
  kind: ManualPolygonWaterKind;
  outer: LatLon[];
  holes: LatLon[][];
  reverseFlow?: boolean;
}

export interface LineWaterShape {
  id: string;
  name?: string;
  tool: 'line';
  kind: ManualLineWaterKind;
  points: LatLon[];
  widthM: number;
  reverseFlow?: boolean;
}

export type ManualWaterShape = PolygonWaterShape | LineWaterShape;

export interface WaterEditorDocument {
  version: 1;
  locationKey: string;
  center: LatLon;
  gridSize: number;
  zoom: number;
  updatedAt: number;
  shapes: ManualWaterShape[];
}

export function isPolygonShape(shape: ManualWaterShape): shape is PolygonWaterShape {
  return shape.tool === 'polygon';
}

export function isLineShape(shape: ManualWaterShape): shape is LineWaterShape {
  return shape.tool === 'line';
}

export function isPolygonWaterKind(kind: string): kind is ManualPolygonWaterKind {
  return (POLYGON_WATER_KINDS as readonly string[]).includes(kind);
}

export function isLineWaterKind(kind: string): kind is ManualLineWaterKind {
  return (LINE_WATER_KINDS as readonly string[]).includes(kind);
}

export function locationKeyForWorld(
  world: Pick<WorldData, 'center' | 'gridSize' | 'zoom'>,
): string {
  return makeLocationKey(world.center.lat, world.center.lon, world.gridSize, world.zoom);
}

export function makeLocationKey(
  lat: number,
  lon: number,
  gridSize: number,
  zoom: number,
): string {
  return `${lat.toFixed(4)},${lon.toFixed(4)}|g${gridSize}|z${zoom}`;
}

export function createEmptyWaterDoc(
  world: Pick<WorldData, 'center' | 'gridSize' | 'zoom'>,
): WaterEditorDocument {
  return {
    version: 1,
    locationKey: locationKeyForWorld(world),
    center: { lat: world.center.lat, lon: world.center.lon },
    gridSize: world.gridSize,
    zoom: world.zoom,
    updatedAt: Date.now(),
    shapes: [],
  };
}

let idCounter = 0;

export function createShapeId(prefix = 'w'): string {
  idCounter += 1;
  return `${prefix}_${Date.now().toString(36)}_${idCounter.toString(36)}_${Math.random()
    .toString(36)
    .slice(2, 6)}`;
}

export function cloneLatLon(p: LatLon): LatLon {
  return { lat: p.lat, lon: p.lon };
}

export function cloneShape(shape: ManualWaterShape): ManualWaterShape {
  if (shape.tool === 'polygon') {
    return {
      id: shape.id,
      ...(shape.name !== undefined ? { name: shape.name } : {}),
      tool: 'polygon',
      kind: shape.kind,
      outer: shape.outer.map(cloneLatLon),
      holes: shape.holes.map((h) => h.map(cloneLatLon)),
      ...(shape.reverseFlow ? { reverseFlow: true } : {}),
    };
  }
  return {
    id: shape.id,
    ...(shape.name !== undefined ? { name: shape.name } : {}),
    tool: 'line',
    kind: shape.kind,
    points: shape.points.map(cloneLatLon),
    widthM: shape.widthM,
    ...(shape.reverseFlow ? { reverseFlow: true } : {}),
  };
}

export function cloneShapes(shapes: ReadonlyArray<ManualWaterShape>): ManualWaterShape[] {
  return shapes.map(cloneShape);
}

/** Approx polygon area in square meters using equirectangular projection around centroid. */
export function approxPolygonAreaM2(ring: ReadonlyArray<LatLon>): number {
  if (ring.length < 3) return 0;
  let lat0 = 0;
  for (const p of ring) lat0 += p.lat;
  lat0 /= ring.length;
  const mPerDegLat = 111320;
  const mPerDegLon = 111320 * Math.cos((lat0 * Math.PI) / 180);
  let area = 0;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const ax = (a.lon - ring[0].lon) * mPerDegLon;
    const ay = (a.lat - ring[0].lat) * mPerDegLat;
    const bx = (b.lon - ring[0].lon) * mPerDegLon;
    const by = (b.lat - ring[0].lat) * mPerDegLat;
    area += ax * by - bx * ay;
  }
  return Math.abs(area) * 0.5;
}

/** Approx polyline length in meters using haversine segments. */
export function approxLineLengthM(pts: ReadonlyArray<LatLon>): number {
  if (pts.length < 2) return 0;
  const R = 6371000;
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1];
    const b = pts[i];
    const dLat = ((b.lat - a.lat) * Math.PI) / 180;
    const dLon = ((b.lon - a.lon) * Math.PI) / 180;
    const la1 = (a.lat * Math.PI) / 180;
    const la2 = (b.lat * Math.PI) / 180;
    const s =
      Math.sin(dLat * 0.5) * Math.sin(dLat * 0.5) +
      Math.cos(la1) * Math.cos(la2) * Math.sin(dLon * 0.5) * Math.sin(dLon * 0.5);
    total += 2 * R * Math.atan2(Math.sqrt(s), Math.sqrt(Math.max(0, 1 - s)));
  }
  return total;
}

export function formatArea(m2: number): string {
  if (m2 >= 1_000_000) return `${(m2 / 1_000_000).toFixed(2)} km²`;
  if (m2 >= 10_000) return `${(m2 / 10_000).toFixed(1)} ha`;
  return `${Math.round(m2)} m²`;
}

export function formatLength(m: number): string {
  if (m >= 1000) return `${(m / 1000).toFixed(2)} km`;
  return `${Math.round(m)} m`;
}
