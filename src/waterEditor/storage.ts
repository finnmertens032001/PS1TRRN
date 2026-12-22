/**
 * Per-location autosave (localStorage) and validated JSON export/import for manual water shapes.
 * Safe in Node tests when given a StorageLike mock.
 */

import type { LatLon } from '../core/geo';
import {
  DEFAULT_LINE_WIDTH_M,
  isLineWaterKind,
  isPolygonWaterKind,
  type ManualWaterShape,
  type WaterEditorDocument,
} from './types';

export const WATER_STORAGE_PREFIX = 'rtw-psx:manual-water:v1:';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    // Private browsing or blocked storage
  }
  return null;
}

function isValidLatLon(raw: unknown): raw is LatLon {
  if (!raw || typeof raw !== 'object') return false;
  const p = raw as Record<string, unknown>;
  return (
    typeof p.lat === 'number' &&
    typeof p.lon === 'number' &&
    Number.isFinite(p.lat) &&
    Number.isFinite(p.lon) &&
    p.lat >= -90 &&
    p.lat <= 90 &&
    p.lon >= -180 &&
    p.lon <= 180
  );
}

function parseRing(raw: unknown, minLen: number): LatLon[] | null {
  if (!Array.isArray(raw)) return null;
  const pts: LatLon[] = [];
  for (const item of raw) {
    if (!isValidLatLon(item)) return null;
    pts.push({ lat: item.lat, lon: item.lon });
  }
  if (pts.length < minLen) return null;
  return pts;
}

function parseShape(raw: unknown): ManualWaterShape | null {
  if (!raw || typeof raw !== 'object') return null;
  const o = raw as Record<string, unknown>;
  const id = typeof o.id === 'string' && o.id.trim().length > 0 ? o.id.trim() : null;
  if (!id) return null;
  const name = typeof o.name === 'string' && o.name.trim().length > 0 ? o.name.trim() : undefined;

  if (o.tool === 'polygon') {
    if (typeof o.kind !== 'string' || !isPolygonWaterKind(o.kind)) return null;
    const outer = parseRing(o.outer, 3);
    if (!outer) return null;
    const holes: LatLon[][] = [];
    if (Array.isArray(o.holes)) {
      for (const h of o.holes) {
        const parsed = parseRing(h, 3);
        if (parsed) holes.push(parsed);
      }
    }
    return {
      id,
      ...(name !== undefined ? { name } : {}),
      tool: 'polygon',
      kind: o.kind,
      outer,
      holes,
      ...(o.reverseFlow === true ? { reverseFlow: true } : {}),
    };
  }

  if (o.tool === 'line') {
    if (typeof o.kind !== 'string' || !isLineWaterKind(o.kind)) return null;
    const points = parseRing(o.points, 2);
    if (!points) return null;
    const widthM =
      typeof o.widthM === 'number' && Number.isFinite(o.widthM)
        ? Math.max(1, Math.min(400, o.widthM))
        : DEFAULT_LINE_WIDTH_M[o.kind];
    return {
      id,
      ...(name !== undefined ? { name } : {}),
      tool: 'line',
      kind: o.kind,
      points,
      widthM,
      ...(o.reverseFlow === true ? { reverseFlow: true } : {}),
    };
  }

  return null;
}

export function serializeWaterDoc(doc: WaterEditorDocument): string {
  return JSON.stringify(doc, null, 2);
}

/**
 * Validates and parses JSON text into a WaterEditorDocument.
 * Also accepts `{ shapes: [...] }` when importing shapes exported from another session.
 */
export function parseWaterDocJson(
  text: string,
  fallbackMeta?: Pick<WaterEditorDocument, 'locationKey' | 'center' | 'gridSize' | 'zoom'>,
): { doc: WaterEditorDocument } | { error: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    return { error: `Invalid JSON: ${err instanceof Error ? err.message : String(err)}` };
  }

  if (!parsed || typeof parsed !== 'object') {
    return { error: 'JSON root must be an object' };
  }
  const obj = parsed as Record<string, unknown>;
  if (!Array.isArray(obj.shapes)) {
    return { error: 'Missing "shapes" array' };
  }

  const shapes: ManualWaterShape[] = [];
  let skipped = 0;
  for (const item of obj.shapes) {
    const s = parseShape(item);
    if (s) shapes.push(s);
    else skipped++;
  }
  if (obj.shapes.length > 0 && shapes.length === 0) {
    return { error: `No valid water shapes found (${skipped} invalid entries)` };
  }

  const center = isValidLatLon(obj.center)
    ? { lat: obj.center.lat, lon: obj.center.lon }
    : fallbackMeta?.center ?? { lat: 0, lon: 0 };
  const gridSize =
    typeof obj.gridSize === 'number' && Number.isFinite(obj.gridSize) && obj.gridSize > 0
      ? Math.round(obj.gridSize)
      : fallbackMeta?.gridSize ?? 5;
  const zoom =
    typeof obj.zoom === 'number' && Number.isFinite(obj.zoom) && obj.zoom > 0
      ? Math.round(obj.zoom)
      : fallbackMeta?.zoom ?? 13;
  const locationKey =
    typeof obj.locationKey === 'string' && obj.locationKey.length > 0
      ? obj.locationKey
      : fallbackMeta?.locationKey ?? `${center.lat.toFixed(4)},${center.lon.toFixed(4)}|g${gridSize}|z${zoom}`;

  return {
    doc: {
      version: 1,
      locationKey,
      center,
      gridSize,
      zoom,
      updatedAt:
        typeof obj.updatedAt === 'number' && Number.isFinite(obj.updatedAt)
          ? obj.updatedAt
          : Date.now(),
      shapes,
    },
  };
}

export function saveWaterDoc(
  doc: WaterEditorDocument,
  storage: StorageLike | null = getDefaultStorage(),
): boolean {
  if (!storage) return false;
  try {
    const payload: WaterEditorDocument = { ...doc, version: 1, updatedAt: Date.now() };
    storage.setItem(WATER_STORAGE_PREFIX + doc.locationKey, serializeWaterDoc(payload));
    return true;
  } catch {
    return false;
  }
}

export function loadWaterDoc(
  locationKey: string,
  storage: StorageLike | null = getDefaultStorage(),
): WaterEditorDocument | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(WATER_STORAGE_PREFIX + locationKey);
    if (!raw) return null;
    const res = parseWaterDocJson(raw);
    if ('error' in res) return null;
    return res.doc;
  } catch {
    return null;
  }
}

export function deleteWaterDoc(
  locationKey: string,
  storage: StorageLike | null = getDefaultStorage(),
): void {
  if (!storage) return;
  try {
    storage.removeItem(WATER_STORAGE_PREFIX + locationKey);
  } catch {
    // ignore
  }
}
