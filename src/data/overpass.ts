/**
 * Concurrent, IndexedDB-cached Overpass API client with exponential backoff,
 * mirror fallback, delayed retry queue, status reporting, and multipolygon support.
 * ZERO Three.js imports.
 */

import { openTileIdb, type SimpleIdbCache } from './cache';
import type {
  AgriculturalAreaFeature,
  ArtificialAreaFeature,
  BuildingFeature,
  CoastlineFeature,
  OsmChunkData,
  RailwayFeature,
  RoadFeature,
  WaterFeature,
  WaterKind,
  WoodlandFeature,
} from './types';

export interface OverpassBounds {
  south: number;
  west: number;
  north: number;
  east: number;
}

export interface OsmTileStatus {
  state: 'pending' | 'loading' | 'ok' | 'failed';
  source?: 'network' | 'idb' | 'memory';
  roads?: number;
  buildings?: number;
  water?: number;
  areas?: number;
  agricultural?: number;
  railways?: number;
  httpStatus?: number;
  retries: number;
  error?: string;
}

const DEFAULT_MIRRORS = [
  'https://overpass.openstreetmap.fr/api/interpreter',
  'https://overpass-api.de/api/interpreter',
  'https://overpass.kumi.systems/api/interpreter',
];

const IDB_KEY_PREFIX = 'v5:';

const ARTIFICIAL_LANDUSE_RE =
  /^(residential|commercial|industrial|retail|construction|garages|farmyard|quarry|railway|brownfield|landfill|cemetery|port|harbour)$/;
const AGRICULTURAL_LANDUSE_RE =
  /^(farmland|farm|orchard|vineyard|greenhouse_horticulture|plant_nursery|allotments|salt_pond)$/;
const WATER_LANDUSE_RE = /^(reservoir|basin)$/;
const ARTIFICIAL_AMENITY_RE = /^(parking|school|hospital|ferry_terminal)$/;
const ARTIFICIAL_LEISURE_RE = /^(pitch|stadium|sports_centre|golf_course|park|garden|marina|slipway)$/;
const ARTIFICIAL_POWER_RE = /^(plant|substation)$/;
const TARGETED_MAN_MADE_RE =
  /^(works|wastewater_plant|water_works|storage_tank|silo|greenhouse|solar_panel|pier|breakwater|groyne|jetty|quay|wharf|lighthouse)$/;
const TARGETED_RAILWAY_RE = /^(rail|light_rail|tram|subway|narrow_gauge|yard|siding)$/;

const ALL_LANDUSE_UNION =
  '^(residential|commercial|industrial|retail|construction|garages|farmyard|quarry|railway|brownfield|landfill|cemetery|port|harbour|farmland|farm|orchard|vineyard|greenhouse_horticulture|plant_nursery|allotments|basin|reservoir|salt_pond|meadow|forest)$';

export function buildOverpassQuery(b: OverpassBounds): string {
  const bbox = `${b.south.toFixed(6)},${b.west.toFixed(6)},${b.north.toFixed(6)},${b.east.toFixed(6)}`;
  return (
    `[out:json][timeout:45];(` +
    `way["highway"](${bbox});` +
    `way["railway"~"^(rail|light_rail|tram|subway|narrow_gauge|yard|siding)$"](${bbox});` +
    `way["waterway"~"^(river|canal|riverbank|dock|boatyard)$"](${bbox});` +
    `way["water"](${bbox});` +
    `way["natural"~"^(water|coastline|bay|wood|scrub)$"](${bbox});` +
    `way["building"](${bbox});` +
    `way["landuse"~"${ALL_LANDUSE_UNION}"](${bbox});` +
    `way["amenity"~"^(parking|school|hospital|ferry_terminal)$"](${bbox});` +
    `way["leisure"~"^(pitch|stadium|sports_centre|golf_course|park|garden|marina|slipway)$"](${bbox});` +
    `way["man_made"~"^(works|wastewater_plant|water_works|storage_tank|silo|greenhouse|solar_panel|pier|breakwater|groyne|jetty|quay|wharf|lighthouse)$"](${bbox});` +
    `way["aeroway"](${bbox});` +
    `way["power"~"^(plant|substation)$"](${bbox});` +
    `relation["type"="multipolygon"]["natural"~"^(water|bay|wood|scrub)$"](${bbox});` +
    `relation["type"="multipolygon"]["water"](${bbox});` +
    `relation["type"="multipolygon"]["waterway"="riverbank"](${bbox});` +
    `relation["type"="multipolygon"]["landuse"~"${ALL_LANDUSE_UNION}"](${bbox});` +
    `relation["type"="multipolygon"]["amenity"~"^(parking|school|hospital|ferry_terminal)$"](${bbox});` +
    `relation["type"="multipolygon"]["leisure"~"^(pitch|stadium|sports_centre|golf_course|park|garden|marina|slipway)$"](${bbox});` +
    `);out tags geom qt;`
  );
}

interface LatLonPt {
  lat: number;
  lon: number;
}

interface RawOverpassMember {
  type: string;
  role?: string;
  geometry?: LatLonPt[];
}

interface RawOverpassElement {
  type: string;
  id: number;
  tags?: Record<string, string>;
  geometry?: LatLonPt[];
  members?: RawOverpassMember[];
}

function pointsMatch(a: LatLonPt, b: LatLonPt): boolean {
  return Math.abs(a.lat - b.lat) < 1e-7 && Math.abs(a.lon - b.lon) < 1e-7;
}

/** Stitches unordered open member ways from an OSM relation into closed rings. */
function stitchRings(segments: LatLonPt[][]): LatLonPt[][] {
  const pool = segments.filter((s) => s.length >= 2).map((s) => s.slice());
  const rings: LatLonPt[][] = [];

  while (pool.length > 0) {
    const cur = pool.shift()!;
    let extended = true;
    while (extended && !pointsMatch(cur[0], cur[cur.length - 1])) {
      extended = false;
      const head = cur[0];
      const tail = cur[cur.length - 1];
      for (let i = 0; i < pool.length; i++) {
        const seg = pool[i];
        if (pointsMatch(tail, seg[0])) {
          cur.push(...seg.slice(1));
          pool.splice(i, 1);
          extended = true;
          break;
        }
        if (pointsMatch(tail, seg[seg.length - 1])) {
          cur.push(...seg.slice(0, -1).reverse());
          pool.splice(i, 1);
          extended = true;
          break;
        }
        if (pointsMatch(head, seg[seg.length - 1])) {
          cur.unshift(...seg.slice(0, -1));
          pool.splice(i, 1);
          extended = true;
          break;
        }
        if (pointsMatch(head, seg[0])) {
          cur.unshift(...seg.slice(1).reverse());
          pool.splice(i, 1);
          extended = true;
          break;
        }
      }
    }
    if (cur.length >= 4) rings.push(cur);
  }

  return rings;
}

function classifyAreaTags(tags: Record<string, string>): { category: 'artificial' | 'agricultural'; kind: string } | null {
  if (tags.natural) return null; // Never touch natural=*
  if (tags.amenity && ARTIFICIAL_AMENITY_RE.test(tags.amenity)) {
    return { category: 'artificial', kind: tags.amenity };
  }
  if (tags.leisure && ARTIFICIAL_LEISURE_RE.test(tags.leisure)) {
    return { category: 'artificial', kind: tags.leisure };
  }
  if (tags.power && ARTIFICIAL_POWER_RE.test(tags.power)) {
    return { category: 'artificial', kind: `power:${tags.power}` };
  }
  if (tags.aeroway) {
    return { category: 'artificial', kind: `aeroway:${tags.aeroway}` };
  }
  if (tags.man_made && TARGETED_MAN_MADE_RE.test(tags.man_made)) {
    return { category: 'artificial', kind: `man_made:${tags.man_made}` };
  }
  if (tags.landuse) {
    if (ARTIFICIAL_LANDUSE_RE.test(tags.landuse)) {
      return { category: 'artificial', kind: tags.landuse };
    }
    if (AGRICULTURAL_LANDUSE_RE.test(tags.landuse)) {
      return { category: 'agricultural', kind: tags.landuse };
    }
    if (tags.landuse === 'meadow' && tags.meadow === 'agricultural') {
      return { category: 'agricultural', kind: 'meadow_agricultural' };
    }
  }
  return null;
}

function parseOsmWidthMeters(raw?: string): number | undefined {
  if (!raw) return undefined;
  const s = raw.trim().toLowerCase();
  const ftMatch = s.match(/^([0-9]+(?:\.[0-9]+)?)\s*(?:ft|feet|')$/);
  if (ftMatch) {
    const v = parseFloat(ftMatch[1]) * 0.3048;
    return Number.isFinite(v) && v > 0 ? v : undefined;
  }
  const numMatch = s.match(/^([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters|metre|metres)?$/);
  if (numMatch) {
    const v = parseFloat(numMatch[1]);
    return Number.isFinite(v) && v > 0 ? v : undefined;
  }
  return undefined;
}

const WATER_TAG_RE = /^(lake|pond|lagoon|reservoir|basin|oxbow|river|canal|cove|sea|ocean)$/;
const EXCLUDED_WATER_TAG_RE =
  /^(wastewater|sewage|ditch|drain|stream_pool|reflecting_pool|pool|moat|harbour|fishpond|lock|rapids|intermittent)$/;

function isArtificialMaritimeTag(tags: Record<string, string>): boolean {
  if (tags.waterway === 'dock' || tags.waterway === 'boatyard') return true;
  if (tags.man_made && /^(pier|breakwater|groyne|jetty|quay|wharf)$/.test(tags.man_made)) return true;
  if (tags.leisure === 'marina' || tags.leisure === 'slipway') return true;
  if (tags.amenity === 'ferry_terminal') return true;
  if (tags.landuse === 'port' || tags.landuse === 'harbour') return true;
  return false;
}

function classifyWaterAreaTags(tags: Record<string, string>): WaterKind | null {
  if (tags.intermittent === 'yes' || tags.seasonal === 'yes') return null;
  if (tags.water && EXCLUDED_WATER_TAG_RE.test(tags.water)) return null;
  if (tags.natural === 'bay') return 'sea';
  if (tags.natural === 'water') {
    if (tags.water === 'river' || tags.water === 'canal') return 'riverbank';
    if (tags.water === 'reservoir') return 'reservoir';
    if (tags.water === 'basin') return 'basin';
    if (tags.water === 'sea' || tags.water === 'ocean' || tags.water === 'cove') return 'sea';
    return 'lake';
  }
  if (tags.water && WATER_TAG_RE.test(tags.water)) {
    if (tags.water === 'river' || tags.water === 'canal') return 'riverbank';
    if (tags.water === 'reservoir') return 'reservoir';
    if (tags.water === 'basin') return 'basin';
    if (tags.water === 'sea' || tags.water === 'ocean' || tags.water === 'cove') return 'sea';
    return 'lake';
  }
  if (tags.waterway === 'riverbank') return 'riverbank';
  if (tags.landuse === 'reservoir') return 'reservoir';
  if (tags.landuse === 'basin') return 'basin';
  if (tags.landuse && WATER_LANDUSE_RE.test(tags.landuse)) return 'reservoir';
  return null;
}

function classifyWoodlandTags(tags: Record<string, string>): 'forest' | 'wood' | 'scrub' | null {
  if (tags.natural === 'wood') return 'wood';
  if (tags.natural === 'scrub') return 'scrub';
  if (tags.landuse === 'forest') return 'forest';
  return null;
}

export function parseOverpassJson(key: string, json: unknown): OsmChunkData {
  const roads: RoadFeature[] = [];
  const water: WaterFeature[] = [];
  const coastlines: CoastlineFeature[] = [];
  const buildings: BuildingFeature[] = [];
  const areas: ArtificialAreaFeature[] = [];
  const agricultural: AgriculturalAreaFeature[] = [];
  const railways: RailwayFeature[] = [];
  const woodland: WoodlandFeature[] = [];

  const elements = (json as { elements?: RawOverpassElement[] })?.elements;
  if (!Array.isArray(elements)) {
    return { key, roads, water, coastlines, buildings, areas, agricultural, railways, woodland };
  }

  for (const el of elements) {
    if (!el.tags) continue;
    const tags = el.tags;

    if (el.type === 'relation' && tags.type === 'multipolygon' && Array.isArray(el.members)) {
      const waterKind = classifyWaterAreaTags(tags);
      const woodKind = waterKind ? null : classifyWoodlandTags(tags);
      const cls = waterKind || woodKind ? null : classifyAreaTags(tags);
      if (!waterKind && !cls && !woodKind) continue;
      const outerSegs: LatLonPt[][] = [];
      const innerSegs: LatLonPt[][] = [];
      for (const m of el.members) {
        if (m.type !== 'way' || !Array.isArray(m.geometry) || m.geometry.length < 2) continue;
        const pts = m.geometry.map((p) => ({ lat: p.lat, lon: p.lon }));
        if (m.role === 'inner') innerSegs.push(pts);
        else outerSegs.push(pts);
      }
      const outerRings = stitchRings(outerSegs);
      const innerRings = stitchRings(innerSegs);
      for (let i = 0; i < outerRings.length; i++) {
        if (waterKind) {
          water.push({
            id: el.id * 10 + i,
            kind: waterKind,
            isArea: true,
            points: outerRings[i],
            innerPolygons: innerRings.length > 0 ? innerRings : undefined,
            waterTag: tags.water ?? (tags.natural === 'bay' ? 'bay' : undefined),
            widthM: parseOsmWidthMeters(tags.width),
            source: 'osm',
          });
        } else if (woodKind) {
          woodland.push({
            id: el.id * 10 + i,
            kind: woodKind,
            polygon: outerRings[i],
            innerPolygons: innerRings.length > 0 ? innerRings : undefined,
          });
        } else if (cls) {
          const feat = {
            id: el.id * 10 + i,
            kind: cls.kind,
            polygon: outerRings[i],
            innerPolygons: innerRings.length > 0 ? innerRings : undefined,
          };
          if (cls.category === 'agricultural') agricultural.push(feat);
          else areas.push(feat);
        }
      }
      continue;
    }

    if (el.type !== 'way' || !Array.isArray(el.geometry) || el.geometry.length < 2) {
      continue;
    }
    const pts = el.geometry.map((p) => ({ lat: p.lat, lon: p.lon }));

    if (tags.highway) {
      roads.push({ id: el.id, kind: tags.highway, points: pts });
    } else if (tags.railway && !tags.landuse && TARGETED_RAILWAY_RE.test(tags.railway)) {
      railways.push({ id: el.id, kind: tags.railway, points: pts });
    } else if (tags.natural === 'coastline') {
      coastlines.push({ id: el.id, points: pts });
    } else if (classifyWaterAreaTags(tags) && pts.length >= 4) {
      const wk = classifyWaterAreaTags(tags)!;
      water.push({
        id: el.id,
        kind: wk,
        isArea: true,
        points: pts,
        waterTag: tags.water ?? (tags.natural === 'bay' ? 'bay' : undefined),
        widthM: parseOsmWidthMeters(tags.width),
        source: 'osm',
      });
    } else if (tags.waterway && tags.waterway !== 'riverbank') {
      if (isArtificialMaritimeTag(tags)) {
        if (pts.length >= 4) {
          areas.push({ id: el.id, kind: `maritime:${tags.waterway}`, polygon: pts });
        }
        continue;
      }
      // Strictly whitelist major permanent waterways only — ignore streams, creeks, drains, ditches, ferries, dams & tunnels
      const ww = tags.waterway;
      if (
        (ww !== 'river' && ww !== 'canal') ||
        tags.intermittent === 'yes' ||
        tags.seasonal === 'yes' ||
        tags.tunnel === 'yes' ||
        tags.covered === 'yes' ||
        tags.route === 'ferry'
      ) {
        continue;
      }
      const kind: WaterKind = ww === 'canal' ? 'canal' : 'river';
      water.push({
        id: el.id,
        kind,
        isArea: false,
        points: pts,
        widthM: parseOsmWidthMeters(tags.width),
        source: 'osm',
      });
    } else if (isArtificialMaritimeTag(tags) && pts.length >= 4) {
      areas.push({
        id: el.id,
        kind: `maritime:${tags.man_made ?? tags.leisure ?? tags.amenity ?? tags.landuse ?? 'dock'}`,
        polygon: pts,
      });
    } else if (tags.building && pts.length >= 4) {
      const levels = tags['building:levels'] ? Number(tags['building:levels']) : undefined;
      const heightM = tags.height ? parseFloat(tags.height) : undefined;
      buildings.push({
        id: el.id,
        levels: Number.isFinite(levels) ? levels : undefined,
        heightM: Number.isFinite(heightM) ? heightM : undefined,
        polygon: pts,
      });
    } else if (pts.length >= 4) {
      const woodKind = classifyWoodlandTags(tags);
      if (woodKind) {
        woodland.push({ id: el.id, kind: woodKind, polygon: pts });
      } else {
        const cls = classifyAreaTags(tags);
        if (cls) {
          if (cls.category === 'agricultural') {
            agricultural.push({ id: el.id, kind: cls.kind, polygon: pts });
          } else {
            areas.push({ id: el.id, kind: cls.kind, polygon: pts });
          }
        }
      }
    }
  }

  return { key, roads, water, coastlines, buildings, areas, agricultural, railways, woodland };
}

/** Merges multiple OsmChunkData results (e.g. from 4 quadrants) with ID deduplication. */
export function mergeOsmChunkData(key: string, parts: ReadonlyArray<OsmChunkData>): OsmChunkData {
  const dedupe = <T extends { id: number }>(lists: T[][]): T[] => {
    const seen = new Set<number>();
    const out: T[] = [];
    for (const list of lists) {
      for (const item of list) {
        if (seen.has(item.id)) continue;
        seen.add(item.id);
        out.push(item);
      }
    }
    return out;
  };
  return {
    key,
    roads: dedupe(parts.map((p) => p.roads)),
    water: dedupe(parts.map((p) => p.water)),
    coastlines: dedupe(parts.map((p) => p.coastlines ?? [])),
    buildings: dedupe(parts.map((p) => p.buildings)),
    areas: dedupe(parts.map((p) => p.areas ?? [])),
    agricultural: dedupe(parts.map((p) => p.agricultural ?? [])),
    railways: dedupe(parts.map((p) => p.railways ?? [])),
    woodland: dedupe(parts.map((p) => p.woodland ?? [])),
  };
}

function countsFromOsm(osm: OsmChunkData): Pick<OsmTileStatus, 'roads' | 'buildings' | 'water' | 'areas' | 'agricultural' | 'railways'> {
  return {
    roads: osm.roads.length,
    buildings: osm.buildings.length,
    water: osm.water.length,
    areas: osm.areas?.length ?? 0,
    agricultural: osm.agricultural?.length ?? 0,
    railways: osm.railways?.length ?? 0,
  };
}

interface HttpFailure {
  message: string;
  httpStatus?: number;
}

function extractHttpErr(err: unknown): HttpFailure {
  if (err && typeof err === 'object' && 'httpStatus' in err) {
    const e = err as { message?: string; httpStatus?: number };
    return { message: e.message ?? 'Overpass HTTP error', httpStatus: e.httpStatus };
  }
  return { message: err instanceof Error ? err.message : String(err) };
}

interface PendingOsmRequest {
  key: string;
  bounds: OverpassBounds;
  priority: number;
  retries: number;
  notBefore: number;
  resolve: (data: OsmChunkData) => void;
  reject: (err: unknown) => void;
}

export class OverpassClient {
  private readonly pauseMs: number;
  private readonly mirrors: string[];
  private readonly maxConcurrency: number;
  private readonly maxRetries = 3;
  private readonly queue: PendingOsmRequest[] = [];
  private readonly statusMap = new Map<string, OsmTileStatus>();
  private statusCb?: (key: string, status: OsmTileStatus) => void;
  private activeCount = 0;
  private lastLaunchAt = 0;
  private readonly mirrorCooldownUntil = new Map<string, number>();
  private idbPromise: Promise<SimpleIdbCache | null> | null = null;
  private retryTimer: number | null = null;

  constructor(
    pauseMs = 600,
    mirrors: string[] = DEFAULT_MIRRORS,
    maxConcurrency = 2,
  ) {
    this.pauseMs = pauseMs;
    this.mirrors = mirrors;
    this.maxConcurrency = Math.max(1, maxConcurrency);
  }

  onStatusChange(cb: (key: string, status: OsmTileStatus) => void): void {
    this.statusCb = cb;
  }

  getStatus(key: string): OsmTileStatus | undefined {
    return this.statusMap.get(key);
  }

  private setStatus(key: string, status: OsmTileStatus): void {
    this.statusMap.set(key, status);
    this.statusCb?.(key, status);
  }

  private getIdb(): Promise<SimpleIdbCache | null> {
    if (!this.idbPromise) {
      this.idbPromise = openTileIdb().catch(() => null);
    }
    return this.idbPromise;
  }

  requestChunk(key: string, bounds: OverpassBounds, priority: number): Promise<OsmChunkData> {
    return new Promise<OsmChunkData>((resolve, reject) => {
      const existing = this.queue.find((q) => q.key === key);
      if (existing) {
        existing.priority = Math.min(existing.priority, priority);
        const r0 = existing.resolve;
        const j0 = existing.reject;
        existing.resolve = (d) => { r0(d); resolve(d); };
        existing.reject = (e) => { j0(e); reject(e); };
        return;
      }
      this.setStatus(key, { state: 'pending', retries: 0 });
      this.queue.push({ key, bounds, priority, retries: 0, notBefore: 0, resolve, reject });
      void this.pump();
    });
  }

  clearPending(): void {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    while (this.queue.length > 0) {
      this.queue.pop()!.reject(new Error('Overpass queue cleared'));
    }
  }

  private schedulePump(delayMs: number): void {
    if (this.retryTimer !== null) return;
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      void this.pump();
    }, Math.max(50, delayMs)) as unknown as number;
  }

  private async pump(): Promise<void> {
    while (this.activeCount < this.maxConcurrency && this.queue.length > 0) {
      const now = Date.now();
      // Pick highest-priority (nearest) ready item
      let bestIdx = -1;
      let nextReadyAt = Infinity;
      for (let i = 0; i < this.queue.length; i++) {
        const q = this.queue[i];
        if (q.notBefore <= now) {
          if (bestIdx < 0 || q.priority < this.queue[bestIdx].priority) {
            bestIdx = i;
          }
        } else if (q.notBefore < nextReadyAt) {
          nextReadyAt = q.notBefore;
        }
      }

      if (bestIdx < 0) {
        if (Number.isFinite(nextReadyAt)) {
          this.schedulePump(nextReadyAt - now);
        }
        return;
      }

      const sinceLast = now - this.lastLaunchAt;
      if (sinceLast < this.pauseMs) {
        this.schedulePump(this.pauseMs - sinceLast);
        return;
      }

      const req = this.queue.splice(bestIdx, 1)[0];
      this.lastLaunchAt = Date.now();
      this.activeCount++;
      void this.runRequest(req).finally(() => {
        this.activeCount--;
        void this.pump();
      });
    }
  }

  private async runRequest(req: PendingOsmRequest): Promise<void> {
    // 1. Check IndexedDB persistent cache first
    const idb = await this.getIdb();
    if (idb) {
      const cached = await idb.get<OsmChunkData>('osm', `${IDB_KEY_PREFIX}${req.key}`);
      if (cached) {
        this.setStatus(req.key, {
          state: 'ok',
          source: 'idb',
          retries: req.retries,
          ...countsFromOsm(cached),
        });
        req.resolve(cached);
        return;
      }
    }

    this.setStatus(req.key, { state: 'loading', retries: req.retries });

    try {
      const data = await this.fetchChunkWithFallback(req.key, req.bounds);
      if (idb) {
        void idb.put('osm', `${IDB_KEY_PREFIX}${req.key}`, data);
      }
      this.setStatus(req.key, {
        state: 'ok',
        source: 'network',
        retries: req.retries,
        ...countsFromOsm(data),
      });
      req.resolve(data);
    } catch (err) {
      const info = extractHttpErr(err);
      const nextRetry = req.retries + 1;
      if (nextRetry <= this.maxRetries) {
        const delayMs = 2000 * Math.pow(2, req.retries);
        console.warn(
          `[Overpass] ${req.key} failed (${info.httpStatus ?? 'net'}: ${info.message}); retrying #${nextRetry} in ${Math.round(delayMs / 1000)}s`,
        );
        this.setStatus(req.key, {
          state: 'failed',
          retries: nextRetry,
          httpStatus: info.httpStatus,
          error: `${info.message} (retry #${nextRetry})`,
        });
        req.retries = nextRetry;
        req.notBefore = Date.now() + delayMs;
        this.queue.push(req);
        this.schedulePump(delayMs);
      } else {
        console.warn(
          `[Overpass] ${req.key} gave up after ${req.retries} retries (${info.httpStatus ?? 'net'}: ${info.message})`,
        );
        this.setStatus(req.key, {
          state: 'failed',
          retries: req.retries,
          httpStatus: info.httpStatus,
          error: info.message,
        });
        req.reject(err);
      }
    }
  }

  /** Fast path: single full-tile Overpass call; falls back to 4 sequential quadrants on timeout/overload. */
  private async fetchChunkWithFallback(key: string, b: OverpassBounds): Promise<OsmChunkData> {
    try {
      return await this.fetchAcrossMirrors(key, b);
    } catch (firstErr) {
      const info = extractHttpErr(firstErr);
      // Split into 4 quadrants when the full tile likely timed out or hit payload limits
      const shouldSplit =
        info.httpStatus === 504 ||
        info.httpStatus === 502 ||
        info.httpStatus === 503 ||
        info.httpStatus === 429 ||
        /timeout|abort|xml|html|non-json/i.test(info.message);
      if (!shouldSplit) throw firstErr;

      const midLat = (b.south + b.north) * 0.5;
      const midLon = (b.west + b.east) * 0.5;
      const quads: OverpassBounds[] = [
        { south: b.south, west: b.west, north: midLat, east: midLon },
        { south: b.south, west: midLon, north: midLat, east: b.east },
        { south: midLat, west: b.west, north: b.north, east: midLon },
        { south: midLat, west: midLon, north: b.north, east: b.east },
      ];
      // Run sequentially to avoid multiplying load and triggering 429/connection drops
      const ok: OsmChunkData[] = [];
      for (const q of quads) {
        try {
          ok.push(await this.fetchAcrossMirrors(key, q));
        } catch {
          // Keep any quadrants that succeeded
        }
      }
      if (ok.length === 0) throw firstErr;
      return mergeOsmChunkData(key, ok);
    }
  }

  private pickOrderedMirrors(): string[] {
    const now = Date.now();
    const ready: string[] = [];
    const cooling: Array<{ mirror: string; until: number }> = [];
    for (const mirror of this.mirrors) {
      const until = this.mirrorCooldownUntil.get(mirror) ?? 0;
      if (until <= now) ready.push(mirror);
      else cooling.push({ mirror, until });
    }
    if (ready.length > 0) return ready;
    cooling.sort((a, b) => a.until - b.until);
    return cooling.map((c) => c.mirror);
  }

  private cooldownMirror(mirror: string, ms: number): void {
    const next = Date.now() + ms;
    const prev = this.mirrorCooldownUntil.get(mirror) ?? 0;
    if (next > prev) this.mirrorCooldownUntil.set(mirror, next);
  }

  private extractXmlError(text: string): string {
    const remarkMatch = text.match(/<remark>([\s\S]*?)<\/remark>/i);
    if (remarkMatch) return remarkMatch[1].replace(/<[^>]+>/g, '').trim();
    const errMatch = text.match(/<strong[^>]*>Error<\/strong>\s*:?\s*([^<]+)/i);
    if (errMatch) return errMatch[1].trim();
    const titleMatch = text.match(/<title>([\s\S]*?)<\/title>/i);
    if (titleMatch) return titleMatch[1].trim();
    return 'Non-JSON XML/HTML response from Overpass mirror';
  }

  private async fetchAcrossMirrors(key: string, bounds: OverpassBounds): Promise<OsmChunkData> {
    const body = `data=${encodeURIComponent(buildOverpassQuery(bounds))}`;
    const orderedMirrors = this.pickOrderedMirrors();
    let lastErr: unknown = null;

    for (const mirror of orderedMirrors) {
      const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
      const timer = ac ? setTimeout(() => ac.abort(), 30000) : null;
      try {
        const res = await fetch(mirror, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
            Accept: 'application/json',
          },
          body,
          signal: ac?.signal,
        });
        if (!res.ok) {
          const err = Object.assign(new Error(`Overpass HTTP ${res.status}`), { httpStatus: res.status });
          lastErr = err;
          if (res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504 || res.status === 406) {
            this.cooldownMirror(mirror, res.status === 429 ? 45000 : 60000);
          }
          continue;
        }

        const text = await res.text();
        const trimmed = text.trimStart();
        if (!trimmed.startsWith('{')) {
          const detail = trimmed.startsWith('<')
            ? this.extractXmlError(trimmed)
            : `Unexpected non-JSON response (${trimmed.slice(0, 48)})`;
          this.cooldownMirror(mirror, 60000);
          lastErr = Object.assign(new Error(`Overpass XML/HTML error: ${detail}`), { httpStatus: 504 });
          continue;
        }

        const json: unknown = JSON.parse(trimmed);
        if (json && typeof json === 'object' && 'remark' in json) {
          const remark = String((json as { remark?: string }).remark);
          if (/runtime error|timed out|out of memory/i.test(remark)) {
            this.cooldownMirror(mirror, 20000);
            lastErr = Object.assign(new Error(`Overpass remark: ${remark}`), { httpStatus: 504 });
            continue;
          }
        }
        // Healthy response — clear any stale cooldown
        this.mirrorCooldownUntil.delete(mirror);
        return parseOverpassJson(key, json);
      } catch (err) {
        this.cooldownMirror(mirror, 30000);
        lastErr = err;
      } finally {
        if (timer !== null) clearTimeout(timer);
      }
    }
    throw lastErr ?? new Error('All Overpass mirrors failed');
  }
}
