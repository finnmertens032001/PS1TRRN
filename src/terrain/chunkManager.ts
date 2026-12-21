/**
 * Streams zoom-13 terrain chunks around the player with:
 * - Nearest-first concurrency-limited fetches
 * - Low-priority 4x4 z15 child imagery upgrade stitched into 1024x1024 (~3 m/px)
 * - LRU tile cache (DEM + z13 raw + z15 child tiles + naturalized results)
 * - Off-main-thread Web Worker naturalization with main-thread yielded fallback
 * - 3 LOD levels with hysteresis and stitched borders (no cracks)
 */

import * as THREE from 'three';
import type { AppConfig } from '../config';
import type { TileCoord, WorldOrigin } from '../core/geo';
import { tileBoundsWorld, tileKey, tileToLatLon, worldToTile } from '../core/geo';
import type { PerfTracker } from '../core/perfLog';
import { LruCache } from '../data/cache';
import { createFallbackDemTile, fetchDemTile, sampleDemContinuous } from '../data/elevation';
import { PriorityFetchQueue } from '../data/fetcher';
import {
  REGIONAL_BIOME_ZOOM,
  RegionalBiomeCache,
  fallbackRegionalBiomeFromLat,
  type RegionalBiomeId,
} from '../data/regionalBiome';
import {
  childTilesFor,
  createBrowserImageDecoder,
  createFallbackImageryTile,
  fetchImageryTile,
  stitchTileGrid,
} from '../data/imagery';
import {
  naturalizeSatelliteBuffer,
  type NaturalizeOptions,
  type NaturalizeResult,
  type NaturalizeStats,
} from '../data/naturalize';
import type { NaturalizeWorkerRequest, NaturalizeWorkerResponse } from '../data/naturalizeWorker';
import { extractEdgeStrip, stylizeSatelliteBuffer, type SatNeighbors } from '../data/satStyle';
import type { DemTile, ImageDecoder, OsmChunkData, RgbaImage } from '../data/types';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import {
  computeForestField,
  FOREST_FIELD_SIZE,
  type ForestField,
  type ForestFieldOptions,
} from '../world/forestField';
import type { HeightSampler } from './heightSampler';
import type { LodLevel } from './lod';
import { planChunkRing } from './lod';
import { buildChunkGeometry, type EdgeNeighborSegments } from './meshBuilder';
import { createTerrainMaterial } from './terrainShader';

export function chebyshevTileDistance(a: TileCoord, b: TileCoord): number {
  const maxTiles = Math.pow(2, a.z);
  let dx = Math.abs(a.x - b.x);
  if (dx > maxTiles * 0.5) dx = maxTiles - dx;
  const dy = Math.abs(a.y - b.y);
  return Math.max(dx, dy);
}

const MAX_NATURALIZE_IN_FLIGHT = 2;
const RENAT_DEBOUNCE_MS = 300;

interface CachedCleanEntry {
  sig: string;
  result: NaturalizeResult;
}

interface LoadedChunk {
  key: string;
  tile: TileCoord;
  lod: LodLevel;
  edgeSegments: EdgeNeighborSegments;
  dem: DemTile;
  satRaw: RgbaImage;
  satHiRes: RgbaImage | null;
  satClean: RgbaImage;
  natMask: Uint8Array | null;
  waterMask: Uint8Array | null;
  natStats: NaturalizeStats | null;
  regionalBiome: RegionalBiomeId;
  satStyled: RgbaImage;
  osm?: OsmChunkData;
  forestField: ForestField;
  forestDensityTex: THREE.DataTexture;
  waterBedTex: THREE.DataTexture;
  beachTex: THREE.DataTexture;
  texture: THREE.DataTexture;
  material: THREE.MeshLambertMaterial;
  mesh: THREE.Mesh;
  triangles: number;
  natEpoch: number;
  z15Done: boolean;
}

export interface ChunkReadyInfo {
  key: string;
  tile: TileCoord;
  dem: DemTile;
  raw: RgbaImage;
  activeImage: RgbaImage;
  styled: RgbaImage;
  mask: Uint8Array | null;
  waterMask: Uint8Array | null;
  stats: NaturalizeStats | null;
  regionalBiome: RegionalBiomeId;
  forestField: ForestField;
}

export interface ChunkTextureUpdateInfo {
  key: string;
  tile: TileCoord;
  dem: DemTile;
  raw: RgbaImage;
  activeImage: RgbaImage;
  styled: RgbaImage;
  mask: Uint8Array | null;
  waterMask: Uint8Array | null;
  stats: NaturalizeStats | null;
  regionalBiome: RegionalBiomeId;
  forestField: ForestField;
}

interface PendingWorkerJob {
  resolve: (res: NaturalizeWorkerResponse) => void;
  reject: (err: Error) => void;
}

interface PendingNatTask {
  key: string;
  tile: TileCoord;
  start: () => void;
}

interface DebouncedRenat {
  timer: number;
  notifyNeighbors: boolean;
  ver: number;
}

export class ChunkManager {
  private readonly group = new THREE.Group();
  private readonly sampler: HeightSampler;
  private readonly grimeMap: THREE.Texture;
  private readonly cliffMap: THREE.Texture;
  private readonly forestCanopyMap: THREE.Texture;
  private readonly forestFloorMap: THREE.Texture;
  private readonly sharedUniforms: PsxSharedUniforms;
  private readonly decoder: ImageDecoder;
  private readonly queue: PriorityFetchQueue;
  private readonly demCache = new LruCache<DemTile>(96);
  private readonly satRawCache = new LruCache<RgbaImage>(96);
  private readonly satZ15Cache = new LruCache<RgbaImage>(256);
  private readonly satCleanCache = new LruCache<CachedCleanEntry>(96);
  private readonly regionalBiomeCache = new RegionalBiomeCache(REGIONAL_BIOME_ZOOM);
  private readonly chunks = new Map<string, LoadedChunk>();
  private readonly rebuildQueue = new Set<string>();
  private readonly restyleQueue = new Set<string>();
  private readonly restyleInFlight = new Set<string>();
  private readonly restyleDirtyWhileInFlight = new Set<string>();
  private readonly inFlight = new Set<string>();
  private readonly inFlightZ15 = new Map<string, string[]>();
  private readonly prevLods = new Map<string, LodLevel>();
  private readonly renatDebounce = new Map<string, DebouncedRenat>();
  private readonly natPendingQueue: PendingNatTask[] = [];
  private natInFlight = 0;
  private cfg: AppConfig;
  private origin: WorldOrigin | null = null;
  private currentPlayerTile: TileCoord | null = null;
  private baseElevation = 0;
  private hasBaseElevation = false;
  private lastFallbackRetryMs = 0;
  private readonly demRetrying = new Set<string>();
  private lastPlanX = Infinity;
  private lastPlanZ = Infinity;
  private lastPlanRadius = -1;
  private onReadyCb?: (info: ChunkReadyInfo) => void;
  private onTextureUpdatedCb?: (info: ChunkTextureUpdateInfo) => void;
  private onDisposeCb?: (key: string) => void;
  private riverCarveProvider?: (key: string) => ((wx: number, wz: number, baseH?: number) => number) | undefined;
  private perfTracker: PerfTracker | null = null;
  private originVersion = 0;
  private totalTriangles = 0;
  private natQueue: Array<() => void> = [];
  private natScheduled = false;
  private worker: Worker | null = null;
  private workerDisabled = false;
  private nextJobId = 1;
  private readonly workerJobs = new Map<number, PendingWorkerJob>();
  private readonly WATER_BED_SIZE = 64;
  private readonly BEACH_TEX_SIZE = 64;
  private lastSampleChunk: LoadedChunk | null = null;

  constructor(
    scene: THREE.Scene,
    sampler: HeightSampler,
    grimeMap: THREE.Texture,
    cliffMap: THREE.Texture,
    forestCanopyMap: THREE.Texture,
    forestFloorMap: THREE.Texture,
    sharedUniforms: PsxSharedUniforms,
    cfg: AppConfig,
  ) {
    this.sampler = sampler;
    this.grimeMap = grimeMap;
    this.cliffMap = cliffMap;
    this.forestCanopyMap = forestCanopyMap;
    this.forestFloorMap = forestFloorMap;
    this.sharedUniforms = sharedUniforms;
    this.cfg = cfg;
    this.decoder = createBrowserImageDecoder();
    this.queue = new PriorityFetchQueue(cfg.FETCH_CONCURRENCY);
    scene.add(this.group);
  }

  onChunkReady(cb: (info: ChunkReadyInfo) => void): void {
    this.onReadyCb = cb;
  }

  onChunkTextureUpdated(cb: (info: ChunkTextureUpdateInfo) => void): void {
    this.onTextureUpdatedCb = cb;
  }

  onChunkDisposed(cb: (key: string) => void): void {
    this.onDisposeCb = cb;
  }

  setRiverCarveProvider(fn: (key: string) => ((wx: number, wz: number, baseH?: number) => number) | undefined): void {
    this.riverCarveProvider = fn;
  }

  setPerfTracker(tracker: PerfTracker | null): void {
    this.perfTracker = tracker;
  }

  isWorkPending(): boolean {
    return (
      this.inFlight.size > 0 ||
      this.inFlightZ15.size > 0 ||
      this.renatDebounce.size > 0 ||
      this.natPendingQueue.length > 0 ||
      this.natInFlight > 0 ||
      this.restyleQueue.size > 0 ||
      this.restyleInFlight.size > 0 ||
      this.rebuildQueue.size > 0 ||
      this.workerJobs.size > 0
    );
  }

  getChunkData(key: string): {
    tile: TileCoord;
    dem: DemTile;
    satRaw: RgbaImage;
    satActive: RgbaImage;
    mask: Uint8Array | null;
    waterMask: Uint8Array | null;
    stats: NaturalizeStats | null;
    regionalBiome: RegionalBiomeId;
    forestField: ForestField;
  } | null {
    const c = this.chunks.get(key);
    return c
      ? {
          tile: c.tile,
          dem: c.dem,
          satRaw: this.getSourceImage(c),
          satActive: this.getActiveImage(c),
          mask: this.cfg.ENABLE_NATURALIZE ? c.natMask : null,
          waterMask: c.waterMask,
          stats: this.cfg.ENABLE_NATURALIZE ? c.natStats : null,
          regionalBiome: c.regionalBiome,
          forestField: c.forestField,
        }
      : null;
  }

  /** Samples pre-carve elevation directly from raw DEM so water levels never chase carving. */
  sampleBaseElevationAt(wx: number, wz: number): number | null {
    if (!this.origin) return null;
    const relief = this.cfg.ENABLE_RELIEF_BOOST ? this.cfg.RELIEF_BOOST_SCALE : 1.0;
    const cached = this.lastSampleChunk;
    if (cached && this.chunks.get(cached.key) === cached) {
      const b = tileBoundsWorld(cached.tile, this.origin);
      if (wx >= b.minX && wx <= b.minX + b.sizeM && wz >= b.minZ && wz <= b.minZ + b.sizeM) {
        const u = (wx - b.minX) / b.sizeM;
        const v = (wz - b.minZ) / b.sizeM;
        const rawH = sampleDemContinuous(cached.dem, u, v, (dx, dy) => this.getNeighborDem(cached.tile, dx, dy));
        return this.baseElevation + (rawH - this.baseElevation) * relief;
      }
    }
    for (const c of this.chunks.values()) {
      const b = tileBoundsWorld(c.tile, this.origin);
      if (wx >= b.minX && wx <= b.minX + b.sizeM && wz >= b.minZ && wz <= b.minZ + b.sizeM) {
        this.lastSampleChunk = c;
        const u = (wx - b.minX) / b.sizeM;
        const v = (wz - b.minZ) / b.sizeM;
        const rawH = sampleDemContinuous(c.dem, u, v, (dx, dy) => this.getNeighborDem(c.tile, dx, dy));
        return this.baseElevation + (rawH - this.baseElevation) * relief;
      }
    }
    return null;
  }

  /** Estimates pre-carve terrain slope in degrees via finite differences. */
  sampleBaseSlopeDegAt(wx: number, wz: number): number {
    const step = 4.0;
    const hL = this.sampleBaseElevationAt(wx - step, wz);
    const hR = this.sampleBaseElevationAt(wx + step, wz);
    const hD = this.sampleBaseElevationAt(wx, wz - step);
    const hU = this.sampleBaseElevationAt(wx, wz + step);
    if (hL === null || hR === null || hD === null || hU === null) return 0;
    const dx = (hR - hL) / (2 * step);
    const dz = (hU - hD) / (2 * step);
    const grad = Math.hypot(dx, dz);
    return Math.atan(grad) * (180 / Math.PI);
  }

  updateChunkWaterBed(key: string, maskBuf: Uint8Array | null): void {
    const c = this.chunks.get(key);
    if (!c) return;
    const n = this.WATER_BED_SIZE;
    const img = c.waterBedTex.image as { data: Uint8Array };
    if (!maskBuf || maskBuf.length < n * n) {
      img.data.fill(0);
    } else {
      // flipY=false: GL uv.y=1 (north) reads row n-1
      for (let y = 0; y < n; y++) {
        const srcOff = y * n;
        const dstOff = (n - 1 - y) * n;
        img.data.set(maskBuf.subarray(srcOff, srcOff + n), dstOff);
      }
    }
    c.waterBedTex.needsUpdate = true;
  }

  private makeWaterBedTex(): THREE.DataTexture {
    const buf = new Uint8Array(this.WATER_BED_SIZE * this.WATER_BED_SIZE);
    const tex = new THREE.DataTexture(buf, this.WATER_BED_SIZE, this.WATER_BED_SIZE, THREE.RedFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.flipY = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    return tex;
  }

  updateChunkBeach(key: string, rgbaBuf: Uint8Array | null): void {
    const c = this.chunks.get(key);
    if (!c) return;
    const n = this.BEACH_TEX_SIZE;
    const img = c.beachTex.image as { data: Uint8Array };
    const rowBytes = n * 4;
    if (!rgbaBuf || rgbaBuf.length < n * rowBytes) {
      img.data.fill(0);
    } else {
      // flipY=false: GL uv.y=1 (north) reads row n-1
      for (let y = 0; y < n; y++) {
        const srcOff = y * rowBytes;
        const dstOff = (n - 1 - y) * rowBytes;
        img.data.set(rgbaBuf.subarray(srcOff, srcOff + rowBytes), dstOff);
      }
    }
    c.beachTex.needsUpdate = true;
  }

  private makeBeachTex(): THREE.DataTexture {
    const buf = new Uint8Array(this.BEACH_TEX_SIZE * this.BEACH_TEX_SIZE * 4);
    const tex = new THREE.DataTexture(buf, this.BEACH_TEX_SIZE, this.BEACH_TEX_SIZE, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.flipY = false;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    return tex;
  }

  scheduleChunkRebuild(key: string): void {
    if (this.chunks.has(key)) this.rebuildQueue.add(key);
  }

  scheduleChunkAndNeighborsRebuild(key: string, neighborFilter?: (dx: number, dy: number, nKey: string) => boolean): void {
    const c = this.chunks.get(key);
    if (!c) return;
    this.rebuildQueue.add(key);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nKey = this.neighborTileKey(c.tile, dx, dy);
        if (!nKey || !this.chunks.has(nKey)) continue;
        if (neighborFilter && !neighborFilter(dx, dy, nKey)) continue;
        this.rebuildQueue.add(nKey);
      }
    }
  }

  pumpRebuilds(maxPerFrame = 2, budgetMs = 4.0): void {
    if (this.rebuildQueue.size === 0) return;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let built = 0;
    for (const key of this.rebuildQueue) {
      this.rebuildQueue.delete(key);
      const c = this.chunks.get(key);
      if (c) {
        this.rebuildChunkGeometry(c, c.lod);
        built++;
        if (built >= maxPerFrame) break;
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        if (now - t0 >= budgetMs) break;
      }
    }
    if (built > 0) this.recountTriangles();
  }

  private initialRegionalBiomeForTile(tile: TileCoord): RegionalBiomeId {
    const cached = this.regionalBiomeCache.peekForChunk(tile);
    if (cached) return cached.biome;
    const nw = tileToLatLon(tile.x, tile.y, tile.z);
    const se = tileToLatLon(tile.x + 1, tile.y + 1, tile.z);
    return fallbackRegionalBiomeFromLat((nw.lat + se.lat) * 0.5).biome;
  }

  private fetchRegionalBiomeInBackground(key: string, tile: TileCoord, ver: number): void {
    const cached = this.regionalBiomeCache.peekForChunk(tile);
    if (cached) return;
    void this.regionalBiomeCache
      .getForChunk(tile, this.decoder)
      .then((info) => {
        if (ver !== this.originVersion) return;
        const chunk = this.chunks.get(key);
        if (!chunk || chunk.regionalBiome === info.biome) return;
        chunk.regionalBiome = info.biome;
        this.scheduleRenaturalize(key, false, RENAT_DEBOUNCE_MS);
      })
      .catch(() => {
        // Fallback latitude biome already active
      });
  }

  private writeForestDensityBuffer(dst: Uint8Array, field: ForestField, enabled: boolean): void {
    if (!enabled) {
      dst.fill(0);
      return;
    }
    const n = FOREST_FIELD_SIZE;
    // flipY=false: GL t=1 (uv.y=1, north) reads row n-1, so flip rows in JS
    for (let y = 0; y < n; y++) {
      const srcOff = y * n;
      const dstOff = (n - 1 - y) * n;
      dst.set(field.density.subarray(srcOff, srcOff + n), dstOff);
    }
  }

  private makeForestDensityTex(field: ForestField): THREE.DataTexture {
    const buf = new Uint8Array(FOREST_FIELD_SIZE * FOREST_FIELD_SIZE);
    this.writeForestDensityBuffer(buf, field, this.cfg.ENABLE_DENSE_FOREST);
    const tex = new THREE.DataTexture(buf, FOREST_FIELD_SIZE, FOREST_FIELD_SIZE, THREE.RedFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.flipY = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    return tex;
  }

  private getSourceImage(c: LoadedChunk): RgbaImage {
    return c.satHiRes ?? c.satRaw;
  }

  private getActiveImage(c: LoadedChunk): RgbaImage {
    return this.cfg.ENABLE_NATURALIZE ? c.satClean : this.getSourceImage(c);
  }

  private naturalizeSig(src: RgbaImage, regionalBiome: RegionalBiomeId, osm?: OsmChunkData): string {
    const osmTag = osm
      ? `osm:${osm.buildings.length}:${osm.roads.length}:${osm.water.length}:${osm.areas?.length ?? 0}:${osm.agricultural?.length ?? 0}:${osm.railways?.length ?? 0}`
      : 'no-osm';
    return `res:${src.width}x${src.height}|rb:${regionalBiome}|${osmTag}|c:${this.cfg.NATURALIZE_CLOUD_STRENGTH.toFixed(2)}|u:${this.cfg.NATURALIZE_URBAN_STRENGTH.toFixed(2)}|fe:${this.cfg.ENABLE_NATURALIZE_FARMLAND ? 1 : 0}|fs:${this.cfg.NATURALIZE_FARMLAND_STRENGTH.toFixed(2)}|t:${this.cfg.TREE_LINE_M}`;
  }

  private ensureWorker(): Worker | null {
    if (this.workerDisabled || typeof Worker === 'undefined') return null;
    if (this.worker) return this.worker;
    try {
      const w = new Worker(new URL('../data/naturalizeWorker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent<NaturalizeWorkerResponse>) => {
        const msg = ev.data;
        const job = this.workerJobs.get(msg.id);
        if (!job) return;
        this.workerJobs.delete(msg.id);
        if (msg.error) job.reject(new Error(msg.error));
        else job.resolve(msg);
      };
      w.onerror = () => {
        // Gracefully fall back to yielded main-thread processing if Worker fails to load
        this.workerDisabled = true;
        for (const job of this.workerJobs.values()) job.reject(new Error('Naturalize worker error'));
        this.workerJobs.clear();
        w.terminate();
        this.worker = null;
      };
      this.worker = w;
      return w;
    } catch {
      this.workerDisabled = true;
      return null;
    }
  }

  private pumpNatQueue(): void {
    while (this.natInFlight < MAX_NATURALIZE_IN_FLIGHT && this.natPendingQueue.length > 0) {
      let bestIdx = 0;
      if (this.currentPlayerTile && this.natPendingQueue.length > 1) {
        let bestDist = chebyshevTileDistance(this.currentPlayerTile, this.natPendingQueue[0].tile);
        for (let i = 1; i < this.natPendingQueue.length; i++) {
          const d = chebyshevTileDistance(this.currentPlayerTile, this.natPendingQueue[i].tile);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
      }
      const next = this.natPendingQueue.splice(bestIdx, 1)[0];
      this.natInFlight += 1;
      next.start();
    }
  }

  private runNaturalizeAsync(
    key: string,
    tile: TileCoord,
    raw: RgbaImage,
    dem: DemTile,
    regionalBiome: RegionalBiomeId,
    osm?: OsmChunkData,
  ): Promise<NaturalizeResult> {
    const sig = this.naturalizeSig(raw, regionalBiome, osm);
    const cached = this.satCleanCache.get(key);
    if (cached && cached.sig === sig) {
      return Promise.resolve(cached.result);
    }

    const opts: NaturalizeOptions = {
      tile,
      osm,
      dem,
      regionalBiome,
      treeLineM: this.cfg.TREE_LINE_M,
      cloudStrength: this.cfg.NATURALIZE_CLOUD_STRENGTH,
      urbanStrength: this.cfg.NATURALIZE_URBAN_STRENGTH,
      farmlandEnabled: this.cfg.ENABLE_NATURALIZE_FARMLAND,
      farmlandStrength: this.cfg.NATURALIZE_FARMLAND_STRENGTH,
    };

    return new Promise<NaturalizeResult>((resolve) => {
      const start = () => {
        const done = (res: NaturalizeResult) => {
          this.natInFlight = Math.max(0, this.natInFlight - 1);
          resolve(res);
          this.pumpNatQueue();
        };

        const worker = this.ensureWorker();
        if (worker) {
          const id = this.nextJobId++;
          // Clone pixel buffer so cached `raw` is never detached by Transferable postMessage
          const imgCopy: RgbaImage = {
            width: raw.width,
            height: raw.height,
            data: new Uint8ClampedArray(raw.data),
          };
          new Promise<NaturalizeWorkerResponse>((resJob, rejJob) => {
            this.workerJobs.set(id, { resolve: resJob, reject: rejJob });
            const req: NaturalizeWorkerRequest = { id, kind: 'naturalize', image: imgCopy, opts };
            worker.postMessage(req, [imgCopy.data.buffer]);
          })
            .then((msg) => {
              if (!msg.result) throw new Error('Missing naturalize result');
              this.satCleanCache.set(key, { sig, result: msg.result });
              done(msg.result);
            })
            .catch(() => this.runNaturalizeMainThread(key, sig, raw, opts).then(done));
          return;
        }

        this.runNaturalizeMainThread(key, sig, raw, opts).then(done);
      };

      this.natPendingQueue.push({ key, tile, start });
      this.pumpNatQueue();
    });
  }

  private runNaturalizeMainThread(
    key: string,
    sig: string,
    raw: RgbaImage,
    opts: NaturalizeOptions,
  ): Promise<NaturalizeResult> {
    return new Promise<NaturalizeResult>((resolve) => {
      this.scheduleWork(() => {
        const cached = this.satCleanCache.get(key);
        if (cached && cached.sig === sig) {
          resolve(cached.result);
          return;
        }
        const res = naturalizeSatelliteBuffer(raw, opts);
        this.satCleanCache.set(key, { sig, result: res });
        resolve(res);
      });
    });
  }

  private runStylizeAsync(
    key: string,
    src: RgbaImage,
    neighbors?: SatNeighbors,
  ): Promise<RgbaImage> {
    const perf = this.perfTracker;
    const t0 = perf ? performance.now() : 0;
    const finish = (styled: RgbaImage): RgbaImage => {
      if (perf) perf.recordStylize(key, performance.now() - t0);
      return styled;
    };

    const worker = this.ensureWorker();
    if (worker) {
      const id = this.nextJobId++;
      const imgCopy: RgbaImage = {
        width: src.width,
        height: src.height,
        data: new Uint8ClampedArray(src.data),
      };
      const transfer: Transferable[] = [imgCopy.data.buffer];
      const strips: SatNeighbors | undefined = neighbors ? {} : undefined;
      if (neighbors && strips) {
        const outSize = this.cfg.SAT_TEX_SIZE;
        if (neighbors.north) {
          strips.north = extractEdgeStrip(neighbors.north, 'north', outSize);
          transfer.push(strips.north.data.buffer);
        }
        if (neighbors.south) {
          strips.south = extractEdgeStrip(neighbors.south, 'south', outSize);
          transfer.push(strips.south.data.buffer);
        }
        if (neighbors.west) {
          strips.west = extractEdgeStrip(neighbors.west, 'west', outSize);
          transfer.push(strips.west.data.buffer);
        }
        if (neighbors.east) {
          strips.east = extractEdgeStrip(neighbors.east, 'east', outSize);
          transfer.push(strips.east.data.buffer);
        }
      }
      return new Promise<NaturalizeWorkerResponse>((resolve, reject) => {
        this.workerJobs.set(id, { resolve, reject });
        const req: NaturalizeWorkerRequest = {
          id,
          kind: 'stylize',
          image: imgCopy,
          outSize: this.cfg.SAT_TEX_SIZE,
          ditherStrength: this.cfg.SAT_DITHER_STRENGTH,
          desaturate: this.cfg.SAT_DESATURATE,
          neighbors: strips,
        };
        worker.postMessage(req, transfer);
      })
        .then((msg) => {
          if (!msg.styled) throw new Error('Missing stylize result');
          return finish(msg.styled);
        })
        .catch(() =>
          finish(
            stylizeSatelliteBuffer(
              src,
              this.cfg.SAT_TEX_SIZE,
              EARTHY_TERRAIN_PALETTE,
              this.cfg.SAT_DITHER_STRENGTH,
              this.cfg.SAT_DESATURATE,
              neighbors,
            ),
          ),
        );
    }

    return new Promise<RgbaImage>((resolve) => {
      this.scheduleWork(() => {
        resolve(
          finish(
            stylizeSatelliteBuffer(
              src,
              this.cfg.SAT_TEX_SIZE,
              EARTHY_TERRAIN_PALETTE,
              this.cfg.SAT_DITHER_STRENGTH,
              this.cfg.SAT_DESATURATE,
              neighbors,
            ),
          ),
        );
      });
    });
  }

  private runForestAsync(
    key: string,
    tile: TileCoord,
    satRaw: RgbaImage,
    activeImage: RgbaImage,
    dem: DemTile,
    mask: Uint8Array | null,
    waterMask: Uint8Array | null,
    regionalBiome: RegionalBiomeId,
    osm?: OsmChunkData,
  ): Promise<ForestField> {
    const perf = this.perfTracker;
    const t0 = perf ? performance.now() : 0;
    const finish = (field: ForestField): ForestField => {
      if (perf) perf.recordForest(key, performance.now() - t0);
      return field;
    };

    const opts: ForestFieldOptions = {
      tile,
      satRaw,
      satActive: activeImage,
      dem,
      treeLineM: this.cfg.TREE_LINE_M,
      mask: this.cfg.ENABLE_NATURALIZE ? mask : null,
      waterMask,
      regionalBiome,
      osm,
      excludeRoads: this.cfg.ENABLE_OSM_ROADS_3D,
      excludeBuildings: this.cfg.ENABLE_OSM_BUILDINGS_3D,
    };

    const worker = this.ensureWorker();
    if (worker) {
      const id = this.nextJobId++;
      const activeCopy: RgbaImage = {
        width: activeImage.width,
        height: activeImage.height,
        data: new Uint8ClampedArray(activeImage.data),
      };
      const transfer: Transferable[] = [activeCopy.data.buffer];
      let rawCopy: RgbaImage | undefined;
      if (satRaw === activeImage) {
        rawCopy = activeCopy;
      } else {
        rawCopy = {
          width: satRaw.width,
          height: satRaw.height,
          data: new Uint8ClampedArray(satRaw.data),
        };
        transfer.push(rawCopy.data.buffer);
      }
      const demCopy: DemTile = {
        ...dem,
        heights: new Float32Array(dem.heights),
      };
      transfer.push(demCopy.heights.buffer);
      const maskCopy = opts.mask ? new Uint8Array(opts.mask) : null;
      if (maskCopy) transfer.push(maskCopy.buffer);
      const waterCopy = waterMask ? new Uint8Array(waterMask) : null;
      if (waterCopy) transfer.push(waterCopy.buffer);

      return new Promise<NaturalizeWorkerResponse>((resolve, reject) => {
        this.workerJobs.set(id, { resolve, reject });
        const req: NaturalizeWorkerRequest = {
          id,
          kind: 'forest',
          opts: {
            ...opts,
            satActive: activeCopy,
            satRaw: rawCopy,
            dem: demCopy,
            mask: maskCopy,
            waterMask: waterCopy,
          },
        };
        worker.postMessage(req, transfer);
      })
        .then((msg) => {
          if (!msg.forest) throw new Error('Missing forest result');
          return finish(msg.forest);
        })
        .catch(() => finish(computeForestField(opts)));
    }

    return new Promise<ForestField>((resolve) => {
      this.scheduleWork(() => {
        resolve(finish(computeForestField(opts)));
      });
    });
  }

  private scheduleWork(fn: () => void): void {
    this.natQueue.push(fn);
    if (this.natScheduled) return;
    this.natScheduled = true;
    const pump = () => {
      const task = this.natQueue.shift();
      if (task) task();
      if (this.natQueue.length > 0) {
        window.setTimeout(pump, 0);
      } else {
        this.natScheduled = false;
      }
    };
    window.setTimeout(pump, 0);
  }

  private scheduleRenaturalize(key: string, notifyNeighbors: boolean, delayMs = RENAT_DEBOUNCE_MS): void {
    const ver = this.originVersion;
    const prev = this.renatDebounce.get(key);
    if (prev) {
      window.clearTimeout(prev.timer);
      prev.notifyNeighbors = prev.notifyNeighbors || notifyNeighbors;
      prev.ver = ver;
      prev.timer = window.setTimeout(() => {
        const entry = this.renatDebounce.get(key);
        this.renatDebounce.delete(key);
        if (!entry || entry.ver !== this.originVersion) return;
        const cur = this.chunks.get(key);
        if (cur) this.renaturalizeChunk(cur, entry.notifyNeighbors);
      }, delayMs);
      return;
    }
    const timer = window.setTimeout(() => {
      const entry = this.renatDebounce.get(key);
      this.renatDebounce.delete(key);
      if (!entry || entry.ver !== this.originVersion) return;
      const cur = this.chunks.get(key);
      if (cur) this.renaturalizeChunk(cur, entry.notifyNeighbors);
    }, delayMs);
    this.renatDebounce.set(key, { timer, notifyNeighbors, ver });
  }

  private applyStyledBufferToChunk(chunk: LoadedChunk, styled: RgbaImage): void {
    chunk.satStyled = styled;
    const img = chunk.texture.image as { data: Uint8ClampedArray; width: number; height: number };
    if (img.width === styled.width && img.height === styled.height) {
      img.data.set(styled.data);
    } else {
      chunk.texture.image = { data: styled.data, width: styled.width, height: styled.height };
    }
    chunk.texture.needsUpdate = true;
  }

  private applyForestFieldToChunk(chunk: LoadedChunk, field: ForestField): void {
    chunk.forestField = field;
    const img = chunk.forestDensityTex.image as { data: Uint8Array };
    this.writeForestDensityBuffer(img.data, field, this.cfg.ENABLE_DENSE_FOREST);
    chunk.forestDensityTex.needsUpdate = true;
  }

  private renaturalizeChunk(chunk: LoadedChunk, notifyNeighbors: boolean): void {
    const key = chunk.key;
    const ver = this.originVersion;
    const epoch = ++chunk.natEpoch;
    const perf = this.perfTracker;
    const t0 = perf ? performance.now() : 0;

    // Coalesce any queued restyle for this chunk since we are stylizing it as part of this pass
    this.restyleQueue.delete(key);

    const finalize = (cur: LoadedChunk, styled: RgbaImage, forest: ForestField) => {
      if (ver !== this.originVersion) return;
      if (this.chunks.get(key) !== cur || cur.natEpoch !== epoch) return;
      this.applyStyledBufferToChunk(cur, styled);
      this.applyForestFieldToChunk(cur, forest);
      if (notifyNeighbors) this.enqueueCardinalRestyles(cur.tile);
      if (perf) perf.recordRenaturalize(key, performance.now() - t0);
      this.onTextureUpdatedCb?.({
        key: cur.key,
        tile: cur.tile,
        dem: cur.dem,
        raw: this.getSourceImage(cur),
        activeImage: this.getActiveImage(cur),
        styled: cur.satStyled,
        mask: this.cfg.ENABLE_NATURALIZE ? cur.natMask : null,
        waterMask: cur.waterMask,
        stats: this.cfg.ENABLE_NATURALIZE ? cur.natStats : null,
        regionalBiome: cur.regionalBiome,
        forestField: cur.forestField,
      });
    };

    if (!this.cfg.ENABLE_NATURALIZE) {
      const src = this.getSourceImage(chunk);
      const active = this.getActiveImage(chunk);
      Promise.all([
        this.runStylizeAsync(key, active, this.getSatNeighbors(chunk.tile)),
        this.runForestAsync(key, chunk.tile, src, active, chunk.dem, null, chunk.waterMask, chunk.regionalBiome, chunk.osm),
      ]).then(([styled, forest]) => finalize(chunk, styled, forest));
      return;
    }

    const src = this.getSourceImage(chunk);
    this.runNaturalizeAsync(key, chunk.tile, src, chunk.dem, chunk.regionalBiome, chunk.osm).then((nat) => {
      if (ver !== this.originVersion) return;
      const cur = this.chunks.get(key);
      if (!cur || cur.natEpoch !== epoch) return;
      cur.satClean = nat.image;
      cur.natMask = nat.mask;
      cur.waterMask = nat.waterMask;
      cur.natStats = nat.stats;
      const active = this.getActiveImage(cur);
      Promise.all([
        this.runStylizeAsync(key, active, this.getSatNeighbors(cur.tile)),
        this.runForestAsync(key, cur.tile, this.getSourceImage(cur), active, cur.dem, cur.natMask, cur.waterMask, cur.regionalBiome, cur.osm),
      ]).then(([styled, forest]) => finalize(cur, styled, forest));
    });
  }

  applyOsmData(key: string, osm: OsmChunkData): void {
    const c = this.chunks.get(key);
    if (!c) return;
    c.osm = osm;
    if (!this.cfg.ENABLE_NATURALIZE) {
      const ver = this.originVersion;
      const epoch = c.natEpoch;
      this.runForestAsync(
        key,
        c.tile,
        this.getSourceImage(c),
        this.getActiveImage(c),
        c.dem,
        null,
        c.waterMask,
        c.regionalBiome,
        osm,
      ).then((field) => {
        if (ver !== this.originVersion) return;
        const cur = this.chunks.get(key);
        if (!cur || cur.natEpoch !== epoch) return;
        this.applyForestFieldToChunk(cur, field);
        this.onTextureUpdatedCb?.({
          key: cur.key,
          tile: cur.tile,
          dem: cur.dem,
          raw: this.getSourceImage(cur),
          activeImage: this.getActiveImage(cur),
          styled: cur.satStyled,
          mask: null,
          waterMask: cur.waterMask,
          stats: null,
          regionalBiome: cur.regionalBiome,
          forestField: cur.forestField,
        });
      });
      return;
    }
    this.scheduleRenaturalize(key, true, RENAT_DEBOUNCE_MS);
  }

  refreshNaturalize(): void {
    for (const key of this.chunks.keys()) {
      this.scheduleRenaturalize(key, false, 80);
    }
  }

  refreshForestFields(): void {
    const ver = this.originVersion;
    for (const chunk of this.chunks.values()) {
      const key = chunk.key;
      const epoch = chunk.natEpoch;
      this.runForestAsync(
        key,
        chunk.tile,
        this.getSourceImage(chunk),
        this.getActiveImage(chunk),
        chunk.dem,
        chunk.natMask,
        chunk.waterMask,
        chunk.regionalBiome,
        chunk.osm,
      ).then((field) => {
        if (ver !== this.originVersion) return;
        const cur = this.chunks.get(key);
        if (!cur || cur.natEpoch !== epoch) return;
        this.applyForestFieldToChunk(cur, field);
        this.onTextureUpdatedCb?.({
          key: cur.key,
          tile: cur.tile,
          dem: cur.dem,
          raw: this.getSourceImage(cur),
          activeImage: this.getActiveImage(cur),
          styled: cur.satStyled,
          mask: this.cfg.ENABLE_NATURALIZE ? cur.natMask : null,
          waterMask: cur.waterMask,
          stats: this.cfg.ENABLE_NATURALIZE ? cur.natStats : null,
          regionalBiome: cur.regionalBiome,
          forestField: cur.forestField,
        });
      });
    }
  }

  rebuildChunk(key: string): void {
    const c = this.chunks.get(key);
    if (!c) return;
    this.rebuildChunkGeometry(c, c.lod);
    this.recountTriangles();
  }

  rebuildChunkAndNeighbors(key: string): void {
    const c = this.chunks.get(key);
    if (!c) return;
    this.rebuildChunkGeometry(c, c.lod);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nKey = this.neighborTileKey(c.tile, dx, dy);
        const nc = nKey ? this.chunks.get(nKey) : undefined;
        if (nc) this.rebuildChunkGeometry(nc, nc.lod);
      }
    }
    this.recountTriangles();
  }

  getOrigin(): WorldOrigin | null {
    return this.origin;
  }

  getBaseElevation(): number {
    return this.baseElevation;
  }

  setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  setOrigin(origin: WorldOrigin): void {
    this.clearChunks();
    this.regionalBiomeCache.clear();
    this.origin = origin;
    this.currentPlayerTile = worldToTile(0, 0, origin);
    this.originVersion += 1;
    this.hasBaseElevation = false;
    this.baseElevation = 0;
    this.lastPlanX = Infinity;
    this.lastPlanZ = Infinity;
    this.lastPlanRadius = -1;
  }

  applyConfig(cfg: AppConfig): void {
    this.cfg = cfg;
    this.lastPlanRadius = -1;
  }

  rebuildAllMeshes(): void {
    if (!this.origin) return;
    for (const chunk of this.chunks.values()) {
      this.rebuildChunkGeometry(chunk, chunk.lod);
    }
    this.recountTriangles();
  }

  update(playerX: number, playerZ: number): void {
    if (!this.origin) return;
    this.retryFallbackChunks();
    const moved = Math.hypot(playerX - this.lastPlanX, playerZ - this.lastPlanZ);
    if (moved < 60 && this.lastPlanRadius === this.cfg.DRAW_RADIUS_CHUNKS) {
      return;
    }
    this.lastPlanX = playerX;
    this.lastPlanZ = playerZ;
    this.lastPlanRadius = this.cfg.DRAW_RADIUS_CHUNKS;
    const playerTile = worldToTile(playerX, playerZ, this.origin);
    this.currentPlayerTile = playerTile;

    const planned = planChunkRing(
      playerX,
      playerZ,
      this.origin,
      this.cfg.DRAW_RADIUS_CHUNKS,
      this.prevLods,
      this.cfg,
    );
    const keep = new Set<string>();
    const plannedDist = new Map<string, number>();

    for (const p of planned) {
      keep.add(p.key);
      plannedDist.set(p.key, p.distM);
      this.prevLods.set(p.key, p.lod);
    }

    for (const key of [...this.chunks.keys()]) {
      if (!keep.has(key)) {
        this.disposeChunk(key);
        this.prevLods.delete(key);
      }
    }
    // Cancel any queued z15 upgrades for chunks that scrolled out of draw or z15 radius
    for (const [k, keys] of [...this.inFlightZ15.entries()]) {
      const c = this.chunks.get(k);
      const outOfZ15Range =
        !c || chebyshevTileDistance(playerTile, c.tile) > this.cfg.Z15_UPGRADE_RADIUS_CHUNKS;
      if (!keep.has(k) || outOfZ15Range) {
        for (const zk of keys) this.queue.cancel(zk);
        this.inFlightZ15.delete(k);
      }
    }

    for (const p of planned) {
      const existing = this.chunks.get(p.key);
      if (existing) {
        const nextEdgeSegs = this.getEdgeSegments(existing.tile);
        if (
          existing.lod !== p.lod ||
          existing.edgeSegments.north !== nextEdgeSegs.north ||
          existing.edgeSegments.south !== nextEdgeSegs.south ||
          existing.edgeSegments.west !== nextEdgeSegs.west ||
          existing.edgeSegments.east !== nextEdgeSegs.east
        ) {
          this.rebuildChunkGeometry(existing, p.lod);
        }
        // Kick off z15 upgrade when an already-loaded chunk enters the z15 radius
        if (
          !existing.z15Done &&
          !this.inFlightZ15.has(existing.key) &&
          chebyshevTileDistance(playerTile, existing.tile) <= this.cfg.Z15_UPGRADE_RADIUS_CHUNKS
        ) {
          this.startZ15Upgrade(existing.key, existing.tile, plannedDist.get(existing.key) ?? 0, this.originVersion);
        }
        continue;
      }
      if (this.inFlight.has(p.key)) {
        this.queue.updatePriority(p.key, p.distM);
        continue;
      }
      this.startChunkFetch(p.key, { z: p.z, x: p.x, y: p.y }, p.distM, p.lod);
    }

    this.recountTriangles();
  }

  isChunkLoadedAt(x: number, z: number): boolean {
    return this.sampler.heightAt(x, z) !== null;
  }

  get stats(): { loadedChunks: number; pendingChunks: number; workQueueCount: number; triangles: number; fallbackUsed: boolean } {
    let fallbackUsed = false;
    for (const c of this.chunks.values()) {
      if (c.dem.isFallback) {
        fallbackUsed = true;
        break;
      }
    }
    const workQueueCount =
      this.inFlight.size +
      this.inFlightZ15.size +
      this.renatDebounce.size +
      this.natPendingQueue.length +
      this.natInFlight +
      this.restyleQueue.size +
      this.restyleInFlight.size +
      this.rebuildQueue.size +
      this.workerJobs.size;
    return {
      loadedChunks: this.chunks.size,
      pendingChunks: this.inFlight.size,
      workQueueCount,
      triangles: this.totalTriangles,
      fallbackUsed,
    };
  }

  private neighborTileKey(tile: TileCoord, dx: number, dy: number): string | null {
    const maxTiles = Math.pow(2, tile.z);
    const ny = tile.y + dy;
    if (ny < 0 || ny >= maxTiles) return null;
    const nx = ((tile.x + dx) % maxTiles + maxTiles) % maxTiles;
    return tileKey(tile.z, nx, ny);
  }

  private getNeighborDem(tile: TileCoord, dx: number, dy: number): DemTile | undefined {
    const nKey = this.neighborTileKey(tile, dx, dy);
    if (!nKey) return undefined;
    const dem = this.chunks.get(nKey)?.dem ?? this.demCache.get(nKey);
    // Placeholder DEMs must never leak into neighbors' edge heights (they would raise walls/ramps)
    return dem && !dem.isFallback ? dem : undefined;
  }

  /** Best guess of local ground level for a placeholder tile: neighbors' mean, else known base, else 0. */
  private fallbackBaseElevation(tile: TileCoord): number {
    let sum = 0;
    let n = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const d = this.getNeighborDem(tile, dx, dy);
        if (!d) continue;
        let m = 0;
        for (let i = 0; i < d.heights.length; i += 7) m += d.heights[i];
        sum += m / Math.ceil(d.heights.length / 7);
        n++;
      }
    }
    if (n > 0) return sum / n;
    return this.hasBaseElevation ? this.baseElevation : 0;
  }

  /** Fetches a DEM tile with a few spaced retries before giving up (transient S3 errors are common). */
  private async fetchDemWithRetry(tile: TileCoord, signal: AbortSignal): Promise<DemTile | null> {
    const delays = [0, 600, 1800];
    for (let i = 0; i < delays.length; i++) {
      if (delays[i] > 0) await new Promise((r) => setTimeout(r, delays[i]));
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      try {
        return await fetchDemTile(tile, this.decoder, signal);
      } catch (err) {
        if (signal.aborted) throw err;
      }
    }
    return null;
  }

  /** Periodically replaces placeholder elevation with real data once the tile becomes reachable. */
  private retryFallbackChunks(): void {
    const now = performance.now();
    if (now - this.lastFallbackRetryMs < 10000) return;
    this.lastFallbackRetryMs = now;
    const ver = this.originVersion;
    for (const chunk of this.chunks.values()) {
      if (!chunk.dem.isFallback || this.demRetrying.has(chunk.key)) continue;
      this.demRetrying.add(chunk.key);
      const ctrl = new AbortController();
      fetchDemTile(chunk.tile, this.decoder, ctrl.signal)
        .then((real) => {
          this.demRetrying.delete(chunk.key);
          if (ver !== this.originVersion) return;
          const cur = this.chunks.get(chunk.key);
          if (!cur || !cur.dem.isFallback) return;
          cur.dem = real;
          this.demCache.set(chunk.key, real);
          if (!this.hasBaseElevation) {
            this.baseElevation = real.heights[Math.floor(real.heights.length * 0.5)];
            this.hasBaseElevation = true;
          }
          this.rebuildChunkAndNeighbors(chunk.key);
          this.scheduleRenaturalize(chunk.key, false, RENAT_DEBOUNCE_MS);
        })
        .catch(() => {
          this.demRetrying.delete(chunk.key);
        });
    }
  }

  private getEdgeSegments(tile: TileCoord): EdgeNeighborSegments {
    const segFor = (dx: number, dy: number): number | undefined => {
      const nKey = this.neighborTileKey(tile, dx, dy);
      if (!nKey) return undefined;
      const lod = this.prevLods.get(nKey) ?? this.chunks.get(nKey)?.lod;
      return lod !== undefined ? this.cfg.LOD_SEGMENTS[lod] : undefined;
    };
    return {
      north: segFor(0, -1),
      south: segFor(0, 1),
      west: segFor(-1, 0),
      east: segFor(1, 0),
    };
  }

  private getSatNeighbors(tile: TileCoord): SatNeighbors {
    const satFor = (dx: number, dy: number): RgbaImage | undefined => {
      const nKey = this.neighborTileKey(tile, dx, dy);
      if (!nKey) return undefined;
      const nc = this.chunks.get(nKey);
      if (nc) return this.getActiveImage(nc);
      return this.satRawCache.get(nKey);
    };
    return {
      north: satFor(0, -1),
      south: satFor(0, 1),
      west: satFor(-1, 0),
      east: satFor(1, 0),
    };
  }

  private enqueueRestyle(key: string): void {
    if (!this.chunks.has(key)) return;
    if (this.restyleInFlight.has(key)) {
      this.restyleDirtyWhileInFlight.add(key);
      return;
    }
    this.restyleQueue.add(key);
  }

  private enqueueCardinalRestyles(tile: TileCoord): void {
    const dirs: Array<[number, number]> = [[0, -1], [0, 1], [-1, 0], [1, 0]];
    for (const [dx, dy] of dirs) {
      const nKey = this.neighborTileKey(tile, dx, dy);
      if (nKey && this.chunks.has(nKey)) {
        this.enqueueRestyle(nKey);
      }
    }
  }

  pumpRestyles(maxPerFrame = 1, budgetMs = 8.0): void {
    if (this.restyleQueue.size === 0 || this.restyleInFlight.size >= 2) return;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let started = 0;
    const ver = this.originVersion;
    for (const key of this.restyleQueue) {
      this.restyleQueue.delete(key);
      const chunk = this.chunks.get(key);
      if (!chunk) continue;
      if (this.restyleInFlight.has(key)) {
        this.restyleDirtyWhileInFlight.add(key);
        continue;
      }
      this.restyleInFlight.add(key);
      const active = this.getActiveImage(chunk);
      const neighbors = this.getSatNeighbors(chunk.tile);
      this.runStylizeAsync(key, active, neighbors)
        .then((styled) => {
          this.restyleInFlight.delete(key);
          if (ver === this.originVersion) {
            const cur = this.chunks.get(key);
            if (cur) this.applyStyledBufferToChunk(cur, styled);
            if (this.restyleDirtyWhileInFlight.delete(key) && cur) {
              this.restyleQueue.add(key);
            }
          } else {
            this.restyleDirtyWhileInFlight.delete(key);
          }
        })
        .catch(() => {
          this.restyleInFlight.delete(key);
          this.restyleDirtyWhileInFlight.delete(key);
        });
      started += 1;
      if (started >= maxPerFrame || this.restyleInFlight.size >= 2) break;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (now - t0 >= budgetMs) break;
    }
  }

  private startZ15Upgrade(chunkKey: string, tile: TileCoord, basePriority: number, ver: number): void {
    if (this.inFlightZ15.has(chunkKey)) return;
    const existing = this.chunks.get(chunkKey);
    if (existing?.z15Done) return;
    if (
      this.currentPlayerTile &&
      chebyshevTileDistance(this.currentPlayerTile, tile) > this.cfg.Z15_UPGRADE_RADIUS_CHUNKS
    ) {
      return;
    }
    const { gridSize, tiles } = childTilesFor(tile, 2); // 4x4 at z15 (~3 m/px)
    const fetchKeys: string[] = [];
    const promises = tiles.map((ct, idx) => {
      const ck = `z15:${tileKey(ct.z, ct.x, ct.y)}`;
      const cached = this.satZ15Cache.get(ck);
      if (cached) return Promise.resolve(cached);
      fetchKeys.push(ck);
      return this.queue
        .enqueue(
          ck,
          basePriority + 50000 + idx, // Low priority so base z13 terrain always streams first
          async (signal) => {
            const img = await fetchImageryTile(ct, this.decoder, signal);
            this.satZ15Cache.set(ck, img);
            return img;
          },
          1,
        );
    });

    if (fetchKeys.length > 0) {
      this.inFlightZ15.set(chunkKey, fetchKeys);
      this.perfTracker?.recordZ15Requests(fetchKeys.length);
    }

    Promise.all(promises)
      .then((children) => {
        this.inFlightZ15.delete(chunkKey);
        if (ver !== this.originVersion) return;
        const chunk = this.chunks.get(chunkKey);
        if (!chunk) return;
        let stitched: RgbaImage;
        try {
          stitched = stitchTileGrid(children, gridSize);
        } catch {
          return; // Keep z13 fallback silently on stitch mismatch
        }
        chunk.satHiRes = stitched;
        chunk.z15Done = true;
        this.scheduleRenaturalize(chunkKey, true, RENAT_DEBOUNCE_MS);
      })
      .catch(() => {
        this.inFlightZ15.delete(chunkKey);
        // Silent fallback to z13 tile if any z15 child fails or aborts
      });
  }

  private startChunkFetch(key: string, tile: TileCoord, priority: number, targetLod: LodLevel): void {
    const ver = this.originVersion;
    this.inFlight.add(key);

    this.queue
      .enqueue(
        key,
        priority,
        async (signal) => {
          let dem = this.demCache.get(key);
          if (!dem) {
            const real = await this.fetchDemWithRetry(tile, signal);
            if (real) {
              dem = real;
              this.demCache.set(key, dem);
            } else {
              // Flat placeholder at local ground level; not cached, so it is retried later
              dem = createFallbackDemTile(tile, 64, this.fallbackBaseElevation(tile));
            }
          }

          let raw = this.satRawCache.get(key);
          if (!raw) {
            try {
              raw = await fetchImageryTile(tile, this.decoder, signal);
            } catch (err) {
              if (signal.aborted) throw err;
              raw = createFallbackImageryTile(tile, 128);
            }
            this.satRawCache.set(key, raw);
          }
          return { dem, raw };
        },
        1,
      )
      .then(async ({ dem, raw }) => {
        this.inFlight.delete(key);
        if (ver !== this.originVersion || !this.origin) return;
        if (!this.prevLods.has(key)) return;

        if (!this.hasBaseElevation && !dem.isFallback) {
          this.baseElevation = dem.heights[Math.floor(dem.heights.length * 0.5)];
          this.hasBaseElevation = true;
        }

        const regionalBiome = this.initialRegionalBiomeForTile(tile);
        let satClean = raw;
        let natMask: Uint8Array | null = null;
        let waterMask: Uint8Array | null = null;
        let natStats: NaturalizeStats | null = null;
        if (this.cfg.ENABLE_NATURALIZE) {
          const nat = await this.runNaturalizeAsync(key, tile, raw, dem, regionalBiome);
          if (ver !== this.originVersion || !this.origin || !this.prevLods.has(key)) return;
          satClean = nat.image;
          natMask = nat.mask;
          waterMask = nat.waterMask;
          natStats = nat.stats;
        }

        const curLod = this.prevLods.get(key) ?? targetLod;
        const activeImage = this.cfg.ENABLE_NATURALIZE ? satClean : raw;

        const [styled, forestField] = await Promise.all([
          this.runStylizeAsync(key, activeImage, this.getSatNeighbors(tile)),
          this.runForestAsync(key, tile, raw, activeImage, dem, natMask, waterMask, regionalBiome),
        ]);
        if (ver !== this.originVersion || !this.origin || !this.prevLods.has(key)) return;

        const tex = new THREE.DataTexture(styled.data, styled.width, styled.height, THREE.RGBAFormat);
        tex.magFilter = THREE.NearestFilter;
        tex.minFilter = THREE.NearestFilter;
        tex.generateMipmaps = false;
        tex.flipY = true;
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;

        const forestDensityTex = this.makeForestDensityTex(forestField);
        if (!this.cfg.ENABLE_DENSE_FOREST) {
          (forestDensityTex.image as { data: Uint8Array }).data.fill(0);
          forestDensityTex.needsUpdate = true;
        }
        const waterBedTex = this.makeWaterBedTex();
        const beachTex = this.makeBeachTex();

        const mat = createTerrainMaterial(
          tex,
          this.grimeMap,
          this.cliffMap,
          this.sharedUniforms,
          forestDensityTex,
          this.forestCanopyMap,
          this.forestFloorMap,
          waterBedTex,
          beachTex,
        );
        const b = tileBoundsWorld(tile, this.origin);
        const seg = this.cfg.LOD_SEGMENTS[curLod];
        const edgeSegments = this.getEdgeSegments(tile);
        const built = buildChunkGeometry(
          key,
          b.minX,
          b.minZ,
          b.sizeM,
          seg,
          dem,
          this.cfg.CHUNK_SKIRT_DEPTH_M,
          this.cfg.ENABLE_RELIEF_BOOST ? this.cfg.RELIEF_BOOST_SCALE : 1.0,
          this.baseElevation,
          this.riverCarveProvider?.(key),
          {
            getNeighborDem: (dx, dy) => this.getNeighborDem(tile, dx, dy),
            edgeSegments,
            satTexSize: styled.width,
          },
        );
        const mesh = new THREE.Mesh(built.geometry, mat);
        mesh.name = `chunk:${key}`;
        mesh.receiveShadow = true;
        this.group.add(mesh);
        this.sampler.register(built.grid);

        const loaded: LoadedChunk = {
          key,
          tile,
          lod: curLod,
          edgeSegments,
          dem,
          satRaw: raw,
          satHiRes: null,
          satClean,
          natMask,
          waterMask,
          natStats,
          regionalBiome,
          satStyled: styled,
          forestField,
          forestDensityTex,
          waterBedTex,
          beachTex,
          texture: tex,
          material: mat,
          mesh,
          triangles: (built.geometry.index?.count ?? 0) / 3,
          natEpoch: 1,
          z15Done: false,
        };
        this.chunks.set(key, loaded);

        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nKey = this.neighborTileKey(tile, dx, dy);
            const nChunk = nKey ? this.chunks.get(nKey) : undefined;
            if (!nChunk) continue;
            if (Math.abs(dx) + Math.abs(dy) === 1) {
              this.enqueueRestyle(nKey!);
            }
            this.rebuildQueue.add(nKey!);
          }
        }

        this.recountTriangles();
        this.onReadyCb?.({
          key,
          tile,
          dem,
          raw,
          activeImage,
          styled,
          mask: natMask,
          waterMask,
          stats: natStats,
          regionalBiome,
          forestField,
        });

        // Low-priority regional biome z10 fetch (schedules debounced re-naturalize only if biome differs)
        this.fetchRegionalBiomeInBackground(key, tile, ver);
        // Kick off low-priority 4x4 z15 imagery upgrade only within Z15_UPGRADE_RADIUS_CHUNKS
        if (
          !this.currentPlayerTile ||
          chebyshevTileDistance(this.currentPlayerTile, tile) <= this.cfg.Z15_UPGRADE_RADIUS_CHUNKS
        ) {
          this.startZ15Upgrade(key, tile, priority, ver);
        }
      })
      .catch(() => {
        this.inFlight.delete(key);
      });
  }

  private rebuildChunkGeometry(chunk: LoadedChunk, newLod: LodLevel): void {
    if (!this.origin) return;
    const b = tileBoundsWorld(chunk.tile, this.origin);
    const seg = this.cfg.LOD_SEGMENTS[newLod];
    const edgeSegments = this.getEdgeSegments(chunk.tile);
    const built = buildChunkGeometry(
      chunk.key,
      b.minX,
      b.minZ,
      b.sizeM,
      seg,
      chunk.dem,
      this.cfg.CHUNK_SKIRT_DEPTH_M,
      this.cfg.ENABLE_RELIEF_BOOST ? this.cfg.RELIEF_BOOST_SCALE : 1.0,
      this.baseElevation,
      this.riverCarveProvider?.(chunk.key),
      {
        getNeighborDem: (dx, dy) => this.getNeighborDem(chunk.tile, dx, dy),
        edgeSegments,
        satTexSize: chunk.satStyled.width,
      },
    );
    chunk.mesh.geometry.dispose();
    chunk.mesh.geometry = built.geometry;
    chunk.lod = newLod;
    chunk.edgeSegments = edgeSegments;
    chunk.triangles = (built.geometry.index?.count ?? 0) / 3;
    this.sampler.register(built.grid);
  }

  private disposeChunk(key: string): void {
    const z15Keys = this.inFlightZ15.get(key);
    if (z15Keys) {
      for (const zk of z15Keys) this.queue.cancel(zk);
      this.inFlightZ15.delete(key);
    }
    const deb = this.renatDebounce.get(key);
    if (deb) {
      window.clearTimeout(deb.timer);
      this.renatDebounce.delete(key);
    }
    this.restyleQueue.delete(key);
    this.restyleInFlight.delete(key);
    this.restyleDirtyWhileInFlight.delete(key);
    for (let i = this.natPendingQueue.length - 1; i >= 0; i--) {
      if (this.natPendingQueue[i].key === key) this.natPendingQueue.splice(i, 1);
    }
    const c = this.chunks.get(key);
    if (!c) return;
    this.group.remove(c.mesh);
    c.mesh.geometry.dispose();
    c.material.dispose();
    c.texture.dispose();
    c.forestDensityTex.dispose();
    c.waterBedTex.dispose();
    c.beachTex.dispose();
    if (this.lastSampleChunk === c) this.lastSampleChunk = null;
    this.sampler.unregister(key);
    this.rebuildQueue.delete(key);
    this.chunks.delete(key);
    this.onDisposeCb?.(key);
  }

  private clearChunks(): void {
    this.lastSampleChunk = null;
    this.queue.clear();
    this.inFlight.clear();
    this.inFlightZ15.clear();
    for (const deb of this.renatDebounce.values()) window.clearTimeout(deb.timer);
    this.renatDebounce.clear();
    this.natPendingQueue.length = 0;
    this.natInFlight = 0;
    this.natQueue.length = 0;
    this.restyleQueue.clear();
    this.restyleInFlight.clear();
    this.restyleDirtyWhileInFlight.clear();
    this.rebuildQueue.clear();
    for (const key of [...this.chunks.keys()]) {
      this.disposeChunk(key);
    }
    this.prevLods.clear();
    this.sampler.clear();
    this.totalTriangles = 0;
  }

  private recountTriangles(): void {
    let tris = 0;
    for (const c of this.chunks.values()) tris += c.triangles;
    this.totalTriangles = tris;
  }

  dispose(): void {
    this.clearChunks();
    this.regionalBiomeCache.clear();
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.workerJobs.clear();
    this.group.parent?.remove(this.group);
  }
}
