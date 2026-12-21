/**
 * IndexedDB cache for baked bounded worlds (WorldData), keyed by rounded lat/lon + grid size.
 * Guarantees that a second load of the same coordinates skips ALL network requests.
 * ZERO Three.js imports (works in Node tests via injected/memory store).
 */

import { bakeWorld, buildWorldCacheKey, type BakeWorldOptions } from '../worldBake/bakeWorld';
import {
  WORLD_BAKE_VERSION,
  WORLD_GRID_SIZE,
  WORLD_ZOOM,
  type WorldData,
} from '../worldBake/types';

export const WORLD_CACHE_DB_NAME = 'psx-bounded-worlds';
const WORLD_CACHE_STORE = 'worlds';
const WORLD_CACHE_SCHEMA_VERSION = 1;

export interface WorldCacheStore {
  get(key: string): Promise<WorldData | undefined>;
  put(key: string, world: WorldData): Promise<void>;
  delete(key: string): Promise<void>;
  keys(): Promise<string[]>;
  clear(): Promise<void>;
}

/** Pure in-memory store fallback (and test double). */
export function createMemoryWorldCache(): WorldCacheStore {
  const map = new Map<string, WorldData>();
  return {
    async get(key) {
      return map.get(key);
    },
    async put(key, world) {
      map.set(key, world);
    },
    async delete(key) {
      map.delete(key);
    },
    async keys() {
      return Array.from(map.keys());
    },
    async clear() {
      map.clear();
    },
  };
}

/** Opens the IndexedDB database holding full baked WorldData records. */
export function openWorldCacheIdb(
  dbName = WORLD_CACHE_DB_NAME,
): Promise<WorldCacheStore | null> {
  if (typeof indexedDB === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(dbName, WORLD_CACHE_SCHEMA_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(WORLD_CACHE_STORE)) {
          db.createObjectStore(WORLD_CACHE_STORE);
        }
      };
      req.onerror = () => resolve(null);
      req.onsuccess = () => {
        const db = req.result;
        resolve({
          get(key: string): Promise<WorldData | undefined> {
            return new Promise((res) => {
              try {
                const tx = db.transaction(WORLD_CACHE_STORE, 'readonly');
                const r = tx.objectStore(WORLD_CACHE_STORE).get(key);
                r.onsuccess = () => res(r.result as WorldData | undefined);
                r.onerror = () => res(undefined);
              } catch {
                res(undefined);
              }
            });
          },
          put(key: string, world: WorldData): Promise<void> {
            return new Promise((res) => {
              try {
                const tx = db.transaction(WORLD_CACHE_STORE, 'readwrite');
                tx.objectStore(WORLD_CACHE_STORE).put(world, key);
                tx.oncomplete = () => res();
                tx.onerror = () => res();
              } catch {
                res();
              }
            });
          },
          delete(key: string): Promise<void> {
            return new Promise((res) => {
              try {
                const tx = db.transaction(WORLD_CACHE_STORE, 'readwrite');
                tx.objectStore(WORLD_CACHE_STORE).delete(key);
                tx.oncomplete = () => res();
                tx.onerror = () => res();
              } catch {
                res();
              }
            });
          },
          keys(): Promise<string[]> {
            return new Promise((res) => {
              try {
                const tx = db.transaction(WORLD_CACHE_STORE, 'readonly');
                const r = tx.objectStore(WORLD_CACHE_STORE).getAllKeys();
                r.onsuccess = () => res((r.result ?? []).map(String));
                r.onerror = () => res([]);
              } catch {
                res([]);
              }
            });
          },
          clear(): Promise<void> {
            return new Promise((res) => {
              try {
                const tx = db.transaction(WORLD_CACHE_STORE, 'readwrite');
                tx.objectStore(WORLD_CACHE_STORE).clear();
                tx.oncomplete = () => res();
                tx.onerror = () => res();
              } catch {
                res();
              }
            });
          },
        });
      };
    } catch {
      resolve(null);
    }
  });
}

function isValidCachedWorld(
  world: WorldData | undefined,
  expectedKey: string,
  expectedGridSize: number,
  expectedZoom: number,
): world is WorldData {
  if (!world) return false;
  if (world.version !== WORLD_BAKE_VERSION) return false;
  if (world.cacheKey !== expectedKey) return false;
  if (world.gridSize !== expectedGridSize || world.zoom !== expectedZoom) return false;
  if (!Array.isArray(world.tiles) || world.tiles.length !== expectedGridSize * expectedGridSize) {
    return false;
  }
  return world.tiles.every(
    (t) =>
      t &&
      t.heightmap?.heights instanceof Float32Array &&
      t.imagery?.naturalized?.data instanceof Uint8ClampedArray &&
      t.waterMask?.data instanceof Uint8Array &&
      t.biomeMap?.mask instanceof Uint8Array,
  );
}

export interface LoadOrBakeWorldOptions extends BakeWorldOptions {
  /** Optional custom store (defaults to IndexedDB, falling back to null if unavailable). */
  cacheStore?: WorldCacheStore | null;
  /** Force bypass reading cache and re-bake from network (still updates cache). */
  forceRebake?: boolean;
}

export interface LoadOrBakeWorldResult {
  world: WorldData;
  fromCache: boolean;
  cacheKey: string;
}

/**
 * Checks IndexedDB for a baked WorldData matching (lat, lon, gridSize, zoom).
 * On cache hit, returns immediately with ZERO network calls.
 * On cache miss (or forceRebake), bakes the world and persists it to the cache.
 */
export async function loadOrBakeWorld(
  opts: LoadOrBakeWorldOptions,
): Promise<LoadOrBakeWorldResult> {
  const gridSize = opts.gridSize ?? WORLD_GRID_SIZE;
  const zoom = opts.zoom ?? WORLD_ZOOM;
  const cacheKey = buildWorldCacheKey(opts.lat, opts.lon, gridSize, zoom);

  const store =
    opts.cacheStore !== undefined ? opts.cacheStore : await openWorldCacheIdb();

  if (store && !opts.forceRebake) {
    const cached = await store.get(cacheKey);
    if (isValidCachedWorld(cached, cacheKey, gridSize, zoom)) {
      const total = cached.tiles.length;
      opts.onProgress?.({
        completedTiles: total,
        totalTiles: total,
        phase: 'done',
        fraction: 1,
        message: `Loaded ${gridSize}x${gridSize} world from cache (0 network calls).`,
      });
      return { world: cached, fromCache: true, cacheKey };
    }
  }

  const world = await bakeWorld(opts);
  if (store) {
    try {
      await store.put(cacheKey, world);
    } catch {
      // Storage quota errors should never block entering the world.
    }
  }
  return { world, fromCache: false, cacheKey };
}
