/**
 * Spatial-hashed water mesh detector.
 * Indexes actual rendered water mesh triangles (from OSM lakes, rivers, coastline seas,
 * and imagery-derived polygons) so vegetation can cheaply test and inhibit tree/shrub
 * growth anywhere on or within a shoreline margin of any water mesh.
 * ZERO Three.js or DOM imports so it stays fast and unit-testable.
 */

export interface WaterMeshBounds {
  minX: number;
  minZ: number;
  maxX: number;
  maxZ: number;
}

export interface WaterMeshHit {
  chunkKey: string;
  waterY: number;
  inside: boolean;
  distM: number;
}

interface IndexedTri {
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  cx: number;
  cy: number;
  cz: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  v0x: number;
  v0z: number;
  v1x: number;
  v1z: number;
  dot00: number;
  dot01: number;
  dot11: number;
  invDenom: number;
}

interface ChunkMeshEntry {
  key: string;
  tris: IndexedTri[];
  bounds: WaterMeshBounds;
  cellKeys: string[];
}

const DEFAULT_CELL_SIZE_M = 128;
const EPS = 1e-6;

function distSqPointToSegment2D(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number,
): number {
  const abx = bx - ax;
  const abz = bz - az;
  const lenSq = abx * abx + abz * abz;
  let t = 0;
  if (lenSq > 1e-10) {
    t = ((px - ax) * abx + (pz - az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (ax + abx * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dz * dz;
}

/** Barycentric point-in-triangle test in XZ plane. Returns interpolated Y if inside, else null. */
function barycentricHitXZ(px: number, pz: number, t: IndexedTri): number | null {
  if (t.invDenom === 0) return null;
  const v2x = px - t.ax;
  const v2z = pz - t.az;
  const dot02 = t.v0x * v2x + t.v0z * v2z;
  const dot12 = t.v1x * v2x + t.v1z * v2z;
  const u = (t.dot11 * dot02 - t.dot01 * dot12) * t.invDenom;
  if (u < -EPS || u > 1 + EPS) return null;
  const v = (t.dot00 * dot12 - t.dot01 * dot02) * t.invDenom;
  if (v >= -EPS && u + v <= 1 + EPS) {
    return t.ay + u * (t.cy - t.ay) + v * (t.by - t.ay);
  }
  return null;
}

/** Closest point distance squared from XZ point (px, pz) to triangle edges, plus approximate Y. */
function edgeDistanceXZ(px: number, pz: number, t: IndexedTri): { distSq: number; waterY: number } {
  const d0 = distSqPointToSegment2D(px, pz, t.ax, t.az, t.bx, t.bz);
  const d1 = distSqPointToSegment2D(px, pz, t.bx, t.bz, t.cx, t.cz);
  const d2 = distSqPointToSegment2D(px, pz, t.cx, t.cz, t.ax, t.az);
  const minD = Math.min(d0, d1, d2);
  const waterY = minD === d0 ? (t.ay + t.by) * 0.5 : minD === d1 ? (t.by + t.cy) * 0.5 : (t.cy + t.ay) * 0.5;
  return { distSq: minD, waterY };
}

export class WaterMeshDetector {
  private readonly cellSizeM: number;
  private readonly chunks = new Map<string, ChunkMeshEntry>();
  private readonly grid = new Map<string, Array<{ chunkKey: string; tri: IndexedTri }>>();
  private totalTriangles = 0;

  constructor(cellSizeM = DEFAULT_CELL_SIZE_M) {
    this.cellSizeM = Math.max(16, cellSizeM);
  }

  private cellKey(cx: number, cz: number): string {
    return `${cx},${cz}`;
  }

  /**
   * Registers or replaces the water mesh geometry for a chunk.
   * Returns the combined dirty bounds (previous + new) so vegetation can invalidate affected cells.
   */
  setChunkMesh(key: string, positions: Float32Array, indices: Uint32Array): WaterMeshBounds | null {
    const prevBounds = this.removeChunk(key);
    const triCount = Math.floor(indices.length / 3);
    if (triCount === 0 || positions.length < 9) return prevBounds;

    const tris: IndexedTri[] = [];
    let gMinX = Infinity;
    let gMaxX = -Infinity;
    let gMinZ = Infinity;
    let gMaxZ = -Infinity;
    const touchedCells = new Set<string>();

    for (let i = 0; i < triCount; i++) {
      const i0 = indices[i * 3] * 3;
      const i1 = indices[i * 3 + 1] * 3;
      const i2 = indices[i * 3 + 2] * 3;
      if (i0 + 2 >= positions.length || i1 + 2 >= positions.length || i2 + 2 >= positions.length) {
        continue;
      }
      const ax = positions[i0];
      const ay = positions[i0 + 1];
      const az = positions[i0 + 2];
      const bx = positions[i1];
      const by = positions[i1 + 1];
      const bz = positions[i1 + 2];
      const cx = positions[i2];
      const cy = positions[i2 + 1];
      const cz = positions[i2 + 2];

      const minX = Math.min(ax, bx, cx);
      const maxX = Math.max(ax, bx, cx);
      const minZ = Math.min(az, bz, cz);
      const maxZ = Math.max(az, bz, cz);

      const v0x = cx - ax;
      const v0z = cz - az;
      const v1x = bx - ax;
      const v1z = bz - az;
      const dot00 = v0x * v0x + v0z * v0z;
      const dot01 = v0x * v1x + v0z * v1z;
      const dot11 = v1x * v1x + v1z * v1z;
      const denom = dot00 * dot11 - dot01 * dot01;
      const invDenom = Math.abs(denom) < 1e-10 ? 0 : 1 / denom;

      const tri: IndexedTri = {
        ax,
        ay,
        az,
        bx,
        by,
        bz,
        cx,
        cy,
        cz,
        minX,
        maxX,
        minZ,
        maxZ,
        v0x,
        v0z,
        v1x,
        v1z,
        dot00,
        dot01,
        dot11,
        invDenom,
      };
      tris.push(tri);

      if (minX < gMinX) gMinX = minX;
      if (maxX > gMaxX) gMaxX = maxX;
      if (minZ < gMinZ) gMinZ = minZ;
      if (maxZ > gMaxZ) gMaxZ = maxZ;

      const x0 = Math.floor(minX / this.cellSizeM);
      const x1 = Math.floor(maxX / this.cellSizeM);
      const z0 = Math.floor(minZ / this.cellSizeM);
      const z1 = Math.floor(maxZ / this.cellSizeM);
      for (let gz = z0; gz <= z1; gz++) {
        for (let gx = x0; gx <= x1; gx++) {
          const ck = this.cellKey(gx, gz);
          let bucket = this.grid.get(ck);
          if (!bucket) {
            bucket = [];
            this.grid.set(ck, bucket);
          }
          bucket.push({ chunkKey: key, tri });
          touchedCells.add(ck);
        }
      }
    }

    if (tris.length === 0) return prevBounds;

    const bounds: WaterMeshBounds = { minX: gMinX, minZ: gMinZ, maxX: gMaxX, maxZ: gMaxZ };
    this.chunks.set(key, { key, tris, bounds, cellKeys: [...touchedCells] });
    this.totalTriangles += tris.length;

    if (!prevBounds) return bounds;
    return {
      minX: Math.min(prevBounds.minX, bounds.minX),
      minZ: Math.min(prevBounds.minZ, bounds.minZ),
      maxX: Math.max(prevBounds.maxX, bounds.maxX),
      maxZ: Math.max(prevBounds.maxZ, bounds.maxZ),
    };
  }

  removeChunk(key: string): WaterMeshBounds | null {
    const entry = this.chunks.get(key);
    if (!entry) return null;
    for (const ck of entry.cellKeys) {
      const bucket = this.grid.get(ck);
      if (!bucket) continue;
      let write = 0;
      for (let i = 0; i < bucket.length; i++) {
        if (bucket[i].chunkKey !== key) bucket[write++] = bucket[i];
      }
      bucket.length = write;
      if (write === 0) this.grid.delete(ck);
    }
    this.totalTriangles -= entry.tris.length;
    this.chunks.delete(key);
    return entry.bounds;
  }

  clear(): void {
    this.chunks.clear();
    this.grid.clear();
    this.totalTriangles = 0;
  }

  getTriangleCount(): number {
    return this.totalTriangles;
  }

  /**
   * Detects whether (wx, wz) lies on or within `marginM` of any indexed water mesh triangle.
   * When `groundY` is supplied, ignores water meshes lying far below high overhangs/cliffs
   * (only triggers when `groundY <= waterY + maxAboveWaterM`, default 1.5 m).
   */
  detectWaterAt(
    wx: number,
    wz: number,
    groundY?: number,
    marginM = 0,
    maxAboveWaterM = 1.5,
  ): WaterMeshHit | null {
    if (this.totalTriangles === 0) return null;
    const pad = Math.max(0, marginM);
    const padSq = pad * pad;
    const x0 = Math.floor((wx - pad) / this.cellSizeM);
    const x1 = Math.floor((wx + pad) / this.cellSizeM);
    const z0 = Math.floor((wz - pad) / this.cellSizeM);
    const z1 = Math.floor((wz + pad) / this.cellSizeM);

    let bestEdgeHit: WaterMeshHit | null = null;

    for (let gz = z0; gz <= z1; gz++) {
      for (let gx = x0; gx <= x1; gx++) {
        const bucket = this.grid.get(this.cellKey(gx, gz));
        if (!bucket) continue;
        for (let i = 0; i < bucket.length; i++) {
          const item = bucket[i];
          const t = item.tri;
          if (wx < t.minX - pad || wx > t.maxX + pad || wz < t.minZ - pad || wz > t.maxZ + pad) {
            continue;
          }

          const hitY = barycentricHitXZ(wx, wz, t);
          if (hitY !== null) {
            if (groundY === undefined || groundY <= hitY + maxAboveWaterM) {
              return { chunkKey: item.chunkKey, waterY: hitY, inside: true, distM: 0 };
            }
          }

          if (pad > 0) {
            const edge = edgeDistanceXZ(wx, wz, t);
            if (edge.distSq <= padSq && (groundY === undefined || groundY <= edge.waterY + maxAboveWaterM)) {
              const distM = Math.sqrt(edge.distSq);
              if (!bestEdgeHit || distM < bestEdgeHit.distM) {
                bestEdgeHit = { chunkKey: item.chunkKey, waterY: edge.waterY, inside: false, distM };
              }
            }
          }
        }
      }
    }

    return bestEdgeHit;
  }

  /** Fast boolean predicate for vegetation inhibition. */
  isOnWaterMesh(
    wx: number,
    wz: number,
    groundY?: number,
    marginM = 0,
    maxAboveWaterM = 1.5,
  ): boolean {
    return this.detectWaterAt(wx, wz, groundY, marginM, maxAboveWaterM) !== null;
  }

  /** Returns the interpolated water surface height at (wx, wz), or null if dry. */
  getWaterHeightAt(wx: number, wz: number): number | null {
    const hit = this.detectWaterAt(wx, wz, undefined, 0);
    return hit && hit.inside ? hit.waterY : null;
  }
}
