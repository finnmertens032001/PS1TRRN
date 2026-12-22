/**
 * Pooled NEAR-band vegetation system for the bounded world.
 * - Generates deterministic 64 m world-aligned sub-cells cached in an LRU map.
 * - Biome-aware selection across 11 PS1 tree variations (conifer, spruceTall, pine,
 *   broad, giantOak, birch, poplar, willow, palm, acacia, dwarf) + bush + trunks.
 * - Strictly pooled: ONE InstancedMesh per variant (unused biome variants = 0 draw calls).
 * - Hides invisible 3D trunks when flying high (> TRUNK_MAX_ALT_M above ground) or
 *   beyond TRUNK_VISIBLE_RADIUS_M horizontally, using crisp 6-tri tapered trunks.
 * - Smoothly scales trees down at the outer NEAR overlap edge (no Bayer stipple flicker),
 *   handing off seamlessly to FarForestSystem's pooled MID/FAR/XFAR bands.
 */

import * as THREE from 'three';
import { clamp } from '../core/math';
import { hash2D } from '../core/noise';
import type { RegionalBiomeId } from '../data/regionalBiome';
import type { FoliageTextureSet } from '../textures/foliage';
import type { WorldData } from '../worldBake/types';
import {
  generateCellInstances,
  sampleForestFieldUV,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_DWARF_PINE,
  SPECIES_NONE,
  type ForestField,
  type ForestSample,
  type ForestSpeciesCode,
} from '../world/forestField';
import type { TrunkCollider } from '../world/vegetation';
import { sampleCellTriangleHeight, sampleWorldHeight } from './cellSlicer';
import { DEFAULT_CELL_LOD_CONFIG, type CellGrid } from './types';

// Tuning constants for world-aligned bounded vegetation sub-cells
export const NEAR_SUBCELL_M = 64;
export const MID_SUBCELL_M = 128;
export const MID_INNER_GAP_M = 0;         // Kept exported for compatibility; zero gap with pooled MID
export const BAND_HYSTERESIS_M = 36;      // Generous deadband (m) to stop flapping while flying/walking
export const NEAR_DENSITY_SCALE = 0.25;   // ~4.3 m grid spacing (~225 grid points per 64 m sub-cell)
export const NEAR_MAX_INSTANCES = 640;    // High enough that dense 64 m sub-cells NEVER truncate mid-row
export const MID_DENSITY_SCALE = 1.0;     // Kept exported for compatibility
export const MID_MAX_INSTANCES = 85;      // Kept exported for compatibility

export const NEAR_POOL_CAP = 12_000;      // Per-variant safety cap (11 variants = 132k total room)
export const NEAR_BUSH_POOL_CAP = 12_000;
export const NEAR_TRUNK_POOL_CAP = 4_500;
export const TRUNK_VISIBLE_RADIUS_M = 95; // Hide 3D trunks beyond this horizontal distance
export const TRUNK_MAX_ALT_M = 70;        // Hide 3D trunks when flying high above canopy
export const NEAR_LRU_MAX_CELLS = 320;
export const NEAR_OVERLAP_FADE_M = 34;    // Smooth shrink-out into overlapping MID band

export const TREE_VARIANTS = [
  'conifer',
  'spruceTall',
  'pine',
  'snowSpruce',
  'snowPine',
  'snowBirch',
  'broad',
  'giantOak',
  'birch',
  'poplar',
  'willow',
  'palm',
  'acacia',
  'dwarf',
] as const;

export type TreeVariant = (typeof TREE_VARIANTS)[number];

export interface VariantProportion {
  widthMult: number;
  heightMult: number;
  hasTrunkMesh: boolean;
  trunkScale: number;
}

export const VARIANT_PROPORTIONS: Record<TreeVariant, VariantProportion> = {
  conifer:    { widthMult: 1.00, heightMult: 1.00, hasTrunkMesh: true,  trunkScale: 1.00 },
  spruceTall: { widthMult: 0.80, heightMult: 1.18, hasTrunkMesh: true,  trunkScale: 0.90 },
  pine:       { widthMult: 1.24, heightMult: 0.98, hasTrunkMesh: true,  trunkScale: 1.05 },
  snowSpruce: { widthMult: 1.04, heightMult: 1.06, hasTrunkMesh: true,  trunkScale: 1.00 },
  snowPine:   { widthMult: 1.24, heightMult: 0.98, hasTrunkMesh: true,  trunkScale: 1.05 },
  snowBirch:  { widthMult: 0.96, heightMult: 1.08, hasTrunkMesh: false, trunkScale: 0.80 },
  broad:      { widthMult: 1.00, heightMult: 1.00, hasTrunkMesh: true,  trunkScale: 1.00 },
  giantOak:   { widthMult: 1.44, heightMult: 1.26, hasTrunkMesh: true,  trunkScale: 1.45 },
  birch:      { widthMult: 0.96, heightMult: 1.08, hasTrunkMesh: false, trunkScale: 0.80 }, // Pale bark baked on card
  poplar:     { widthMult: 0.62, heightMult: 1.34, hasTrunkMesh: true,  trunkScale: 0.72 },
  willow:     { widthMult: 1.32, heightMult: 0.94, hasTrunkMesh: true,  trunkScale: 1.20 },
  palm:       { widthMult: 1.08, heightMult: 1.14, hasTrunkMesh: false, trunkScale: 0.80 }, // Curved ringed stem baked on card
  acacia:     { widthMult: 1.54, heightMult: 0.86, hasTrunkMesh: false, trunkScale: 0.80 }, // Splayed dark trunk baked on card
  dwarf:      { widthMult: 1.00, heightMult: 1.00, hasTrunkMesh: false, trunkScale: 0.60 },
};

/**
 * Pure deterministic biome-aware tree variation selector.
 * Combines coarse grove noise (~56 m) with fine hash so oaks, poplars, pines, and birches
 * cluster naturally instead of scattering like pure random noise.
 */
export function pickTreeVariant(
  species: ForestSpeciesCode,
  biome: RegionalBiomeId,
  absLat: number,
  nearWater: boolean,
  wx: number,
  wz: number,
): TreeVariant {
  if (species === SPECIES_DWARF_PINE) return 'dwarf';

  const gx = Math.floor(wx / 56);
  const gz = Math.floor(wz / 56);
  const groveRoll = hash2D(gx, gz, 4903);
  const fineRoll = hash2D(Math.floor(wx * 0.5), Math.floor(wz * 0.5), 4919);
  const r = clamp(groveRoll * 0.62 + fineRoll * 0.38, 0, 0.9999);

  if (nearWater) {
    if (biome === 'arid' || biome === 'semi_arid' || absLat < 32) {
      return r < 0.70 ? 'palm' : 'willow';
    }
    if (r < 0.54) return 'willow';
    if (r < 0.84) return 'poplar';
    return 'birch';
  }

  if (biome === 'arid') {
    if (absLat < 36) {
      if (r < 0.44) return 'palm';
      if (r < 0.88) return 'acacia';
      return 'pine';
    }
    if (r < 0.54) return 'acacia';
    if (r < 0.88) return 'pine';
    return 'dwarf';
  }

  if (biome === 'semi_arid') {
    if (absLat < 34) {
      if (r < 0.42) return 'acacia';
      if (r < 0.62) return 'palm';
      if (r < 0.88) return 'pine';
      return 'giantOak';
    }
    if (r < 0.44) return 'pine';
    if (r < 0.68) return 'acacia';
    if (r < 0.84) return 'giantOak';
    return 'poplar';
  }

  if (biome === 'snow') {
    if (species === SPECIES_BIRCH) return r < 0.76 ? 'snowBirch' : 'snowPine';
    if (species === SPECIES_BROADLEAF) {
      if (r < 0.56) return 'snowBirch';
      if (r < 0.82) return 'snowPine';
      return 'snowSpruce';
    }
    if (r < 0.52) return 'snowSpruce';
    if (r < 0.82) return 'snowPine';
    return 'spruceTall';
  }

  if (biome === 'boreal') {
    if (absLat >= 62 && r > 0.82) {
      return species === SPECIES_BIRCH || species === SPECIES_BROADLEAF ? 'snowBirch' : 'snowSpruce';
    }
    if (species === SPECIES_BIRCH) return r < 0.72 ? 'birch' : 'poplar';
    if (species === SPECIES_BROADLEAF) {
      if (r < 0.46) return 'birch';
      if (r < 0.80) return 'poplar';
      return 'broad';
    }
    if (r < 0.48) return 'spruceTall';
    if (r < 0.78) return 'conifer';
    return 'pine';
  }

  // Temperate & lush tropical/subtropical
  if (absLat < 26) {
    if (r < 0.30) return 'palm';
    if (r < 0.60) return 'giantOak';
    if (r < 0.88) return 'broad';
    return 'willow';
  }

  if (species === SPECIES_BIRCH) {
    return r < 0.68 ? 'birch' : 'poplar';
  }
  if (species === SPECIES_BROADLEAF) {
    if (r < 0.44) return 'broad';
    if (r < 0.66) return 'giantOak';
    if (r < 0.88) return 'poplar';
    return 'birch';
  }
  // Conifer stands: mix of Norway spruce, narrow alpine spruce, and Scots pine
  if (r < 0.44) return 'conifer';
  if (r < 0.78) return 'spruceTall';
  return 'pine';
}

interface NearSubCellData {
  key: string;
  sx: number;
  sz: number;
  originX: number;
  originZ: number;
  variants: Record<TreeVariant, number[]>;
  bush: number[];
  trunk: number[];
  trunks: TrunkCollider[];
  instanceCount: number;
}

interface SubCellSpec {
  key: string;
  sx: number;
  sz: number;
  originX: number;
  originZ: number;
  distM: number;
}

interface NearFadeUniforms {
  uFadeStart: THREE.IUniform<number>;
  uFadeEnd: THREE.IUniform<number>;
}

function buildCrossedCardGeo(): THREE.BufferGeometry {
  const hw = 0.5;
  const positions = new Float32Array([
    -hw, 0, 0, hw, 0, 0, -hw, 1, 0,
    hw, 0, 0, hw, 1, 0, -hw, 1, 0,
    0, 0, -hw, 0, 0, hw, 0, 1, -hw,
    0, 0, hw, 0, 1, hw, 0, 1, -hw,
  ]);
  const uvs = new Float32Array([
    0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1,
    0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  return geo;
}

/** 3-sided tapered prism trunk: 6 triangles instead of 16 (saves 62% of trunk tris). */
function buildLowPolyTrunkGeo(): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(0.28, 0.48, 1, 3, 1, true);
  geo.translate(0, 0.5, 0);
  return geo;
}

function makeNearCardMat(
  map: THREE.Texture,
  uniforms: NearFadeUniforms,
  tag: string,
  alphaTest = 0.48,
): THREE.MeshLambertMaterial {
  const mat = new THREE.MeshLambertMaterial({
    map,
    color: 0xffffff,
    alphaTest,
    side: THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () => `psx-near-tree-v2-${tag}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uFadeStart = uniforms.uFadeStart;
    shader.uniforms.uFadeEnd = uniforms.uFadeEnd;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uFadeStart;
        uniform float uFadeEnd;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          vec2 instXz = instanceMatrix[3].xz;
          float nDist = length(instXz - cameraPosition.xz);
          float nVis = 1.0 - smoothstep(uFadeStart, uFadeEnd, nDist);
          transformed.y = transformed.y * nVis;
          transformed.xz = transformed.xz * (0.35 + 0.65 * nVis) * step(0.01, nVis);
        #endif`,
      );
  };
  return mat;
}

function makeEmptyVariantArrays(): Record<TreeVariant, number[]> {
  return {
    conifer: [],
    spruceTall: [],
    pine: [],
    snowSpruce: [],
    snowPine: [],
    snowBirch: [],
    broad: [],
    giantOak: [],
    birch: [],
    poplar: [],
    willow: [],
    palm: [],
    acacia: [],
    dwarf: [],
  };
}

export class CellVegetationSystem {
  private readonly parent = new THREE.Group();
  private readonly active = new Map<string, NearSubCellData>();
  private readonly lru = new Map<string, NearSubCellData>();
  private readonly cardGeo: THREE.BufferGeometry;
  private readonly trunkGeo: THREE.BufferGeometry;
  private readonly fadeUniforms: NearFadeUniforms;
  private readonly bushUniforms: NearFadeUniforms;
  private readonly variantMats: Record<TreeVariant, THREE.MeshLambertMaterial>;
  private readonly bushMat: THREE.MeshLambertMaterial;
  private readonly trunkMat: THREE.MeshLambertMaterial;
  private readonly variantPools: Record<TreeVariant, THREE.InstancedMesh>;
  private readonly bushPool: THREE.InstancedMesh;
  private readonly trunkPool: THREE.InstancedMesh;
  private readonly variantStaging: Record<TreeVariant, Float32Array>;
  private readonly bushStaging: Float32Array;
  private readonly trunkStaging: Float32Array;

  private world: WorldData | null = null;
  private grid: CellGrid | null = null;
  private fields: ForestField[] = [];
  private reliefScale = 1;
  private densityScale = 1;
  private segments: [number, number, number] = [...DEFAULT_CELL_LOD_CONFIG.segments];
  private isWaterFn: ((wx: number, wz: number) => boolean) | null = null;
  private carveFn: ((wx: number, wz: number, baseH: number) => number) | null = null;
  private ignoreTileWaterMask = false;
  private activeInstanceCount = 0;
  private activeTreeTris = 0;
  private activeTrunkTris = 0;
  private poolDirty = false;
  private lastTrunkCenterKey = '';

  private readonly _mat = new THREE.Matrix4();
  private readonly _pos = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _scale = new THREE.Vector3();
  private readonly _yAxis = new THREE.Vector3(0, 1, 0);

  constructor(scene: THREE.Scene, foliage: FoliageTextureSet, bark: THREE.Texture) {
    this.parent.name = 'cell-vegetation-root';
    scene.add(this.parent);

    this.cardGeo = buildCrossedCardGeo();
    this.trunkGeo = buildLowPolyTrunkGeo();
    this.fadeUniforms = {
      uFadeStart: { value: 230 },
      uFadeEnd: { value: 280 },
    };
    this.bushUniforms = {
      uFadeStart: { value: 160 },
      uFadeEnd: { value: 215 },
    };

    const texByVariant: Record<TreeVariant, THREE.Texture> = {
      conifer: foliage.conifer,
      spruceTall: foliage.spruceTall,
      pine: foliage.pine,
      snowSpruce: foliage.snowSpruce,
      snowPine: foliage.snowPine,
      snowBirch: foliage.snowBirch,
      broad: foliage.broadleaf,
      giantOak: foliage.giantOak,
      birch: foliage.birch,
      poplar: foliage.poplar,
      willow: foliage.willow,
      palm: foliage.palm,
      acacia: foliage.acacia,
      dwarf: foliage.dwarfPine,
    };

    const variantMats = {} as Record<TreeVariant, THREE.MeshLambertMaterial>;
    const variantPools = {} as Record<TreeVariant, THREE.InstancedMesh>;
    const variantStaging = {} as Record<TreeVariant, Float32Array>;

    const makePool = (geo: THREE.BufferGeometry, mat: THREE.Material, cap: number, name: string) => {
      const im = new THREE.InstancedMesh(geo, mat, cap);
      im.name = name;
      im.count = 0;
      im.visible = false;
      im.frustumCulled = false;
      this.parent.add(im);
      return im;
    };

    for (const v of TREE_VARIANTS) {
      variantMats[v] = makeNearCardMat(texByVariant[v], this.fadeUniforms, v);
      variantPools[v] = makePool(this.cardGeo, variantMats[v], NEAR_POOL_CAP, `near-${v}`);
      variantStaging[v] = new Float32Array(NEAR_POOL_CAP * 16);
    }

    this.variantMats = variantMats;
    this.variantPools = variantPools;
    this.variantStaging = variantStaging;

    this.bushMat = makeNearCardMat(foliage.bush, this.bushUniforms, 'bush');
    this.trunkMat = new THREE.MeshLambertMaterial({ map: bark, color: 0xffffff });
    this.bushPool = makePool(this.cardGeo, this.bushMat, NEAR_BUSH_POOL_CAP, 'near-bush');
    this.trunkPool = makePool(this.trunkGeo, this.trunkMat, NEAR_TRUNK_POOL_CAP, 'near-trunk');
    this.bushStaging = new Float32Array(NEAR_BUSH_POOL_CAP * 16);
    this.trunkStaging = new Float32Array(NEAR_TRUNK_POOL_CAP * 16);
  }

  setWorld(
    world: WorldData,
    grid: CellGrid,
    reliefScale = 1,
    densityScale = 1,
    segments?: [number, number, number],
    isWaterAt?: (wx: number, wz: number) => boolean,
    carveFn?: (wx: number, wz: number, baseH: number) => number,
    ignoreTileWaterMask = false,
  ): void {
    this.clearBatches();
    this.world = world;
    this.grid = grid;
    this.reliefScale = reliefScale;
    this.densityScale = densityScale;
    this.segments = segments ? [...segments] : [...DEFAULT_CELL_LOD_CONFIG.segments];
    this.isWaterFn = isWaterAt ?? null;
    this.carveFn = carveFn ?? null;
    this.ignoreTileWaterMask = ignoreTileWaterMask;
    this.fields = world.tiles.map((t) => ({
      tile: t.coord,
      size: t.forest.size,
      density: t.forest.density,
      species: t.forest.species,
      heightScale: t.forest.heightScale,
      shrubDensity: t.forest.shrubDensity,
      coverage: t.forest.coverage,
    }));
  }

  setVisible(visible: boolean): void {
    this.parent.visible = visible;
  }

  setDensityScale(scale: number): void {
    const next = clamp(scale, 0.2, 1.8);
    if (Math.abs(next - this.densityScale) < 0.05) return;
    this.densityScale = next;
    this.clearBatches();
  }

  sampleForestAt(wx: number, wz: number): ForestSample | null {
    const w = this.world;
    if (!w) return null;
    const b = w.worldBounds;
    if (wx < b.minX || wx > b.maxX || wz < b.minZ || wz > b.maxZ) return null;
    const tileSizeM = w.origin.tileSizeM;
    const fx = (wx - b.minX) / tileSizeM;
    const fz = (wz - b.minZ) / tileSizeM;
    const gx = clamp(Math.floor(fx), 0, w.gridSize - 1);
    const gy = clamp(Math.floor(fz), 0, w.gridSize - 1);
    const field = this.fields[gy * w.gridSize + gx];
    if (!field) return null;
    return sampleForestFieldUV(field, clamp(fx - gx, 0, 1), clamp(fz - gy, 0, 1));
  }

  private sampleTileContext(wx: number, wz: number): { biome: RegionalBiomeId; nearWater: boolean } {
    const w = this.world;
    if (!w) return { biome: 'temperate', nearWater: false };
    const b = w.worldBounds;
    const tileSizeM = w.origin.tileSizeM;
    const fx = clamp((wx - b.minX) / tileSizeM, 0, w.gridSize - 0.001);
    const fz = clamp((wz - b.minZ) / tileSizeM, 0, w.gridSize - 0.001);
    const gx = Math.floor(fx);
    const gy = Math.floor(fz);
    const tile = w.tiles[gy * w.gridSize + gx];
    if (!tile) return { biome: 'temperate', nearWater: false };

    let nearWater = false;
    if (this.ignoreTileWaterMask) {
      if (this.isWaterFn) {
        const probe = 18;
        nearWater =
          this.isWaterFn(wx, wz) ||
          this.isWaterFn(wx + probe, wz) ||
          this.isWaterFn(wx - probe, wz) ||
          this.isWaterFn(wx, wz + probe) ||
          this.isWaterFn(wx, wz - probe);
      }
      return { biome: tile.biomeMap.regionalBiome, nearWater };
    }
    const wm = tile.waterMask;
    if (wm && wm.width > 0 && wm.height > 0 && wm.data.length >= wm.width * wm.height) {
      const cx = clamp(Math.floor((fx - gx) * wm.width), 0, wm.width - 1);
      const cy = clamp(Math.floor((fz - gy) * wm.height), 0, wm.height - 1);
      const step = Math.max(1, Math.round(wm.width / 48));
      outer: for (let dy = -2; dy <= 2; dy++) {
        const ny = cy + dy * step;
        if (ny < 0 || ny >= wm.height) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = cx + dx * step;
          if (nx < 0 || nx >= wm.width) continue;
          if (wm.data[ny * wm.width + nx] > 0) {
            nearWater = true;
            break outer;
          }
        }
      }
    }
    return { biome: tile.biomeMap.regionalBiome, nearWater };
  }

  collectNearbyTrunks(px: number, pz: number, radiusM: number, out: TrunkCollider[]): void {
    out.length = 0;
    const rSq = radiusM * radiusM;
    for (const sub of this.active.values()) {
      const cx = sub.originX + NEAR_SUBCELL_M * 0.5;
      const cz = sub.originZ + NEAR_SUBCELL_M * 0.5;
      if (Math.hypot(cx - px, cz - pz) > radiusM + NEAR_SUBCELL_M * 0.72) continue;
      for (let i = 0; i < sub.trunks.length; i++) {
        const t = sub.trunks[i];
        const dx = t.x - px;
        const dz = t.z - pz;
        if (dx * dx + dz * dz <= rSq) out.push(t);
      }
    }
  }

  /**
   * Synchronizes pooled world-aligned 64 m NEAR vegetation sub-cells around the player.
   * MID/FAR/XFAR bands live in FarForestSystem so there is ZERO gap and minimal draw calls.
   */
  update(
    playerX: number,
    playerZ: number,
    nearRadiusM: number,
    _midRadiusM: number,
    budgetMs = 4.0,
    playerY?: number,
  ): { cells: number; instances: number; triangles: number; drawCalls: number } {
    if (!this.world || !this.grid || !this.parent.visible) {
      return { cells: 0, instances: 0, triangles: 0, drawCalls: 0 };
    }

    this.fadeUniforms.uFadeStart.value = Math.max(40, nearRadiusM - NEAR_OVERLAP_FADE_M * 0.65);
    this.fadeUniforms.uFadeEnd.value = nearRadiusM + NEAR_OVERLAP_FADE_M * 0.55;
    this.bushUniforms.uFadeStart.value = Math.max(30, nearRadiusM * 0.62);
    this.bushUniforms.uFadeEnd.value = Math.max(50, nearRadiusM * 0.85);

    const wb = this.world.worldBounds;
    const S = NEAR_SUBCELL_M;
    const searchR = nearRadiusM + BAND_HYSTERESIS_M;
    const maxSx = Math.ceil(wb.widthM / S) - 1;
    const maxSz = Math.ceil(wb.depthM / S) - 1;
    const minSx = Math.max(0, Math.floor((playerX - searchR - wb.minX) / S));
    const hiSx = Math.min(maxSx, Math.floor((playerX + searchR - wb.minX) / S));
    const minSz = Math.max(0, Math.floor((playerZ - searchR - wb.minZ) / S));
    const hiSz = Math.min(maxSz, Math.floor((playerZ + searchR - wb.minZ) / S));

    const desired = new Map<string, SubCellSpec>();
    for (let sz = minSz; sz <= hiSz; sz++) {
      const originZ = wb.minZ + sz * S;
      const cz = originZ + S * 0.5;
      for (let sx = minSx; sx <= hiSx; sx++) {
        const originX = wb.minX + sx * S;
        const cx = originX + S * 0.5;
        const distM = Math.hypot(cx - playerX, cz - playerZ);
        const key = `${sx},${sz}`;
        const cutoff = this.active.has(key) ? nearRadiusM + BAND_HYSTERESIS_M : nearRadiusM;
        if (distM <= cutoff) {
          desired.set(key, { key, sx, sz, originX, originZ, distM });
        }
      }
    }

    let changed = false;
    for (const key of this.active.keys()) {
      if (!desired.has(key)) {
        this.active.delete(key);
        changed = true;
      }
    }

    const toBuild = Array.from(desired.values())
      .filter((d) => !this.active.has(d.key))
      .sort((a, b) => a.distM - b.distM);

    const t0 = performance.now();
    for (const spec of toBuild) {
      let data = this.getFromLru(spec.key);
      if (!data) {
        data = this.buildSubCellData(spec);
        this.putInLru(spec.key, data);
      }
      this.active.set(spec.key, data);
      changed = true;
      if (performance.now() - t0 >= budgetMs) break;
    }

    const groundY =
      playerY !== undefined
        ? sampleWorldHeight(this.world, playerX, playerZ, this.reliefScale, this.carveFn ?? undefined)
        : null;
    const altAboveGround = playerY !== undefined && groundY !== null ? playerY - groundY : 0;
    const showTrunks = altAboveGround <= TRUNK_MAX_ALT_M;

    const trunkCellKey = showTrunks
      ? `${Math.floor(playerX / 32)},${Math.floor(playerZ / 32)}`
      : 'OFF';
    const trunkChanged = trunkCellKey !== this.lastTrunkCenterKey;
    if (changed || this.poolDirty || trunkChanged) {
      this.commitPools(playerX, playerZ, showTrunks);
      this.poolDirty = false;
      this.lastTrunkCenterKey = trunkCellKey;
    }

    let drawCalls = 0;
    for (const v of TREE_VARIANTS) {
      const m = this.variantPools[v];
      if (m.visible && m.count > 0) drawCalls++;
    }
    if (this.bushPool.visible && this.bushPool.count > 0) drawCalls++;
    if (this.trunkPool.visible && this.trunkPool.count > 0) drawCalls++;

    return {
      cells: this.active.size,
      instances: this.activeInstanceCount,
      triangles: this.activeTreeTris + (this.trunkPool.visible ? this.activeTrunkTris : 0),
      drawCalls,
    };
  }

  private getFromLru(key: string): NearSubCellData | undefined {
    const v = this.lru.get(key);
    if (!v) return undefined;
    this.lru.delete(key);
    this.lru.set(key, v);
    return v;
  }

  private putInLru(key: string, data: NearSubCellData): void {
    if (this.lru.has(key)) this.lru.delete(key);
    while (this.lru.size >= NEAR_LRU_MAX_CELLS) {
      const oldest = this.lru.keys().next().value;
      if (oldest === undefined) break;
      this.lru.delete(oldest);
    }
    this.lru.set(key, data);
  }

  private buildSubCellData(sub: SubCellSpec): NearSubCellData {
    const world = this.world!;
    const absLat = Math.abs(world.center.lat);
    const variants = makeEmptyVariantArrays();
    const bush: number[] = [];
    const trunk: number[] = [];
    const trunks: TrunkCollider[] = [];

    const rawInstances = generateCellInstances({
      cellX: sub.sx,
      cellZ: sub.sz,
      cellSizeM: NEAR_SUBCELL_M,
      originX: sub.originX,
      originZ: sub.originZ,
      band: 'near',
      densityScale: this.densityScale * NEAR_DENSITY_SCALE,
      maxInstances: NEAR_MAX_INSTANCES,
      sampleAt: (wx, wz) => this.sampleForestAt(wx, wz),
    });

    const pushMat = (arr: number[], x: number, y: number, z: number, sx: number, sy: number, sz: number, yaw: number) => {
      this._pos.set(x, y, z);
      this._quat.setFromAxisAngle(this._yAxis, yaw);
      this._scale.set(sx, sy, sz);
      this._mat.compose(this._pos, this._quat, this._scale);
      const e = this._mat.elements;
      for (let k = 0; k < 16; k++) arr.push(e[k]);
    };

    const grid = this.grid!;
    const seg0 = this.segments[0];
    const carve = this.carveFn ?? undefined;
    const isWater = this.isWaterFn;
    const sampleGround = (wx: number, wz: number): number | null =>
      sampleCellTriangleHeight(world, grid, wx, wz, seg0, this.reliefScale, carve) ??
      sampleWorldHeight(world, wx, wz, this.reliefScale, carve);

    // Returns minimum rendered LOD0 triangle height across the card's crossed footprint
    // so both steep slopes and sharp ridge crests keep edges flush with the terrain.
    const computeFootprintY = (wx: number, wz: number, halfWidth: number, yaw: number, basePad: number, maxSink: number): number | null => {
      const yc = sampleGround(wx, wz);
      if (yc === null) return null;
      const r = Math.max(0.4, halfWidth * 0.85);
      const ca = Math.cos(yaw) * r;
      const sa = Math.sin(yaw) * r;
      const y1 = sampleGround(wx + ca, wz - sa) ?? yc;
      const y2 = sampleGround(wx - ca, wz + sa) ?? yc;
      const y3 = sampleGround(wx + sa, wz + ca) ?? yc;
      const y4 = sampleGround(wx - sa, wz - ca) ?? yc;
      const yMin = Math.min(yc, y1, y2, y3, y4);
      const sink = clamp((yc - yMin) + basePad, basePad, maxSink);
      return yc - sink;
    };

    let instanceCount = 0;
    for (const inst of rawInstances) {
      if (inst.species === SPECIES_NONE) continue;
      if (isWater && isWater(inst.wx, inst.wz)) continue;

      if (inst.isUndergrowth) {
        const by = computeFootprintY(inst.wx, inst.wz, inst.widthM * 0.5, inst.yaw, 0.16, inst.heightM * 0.45);
        if (by === null) continue;
        pushMat(bush, inst.wx, by, inst.wz, inst.widthM, inst.heightM, inst.widthM, inst.yaw);
        instanceCount++;
        continue;
      }

      const ctx = this.sampleTileContext(inst.wx, inst.wz);
      const variant = pickTreeVariant(inst.species, ctx.biome, absLat, ctx.nearWater, inst.wx, inst.wz);
      const prop = VARIANT_PROPORTIONS[variant];
      const w = inst.widthM * prop.widthMult;
      const h = inst.heightM * prop.heightMult;

      const ty = computeFootprintY(inst.wx, inst.wz, w * 0.34, inst.yaw, 0.28, Math.min(h * 0.30, 3.2));
      if (ty === null) continue;
      pushMat(variants[variant], inst.wx, ty, inst.wz, w, h, w, inst.yaw);
      instanceCount++;

      if (inst.trunkRadiusM > 0 && inst.species !== SPECIES_DWARF_PINE) {
        const tRad = inst.trunkRadiusM * prop.trunkScale;
        trunks.push({ x: inst.wx, z: inst.wz, radius: tRad });
        if (prop.hasTrunkMesh) {
          pushMat(trunk, inst.wx, ty - 0.15, inst.wz, tRad * 2, h * 0.46, tRad * 2, inst.yaw);
        }
      }
    }

    return {
      key: sub.key,
      sx: sub.sx,
      sz: sub.sz,
      originX: sub.originX,
      originZ: sub.originZ,
      variants,
      bush,
      trunk,
      trunks,
      instanceCount,
    };
  }

  private commitPools(playerX: number, playerZ: number, showTrunks: boolean): void {
    const vCounts = {} as Record<TreeVariant, number>;
    for (const v of TREE_VARIANTS) vCounts[v] = 0;
    let buN = 0;
    let tN = 0;

    const append = (dst: Float32Array, cur: number, src: number[], cap: number): number => {
      if (src.length === 0 || cur >= cap) return cur;
      const room = cap - cur;
      const n = Math.min(room, src.length / 16);
      const len = n * 16;
      const offset = cur * 16;
      for (let i = 0; i < len; i++) dst[offset + i] = src[i];
      return cur + n;
    };

    for (const sub of this.active.values()) {
      for (const v of TREE_VARIANTS) {
        vCounts[v] = append(this.variantStaging[v], vCounts[v], sub.variants[v], NEAR_POOL_CAP);
      }
      buN = append(this.bushStaging, buN, sub.bush, NEAR_BUSH_POOL_CAP);

      if (showTrunks) {
        const cx = sub.originX + NEAR_SUBCELL_M * 0.5;
        const cz = sub.originZ + NEAR_SUBCELL_M * 0.5;
        if (Math.hypot(cx - playerX, cz - playerZ) <= TRUNK_VISIBLE_RADIUS_M) {
          tN = append(this.trunkStaging, tN, sub.trunk, NEAR_TRUNK_POOL_CAP);
        }
      }
    }

    const flush = (mesh: THREE.InstancedMesh, src: Float32Array, count: number) => {
      if (count > 0) {
        (mesh.instanceMatrix.array as Float32Array).set(src.subarray(0, count * 16));
        mesh.instanceMatrix.needsUpdate = true;
      }
      mesh.count = count;
      mesh.visible = count > 0;
    };

    let cardCount = 0;
    for (const v of TREE_VARIANTS) {
      flush(this.variantPools[v], this.variantStaging[v], vCounts[v]);
      cardCount += vCounts[v];
    }
    flush(this.bushPool, this.bushStaging, buN);
    flush(this.trunkPool, this.trunkStaging, tN);
    cardCount += buN;

    this.activeInstanceCount = cardCount + tN;
    this.activeTreeTris = cardCount * 4;
    this.activeTrunkTris = tN * 6;
  }

  private clearBatches(): void {
    this.active.clear();
    this.lru.clear();
    this.activeInstanceCount = 0;
    this.activeTreeTris = 0;
    this.activeTrunkTris = 0;
    this.lastTrunkCenterKey = '';
    this.poolDirty = true;
    for (const v of TREE_VARIANTS) {
      this.variantPools[v].count = 0;
      this.variantPools[v].visible = false;
    }
    this.bushPool.count = 0;
    this.bushPool.visible = false;
    this.trunkPool.count = 0;
    this.trunkPool.visible = false;
  }

  dispose(): void {
    this.clearBatches();
    this.parent.parent?.remove(this.parent);
    this.cardGeo.dispose();
    this.trunkGeo.dispose();
    for (const v of TREE_VARIANTS) {
      this.variantMats[v].dispose();
      this.variantPools[v].dispose();
    }
    this.bushMat.dispose();
    this.trunkMat.dispose();
    this.bushPool.dispose();
    this.trunkPool.dispose();
  }
}
