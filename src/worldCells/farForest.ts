/**
 * Seamless pooled MID/FAR/XFAR forest bands for the bounded world.
 * - MID  band: 128 m sub-cells, ~14 m spacing, (nearRadiusM - 35) .. 640 m
 * - FAR  band: 256 m sub-cells, ~26 m spacing, 540 .. 1560 m
 * - XFAR band: 512 m sub-cells, ~48 m spacing, 1400 .. maxDrawM
 *
 * Key anti-flicker & seamless-density fixes:
 * - Strictly pooled: ONE InstancedMesh per species group per band (6 draw calls total).
 * - Static world-aligned crossed quads + horizontal top-down canopy cap (6 tris/clump):
 *   never spins around Y, never collapses to thin lines from overhead flight, and fills
 *   gaps continuously across every angle.
 * - Mipmapped clump+canopy atlas per species (RGB bleed filled in alpha=0 pixels +
 *   alphaTest=0.28) eliminates distant 1px scintillation while staying crisp up close.
 * - NO Bayer screen-door discard; smooth vertex scale/sink transitions across generous
 *   overlapping rings (zero stipple crawl, zero popping, zero bald moat).
 * - Never aborts in-flight rebuilds: finishes staging into double-buffered CPU arrays
 *   with generous over-fetch margin, then swaps atomically (zero empty rectangular holes).
 */

import * as THREE from 'three';
import { clamp } from '../core/math';
import { hash2D } from '../core/noise';
import { ditherBufferToPalette } from '../style/dither';
import { TREE_FOLIAGE_PALETTE, type RGB } from '../style/palettes';
import type { FoliageTextureSet } from '../textures/foliage';
import type { WorldData } from '../worldBake/types';
import {
  SPECIES_CONIFER,
  SPECIES_DWARF_PINE,
  SPECIES_NONE,
  type ForestSample,
} from '../world/forestField';
import { sampleCellTriangleHeight, sampleWorldHeight, sampleWorldNormal } from './cellSlicer';
import { DEFAULT_CELL_LOD_CONFIG, type CellGrid } from './types';

// Named tuning constants for all three pooled far bands (25k hard cap combined)
export const MID_POOL_SUBCELL_M = 128;
export const MID_POOL_SPACING_M = 14;
export const MID_POOL_INNER_OVERLAP_M = 35;
export const MID_POOL_OUTER_RADIUS_M = 640;
export const MID_POOL_MAX_INSTANCES = 6_500;

export const FAR_SUBCELL_M = 256;
export const FAR_GRID_SPACING_M = 26;
export const FAR_INNER_RADIUS_M = 540;
export const FAR_INNER_OVERLAP_M = 35;    // Kept exported for compatibility
export const FAR_OUTER_RADIUS_M = 1560;
export const FAR_MAX_INSTANCES = 9_500;

export const XFAR_SUBCELL_M = 512;
export const XFAR_GRID_SPACING_M = 48;
export const XFAR_INNER_RADIUS_M = 1400;
export const XFAR_MAX_INSTANCES = 9_000;

export const FAR_TOTAL_MAX_INSTANCES = 25_000;
export const FAR_CLUMP_WIDTH_SCALE = 1.95;
export const XFAR_CLUMP_WIDTH_SCALE = 2.05;
export const FAR_RING_BLEND_M = 110;
export const FAR_OVERFETCH_M = 160;       // Extra ring buffer so flying never outruns committed pool
export const FAR_REBUILD_MOVE_M = 128;
export const FAR_LRU_MAX_CELLS = 260;
export const FAR_BUILD_BUDGET_MS = 3.5;

// QualityGuard thresholds for progressive band shedding
export const FAR_SHED_XFAR_RADIUS_SCALE = 0.85;
export const FAR_SHED_FAR_RADIUS_SCALE = 0.68;

export type FarBandId = 'mid' | 'far' | 'xfar';

/** Stride-7 packed sub-cell instances: [wx, y, wz, widthM, heightM, speciesGroup (0=conifer, 1=broadleaf, 2=snowConifer, 3=snowBroad), yaw]. */
export const FAR_INST_STRIDE = 7;

export interface GenerateFarSubCellParams {
  band: FarBandId;
  sx: number;
  sz: number;
  cellSizeM: number;
  originX: number;
  originZ: number;
  spacingM: number;
  sampleAt: (wx: number, wz: number) => ForestSample | null;
  heightAt: (wx: number, wz: number) => number | null;
  isSnowyAt?: (wx: number, wz: number) => boolean;
  isWaterAt?: (wx: number, wz: number) => boolean;
}

/**
 * Deterministically generates clump instances for a single world-aligned sub-cell.
 * Zero dependency on player position: identical sub-cell always produces identical instances.
 */
export function generateFarSubCellInstances(params: GenerateFarSubCellParams): Float32Array {
  const { band, sx, sz, cellSizeM, originX, originZ, spacingM, sampleAt, heightAt, isSnowyAt, isWaterAt } = params;
  const baseStep = Math.max(8, spacingM);
  const cols = Math.max(1, Math.round(cellSizeM / baseStep));
  const step = cellSizeM / cols;
  const seedBase = band === 'mid' ? 9203 : band === 'far' ? 11311 : 17491;
  const widthScale = band === 'xfar' ? XFAR_CLUMP_WIDTH_SCALE : FAR_CLUMP_WIDTH_SCALE;
  const minH = band === 'mid' ? 8 : band === 'far' ? 11 : 16;
  const maxH = band === 'mid' ? 30 : band === 'far' ? 36 : 46;
  const heightBoost = band === 'mid' ? 1.0 : band === 'far' ? 1.12 : 1.24;
  const out: number[] = [];

  for (let gz = 0; gz < cols; gz++) {
    for (let gx = 0; gx < cols; gx++) {
      const hx = sx * 409 + gx;
      const hz = sz * 409 + gz;
      const jx = hash2D(hx, hz, seedBase + 1);
      const jz = hash2D(hx, hz, seedBase + 3);
      const wx = originX + (gx + 0.12 + jx * 0.76) * step;
      const wz = originZ + (gz + 0.12 + jz * 0.76) * step;

      if (isWaterAt?.(wx, wz)) continue;
      const sample = sampleAt(wx, wz);
      if (!sample || sample.species === SPECIES_NONE || sample.density < 0.08) continue;

      const keepRoll = hash2D(hx, hz, seedBase + 7);
      const prob = clamp(Math.pow(Math.min(1, sample.density * 1.22), 1.02) * 0.97, 0, 0.985);
      if (keepRoll > prob) continue;

      const y = heightAt(wx, wz);
      if (y === null) continue;

      const varA = hash2D(hx, hz, seedBase + 11);
      const varB = hash2D(hx, hz, seedBase + 13);
      const yaw = hash2D(hx, hz, seedBase + 19) * Math.PI;
      const widthM = baseStep * widthScale * (0.92 + varA * 0.24);
      const heightM = clamp(sample.heightM * heightBoost * (0.92 + varB * 0.26), minH, maxH);
      const baseGroup =
        sample.species === SPECIES_CONIFER || sample.species === SPECIES_DWARF_PINE ? 0 : 1;
      const speciesGroup = isSnowyAt?.(wx, wz) ? baseGroup + 2 : baseGroup;

      out.push(wx, y, wz, widthM, heightM, speciesGroup, yaw);
    }
  }

  return new Float32Array(out);
}

/** Small deterministic LRU cache for packed sub-cell instance arrays. */
export class FarSubCellCache {
  private readonly maxEntries: number;
  private readonly map = new Map<string, Float32Array>();

  constructor(maxEntries = FAR_LRU_MAX_CELLS) {
    this.maxEntries = Math.max(8, maxEntries);
  }

  get(key: string): Float32Array | undefined {
    const val = this.map.get(key);
    if (val === undefined) return undefined;
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key: string, val: Float32Array): void {
    if (this.map.has(key)) this.map.delete(key);
    while (this.map.size >= this.maxEntries) {
      const oldest = this.map.keys().next().value;
      if (oldest === undefined) break;
      this.map.delete(oldest);
    }
    this.map.set(key, val);
  }

  clear(): void {
    this.map.clear();
  }

  get size(): number {
    return this.map.size;
  }
}

/**
 * Static 6-triangle clump mesh:
 * - Two crossed vertical quads (UV v in [0.52..0.98] -> side clump silhouette)
 * - One horizontal canopy cap quad at y = 0.56 (UV v in [0.02..0.48] -> top-down crown cluster)
 */
function buildStaticClumpWithCapGeo(): THREE.BufferGeometry {
  const hw = 0.5;
  const cw = 0.44;
  const capY = 0.44;
  const positions = new Float32Array([
    // Vertical quad A (X axis)
    -hw, 0, 0,  hw, 0, 0,  -hw, 1, 0,
     hw, 0, 0,  hw, 1, 0,  -hw, 1, 0,
    // Vertical quad B (Z axis)
     0, 0, -hw,  0, 0, hw,  0, 1, -hw,
     0, 0, hw,   0, 1, hw,  0, 1, -hw,
    // Horizontal crown cap (facing +Y so aerial views see lush solid forest)
    -cw, capY,  cw,   cw, capY,  cw,  -cw, capY, -cw,
     cw, capY,  cw,   cw, capY, -cw,  -cw, capY, -cw,
  ]);
  const uvs = new Float32Array([
    0.04, 0.52,  0.96, 0.52,  0.04, 0.98,
    0.96, 0.52,  0.96, 0.98,  0.04, 0.98,
    0.04, 0.52,  0.96, 0.52,  0.04, 0.98,
    0.96, 0.52,  0.96, 0.98,  0.04, 0.98,
    0.04, 0.02,  0.96, 0.02,  0.04, 0.48,
    0.96, 0.02,  0.96, 0.48,  0.04, 0.48,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  return geo;
}

/**
 * Packs a species clump texture (top half) + procedural top-down canopy cluster (bottom half)
 * into a single mipmapped atlas. Transparent pixels keep dark canopy RGB so mipmaps never
 * create dark/grey halo fringes or cause distant flickering.
 */
function buildFarClumpAtlas(srcTex: THREE.CanvasTexture, kind: 'conifer' | 'broadleaf'): THREE.CanvasTexture {
  const w = 192;
  const halfH = 128;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = halfH * 2;
  const ctx = canvas.getContext('2d')!;

  // Top half: side-view clump silhouette copied from existing foliage texture
  ctx.drawImage(srcTex.image as HTMLCanvasElement, 0, 0, w, halfH);

  // Bottom half: dense scalloped top-down crown cluster (for aerial views)
  const seed = kind === 'conifer' ? 7717 : 8831;
  const cx = w * 0.5;
  const cy = halfH + halfH * 0.5;
  const crowns = kind === 'conifer' ? 14 : 11;
  for (let i = 0; i < crowns; i++) {
    const a = (i / crowns) * Math.PI * 2 + hash2D(i, 1, seed) * 0.55;
    const rad = i < 3 ? 8 + hash2D(i, 2, seed) * 14 : 18 + hash2D(i, 3, seed) * 28;
    const rx = (kind === 'conifer' ? 22 : 27) + hash2D(i, 4, seed) * 14;
    const ry = rx * 0.68;
    const px = cx + Math.cos(a) * rad * 1.35;
    const py = cy + Math.sin(a) * rad * 0.85;

    // Dark shaded underside rim
    ctx.fillStyle = kind === 'conifer' ? 'rgb(30,44,22)' : 'rgb(34,48,20)';
    ctx.beginPath();
    ctx.ellipse(px, py + 3, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    // Sunlit crown body
    const roll = hash2D(i, 5, seed);
    ctx.fillStyle =
      roll > 0.72
        ? 'rgb(70,90,38)'
        : roll > 0.35
          ? 'rgb(50,68,28)'
          : 'rgb(38,56,26)';
    ctx.beginPath();
    ctx.ellipse(px, py - 2, rx * 0.84, ry * 0.82, 0, 0, Math.PI * 2);
    ctx.fill();

    // Subtle bright highlight cap on top-left crown
    if (roll > 0.45) {
      ctx.fillStyle = kind === 'conifer' ? 'rgb(80,96,42)' : 'rgb(86,102,44)';
      ctx.beginPath();
      ctx.ellipse(px - rx * 0.16, py - ry * 0.22, rx * 0.36, ry * 0.34, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Palette-quantize & fill RGB of transparent texels with matching forest green (prevents mip halos)
  const img = ctx.getImageData(0, 0, w, halfH * 2);
  const d = img.data;
  ditherBufferToPalette(d, w, halfH * 2, TREE_FOLIAGE_PALETTE, 0.25, 28);
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] < 128) {
      d[i + 3] = 0;
      d[i] = 36;
      d[i + 1] = 48;
      d[i + 2] = 24;
    } else {
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  // Crisp nearest magnification up close + smooth mipmaps at distance = ZERO shimmering!
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

const SNOW_FAR_PALETTE: ReadonlyArray<RGB> = [
  ...TREE_FOLIAGE_PALETTE,
  [48, 44, 38],
  [88, 96, 102],   // cool snow shadow
  [126, 130, 128], // shaded frost / snow underside
  [154, 150, 140], // muted snow midtone
  [178, 174, 164], // soft sunlit snow (never pure white)
];

/**
 * Snow-laden counterpart to buildFarClumpAtlas matching the near snowSpruce / snowPine /
 * snowBirch palette so snowy biomes stay snowy all the way to the horizon.
 */
function buildSnowFarClumpAtlas(srcTex: THREE.CanvasTexture, kind: 'conifer' | 'broadleaf'): THREE.CanvasTexture {
  const w = 192;
  const halfH = 128;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = halfH * 2;
  const ctx = canvas.getContext('2d')!;

  // Top half: side-view silhouette dusted heavily on upward-facing crown edges
  ctx.drawImage(srcTex.image as HTMLCanvasElement, 0, 0, w, halfH);
  const sideImg = ctx.getImageData(0, 0, w, halfH);
  const sd = sideImg.data;
  const seed = kind === 'conifer' ? 9137 : 9419;
  for (let y = 0; y < halfH; y++) {
    const heightFrac = 1 - y / halfH; // 1 near crown tip, 0 at base
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      if (sd[idx + 3] < 128) continue;
      // Measure how exposed this pixel is to falling snow above it
      let openAbove = 0;
      for (let dy = 1; dy <= 5; dy++) {
        const ny = y - dy;
        if (ny < 0 || sd[(ny * w + x) * 4 + 3] < 128) {
          openAbove++;
          break;
        }
      }
      // Also snow-dust interior bright sunlit ridges so boughs read clearly at distance
      const luma = sd[idx] * 0.299 + sd[idx + 1] * 0.587 + sd[idx + 2] * 0.114;
      const noise = hash2D(x, y, seed);
      const boughBand = Math.sin(y * 0.55 + Math.sin(x * 0.18) * 1.4) > 0.15;
      const snowScore =
        (openAbove > 0 ? 0.62 : 0.0) +
        (boughBand ? 0.24 : -0.06) +
        (luma > 56 ? 0.22 : -0.08) +
        heightFrac * 0.24 +
        (noise - 0.5) * 0.28;

      if (snowScore > 0.58) {
        sd[idx] = 178;
        sd[idx + 1] = 174;
        sd[idx + 2] = 164;
      } else if (snowScore > 0.36) {
        sd[idx] = 154;
        sd[idx + 1] = 150;
        sd[idx + 2] = 140;
      } else if (snowScore > 0.16) {
        sd[idx] = 126;
        sd[idx + 1] = 130;
        sd[idx + 2] = 128;
      } else if (snowScore > 0.0) {
        sd[idx] = 88;
        sd[idx + 1] = 96;
        sd[idx + 2] = 102;
      }
    }
  }
  ctx.putImageData(sideImg, 0, 0);

  // Bottom half: frosted/snow-capped top-down crown cluster for aerial views
  const cx = w * 0.5;
  const cy = halfH + halfH * 0.5;
  const crowns = kind === 'conifer' ? 14 : 11;
  for (let i = 0; i < crowns; i++) {
    const a = (i / crowns) * Math.PI * 2 + hash2D(i, 1, seed) * 0.55;
    const rad = i < 3 ? 8 + hash2D(i, 2, seed) * 14 : 18 + hash2D(i, 3, seed) * 28;
    const rx = (kind === 'conifer' ? 22 : 27) + hash2D(i, 4, seed) * 14;
    const ry = rx * 0.68;
    const px = cx + Math.cos(a) * rad * 1.35;
    const py = cy + Math.sin(a) * rad * 0.85;

    // Dark evergreen/slate shaded underside rim
    ctx.fillStyle = 'rgb(36,48,34)';
    ctx.beginPath();
    ctx.ellipse(px, py + 3, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    // Cool frosted shadow body
    const roll = hash2D(i, 5, seed);
    ctx.fillStyle = roll > 0.58 ? 'rgb(126,130,128)' : roll > 0.22 ? 'rgb(88,96,102)' : 'rgb(48,56,36)';
    ctx.beginPath();
    ctx.ellipse(px, py - 1, rx * 0.86, ry * 0.84, 0, 0, Math.PI * 2);
    ctx.fill();

    // Snow-laden crown top
    if (roll > 0.14) {
      ctx.fillStyle = roll > 0.52 ? 'rgb(178,174,164)' : 'rgb(154,150,140)';
      ctx.beginPath();
      ctx.ellipse(px - rx * 0.08, py - ry * 0.14, rx * 0.62, ry * 0.58, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Palette-quantize & fill RGB of transparent texels with cool slate-green (prevents mip halos)
  const img = ctx.getImageData(0, 0, w, halfH * 2);
  const d = img.data;
  ditherBufferToPalette(d, w, halfH * 2, SNOW_FAR_PALETTE, 0.25, 28);
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] < 128) {
      d[i + 3] = 0;
      d[i] = 44;
      d[i + 1] = 52;
      d[i + 2] = 44;
    } else {
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

interface PendingCellJob {
  band: FarBandId;
  key: string;
  sx: number;
  sz: number;
  sizeM: number;
  originX: number;
  originZ: number;
  spacingM: number;
  distM: number;
}

interface FadeUniforms {
  uFadeInStart: THREE.IUniform<number>;
  uFadeInEnd: THREE.IUniform<number>;
  uFadeOutStart: THREE.IUniform<number>;
  uFadeOutEnd: THREE.IUniform<number>;
}

interface BandPool {
  conifer: THREE.InstancedMesh;
  broad: THREE.InstancedMesh;
  snowConifer: THREE.InstancedMesh;
  snowBroad: THREE.InstancedMesh;
  coniferMat: THREE.MeshLambertMaterial;
  broadMat: THREE.MeshLambertMaterial;
  snowConiferMat: THREE.MeshLambertMaterial;
  snowBroadMat: THREE.MeshLambertMaterial;
  uniforms: FadeUniforms;
  stageConifer: Float32Array;
  stageBroad: Float32Array;
  stageSnowConifer: Float32Array;
  stageSnowBroad: Float32Array;
  stageConiferCount: number;
  stageBroadCount: number;
  stageSnowConiferCount: number;
  stageSnowBroadCount: number;
  activeCount: number;
  cap: number;
}

function makeFarClumpMaterial(
  map: THREE.Texture,
  uniforms: FadeUniforms,
  cacheTag: string,
): THREE.MeshLambertMaterial {
  const mat = new THREE.MeshLambertMaterial({
    map,
    color: 0xffffff,
    alphaTest: 0.28,
    side: THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () => `psx-far-clump-v2-${cacheTag}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uFadeInStart = uniforms.uFadeInStart;
    shader.uniforms.uFadeInEnd = uniforms.uFadeInEnd;
    shader.uniforms.uFadeOutStart = uniforms.uFadeOutStart;
    shader.uniforms.uFadeOutEnd = uniforms.uFadeOutEnd;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uFadeInStart;
        uniform float uFadeInEnd;
        uniform float uFadeOutStart;
        uniform float uFadeOutEnd;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          vec2 cXz = instanceMatrix[3].xz;
          float cDist = length(cXz - cameraPosition.xz);
          float cIn = smoothstep(uFadeInStart, uFadeInEnd, cDist);
          float cOut = 1.0 - smoothstep(uFadeOutStart, uFadeOutEnd, cDist);
          float cVis = cIn * cOut;
          // Smooth sink/emerge scale transition (zero Bayer stipple flicker!)
          transformed.y = transformed.y * cVis;
          transformed.xz = transformed.xz * (0.45 + 0.55 * cVis) * step(0.01, cVis);
        #endif`,
      );
  };
  return mat;
}

function writeYawedMatrix(
  buf: Float32Array,
  index: number,
  x: number,
  y: number,
  z: number,
  w: number,
  h: number,
  yaw: number,
): void {
  const c = Math.cos(yaw) * w;
  const s = Math.sin(yaw) * w;
  const o = index * 16;
  buf[o] = c;       buf[o + 1] = 0;  buf[o + 2] = -s;  buf[o + 3] = 0;
  buf[o + 4] = 0;   buf[o + 5] = h;  buf[o + 6] = 0;   buf[o + 7] = 0;
  buf[o + 8] = s;   buf[o + 9] = 0;  buf[o + 10] = c;  buf[o + 11] = 0;
  buf[o + 12] = x;  buf[o + 13] = y; buf[o + 14] = z;  buf[o + 15] = 1;
}

function createBandPool(
  parent: THREE.Group,
  clumpGeo: THREE.BufferGeometry,
  coniferAtlas: THREE.Texture,
  broadAtlas: THREE.Texture,
  snowConiferAtlas: THREE.Texture,
  snowBroadAtlas: THREE.Texture,
  cap: number,
  tag: string,
  fade: [number, number, number, number],
): BandPool {
  const uniforms: FadeUniforms = {
    uFadeInStart: { value: fade[0] },
    uFadeInEnd: { value: fade[1] },
    uFadeOutStart: { value: fade[2] },
    uFadeOutEnd: { value: fade[3] },
  };
  const coniferMat = makeFarClumpMaterial(coniferAtlas, uniforms, `${tag}-c`);
  const broadMat = makeFarClumpMaterial(broadAtlas, uniforms, `${tag}-b`);
  const snowConiferMat = makeFarClumpMaterial(snowConiferAtlas, uniforms, `${tag}-sc`);
  const snowBroadMat = makeFarClumpMaterial(snowBroadAtlas, uniforms, `${tag}-sb`);

  const makeMesh = (mat: THREE.MeshLambertMaterial, name: string) => {
    const m = new THREE.InstancedMesh(clumpGeo, mat, cap);
    m.name = name;
    m.count = 0;
    m.visible = false;
    m.frustumCulled = false;
    return m;
  };

  const conifer = makeMesh(coniferMat, `farpool-${tag}-conifer`);
  const broad = makeMesh(broadMat, `farpool-${tag}-broad`);
  const snowConifer = makeMesh(snowConiferMat, `farpool-${tag}-snow-conifer`);
  const snowBroad = makeMesh(snowBroadMat, `farpool-${tag}-snow-broad`);

  parent.add(conifer, broad, snowConifer, snowBroad);
  return {
    conifer,
    broad,
    snowConifer,
    snowBroad,
    coniferMat,
    broadMat,
    snowConiferMat,
    snowBroadMat,
    uniforms,
    stageConifer: new Float32Array(cap * 16),
    stageBroad: new Float32Array(cap * 16),
    stageSnowConifer: new Float32Array(cap * 16),
    stageSnowBroad: new Float32Array(cap * 16),
    stageConiferCount: 0,
    stageBroadCount: 0,
    stageSnowConiferCount: 0,
    stageSnowBroadCount: 0,
    activeCount: 0,
    cap,
  };
}

export class FarForestSystem {
  private readonly parent = new THREE.Group();
  private readonly clumpGeo: THREE.BufferGeometry;
  private readonly coniferAtlas: THREE.CanvasTexture;
  private readonly broadAtlas: THREE.CanvasTexture;
  private readonly snowConiferAtlas: THREE.CanvasTexture;
  private readonly snowBroadAtlas: THREE.CanvasTexture;
  private readonly midPool: BandPool;
  private readonly farPool: BandPool;
  private readonly xfarPool: BandPool;
  private readonly cache = new FarSubCellCache(FAR_LRU_MAX_CELLS);
  private nearRadiusM: number;
  private midRadiusM: number;
  private userMaxRadiusM: number;
  private qualityDensityScale = 1.0;
  private qualityRadiusScale = 1.0;
  private world: WorldData | null = null;
  private grid: CellGrid | null = null;
  private segments: [number, number, number] = [...DEFAULT_CELL_LOD_CONFIG.segments];
  private reliefScale = 1.0;
  private sampleFn: ((wx: number, wz: number) => ForestSample | null) | null = null;
  private isSnowyFn: ((wx: number, wz: number) => boolean) | null = null;
  private isWaterFn: ((wx: number, wz: number) => boolean) | null = null;
  private carveFn: ((wx: number, wz: number, baseH: number) => number) | null = null;

  private lastBuildX = NaN;
  private lastBuildZ = NaN;
  private buildDirty = true;
  private rebuildActive = false;
  private pendingFade: { mid: [number, number, number, number]; far: [number, number, number, number]; xfar: [number, number, number, number] } | null = null;
  private jobQueue: PendingCellJob[] = [];
  private jobCursor = 0;
  private stageTotal = 0;

  constructor(
    scene: THREE.Scene,
    foliage: FoliageTextureSet,
    midRadiusM: number,
    maxDrawM: number,
    nearRadiusM = 180,
  ) {
    this.nearRadiusM = nearRadiusM;
    this.midRadiusM = Math.max(midRadiusM, MID_POOL_OUTER_RADIUS_M);
    this.userMaxRadiusM = maxDrawM;
    this.parent.name = 'bounded-far-forest';
    this.parent.visible = false;
    scene.add(this.parent);

    this.clumpGeo = buildStaticClumpWithCapGeo();
    this.coniferAtlas = buildFarClumpAtlas(foliage.coniferClump, 'conifer');
    this.broadAtlas = buildFarClumpAtlas(foliage.broadleafClump, 'broadleaf');
    this.snowConiferAtlas = buildSnowFarClumpAtlas(foliage.coniferClump, 'conifer');
    this.snowBroadAtlas = buildSnowFarClumpAtlas(foliage.broadleafClump, 'broadleaf');

    const midIn = Math.max(0, nearRadiusM - MID_POOL_INNER_OVERLAP_M);
    this.midPool = createBandPool(
      this.parent,
      this.clumpGeo,
      this.coniferAtlas,
      this.broadAtlas,
      this.snowConiferAtlas,
      this.snowBroadAtlas,
      MID_POOL_MAX_INSTANCES,
      'mid',
      [midIn - 10, midIn + 45, this.midRadiusM - 80, this.midRadiusM + 20],
    );
    this.farPool = createBandPool(
      this.parent,
      this.clumpGeo,
      this.coniferAtlas,
      this.broadAtlas,
      this.snowConiferAtlas,
      this.snowBroadAtlas,
      FAR_MAX_INSTANCES,
      'far',
      [FAR_INNER_RADIUS_M - 30, FAR_INNER_RADIUS_M + 75, FAR_OUTER_RADIUS_M - 85, FAR_OUTER_RADIUS_M + 35],
    );
    this.xfarPool = createBandPool(
      this.parent,
      this.clumpGeo,
      this.coniferAtlas,
      this.broadAtlas,
      this.snowConiferAtlas,
      this.snowBroadAtlas,
      XFAR_MAX_INSTANCES,
      'xfar',
      [XFAR_INNER_RADIUS_M - 45, XFAR_INNER_RADIUS_M + 85, maxDrawM - FAR_RING_BLEND_M, maxDrawM],
    );
  }

  setWorld(
    world: WorldData,
    reliefScale: number,
    sampleAt: (wx: number, wz: number) => ForestSample | null,
    grid?: CellGrid | null,
    segments?: [number, number, number],
    isSnowyAt?: (wx: number, wz: number) => boolean,
    isWaterAt?: (wx: number, wz: number) => boolean,
    carveFn?: (wx: number, wz: number, baseH: number) => number,
  ): void {
    this.world = world;
    this.grid = grid ?? null;
    this.segments = segments ? [...segments] : [...DEFAULT_CELL_LOD_CONFIG.segments];
    this.reliefScale = reliefScale;
    this.sampleFn = sampleAt;
    this.isSnowyFn = isSnowyAt ?? null;
    this.isWaterFn = isWaterAt ?? null;
    this.carveFn = carveFn ?? null;
    this.cache.clear();
    this.clearPools();
    this.lastBuildX = NaN;
    this.lastBuildZ = NaN;
    this.buildDirty = true;
    this.rebuildActive = false;
    this.pendingFade = null;
    this.jobQueue = [];
    this.jobCursor = 0;
  }

  setVisible(visible: boolean): void {
    this.parent.visible = visible;
  }

  setMaxRadius(radiusM: number): void {
    const next = Math.max(0, Math.round(radiusM));
    if (next === this.userMaxRadiusM) return;
    this.userMaxRadiusM = next;
    this.buildDirty = true;
  }

  setNearRadius(nearRadiusM: number): void {
    const nextNear = clamp(Math.round(nearRadiusM), 80, 520);
    const nextMid = Math.max(MID_POOL_OUTER_RADIUS_M, nextNear + 340);
    if (nextNear === this.nearRadiusM && nextMid === this.midRadiusM) return;
    this.nearRadiusM = nextNear;
    this.midRadiusM = nextMid;
    this.buildDirty = true;
  }

  setQualityScale(densityScale: number, radiusScale: number): void {
    const d = clamp(densityScale, 0.35, 1.8);
    const r = clamp(radiusScale, 0.4, 1.0);
    if (Math.abs(d - this.qualityDensityScale) < 0.02 && Math.abs(r - this.qualityRadiusScale) < 0.02) {
      return;
    }
    this.qualityDensityScale = d;
    this.qualityRadiusScale = r;
    this.buildDirty = true;
  }

  update(playerX: number, playerZ: number): { instances: number; triangles: number; drawCalls: number } {
    if (!this.world || !this.sampleFn || !this.parent.visible) {
      return { instances: 0, triangles: 0, drawCalls: 0 };
    }

    const effMax = this.userMaxRadiusM * this.qualityRadiusScale;
    const midAllowed = this.userMaxRadiusM > 0;
    const farAllowed = midAllowed && this.qualityRadiusScale > FAR_SHED_FAR_RADIUS_SCALE && effMax > FAR_INNER_RADIUS_M;
    const xfarAllowed = farAllowed && this.qualityRadiusScale > FAR_SHED_XFAR_RADIUS_SCALE && effMax > XFAR_INNER_RADIUS_M;

    if (!midAllowed) {
      this.clearPools();
      this.jobQueue = [];
      this.rebuildActive = false;
      this.buildDirty = false;
      return { instances: 0, triangles: 0, drawCalls: 0 };
    }

    // Never abort an in-flight rebuild: finish & commit atomically first so flying never leaves empty holes!
    const moved =
      Number.isNaN(this.lastBuildX) ||
      Math.hypot(playerX - this.lastBuildX, playerZ - this.lastBuildZ) > FAR_REBUILD_MOVE_M;

    if (!this.rebuildActive && (moved || this.buildDirty)) {
      this.beginRebuild(playerX, playerZ, effMax, farAllowed, xfarAllowed);
    }

    if (this.rebuildActive) {
      this.stepRebuild();
    }

    return this.getRenderStats();
  }

  private beginRebuild(
    playerX: number,
    playerZ: number,
    effMaxM: number,
    farAllowed: boolean,
    xfarAllowed: boolean,
  ): void {
    this.lastBuildX = playerX;
    this.lastBuildZ = playerZ;
    this.buildDirty = false;
    this.rebuildActive = true;
    this.jobQueue = [];
    this.jobCursor = 0;
    this.stageTotal = 0;
    this.midPool.stageConiferCount = 0;
    this.midPool.stageBroadCount = 0;
    this.midPool.stageSnowConiferCount = 0;
    this.midPool.stageSnowBroadCount = 0;
    this.farPool.stageConiferCount = 0;
    this.farPool.stageBroadCount = 0;
    this.farPool.stageSnowConiferCount = 0;
    this.farPool.stageSnowBroadCount = 0;
    this.xfarPool.stageConiferCount = 0;
    this.xfarPool.stageBroadCount = 0;
    this.xfarPool.stageSnowConiferCount = 0;
    this.xfarPool.stageSnowBroadCount = 0;

    const wb = this.world!.worldBounds;
    const densityInvSqrt = 1 / Math.sqrt(clamp(this.qualityDensityScale, 0.35, 1.8));
    const midSpacing = MID_POOL_SPACING_M * densityInvSqrt;
    const farSpacing = FAR_GRID_SPACING_M * densityInvSqrt;
    const xfarSpacing = XFAR_GRID_SPACING_M * densityInvSqrt;

    const midIn = Math.max(0, this.nearRadiusM - MID_POOL_INNER_OVERLAP_M);
    const midOut = Math.min(this.midRadiusM, effMaxM);
    const farOut = Math.min(FAR_OUTER_RADIUS_M, effMaxM);
    const xfarOut = effMaxM;

    this.pendingFade = {
      mid: [midIn - 10, midIn + 45, Math.max(midIn + 60, midOut - 85), Math.max(midIn + 70, midOut + 20)],
      far: [FAR_INNER_RADIUS_M - 30, FAR_INNER_RADIUS_M + 75, Math.max(FAR_INNER_RADIUS_M + 80, farOut - 85), Math.max(FAR_INNER_RADIUS_M + 90, farOut + 35)],
      xfar: [XFAR_INNER_RADIUS_M - 45, XFAR_INNER_RADIUS_M + 85, Math.max(XFAR_INNER_RADIUS_M + 90, xfarOut - FAR_RING_BLEND_M), Math.max(XFAR_INNER_RADIUS_M + 100, xfarOut)],
    };

    const pushBandJobs = (
      band: FarBandId,
      cellSizeM: number,
      spacingM: number,
      minR: number,
      maxR: number,
    ) => {
      if (maxR <= minR) return;
      const halfDiag = cellSizeM * 0.72;
      const outerFetch = maxR + FAR_OVERFETCH_M;
      const innerFetch = Math.max(0, minR - FAR_OVERFETCH_M);
      const searchR = outerFetch + halfDiag;
      const maxSx = Math.ceil(wb.widthM / cellSizeM) - 1;
      const maxSz = Math.ceil(wb.depthM / cellSizeM) - 1;
      const minSx = Math.max(0, Math.floor((playerX - searchR - wb.minX) / cellSizeM));
      const hiSx = Math.min(maxSx, Math.floor((playerX + searchR - wb.minX) / cellSizeM));
      const minSz = Math.max(0, Math.floor((playerZ - searchR - wb.minZ) / cellSizeM));
      const hiSz = Math.min(maxSz, Math.floor((playerZ + searchR - wb.minZ) / cellSizeM));
      const rKey = Math.round(spacingM);

      for (let sz = minSz; sz <= hiSz; sz++) {
        const originZ = wb.minZ + sz * cellSizeM;
        const cz = originZ + cellSizeM * 0.5;
        for (let sx = minSx; sx <= hiSx; sx++) {
          const originX = wb.minX + sx * cellSizeM;
          const cx = originX + cellSizeM * 0.5;
          const distM = Math.hypot(cx - playerX, cz - playerZ);
          if (distM + halfDiag < innerFetch || distM - halfDiag > outerFetch) continue;
          this.jobQueue.push({
            band,
            key: `${band}:${rKey}:${sx},${sz}`,
            sx,
            sz,
            sizeM: cellSizeM,
            originX,
            originZ,
            spacingM,
            distM,
          });
        }
      }
    };

    pushBandJobs('mid', MID_POOL_SUBCELL_M, midSpacing, midIn, midOut);
    if (farAllowed) {
      pushBandJobs('far', FAR_SUBCELL_M, farSpacing, FAR_INNER_RADIUS_M, farOut);
    }
    if (xfarAllowed) {
      pushBandJobs('xfar', XFAR_SUBCELL_M, xfarSpacing, XFAR_INNER_RADIUS_M, xfarOut);
    }

    // Nearest first so midground always fills before horizon
    this.jobQueue.sort((a, b) => a.distM - b.distM);
  }

  private stepRebuild(): void {
    const world = this.world!;
    const grid = this.grid;
    const sampleAt = this.sampleFn!;
    const isSnowyAt = this.isSnowyFn ?? undefined;
    const isWaterAt = this.isWaterFn ?? undefined;
    const carve = this.carveFn ?? undefined;
    const [seg0, seg1, seg2] = this.segments;
    const t0 = performance.now();

    const heightForBand = (band: FarBandId, wx: number, wz: number): number | null => {
      if (!grid) return sampleWorldHeight(world, wx, wz, this.reliefScale, carve);
      if (band === 'mid') {
        const h0 = sampleCellTriangleHeight(world, grid, wx, wz, seg0, this.reliefScale, carve);
        return h0 ?? sampleWorldHeight(world, wx, wz, this.reliefScale, carve);
      }
      if (band === 'far') {
        const h0 = sampleCellTriangleHeight(world, grid, wx, wz, seg0, this.reliefScale, carve);
        const h1 = sampleCellTriangleHeight(world, grid, wx, wz, seg1, this.reliefScale, carve);
        if (h0 !== null && h1 !== null) return Math.min(h0, h1);
        return h0 ?? h1 ?? sampleWorldHeight(world, wx, wz, this.reliefScale, carve);
      }
      const h1 = sampleCellTriangleHeight(world, grid, wx, wz, seg1, this.reliefScale, carve);
      const h2 = sampleCellTriangleHeight(world, grid, wx, wz, seg2, this.reliefScale, carve);
      if (h1 !== null && h2 !== null) return Math.min(h1, h2);
      return h1 ?? h2 ?? sampleWorldHeight(world, wx, wz, this.reliefScale, carve);
    };

    const poolUsed = (p: BandPool) =>
      p.stageConiferCount + p.stageBroadCount + p.stageSnowConiferCount + p.stageSnowBroadCount;

    while (this.jobCursor < this.jobQueue.length) {
      if (this.stageTotal >= FAR_TOTAL_MAX_INSTANCES) {
        this.jobCursor = this.jobQueue.length;
        break;
      }
      const job = this.jobQueue[this.jobCursor++];
      const pool = job.band === 'mid' ? this.midPool : job.band === 'far' ? this.farPool : this.xfarPool;
      if (poolUsed(pool) >= pool.cap) continue;

      let packed = this.cache.get(job.key);
      if (!packed) {
        packed = generateFarSubCellInstances({
          band: job.band,
          sx: job.sx,
          sz: job.sz,
          cellSizeM: job.sizeM,
          originX: job.originX,
          originZ: job.originZ,
          spacingM: job.spacingM,
          sampleAt,
          heightAt: (wx, wz) => heightForBand(job.band, wx, wz),
          isSnowyAt,
          isWaterAt,
        });
        this.cache.set(job.key, packed);
      }

      for (let i = 0; i < packed.length; i += FAR_INST_STRIDE) {
        if (this.stageTotal >= FAR_TOTAL_MAX_INSTANCES) break;
        if (poolUsed(pool) >= pool.cap) break;
        const x = packed[i];
        const z = packed[i + 2];
        const w = packed[i + 3];
        const h = packed[i + 4];
        const sp = packed[i + 5];
        const yaw = packed[i + 6];
        // Slope-aware sink so wide clumps hug steep fjord/mountain walls instead of overhanging
        const n = sampleWorldNormal(world, x, z, this.reliefScale, job.band === 'mid' ? 12 : 22, carve);
        const slopeTan = Math.hypot(n.nx, n.nz) / Math.max(0.35, n.ny);
        const sink = Math.min(h * 0.36, w * 0.30 * slopeTan + 0.9);
        const y = packed[i + 1] - sink;

        if (sp === 0) {
          writeYawedMatrix(pool.stageConifer, pool.stageConiferCount++, x, y, z, w, h, yaw);
        } else if (sp === 1) {
          writeYawedMatrix(pool.stageBroad, pool.stageBroadCount++, x, y, z, w, h, yaw);
        } else if (sp === 2) {
          writeYawedMatrix(pool.stageSnowConifer, pool.stageSnowConiferCount++, x, y, z, w, h, yaw);
        } else {
          writeYawedMatrix(pool.stageSnowBroad, pool.stageSnowBroadCount++, x, y, z, w, h, yaw);
        }
        this.stageTotal++;
      }

      if (performance.now() - t0 >= FAR_BUILD_BUDGET_MS) break;
    }

    // Atomic double-buffer swap once all queued sub-cells finish staging
    if (this.jobCursor >= this.jobQueue.length) {
      if (this.pendingFade) {
        const applyFade = (p: BandPool, f: [number, number, number, number]) => {
          p.uniforms.uFadeInStart.value = f[0];
          p.uniforms.uFadeInEnd.value = f[1];
          p.uniforms.uFadeOutStart.value = f[2];
          p.uniforms.uFadeOutEnd.value = f[3];
        };
        applyFade(this.midPool, this.pendingFade.mid);
        applyFade(this.farPool, this.pendingFade.far);
        applyFade(this.xfarPool, this.pendingFade.xfar);
        this.pendingFade = null;
      }
      this.commitPool(this.midPool);
      this.commitPool(this.farPool);
      this.commitPool(this.xfarPool);
      this.rebuildActive = false;
    }
  }

  private commitPool(pool: BandPool): void {
    const flush = (mesh: THREE.InstancedMesh, src: Float32Array, count: number) => {
      if (count > 0) {
        (mesh.instanceMatrix.array as Float32Array).set(src.subarray(0, count * 16));
        mesh.instanceMatrix.needsUpdate = true;
      }
      mesh.count = count;
      mesh.visible = count > 0;
    };

    const cCount = pool.stageConiferCount;
    const bCount = pool.stageBroadCount;
    const scCount = pool.stageSnowConiferCount;
    const sbCount = pool.stageSnowBroadCount;
    flush(pool.conifer, pool.stageConifer, cCount);
    flush(pool.broad, pool.stageBroad, bCount);
    flush(pool.snowConifer, pool.stageSnowConifer, scCount);
    flush(pool.snowBroad, pool.stageSnowBroad, sbCount);
    pool.activeCount = cCount + bCount + scCount + sbCount;
  }

  private clearPools(): void {
    for (const p of [this.midPool, this.farPool, this.xfarPool]) {
      p.conifer.count = 0;
      p.conifer.visible = false;
      p.broad.count = 0;
      p.broad.visible = false;
      p.snowConifer.count = 0;
      p.snowConifer.visible = false;
      p.snowBroad.count = 0;
      p.snowBroad.visible = false;
      p.activeCount = 0;
    }
  }

  private getRenderStats(): { instances: number; triangles: number; drawCalls: number } {
    const instances = this.midPool.activeCount + this.farPool.activeCount + this.xfarPool.activeCount;
    let drawCalls = 0;
    for (const p of [this.midPool, this.farPool, this.xfarPool]) {
      if (p.conifer.visible && p.conifer.count > 0) drawCalls++;
      if (p.broad.visible && p.broad.count > 0) drawCalls++;
      if (p.snowConifer.visible && p.snowConifer.count > 0) drawCalls++;
      if (p.snowBroad.visible && p.snowBroad.count > 0) drawCalls++;
    }
    return { instances, triangles: instances * 6, drawCalls };
  }

  dispose(): void {
    this.clearPools();
    this.cache.clear();
    this.parent.parent?.remove(this.parent);
    this.clumpGeo.dispose();
    this.coniferAtlas.dispose();
    this.broadAtlas.dispose();
    this.snowConiferAtlas.dispose();
    this.snowBroadAtlas.dispose();
    for (const p of [this.midPool, this.farPool, this.xfarPool]) {
      p.conifer.dispose();
      p.broad.dispose();
      p.snowConifer.dispose();
      p.snowBroad.dispose();
      p.coniferMat.dispose();
      p.broadMat.dispose();
      p.snowConiferMat.dispose();
      p.snowBroadMat.dispose();
    }
  }
}
