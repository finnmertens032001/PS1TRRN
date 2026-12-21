/**
 * High-FPS single-draw-call PSX water system.
 * - Pre-builds chunk water buffers once when data arrives (Douglas-Peucker, vertex cap, quality tiers).
 * - Merges all visible chunks into ONE BufferGeometry and ONE Mesh (1 draw call total).
 * - Opaque/Bayer-dithered shader (zero large transparent overdraw, writes depth cleanly).
 * - Scrolling pixel-wave UV uniform, Fresnel sky reflection tint, shoreline foam & sun glints
 *   culled beyond 600 m.
 */

import * as THREE from 'three';
import type { DayKeyframeConfig } from '../config';
import {
  AREA_WATER_CONFORM_TUNING,
  buildConformingAreaMeshXZ,
  simplifyPolyline,
  type ResolvedWaterArea,
  type ResolvedWaterRiver,
  type XZPt,
} from '../terrain/waterModel';
import type { WaterTextureSet } from '../textures/water';
import type { CelestialState } from './celestial';
import { WaterMeshDetector, type WaterMeshBounds } from './waterMeshDetector';
import type { WeatherState } from './weather';

interface WaterSamplePoint {
  x: number;
  y: number;
  z: number;
}

interface ChunkWaterBuffer {
  pos: Float32Array;
  uv: Float32Array;
  shore: Float32Array;
  idx: Uint32Array;
  samples: WaterSamplePoint[];
  areas: ResolvedWaterArea[];
  rivers: ResolvedWaterRiver[];
}

interface QualityPreset {
  dpTolM: number;
  maxVertsPerChunk: number;
  maxRiverPts: number;
  gridCellM: number;
}

const WATER_QUALITY_PRESETS: Record<0 | 1 | 2, QualityPreset> = {
  0: { dpTolM: 18, maxVertsPerChunk: 1500, maxRiverPts: 140, gridCellM: 16 },
  1: { dpTolM: 8, maxVertsPerChunk: 4000, maxRiverPts: 320, gridCellM: 14 },
  2: { dpTolM: 3, maxVertsPerChunk: 8000, maxRiverPts: 640, gridCellM: 12 },
};

type SamplePreCarveFn = (wx: number, wz: number) => number | null;

function stripClosingDup(ring: ReadonlyArray<XZPt>): XZPt[] {
  if (ring.length >= 2) {
    const f = ring[0];
    const l = ring[ring.length - 1];
    if (Math.hypot(f.x - l.x, f.z - l.z) < 0.25) return ring.slice(0, -1);
  }
  return ring.slice();
}

/**
 * Pulls a river bank vertex inward along the cross-section unit normal (ux, uz) toward the
 * centreline until its vertical hang above ground is <= maxHangM. Leaves banks untouched when
 * ground is above water or missing.
 */
export function clampRiverRibbonBankOffset(
  px: number,
  pz: number,
  waterY: number,
  ux: number,
  uz: number,
  halfWidthM: number,
  sampleH?: (wx: number, wz: number) => number | null,
  maxHangM = AREA_WATER_CONFORM_TUNING.RIVER_MAX_BANK_HANG_M,
): number {
  if (!sampleH || halfWidthM <= 0) return halfWidthM;
  const gEdge = sampleH(px + ux * halfWidthM, pz + uz * halfWidthM);
  if (gEdge === null || !Number.isFinite(gEdge) || waterY - gEdge <= maxHangM) {
    return halfWidthM;
  }
  const gCenter = sampleH(px, pz);
  if (gCenter === null || !Number.isFinite(gCenter) || waterY - gCenter > maxHangM) {
    return 0;
  }
  let lo = 0;
  let hi = halfWidthM;
  for (let iter = 0; iter < 10; iter++) {
    const mid = (lo + hi) * 0.5;
    const gMid = sampleH(px + ux * mid, pz + uz * mid);
    if (gMid !== null && Number.isFinite(gMid) && waterY - gMid > maxHangM) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return lo;
}

export class WaterSystem {
  readonly detector = new WaterMeshDetector();
  private readonly group = new THREE.Group();
  private readonly mesh: THREE.Mesh;
  private readonly mergedGeo: THREE.BufferGeometry;
  private readonly surfaceMat: THREE.MeshLambertMaterial;
  private readonly chunkBuffers = new Map<string, ChunkWaterBuffer>();
  private readonly chunkInputs = new Map<string, { areas: ResolvedWaterArea[]; rivers: ResolvedWaterRiver[]; sampleH?: SamplePreCarveFn }>();
  private onBoundsChangedCb?: (bounds: WaterMeshBounds) => void;
  private readonly uSkyReflect = { value: new THREE.Color(0xbcd4e8) };
  private readonly uSunDir = { value: new THREE.Vector3(0.4, 0.7, 0.3) };
  private readonly uSunColor = { value: new THREE.Color(0xfff4dc) };
  private readonly uTime = { value: 0 };
  private readonly uGlintStrength = { value: 1.0 };
  private readonly uWaterScroll = { value: new THREE.Vector2(0, 0) };
  private quality: 0 | 1 | 2 = 1;
  private dirty = false;
  private triCount = 0;

  constructor(scene: THREE.Scene, tex: WaterTextureSet, initialQuality: 0 | 1 | 2 = 1) {
    this.quality = initialQuality;
    this.mergedGeo = new THREE.BufferGeometry();
    this.mergedGeo.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
    this.mergedGeo.setAttribute('uv', new THREE.Float32BufferAttribute([], 2));
    this.mergedGeo.setAttribute('aShore', new THREE.Float32BufferAttribute([], 1));

    // Opaque material using Bayer 4x4 alpha-test discard at shoreline for zero transparent overdraw
    this.surfaceMat = new THREE.MeshLambertMaterial({
      map: tex.surface,
      color: 0xffffff,
      transparent: false,
      depthWrite: true,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -2,
    });
    this.surfaceMat.customProgramCacheKey = () => 'psx-water-merged-v2';
    this.surfaceMat.onBeforeCompile = (shader) => {
      shader.uniforms.uSkyReflect = this.uSkyReflect;
      shader.uniforms.uSunDir = this.uSunDir;
      shader.uniforms.uSunColor = this.uSunColor;
      shader.uniforms.uWaterTime = this.uTime;
      shader.uniforms.uGlintStrength = this.uGlintStrength;
      shader.uniforms.uWaterScroll = this.uWaterScroll;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute float aShore;
          varying vec3 vWaterWorldPos;
          varying float vShore;`,
        )
        .replace(
          '#include <project_vertex>',
          `#include <project_vertex>
          vWaterWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vShore = aShore;`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uSkyReflect;
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          uniform float uWaterTime;
          uniform float uGlintStrength;
          uniform vec2 uWaterScroll;
          varying vec3 vWaterWorldPos;
          varying float vShore;
          float bayer4(vec2 p) {
            vec2 q = mod(floor(p), 4.0);
            float i = q.x + q.y * 4.0;
            if (i < 0.5) return 0.0 / 16.0;
            if (i < 1.5) return 8.0 / 16.0;
            if (i < 2.5) return 2.0 / 16.0;
            if (i < 3.5) return 10.0 / 16.0;
            if (i < 4.5) return 12.0 / 16.0;
            if (i < 5.5) return 4.0 / 16.0;
            if (i < 6.5) return 14.0 / 16.0;
            if (i < 7.5) return 6.0 / 16.0;
            if (i < 8.5) return 3.0 / 16.0;
            if (i < 9.5) return 11.0 / 16.0;
            if (i < 10.5) return 1.0 / 16.0;
            if (i < 11.5) return 9.0 / 16.0;
            if (i < 12.5) return 15.0 / 16.0;
            if (i < 13.5) return 7.0 / 16.0;
            if (i < 14.5) return 13.0 / 16.0;
            return 5.0 / 16.0;
          }`,
        )
        .replace(
          '#include <map_fragment>',
          `float camDist = length(cameraPosition - vWaterWorldPos);
          // Bayer 4x4 dithered shoreline edge fade (opaque discard, no sorting/overdraw)
          if (vShore < 0.28 && camDist < 600.0) {
            float shoreAlpha = smoothstep(0.0, 0.28, vShore);
            if (shoreAlpha < bayer4(gl_FragCoord.xy)) discard;
          }
          #ifdef USE_MAP
            vec2 scrolledUv = vMapUv + uWaterScroll;
            vec4 sampledDiffuseColor = texture2D(map, scrolledUv);
            diffuseColor *= sampledDiffuseColor;
          #endif
          vec3 vDir = normalize(cameraPosition - vWaterWorldPos);
          float fresnel = pow(1.0 - max(vDir.y, 0.0), 3.0);
          diffuseColor.rgb = mix(diffuseColor.rgb, uSkyReflect, clamp(0.10 + fresnel * 0.32, 0.0, 0.42));
          // Shoreline foam rim only within 600 m
          if (camDist < 600.0 && vShore < 0.22) {
            float wave = 0.5 + 0.5 * sin(uWaterTime * 2.2 + vWaterWorldPos.x * 0.35 + vWaterWorldPos.z * 0.27);
            float foamMask = smoothstep(0.22, 0.02, vShore) * (0.45 + 0.55 * wave) * (1.0 - smoothstep(420.0, 600.0, camDist));
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.84, 0.89, 0.88), foamMask * 0.55);
          }`,
        )
        .replace(
          '#include <opaque_fragment>',
          `float glintDist = length(cameraPosition - vWaterWorldPos);
          if (glintDist < 600.0 && uGlintStrength > 0.02) {
            vec3 viewDirW = normalize(cameraPosition - vWaterWorldPos);
            vec3 halfVec = normalize(normalize(uSunDir) + viewDirW);
            float spec = pow(max(halfVec.y, 0.0), 64.0);
            vec2 cell = floor(vWaterWorldPos.xz * 0.85);
            float sparkle = fract(sin(dot(cell + floor(uWaterTime * 6.0) * 0.37, vec2(12.9898, 78.233))) * 43758.5453);
            float distFade = 1.0 - smoothstep(420.0, 600.0, glintDist);
            float glint = step(0.92 - spec * 0.38, sparkle) * step(0.08, spec) * uGlintStrength * distFade;
            outgoingLight += uSunColor * glint * 1.1;
          }
          #include <opaque_fragment>`,
        );
    };

    this.mesh = new THREE.Mesh(this.mergedGeo, this.surfaceMat);
    this.mesh.name = 'merged-water';
    this.mesh.frustumCulled = false; // single world-space merged mesh spanning active chunks
    this.mesh.visible = false;
    this.group.name = 'osm-water';
    this.group.add(this.mesh);
    scene.add(this.group);
  }

  onBoundsChanged(cb: (bounds: WaterMeshBounds) => void): void {
    this.onBoundsChangedCb = cb;
  }

  setVisible(v: boolean): void {
    this.group.visible = v;
  }

  setQuality(q: 0 | 1 | 2): void {
    if (this.quality === q) return;
    this.quality = q;
    for (const [key, inp] of this.chunkInputs.entries()) {
      const buf = this.buildChunkBuffer(inp.areas, inp.rivers, q, inp.sampleH);
      if (buf) {
        this.chunkBuffers.set(key, buf);
        const dirtyBounds = this.detector.setChunkMesh(key, buf.pos, buf.idx);
        if (dirtyBounds) this.onBoundsChangedCb?.(dirtyBounds);
      } else {
        this.chunkBuffers.delete(key);
        const prevBounds = this.detector.removeChunk(key);
        if (prevBounds) this.onBoundsChangedCb?.(prevBounds);
      }
    }
    this.dirty = true;
    this.rebuildMergedIfDirty();
  }

  getTriangleCount(): number {
    return this.triCount;
  }

  getDrawCalls(): number {
    return this.group.visible && this.mesh.visible && this.triCount > 0 ? 1 : 0;
  }

  setChunkResolved(
    key: string,
    areas: ReadonlyArray<ResolvedWaterArea>,
    rivers: ReadonlyArray<ResolvedWaterRiver>,
    sampleH?: SamplePreCarveFn,
  ): void {
    if (areas.length === 0 && rivers.length === 0) {
      this.removeChunk(key);
      return;
    }
    const aCopy = areas.slice();
    const rCopy = rivers.slice();
    this.chunkInputs.set(key, { areas: aCopy, rivers: rCopy, sampleH });
    const buf = this.buildChunkBuffer(aCopy, rCopy, this.quality, sampleH);
    if (buf) {
      this.chunkBuffers.set(key, buf);
      const dirtyBounds = this.detector.setChunkMesh(key, buf.pos, buf.idx);
      if (dirtyBounds) this.onBoundsChangedCb?.(dirtyBounds);
    } else {
      this.chunkBuffers.delete(key);
      const prevBounds = this.detector.removeChunk(key);
      if (prevBounds) this.onBoundsChangedCb?.(prevBounds);
    }
    this.dirty = true;
  }

  private buildChunkBuffer(
    areas: ReadonlyArray<ResolvedWaterArea>,
    rivers: ReadonlyArray<ResolvedWaterRiver>,
    quality: 0 | 1 | 2,
    sampleH?: SamplePreCarveFn,
  ): ChunkWaterBuffer | null {
    const preset = WATER_QUALITY_PRESETS[quality];
    const pos: number[] = [];
    const uv: number[] = [];
    const shore: number[] = [];
    const idx: number[] = [];
    const samples: WaterSamplePoint[] = [];
    let vertCount = 0;

    // 1. Area water polygons (lakes, seas, riverbanks, reservoirs, wetlands, imagery-derived)
    for (const a of areas) {
      if (vertCount >= preset.maxVertsPerChunk) break;
      // Non-sea areas with a pre-carve DEM sampler use terrain-conforming marching clipping + spill check
      if (a.kind !== 'sea' && sampleH) {
        const remainingVerts = preset.maxVertsPerChunk - vertCount;
        const conf = buildConformingAreaMeshXZ(a, sampleH, {
          cellSizeM: preset.gridCellM,
          maxVerts: Math.max(64, Math.min(remainingVerts, Math.floor(preset.maxVertsPerChunk * 0.75))),
        });
        if (!conf.isFlat) {
          if (!conf.contained || conf.idx.length === 0) continue;
          const baseVert = vertCount;
          const cVerts = conf.pos.length / 3;
          if (baseVert + cVerts > preset.maxVertsPerChunk) continue;
          for (let i = 0; i < conf.pos.length; i++) pos.push(conf.pos[i]);
          for (let i = 0; i < conf.uv.length; i++) uv.push(conf.uv[i]);
          for (let i = 0; i < conf.shore.length; i++) shore.push(conf.shore[i]);
          for (let i = 0; i < conf.idx.length; i++) idx.push(baseVert + conf.idx[i]);
          const sampleStride = Math.max(1, Math.floor(cVerts / 24));
          for (let i = 0; i < cVerts && samples.length < 36; i += sampleStride) {
            samples.push({ x: conf.pos[i * 3], y: conf.pos[i * 3 + 1], z: conf.pos[i * 3 + 2] });
          }
          vertCount += cVerts;
          continue;
        }
      }
      const outerSimp = simplifyPolyline(a.outer, preset.dpTolM, Math.min(220, preset.maxVertsPerChunk - vertCount));
      const outerClean = stripClosingDup(outerSimp);
      if (outerClean.length < 3) continue;

      const outerV2 = outerClean.map((p) => new THREE.Vector2(p.x, p.z));
      const holeV2s: THREE.Vector2[][] = [];
      for (const h of a.inners) {
        if (h.length < 3) continue;
        const hSimp = simplifyPolyline(h, preset.dpTolM, 96);
        const hClean = stripClosingDup(hSimp);
        if (hClean.length >= 3) holeV2s.push(hClean.map((p) => new THREE.Vector2(p.x, p.z)));
      }

      const tris = THREE.ShapeUtils.triangulateShape(outerV2, holeV2s);
      if (tris.length === 0) continue;

      const allV2: THREE.Vector2[] = [...outerV2];
      for (const hv of holeV2s) allV2.push(...hv);

      const baseVert = vertCount;
      const y = a.waterY;
      // Note: boundary vertices from triangulateShape lie directly on the shoreline (aShore = 0).
      // For wide lakes/seas, add an inset centroid fan? Instead, mark edge vertices 0.14 so dithered
      // fringe stays tight while wide interiors avoid discarding away from banks.
      const isBroad = a.kind === 'sea' || outerV2.length > 10;
      const areaShoreVal = isBroad ? 0.36 : 0.26;

      for (let i = 0; i < allV2.length; i++) {
        const p = allV2[i];
        pos.push(p.x, y, p.y);
        uv.push(p.x * 0.035, p.y * 0.035);
        shore.push(areaShoreVal);
        if (samples.length < 36 && i % 4 === 0) samples.push({ x: p.x, y, z: p.y });
      }
      // Flip winding so +Y faces upward in Three.js XZ plane
      for (let i = 0; i < tris.length; i++) {
        const [t0, t1, t2] = tris[i];
        idx.push(baseVert + t0, baseVert + t2, baseVert + t1);
      }
      vertCount += allV2.length;
    }

    // 2. River/stream/canal flat-cross-section ribbons matching exact carving widths
    for (const r of rivers) {
      if (vertCount >= preset.maxVertsPerChunk) break;
      const n = r.pts.length;
      if (n < 2) continue;

      // Simplify index stride if way exceeds quality cap
      const step = Math.max(1, Math.ceil(n / preset.maxRiverPts));
      const pts: XZPt[] = [];
      const ys: number[] = [];
      for (let i = 0; i < n; i += step) {
        pts.push(r.pts[i]);
        ys.push(r.ys[i]);
      }
      if (pts[pts.length - 1] !== r.pts[n - 1]) {
        pts.push(r.pts[n - 1]);
        ys.push(r.ys[n - 1]);
      }

      const m = pts.length;
      if (vertCount + m * 3 > preset.maxVertsPerChunk) break;

      // 3 vertices across width (left bank=0, center=1, right bank=0) for sharp shoreline dither/foam
      const baseVert = vertCount;
      let dist = 0;
      const halfW = r.halfWidthM;
      for (let i = 0; i < m; i++) {
        const prev = pts[Math.max(0, i - 1)];
        const next = pts[Math.min(m - 1, i + 1)];
        const dx = next.x - prev.x;
        const dz = next.z - prev.z;
        const len = Math.max(1e-4, Math.hypot(dx, dz));
        const ux = -dz / len;
        const uz = dx / len;
        if (i > 0) dist += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z);
        const vCoord = dist * 0.03;
        const y = ys[i];
        const p = pts[i];

        const leftOff = clampRiverRibbonBankOffset(p.x, p.z, y, -ux, -uz, halfW, sampleH);
        const rightOff = clampRiverRibbonBankOffset(p.x, p.z, y, ux, uz, halfW, sampleH);

        pos.push(p.x - ux * leftOff, y, p.z - uz * leftOff);
        uv.push(0, vCoord);
        shore.push(0.05);

        pos.push(p.x, y, p.z);
        uv.push(0.5, vCoord);
        shore.push(1.0);

        pos.push(p.x + ux * rightOff, y, p.z + uz * rightOff);
        uv.push(1, vCoord);
        shore.push(0.05);

        if (samples.length < 48 && i % 3 === 0) samples.push({ x: p.x, y, z: p.z });
      }

      for (let i = 0; i < m - 1; i++) {
        const r0 = baseVert + i * 3;
        const r1 = r0 + 3;
        // Left strip
        idx.push(r0, r0 + 1, r1, r1, r0 + 1, r1 + 1);
        // Right strip
        idx.push(r0 + 1, r0 + 2, r1 + 1, r1 + 1, r0 + 2, r1 + 2);
      }
      vertCount += m * 3;
    }

    if (idx.length === 0) return null;
    return {
      pos: new Float32Array(pos),
      uv: new Float32Array(uv),
      shore: new Float32Array(shore),
      idx: new Uint32Array(idx),
      samples,
      areas: areas.slice(),
      rivers: rivers.slice(),
    };
  }

  private rebuildMergedIfDirty(): void {
    if (!this.dirty) return;
    this.dirty = false;

    let totalVerts = 0;
    let totalIdx = 0;
    for (const b of this.chunkBuffers.values()) {
      totalVerts += b.pos.length / 3;
      totalIdx += b.idx.length;
    }

    if (totalIdx === 0 || totalVerts === 0) {
      this.mergedGeo.setDrawRange(0, 0);
      this.triCount = 0;
      this.mesh.visible = false;
      return;
    }

    const pos = new Float32Array(totalVerts * 3);
    const uv = new Float32Array(totalVerts * 2);
    const shore = new Float32Array(totalVerts);
    const idx = new Uint32Array(totalIdx);

    let vOff = 0;
    let iOff = 0;
    for (const b of this.chunkBuffers.values()) {
      pos.set(b.pos, vOff * 3);
      uv.set(b.uv, vOff * 2);
      shore.set(b.shore, vOff);
      for (let i = 0; i < b.idx.length; i++) idx[iOff + i] = b.idx[i] + vOff;
      vOff += b.pos.length / 3;
      iOff += b.idx.length;
    }

    const nrm = new Float32Array(totalVerts * 3);
    for (let i = 1; i < nrm.length; i += 3) nrm[i] = 1; // flat upward water normal

    this.mergedGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.mergedGeo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    this.mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    this.mergedGeo.setAttribute('aShore', new THREE.BufferAttribute(shore, 1));
    this.mergedGeo.setIndex(new THREE.BufferAttribute(idx, 1));
    this.mergedGeo.setDrawRange(0, totalIdx);
    this.mergedGeo.computeBoundingSphere();

    this.triCount = totalIdx / 3;
    this.mesh.visible = true;
  }

  getNearbyWaterDistance(px: number, pz: number): number {
    let bestSq = Infinity;
    for (const buf of this.chunkBuffers.values()) {
      for (const p of buf.samples) {
        const dx = p.x - px;
        const dz = p.z - pz;
        const d2 = dx * dx + dz * dz;
        if (d2 < bestSq) bestSq = d2;
      }
    }
    return bestSq === Infinity ? Infinity : Math.sqrt(bestSq);
  }

  collectSamplePoints(out: Array<{ x: number; y: number; z: number }>, limit = 80): void {
    out.length = 0;
    for (const buf of this.chunkBuffers.values()) {
      for (const p of buf.samples) {
        out.push(p);
        if (out.length >= limit) return;
      }
    }
  }

  update(dt: number, elapsed: number, pal: DayKeyframeConfig, cel: CelestialState, weather: WeatherState): void {
    this.rebuildMergedIfDirty();
    const speed = 0.08 + weather.windSpeed * 0.06;
    this.uWaterScroll.value.y = (this.uWaterScroll.value.y - dt * speed) % 1;
    this.uWaterScroll.value.x = (this.uWaterScroll.value.x + dt * 0.02 * weather.windDirX) % 1;
    this.uTime.value = elapsed;
    this.uSkyReflect.value.setHex(pal.horizon);
    this.uSunDir.value.set(cel.sunDir.x, cel.sunDir.y, cel.sunDir.z);
    this.uSunColor.value.setHex(pal.lightColor);
    this.uGlintStrength.value = Math.max(0, 1 - cel.nightFactor * 0.9);
  }

  removeChunk(key: string): void {
    const had = this.chunkBuffers.delete(key) || this.chunkInputs.delete(key);
    const prevBounds = this.detector.removeChunk(key);
    if (prevBounds) this.onBoundsChangedCb?.(prevBounds);
    if (had) this.dirty = true;
  }

  clear(): void {
    this.chunkBuffers.clear();
    this.chunkInputs.clear();
    this.detector.clear();
    this.dirty = true;
    this.rebuildMergedIfDirty();
  }

  dispose(): void {
    this.clear();
    this.mergedGeo.dispose();
    this.surfaceMat.dispose();
    this.group.parent?.remove(this.group);
  }
}
