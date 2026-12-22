/**
 * Bounded-world cell manager:
 * - Slices baked 5x5 z13 WorldData into ~256 m cells
 * - Reuses existing PSX terrain shader (createTerrainMaterial), shared per z13 tile
 * - Distance LOD (0/1/2) with hysteresis + frustum culling
 * - Hi-res imagery ONLY within a radius of the player (cropped from z13 tile with
 *   optional crisp nearest/linear upgrade, reverting to shared low-res tile outside)
 * - Instanced vegetation batches per cell (CellVegetationSystem)
 * - Hard border handling: void apron, fog fade factor, and invisible wall clamp
 */

import * as THREE from 'three';
import type { DayKeyframeConfig } from '../config';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import { createTerrainMaterial } from '../terrain/terrainShader';
import {
  computeWaterCarveDeltaIndexed,
  evalWaterFieldAt,
  sampleWaterBedMask,
  type WaterCarveIndex,
} from '../terrain/waterModel';
import { resolveManualWorldWater } from '../waterEditor/manualResolver';
import type { WaterEditorDocument } from '../waterEditor/types';
import type { FoliageTextureSet } from '../textures/foliage';
import { createGroundDetailTextures, type GroundDetailTextureSet } from '../textures/groundDetail';
import type { WaterTextureSet } from '../textures/water';
import {
  BEACH_TEX_SIZE,
  buildBeachTextureData,
  sampleBeachBufferAlpha,
} from '../world/beachSystem';
import type { CelestialState } from '../world/celestial';
import { WaterSystem } from '../world/water';
import type { WeatherState } from '../world/weather';
import type { WorldData } from '../worldBake/types';
import { buildBorderVoidGroup, buildCellGeometry } from './cellMesh';
import {
  chooseCellLod,
  clampToWorldBorder,
  computeBorderFogFade,
  sampleWorldHeight,
  sampleWorldNormal,
  sliceWorldIntoCells,
} from './cellSlicer';
import {
  makeCellHiResTexture,
  makeForestDensityTexture,
  makeManualWaterBedTexture,
  makeTileSatTexture,
  makeWaterBedTexture,
} from './cellTextures';
import { CellVegetationSystem } from './cellVegetation';
import { resolveWorldWater, sampleWorldWaterMask } from './cellWater';
import { FarForestSystem } from './farForest';
import {
  DEFAULT_CELL_LOD_CONFIG,
  DEFAULT_CELL_SIZE_M,
  type CellGrid,
  type CellLod,
  type CellLodConfig,
  type CellSpec,
  type CellWorldStats,
} from './types';

interface TileRenderResources {
  tileTex: THREE.DataTexture;
  forestTex: THREE.DataTexture;
  waterBedTex: THREE.DataTexture;
  beachBuf: Uint8Array;
  beachTex: THREE.DataTexture;
  material: THREE.MeshLambertMaterial;
}

const HI_RES_BEACH_TEX_SIZE = 128;
const MANUAL_WATER_BED_TEX_SIZE = 256;

interface CellRuntime {
  spec: CellSpec;
  mesh: THREE.Mesh | null;
  lod: CellLod | null;
  hiResActive: boolean;
  hiResTex: THREE.DataTexture | null;
  hiResBeachTex: THREE.DataTexture | null;
  hiResMat: THREE.MeshLambertMaterial | null;
  geoCache: Map<string, THREE.BufferGeometry>;
  sphere: THREE.Sphere;
}

export interface CellTerrainTextures {
  grimeOverlay: THREE.Texture;
  cliff: THREE.Texture;
  forestCanopy: THREE.Texture;
  forestFloor: THREE.Texture;
  foliage: FoliageTextureSet;
  bark: THREE.Texture;
  water: WaterTextureSet;
}

export class CellWorldManager {
  private readonly scene: THREE.Scene;
  private readonly group = new THREE.Group();
  private readonly shared: PsxSharedUniforms;
  private readonly tex: CellTerrainTextures;
  private readonly cfg: CellLodConfig;
  private readonly groundDetail: GroundDetailTextureSet;
  readonly vegetation: CellVegetationSystem;
  readonly water: WaterSystem;
  private readonly farForest: FarForestSystem;

  private world: WorldData | null = null;
  private grid: CellGrid | null = null;
  private tileRes: TileRenderResources[] = [];
  private cells: CellRuntime[] = [];
  private borderVoid: THREE.Group | null = null;
  private carveIndex: WaterCarveIndex | null = null;
  private carveFn: ((wx: number, wz: number, baseH: number) => number) | undefined = undefined;
  private manualWaterDoc: WaterEditorDocument | null = null;
  private manualWaterOnly = false;
  private carvingEnabled = true;
  private waterVisible = true;
  private reliefScale = 1;
  private baseElevation = 0;
  private visible = false;

  private readonly _frustum = new THREE.Frustum();
  private readonly _projScreen = new THREE.Matrix4();
  private stats: CellWorldStats = {
    totalCells: 0,
    visibleCells: 0,
    lod0Cells: 0,
    lod1Cells: 0,
    lod2Cells: 0,
    hiResCells: 0,
    vegCells: 0,
    vegInstances: 0,
    farVegInstances: 0,
    triangles: 0,
    drawCalls: 0,
    borderFadeFactor: 0,
  };

  constructor(
    scene: THREE.Scene,
    tex: CellTerrainTextures,
    shared: PsxSharedUniforms,
    cfg: Partial<CellLodConfig> = {},
  ) {
    this.scene = scene;
    this.tex = tex;
    this.shared = shared;
    this.cfg = { ...DEFAULT_CELL_LOD_CONFIG, ...cfg };
    this.groundDetail = createGroundDetailTextures();
    this.group.name = 'bounded-cell-world';
    this.group.visible = false;
    scene.add(this.group);
    this.vegetation = new CellVegetationSystem(scene, tex.foliage, tex.bark);
    this.vegetation.setVisible(false);
    this.farForest = new FarForestSystem(
      scene,
      tex.foliage,
      this.cfg.vegMidRadiusM,
      this.cfg.maxDrawM,
      this.cfg.vegNearRadiusM,
    );
    this.farForest.setVisible(false);
    this.water = new WaterSystem(scene, tex.water, 1);
    this.water.setVisible(false);
  }

  loadWorld(
    world: WorldData,
    reliefScale = 1,
    targetCellSizeM = DEFAULT_CELL_SIZE_M,
    manualWaterDoc?: WaterEditorDocument | null,
  ): void {
    this.clearWorld();
    this.world = world;
    this.reliefScale = reliefScale;
    this.manualWaterOnly = manualWaterDoc !== undefined;
    this.manualWaterDoc = manualWaterDoc ?? null;
    this.baseElevation = (world.stats.minElevationM + world.stats.maxElevationM) * 0.5 * reliefScale;
    this.grid = sliceWorldIntoCells(world, targetCellSizeM);

    const resolvedWater = this.manualWaterOnly
      ? resolveManualWorldWater(world, this.manualWaterDoc, reliefScale)
      : resolveWorldWater(world, reliefScale, {
          enableAreaCarving: true,
          enableRiverCarving: true,
        });
    this.carveIndex = resolvedWater.carveIndex;
    this.updateCarveFn();
    for (const tw of resolvedWater.tiles) {
      if (tw.areas.length > 0 || tw.rivers.length > 0) {
        if (this.manualWaterOnly) {
          this.water.setManualChunkResolved(tw.key, tw.areas, tw.rivers);
        } else {
          this.water.setChunkResolved(tw.key, tw.areas, tw.rivers, tw.samplePreCarveH);
        }
      }
    }

    const wb = world.worldBounds;
    const tileSizeM = world.origin.tileSizeM;
    const treeLineM = Math.max(350, 3200 - Math.abs(world.center.lat) * 38);
    const sampleBaseH = (wx: number, wz: number): number =>
      sampleWorldHeight(world, wx, wz, reliefScale) ?? 0;
    const sampleSlopeDeg = (wx: number, wz: number): number => {
      const n = sampleWorldNormal(world, wx, wz, reliefScale, 8);
      const ny = Math.max(-1, Math.min(1, n.ny));
      return (Math.acos(ny) * 180) / Math.PI;
    };

    // One shared PSX terrain material per z13 tile (<= 25 materials for entire world)
    this.tileRes = world.tiles.map((tile) => {
      const tileTex = makeTileSatTexture(tile);
      const forestTex = makeForestDensityTexture(tile);
      const tileMinX = wb.minX + tile.gridX * tileSizeM;
      const tileMinZ = wb.minZ + tile.gridY * tileSizeM;
      const waterBedTex = this.manualWaterOnly
        ? makeManualWaterBedTexture(
            sampleWaterBedMask(
              resolvedWater.carveBodies,
              tileMinX,
              tileMinZ,
              tileSizeM,
              sampleBaseH,
              MANUAL_WATER_BED_TEX_SIZE,
              resolvedWater.carveIndex ?? undefined,
            ),
            MANUAL_WATER_BED_TEX_SIZE,
          )
        : makeWaterBedTexture(tile);
      const beachBuf = buildBeachTextureData({
        bodies: resolvedWater.carveBodies,
        minX: tileMinX,
        minZ: tileMinZ,
        sizeM: tileSizeM,
        sampleBaseH,
        sampleSlopeDeg,
        regionalBiome: tile.biomeMap.regionalBiome,
        latitude: world.center.lat,
        treeLineM,
        texSize: BEACH_TEX_SIZE,
        carveIndex: resolvedWater.carveIndex ?? undefined,
      });
      const beachTex = new THREE.DataTexture(beachBuf, BEACH_TEX_SIZE, BEACH_TEX_SIZE, THREE.RGBAFormat);
      beachTex.colorSpace = THREE.SRGBColorSpace;
      beachTex.magFilter = THREE.LinearFilter;
      beachTex.minFilter = THREE.LinearFilter;
      beachTex.flipY = true;
      beachTex.wrapS = THREE.ClampToEdgeWrapping;
      beachTex.wrapT = THREE.ClampToEdgeWrapping;
      beachTex.needsUpdate = true;

      const material = createTerrainMaterial(
        tileTex,
        this.tex.grimeOverlay,
        this.tex.cliff,
        this.shared,
        forestTex,
        this.tex.forestCanopy,
        this.tex.forestFloor,
        waterBedTex,
        beachTex,
        this.groundDetail,
        { useTileUvAttr: true, beachUsesLocalUv: false },
      );
      return { tileTex, forestTex, waterBedTex, beachBuf, beachTex, material };
    });

    this.cells = this.grid.cells.map((spec) => ({
      spec,
      mesh: null,
      lod: null,
      hiResActive: false,
      hiResTex: null,
      hiResBeachTex: null,
      hiResMat: null,
      geoCache: new Map(),
      sphere: new THREE.Sphere(
        new THREE.Vector3(spec.centerX, (spec.minY + spec.maxY) * 0.5 * reliefScale, spec.centerZ),
        spec.boundingRadius * Math.max(1, reliefScale),
      ),
    }));

    this.borderVoid = buildBorderVoidGroup(world.worldBounds, 0x0b0d10);
    this.group.add(this.borderVoid);

    const isWaterAt = (wx: number, wz: number): boolean => this.isWaterAtWorld(wx, wz);

    this.vegetation.setWorld(
      world,
      this.grid,
      reliefScale,
      1.0,
      this.cfg.segments,
      isWaterAt,
      this.carveFn,
      this.manualWaterOnly,
    );
    const isSnowyAt = (wx: number, wz: number): boolean => {
      if (wx < wb.minX || wx > wb.maxX || wz < wb.minZ || wz > wb.maxZ) return false;
      const fx = (wx - wb.minX) / tileSizeM;
      const fz = (wz - wb.minZ) / tileSizeM;
      const gx = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fx)));
      const gy = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fz)));
      const tile = world.tiles[gy * world.gridSize + gx];
      return tile?.biomeMap.regionalBiome === 'snow';
    };
    this.farForest.setWorld(
      world,
      reliefScale,
      (wx, wz) => this.vegetation.sampleForestAt(wx, wz),
      this.grid,
      this.cfg.segments,
      isSnowyAt,
      isWaterAt,
      this.carveFn,
    );
    this.stats.totalCells = this.cells.length;
  }

  private updateCarveFn(): void {
    const idx = this.carveIndex;
    this.carveFn =
      this.carvingEnabled && idx
        ? (wx: number, wz: number, baseH: number) => computeWaterCarveDeltaIndexed(wx, wz, baseH, idx)
        : undefined;
  }

  private sampleBeachAlpha(wx: number, wz: number): number {
    const world = this.world;
    if (!world || this.tileRes.length === 0) return 0;
    const wb = world.worldBounds;
    if (wx < wb.minX || wx > wb.maxX || wz < wb.minZ || wz > wb.maxZ) return 0;
    const ts = world.origin.tileSizeM;
    const fx = (wx - wb.minX) / ts;
    const fz = (wz - wb.minZ) / ts;
    const gx = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fx)));
    const gy = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fz)));
    const tr = this.tileRes[gy * world.gridSize + gx];
    if (!tr) return 0;
    return sampleBeachBufferAlpha(tr.beachBuf, BEACH_TEX_SIZE, fx - gx, fz - gy);
  }

  private isWaterAtWorld(wx: number, wz: number): boolean {
    const world = this.world;
    if (!world) return false;
    if (!this.manualWaterOnly && sampleWorldWaterMask(world, wx, wz)) return true;
    if (this.sampleBeachAlpha(wx, wz) > 0.22) return true;
    if (this.manualWaterOnly) {
      // Check unified shoreline field directly so even narrow 2 m streams exclude trees & grass
      if (this.carveIndex) {
        const f = evalWaterFieldAt(wx, wz, this.carveIndex, 16);
        if (f && f.signedDistM <= 1.0) return true;
      }
      return this.water.detector.isOnWaterMesh(wx, wz, undefined, 1.5);
    }
    const preH = sampleWorldHeight(world, wx, wz, this.reliefScale);
    return preH !== null && this.water.detector.isOnWaterMesh(wx, wz, preH, 2.0);
  }

  getWaterHeightAt(wx: number, wz: number): number | null {
    if (!this.world || !this.waterVisible) return null;
    return this.water.detector.getWaterHeightAt(wx, wz);
  }

  hasWorld(): boolean {
    return this.world !== null;
  }

  getWorld(): WorldData | null {
    return this.world;
  }

  getGrid(): CellGrid | null {
    return this.grid;
  }

  getBaseElevation(): number {
    return this.baseElevation;
  }

  getStats(): CellWorldStats {
    return this.stats;
  }

  setVisible(visible: boolean): void {
    this.visible = visible;
    this.group.visible = visible;
    this.vegetation.setVisible(visible);
    this.farForest.setVisible(visible);
    this.water.setVisible(visible && this.waterVisible);
  }

  setWaterVisible(visible: boolean): void {
    this.waterVisible = visible;
    this.water.setVisible(this.visible && visible);
  }

  setWaterCarvingEnabled(enabled: boolean): void {
    if (this.carvingEnabled === enabled) return;
    this.carvingEnabled = enabled;
    this.updateCarveFn();
    for (const rt of this.cells) {
      if (!this.cellWaterFlags(rt.spec).touchesWater) continue;
      for (const g of rt.geoCache.values()) g.dispose();
      rt.geoCache.clear();
      if (rt.mesh && rt.lod !== null) {
        this.ensureCellMesh(rt, rt.lod, rt.hiResActive);
      }
    }
    if (this.world && this.grid) {
      const world = this.world;
      const isWaterAt = (wx: number, wz: number): boolean => this.isWaterAtWorld(wx, wz);
      this.vegetation.setWorld(
        world,
        this.grid,
        this.reliefScale,
        1.0,
        this.cfg.segments,
        isWaterAt,
        this.carveFn,
        this.manualWaterOnly,
      );
      const wb = world.worldBounds;
      const tileSizeM = world.origin.tileSizeM;
      const isSnowyAt = (wx: number, wz: number): boolean => {
        if (wx < wb.minX || wx > wb.maxX || wz < wb.minZ || wz > wb.maxZ) return false;
        const fx = (wx - wb.minX) / tileSizeM;
        const fz = (wz - wb.minZ) / tileSizeM;
        const gx = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fx)));
        const gy = Math.max(0, Math.min(world.gridSize - 1, Math.floor(fz)));
        const tile = world.tiles[gy * world.gridSize + gx];
        return tile?.biomeMap.regionalBiome === 'snow';
      };
      this.farForest.setWorld(
        world,
        this.reliefScale,
        (wx, wz) => this.vegetation.sampleForestAt(wx, wz),
        this.grid,
        this.cfg.segments,
        isSnowyAt,
        isWaterAt,
        this.carveFn,
      );
    }
  }

  setWaterQuality(q: 0 | 1 | 2): void {
    this.water.setQuality(q);
  }

  updateWater(
    dt: number,
    elapsed: number,
    pal: DayKeyframeConfig,
    cel: CelestialState,
    weather: WeatherState,
  ): void {
    if (!this.visible || !this.waterVisible) return;
    this.water.update(dt, elapsed, pal, cel, weather);
  }

  getNearbyWaterDistance(px: number, pz: number): number {
    return this.water.getNearbyWaterDistance(px, pz);
  }

  setFarTreesMaxRadius(radiusM: number): void {
    this.farForest.setMaxRadius(radiusM);
  }

  setTreeQualityRadius(radiusM: number): void {
    const next = Math.max(80, Math.min(520, Math.round(radiusM)));
    this.cfg.vegNearRadiusM = next;
    this.cfg.vegMidRadiusM = Math.max(640, next + 340);
    this.farForest.setNearRadius(next);
  }

  setQualityScale(densityScale: number, radiusScale: number): void {
    this.farForest.setQualityScale(densityScale, radiusScale);
  }

  setReliefScale(scale: number): void {
    if (!this.world || Math.abs(scale - this.reliefScale) < 0.01) return;
    const prev = this.world;
    this.loadWorld(prev, scale, DEFAULT_CELL_SIZE_M, this.manualWaterOnly ? this.manualWaterDoc : undefined);
    this.setVisible(this.visible);
  }

  heightAt(wx: number, wz: number): number | null {
    if (!this.world) return null;
    return sampleWorldHeight(this.world, wx, wz, this.reliefScale, this.carveFn);
  }

  normalAt(wx: number, wz: number): { nx: number; ny: number; nz: number } {
    if (!this.world) return { nx: 0, ny: 1, nz: 0 };
    return sampleWorldNormal(this.world, wx, wz, this.reliefScale, 8, this.carveFn);
  }

  clampPlayerToBorder(wx: number, wz: number): { x: number; z: number; clamped: boolean } {
    if (!this.world) return { x: wx, z: wz, clamped: false };
    return clampToWorldBorder(wx, wz, this.world.worldBounds, this.cfg.borderWallMarginM);
  }

  /**
   * Updates frustum culling, cell LOD meshes, hi-res imagery radius, and
   * instanced vegetation batches around the player.
   */
  update(playerX: number, playerZ: number, camera: THREE.PerspectiveCamera): CellWorldStats {
    if (!this.world || !this.grid || !this.visible) {
      return this.stats;
    }

    camera.updateMatrixWorld();
    this._projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this._frustum.setFromProjectionMatrix(this._projScreen);

    let visibleCells = 0;
    let lod0Cells = 0;
    let lod1Cells = 0;
    let lod2Cells = 0;
    let hiResCells = 0;
    let terrainTris = 0;
    let terrainCalls = 0;
    const buildBudgetPerFrame = 10;
    let builtThisFrame = 0;

    for (let i = 0; i < this.cells.length; i++) {
      const rt = this.cells[i];
      const spec = rt.spec;
      const distM = Math.hypot(spec.centerX - playerX, spec.centerZ - playerZ);
      const nextLod = chooseCellLod(distM, rt.lod, this.cfg);

      if (nextLod === null) {
        if (rt.mesh) rt.mesh.visible = false;
        if (rt.hiResActive) this.releaseHiRes(rt);
        rt.lod = null;
        continue;
      }

      const inFrustum = this._frustum.intersectsSphere(rt.sphere);
      if (!inFrustum) {
        if (rt.mesh) rt.mesh.visible = false;
        if (rt.hiResActive && distM > this.cfg.hiResRadiusM + 260) {
          this.releaseHiRes(rt);
        }
        continue;
      }

      // Hi-res imagery strictly inside player radius
      const wantHiRes = distM <= this.cfg.hiResRadiusM;
      const needSwapGeo = rt.lod !== nextLod || rt.hiResActive !== wantHiRes;
      if ((!rt.mesh || needSwapGeo) && builtThisFrame < buildBudgetPerFrame) {
        this.ensureCellMesh(rt, nextLod, wantHiRes);
        builtThisFrame++;
      } else if (rt.mesh && !wantHiRes && rt.hiResActive) {
        this.releaseHiRes(rt);
        this.ensureCellMesh(rt, nextLod, false);
      }

      if (!rt.mesh) continue;
      rt.mesh.visible = true;
      visibleCells++;
      if (rt.lod === 0) lod0Cells++;
      else if (rt.lod === 1) lod1Cells++;
      else lod2Cells++;
      if (rt.hiResActive) hiResCells++;

      const idxAttr = rt.mesh.geometry.getIndex();
      if (idxAttr) terrainTris += idxAttr.count / 3;
      terrainCalls++;
    }

    const veg = this.vegetation.update(
      playerX,
      playerZ,
      this.cfg.vegNearRadiusM,
      this.cfg.vegMidRadiusM,
      4.0,
      camera.position.y,
    );
    const far = this.farForest.update(playerX, playerZ);

    const borderFadeFactor = computeBorderFogFade(
      playerX,
      playerZ,
      this.world.worldBounds,
      this.cfg.borderFogFadeM,
    );

    const waterTris = this.waterVisible ? this.water.getTriangleCount() : 0;
    const waterCalls = this.waterVisible ? this.water.getDrawCalls() : 0;

    this.stats = {
      totalCells: this.cells.length,
      visibleCells,
      lod0Cells,
      lod1Cells,
      lod2Cells,
      hiResCells,
      vegCells: veg.cells,
      vegInstances: veg.instances,
      farVegInstances: far.instances,
      triangles: Math.round(terrainTris + veg.triangles + far.triangles + waterTris),
      drawCalls: terrainCalls + veg.drawCalls + far.drawCalls + waterCalls,
      borderFadeFactor,
    };
    return this.stats;
  }

  private cellWaterFlags(spec: CellSpec): { touchesWater: boolean; touchesRiver: boolean } {
    const idx = this.carveIndex;
    if (!idx || idx.bodies.length === 0) return { touchesWater: false, touchesRiver: false };
    const pad = 48;
    const cMinX = spec.minX - pad;
    const cMaxX = spec.maxX + pad;
    const cMinZ = spec.minZ - pad;
    const cMaxZ = spec.maxZ + pad;
    let touchesWater = false;
    let touchesRiver = false;
    for (let i = 0; i < idx.bodies.length; i++) {
      const b = idx.bodies[i];
      if (b.kind === 'river') {
        const r = b.bankOuterM;
        const bMinX = Math.min(b.ax, b.bx) - r;
        const bMaxX = Math.max(b.ax, b.bx) + r;
        const bMinZ = Math.min(b.az, b.bz) - r;
        const bMaxZ = Math.max(b.az, b.bz) + r;
        if (bMaxX >= cMinX && bMinX <= cMaxX && bMaxZ >= cMinZ && bMinZ <= cMaxZ) {
          touchesWater = true;
          touchesRiver = true;
          break;
        }
      } else {
        const r = b.bankFalloffM;
        if (
          b.maxX + r >= cMinX &&
          b.minX - r <= cMaxX &&
          b.maxZ + r >= cMinZ &&
          b.minZ - r <= cMaxZ
        ) {
          touchesWater = true;
        }
      }
    }
    return { touchesWater, touchesRiver };
  }

  private ensureCellMesh(rt: CellRuntime, lod: CellLod, wantHiRes: boolean): void {
    const world = this.world!;
    const tile = world.tiles[rt.spec.tileIndex];
    const tRes = this.tileRes[rt.spec.tileIndex];
    let segs = this.cfg.segments[lod];
    const { touchesWater, touchesRiver } = this.cellWaterFlags(rt.spec);
    if (this.manualWaterOnly && touchesWater) {
      // Keep matching fine resolution across LODs on water-touching cells only (preserves FPS on dry cells)
      const waterSegs = touchesRiver ? 64 : 48;
      segs = Math.max(segs, waterSegs);
    }
    const geoKey = `${lod}:${segs}:${wantHiRes ? 1 : 0}`;
    let geo = rt.geoCache.get(geoKey);
    if (!geo) {
      geo = buildCellGeometry(world, rt.spec, segs, this.reliefScale, wantHiRes, 18, 280, this.carveFn);
      rt.geoCache.set(geoKey, geo);
    }

    if (wantHiRes && !rt.hiResActive) {
      rt.hiResTex = makeCellHiResTexture(tile, rt.spec);
      let beachTex = tRes.beachTex;
      if (touchesWater && this.carveIndex) {
        const treeLineM = Math.max(350, 3200 - Math.abs(world.center.lat) * 38);
        const sampleBaseH = (wx: number, wz: number): number =>
          sampleWorldHeight(world, wx, wz, this.reliefScale) ?? 0;
        const sampleSlopeDeg = (wx: number, wz: number): number => {
          const n = sampleWorldNormal(world, wx, wz, this.reliefScale, 4);
          return (Math.acos(Math.max(-1, Math.min(1, n.ny))) * 180) / Math.PI;
        };
        const hiBuf = buildBeachTextureData({
          bodies: this.carveIndex.bodies,
          minX: rt.spec.minX,
          minZ: rt.spec.minZ,
          sizeM: rt.spec.sizeM,
          sampleBaseH,
          sampleSlopeDeg,
          regionalBiome: tile.biomeMap.regionalBiome,
          latitude: world.center.lat,
          treeLineM,
          texSize: HI_RES_BEACH_TEX_SIZE,
          carveIndex: this.carveIndex,
        });
        const hiBeach = new THREE.DataTexture(
          hiBuf,
          HI_RES_BEACH_TEX_SIZE,
          HI_RES_BEACH_TEX_SIZE,
          THREE.RGBAFormat,
        );
        hiBeach.colorSpace = THREE.SRGBColorSpace;
        hiBeach.magFilter = THREE.LinearFilter;
        hiBeach.minFilter = THREE.LinearFilter;
        hiBeach.flipY = true;
        hiBeach.wrapS = THREE.ClampToEdgeWrapping;
        hiBeach.wrapT = THREE.ClampToEdgeWrapping;
        hiBeach.needsUpdate = true;
        rt.hiResBeachTex = hiBeach;
        beachTex = hiBeach;
      }
      rt.hiResMat = createTerrainMaterial(
        rt.hiResTex,
        this.tex.grimeOverlay,
        this.tex.cliff,
        this.shared,
        tRes.forestTex,
        this.tex.forestCanopy,
        this.tex.forestFloor,
        tRes.waterBedTex,
        beachTex,
        this.groundDetail,
        { useTileUvAttr: true, beachUsesLocalUv: Boolean(rt.hiResBeachTex) },
      );
      rt.hiResActive = true;
    } else if (!wantHiRes && rt.hiResActive) {
      this.releaseHiRes(rt);
    }

    const mat = rt.hiResActive && rt.hiResMat ? rt.hiResMat : tRes.material;
    if (!rt.mesh) {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(rt.spec.centerX, 0, rt.spec.centerZ);
      m.frustumCulled = false; // We already frustum-cull via CellRuntime.sphere
      this.group.add(m);
      rt.mesh = m;
    } else {
      rt.mesh.geometry = geo;
      rt.mesh.material = mat;
    }
    rt.lod = lod;
  }

  private releaseHiRes(rt: CellRuntime): void {
    if (rt.hiResMat) {
      rt.hiResMat.dispose();
      rt.hiResMat = null;
    }
    if (rt.hiResTex) {
      rt.hiResTex.dispose();
      rt.hiResTex = null;
    }
    if (rt.hiResBeachTex) {
      rt.hiResBeachTex.dispose();
      rt.hiResBeachTex = null;
    }
    rt.hiResActive = false;
  }

  private clearWorld(): void {
    for (const rt of this.cells) {
      if (rt.mesh) {
        this.group.remove(rt.mesh);
        rt.mesh = null;
      }
      this.releaseHiRes(rt);
      for (const g of rt.geoCache.values()) g.dispose();
      rt.geoCache.clear();
    }
    this.cells = [];
    for (const tr of this.tileRes) {
      tr.material.dispose();
      tr.tileTex.dispose();
      tr.forestTex.dispose();
      tr.waterBedTex.dispose();
      tr.beachTex.dispose();
    }
    this.tileRes = [];
    if (this.borderVoid) {
      this.group.remove(this.borderVoid);
      const mats = new Set<THREE.Material>();
      this.borderVoid.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.geometry.dispose();
          if (m.material instanceof THREE.Material) mats.add(m.material);
        }
      });
      mats.forEach((m) => m.dispose());
      this.borderVoid = null;
    }
    this.water.clear();
    this.carveIndex = null;
    this.carveFn = undefined;
    this.world = null;
    this.grid = null;
  }

  dispose(): void {
    this.clearWorld();
    this.water.dispose();
    this.vegetation.dispose();
    this.farForest.dispose();
    this.groundDetail.dispose();
    this.scene.remove(this.group);
  }
}
