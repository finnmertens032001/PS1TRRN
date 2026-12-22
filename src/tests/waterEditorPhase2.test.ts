import { describe, expect, it } from 'vitest';
import { createWorldOrigin, worldToLatLon } from '../core/geo';
import {
  computeWaterCarveDeltaIndexed,
  evalAreaSurfaceY,
  pointInRingXZ,
  type ResolvedWaterArea,
  type XZPt,
} from '../terrain/waterModel';
import {
  buildExactAreaMeshData,
  buildExactRiverMeshData,
  computeLowShoreLakeLevel,
  computeManualRiverProfile,
  resolveManualWorldWater,
  smoothClosedCatmullRom,
  smoothOpenCatmullRom,
  splitWaterBuffersIntoBatches,
  WATER_WORLD_UV_SCALE,
  type ExactWaterMeshData,
} from '../waterEditor/manualResolver';
import { createEmptyWaterDoc } from '../waterEditor/types';
import { BEACH_TEX_SIZE } from '../world/beachSystem';
import { polishWorldWaterAndCoastlines } from '../worldBake/polishWorld';
import { WORLD_BAKE_VERSION, type TileData, type WorldData } from '../worldBake/types';
import { sampleWorldHeight } from '../worldCells/cellSlicer';

function makeSyntheticWorld(opts: {
  gridSize?: number;
  tileSizeM?: number;
  heightFn?: (wx: number, wz: number) => number;
  fillWaterMask?: number;
  includeOsmWater?: boolean;
}): WorldData {
  const gridSize = opts.gridSize ?? 2;
  const tileSizeM = opts.tileSizeM ?? 2000;
  const center = { lat: 47.0, lon: -122.0 };
  const origin = { ...createWorldOrigin(center.lat, center.lon, 13), tileSizeM };
  const half = (gridSize * tileSizeM) / 2;
  const worldBounds = {
    minX: -half,
    maxX: half,
    minZ: -half,
    maxZ: half,
    widthM: gridSize * tileSizeM,
    depthM: gridSize * tileSizeM,
  };
  const hSize = 33;
  const heightFn = opts.heightFn ?? (() => 10);
  const tiles: TileData[] = [];

  for (let gy = 0; gy < gridSize; gy++) {
    for (let gx = 0; gx < gridSize; gx++) {
      const tileMinX = worldBounds.minX + gx * tileSizeM;
      const tileMinZ = worldBounds.minZ + gy * tileSizeM;
      const heights = new Float32Array(hSize * hSize);
      let minM = Infinity;
      let maxM = -Infinity;
      for (let z = 0; z < hSize; z++) {
        for (let x = 0; x < hSize; x++) {
          const wx = tileMinX + (x / (hSize - 1)) * tileSizeM;
          const wz = tileMinZ + (z / (hSize - 1)) * tileSizeM;
          const h = heightFn(wx, wz);
          heights[z * hSize + x] = h;
          if (h < minM) minM = h;
          if (h > maxM) maxM = h;
        }
      }
      const wm = new Uint8Array(16 * 16);
      if (opts.fillWaterMask) wm.fill(opts.fillWaterMask);

      tiles.push({
        key: `${gx},${gy}`,
        gridX: gx,
        gridY: gy,
        coord: { z: 13, x: gx, y: gy },
        bounds: { south: 46.9, north: 47.1, west: -122.1, east: -121.9 },
        heightmap: { width: hSize, height: hSize, heights, minM, maxM, isFallback: false },
        imagery: {
          width: 16,
          height: 16,
          naturalized: { width: 16, height: 16, data: new Uint8ClampedArray(16 * 16 * 4) },
          isFallback: false,
        },
        biomeMap: {
          width: 16,
          height: 16,
          mask: new Uint8Array(16 * 16),
          primaryBiome: 'grass',
          regionalBiome: 'temperate',
        },
        waterMask: { width: 16, height: 16, data: wm },
        features: {
          source: 'network',
          roads: [],
          water: opts.includeOsmWater
            ? [
                {
                  id: 999,
                  kind: 'lake',
                  isArea: true,
                  points: [
                    worldToLatLon(0, 0, origin),
                    worldToLatLon(400, 0, origin),
                    worldToLatLon(400, 400, origin),
                    worldToLatLon(0, 400, origin),
                  ],
                  source: 'osm',
                },
              ]
            : [],
          coastlines: opts.includeOsmWater
            ? [
                {
                  id: 1000,
                  points: [
                    worldToLatLon(-half, 0, origin),
                    worldToLatLon(half, 0, origin),
                  ],
                },
              ]
            : [],
          buildings: [],
          areas: [],
          agricultural: [],
          railways: [],
          woodland: [],
        },
        forest: {
          size: 8,
          density: new Uint8Array(64),
          species: new Uint8Array(64),
          heightScale: new Uint8Array(64),
          shrubDensity: new Uint8Array(64),
          coverage: 0,
        },
        naturalizeStats: {
          totalPixels: 256,
          artificialPixels: 0,
          agriculturalPixels: 0,
          cloudPixels: 0,
          shadowPixels: 0,
          osmMaskPixels: 0,
          heuristicMaskPixels: 0,
          maskedRatio: 0,
          biome: 'grass',
          naturalMedianLum: 100,
          fillMeanLum: 100,
        },
        regionalBiomeInfo: {
          biome: 'temperate',
          meanR: 90,
          meanG: 112,
          meanB: 72,
          meanSat: 0.35,
          meanLum: 100,
          greenFrac: 0.7,
          sandFrac: 0.05,
          aridity: 0.3,
          confidence: 1,
          source: 'latitude',
        },
        sources: { dem: 'network', imagery: 'network', osm: 'network' },
      });
    }
  }

  return {
    version: WORLD_BAKE_VERSION,
    cacheKey: 'test',
    center,
    zoom: 13,
    gridSize,
    origin,
    worldBounds,
    createdAt: 0,
    tiles,
    stats: {
      minElevationM: 0,
      maxElevationM: 50,
      waterRatio: 0,
      forestRatio: 0,
      osmTilesOk: tiles.length,
      osmTilesFallback: 0,
      demFallbackTiles: 0,
      imageryFallbackTiles: 0,
      totalFeatures: {
        roads: 0,
        water: opts.includeOsmWater ? tiles.length : 0,
        coastlines: opts.includeOsmWater ? tiles.length : 0,
        buildings: 0,
        areas: 0,
        agricultural: 0,
        railways: 0,
        woodland: 0,
      },
    },
  };
}

function pointInTriXZ(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number,
  cx: number,
  cz: number,
): boolean {
  const v0x = cx - ax;
  const v0z = cz - az;
  const v1x = bx - ax;
  const v1z = bz - az;
  const v2x = px - ax;
  const v2z = pz - az;
  const dot00 = v0x * v0x + v0z * v0z;
  const dot01 = v0x * v1x + v0z * v1z;
  const dot02 = v0x * v2x + v0z * v2z;
  const dot11 = v1x * v1x + v1z * v1z;
  const dot12 = v1x * v2x + v1z * v2z;
  const denom = dot00 * dot11 - dot01 * dot01;
  if (Math.abs(denom) < 1e-10) return false;
  const inv = 1 / denom;
  const u = (dot11 * dot02 - dot01 * dot12) * inv;
  const v = (dot00 * dot12 - dot01 * dot02) * inv;
  return u >= -1e-4 && v >= -1e-4 && u + v <= 1 + 1e-4;
}

function measureMeshCoverage(area: ResolvedWaterArea, mesh: ExactWaterMeshData, samplesPerAxis = 36): number {
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of area.outer) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.z < minZ) minZ = p.z;
    if (p.z > maxZ) maxZ = p.z;
  }

  let insideCount = 0;
  let coveredCount = 0;
  const triCount = mesh.idx.length / 3;

  for (let iz = 0; iz < samplesPerAxis; iz++) {
    const wz = minZ + ((iz + 0.5) / samplesPerAxis) * (maxZ - minZ);
    for (let ix = 0; ix < samplesPerAxis; ix++) {
      const wx = minX + ((ix + 0.5) / samplesPerAxis) * (maxX - minX);
      if (!pointInRingXZ(wx, wz, area.outer)) continue;
      if (area.inners.some((h) => pointInRingXZ(wx, wz, h))) continue;
      insideCount++;
      for (let t = 0; t < triCount; t++) {
        const i0 = mesh.idx[t * 3] * 3;
        const i1 = mesh.idx[t * 3 + 1] * 3;
        const i2 = mesh.idx[t * 3 + 2] * 3;
        if (
          pointInTriXZ(
            wx,
            wz,
            mesh.pos[i0],
            mesh.pos[i0 + 2],
            mesh.pos[i1],
            mesh.pos[i1 + 2],
            mesh.pos[i2],
            mesh.pos[i2 + 2],
          )
        ) {
          coveredCount++;
          break;
        }
      }
    }
  }

  return insideCount === 0 ? 1 : coveredCount / insideCount;
}

function makeOrganicLakeRing(radiusX: number, radiusZ: number, verts = 40): XZPt[] {
  const pts: XZPt[] = [];
  for (let i = 0; i < verts; i++) {
    const a = (i / verts) * Math.PI * 2;
    const wobble = 1 + 0.14 * Math.sin(a * 3) + 0.08 * Math.cos(a * 5);
    pts.push({ x: Math.cos(a) * radiusX * wobble, z: Math.sin(a) * radiusZ * wobble });
  }
  return pts;
}

describe('waterEditor Phase 2', () => {
  it.each([200, 800, 1500, 3000])(
    'covers at least 98% of a %dm wide lake including concave bay and island hole',
    (widthM) => {
      const r = widthM * 0.5;
      const outer = makeOrganicLakeRing(r, r * 0.78, 48);
      const hole = makeOrganicLakeRing(r * 0.18, r * 0.15, 16).reverse();
      const area: ResolvedWaterArea = {
        id: 1,
        kind: 'lake',
        waterY: 12,
        outer,
        inners: [hole],
      };

      const mesh = buildExactAreaMeshData(area);
      expect(mesh.idx.length).toBeGreaterThan(0);
      expect(measureMeshCoverage(area, mesh, 40)).toBeGreaterThanOrEqual(0.98);
      // Verify uniform world UV scale and zero flow on flat lakes
      expect(mesh.flow.every((f) => f === 0)).toBe(true);
      expect(mesh.uv[0]).toBeCloseTo(mesh.pos[0] * WATER_WORLD_UV_SCALE, 5);
      expect(mesh.uv[1]).toBeCloseTo(mesh.pos[2] * WATER_WORLD_UV_SCALE, 5);
    },
  );

  it('covers at least 98% of a concave U-shaped lake', () => {
    const outer: XZPt[] = [
      { x: -600, z: -500 },
      { x: -250, z: -500 },
      { x: -250, z: 100 },
      { x: 250, z: 100 },
      { x: 250, z: -500 },
      { x: 600, z: -500 },
      { x: 600, z: 500 },
      { x: -600, z: 500 },
    ];
    const area: ResolvedWaterArea = { id: 2, kind: 'lake', waterY: 5, outer, inners: [] };
    const mesh = buildExactAreaMeshData(area);
    expect(measureMeshCoverage(area, mesh, 36)).toBeGreaterThanOrEqual(0.98);
  });

  it('returns zero water bodies when manual doc is empty even with OSM & waterMask populated', () => {
    const world = makeSyntheticWorld({ fillWaterMask: 1, includeOsmWater: true });
    const resolved = resolveManualWorldWater(world, createEmptyWaterDoc(world), 1);
    expect(resolved.totalAreas).toBe(0);
    expect(resolved.totalRivers).toBe(0);
    expect(resolved.carveBodies).toHaveLength(0);
    expect(resolved.carveIndex).toBeNull();
  });

  it('sets lake level from lowest shoreline DEM percentile and sea level to 0 snapped to map edge', () => {
    const ring: XZPt[] = [
      { x: -100, z: -100 },
      { x: 100, z: -100 },
      { x: 100, z: 100 },
      { x: -100, z: 100 },
    ];
    // Shoreline rises linearly from 10m on west edge to 50m on east edge
    const level = computeLowShoreLakeLevel(ring, (wx) => 30 + wx * 0.2, 0.15, 0.15);
    expect(level).toBeLessThan(15);
    expect(level).toBeGreaterThan(9);

    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1000, heightFn: () => 18 });
    const doc = createEmptyWaterDoc(world);
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    doc.shapes = [
      {
        id: 'sea_1',
        tool: 'polygon',
        kind: 'sea',
        outer: [
          toLL(-960, -960), // within 90m of worldBounds.minX/minZ (-1000, -1000)
          toLL(0, -960),
          toLL(0, 960),
          toLL(-960, 960),
        ],
        holes: [],
      },
    ];
    const resolved = resolveManualWorldWater(world, doc, 1);
    const sea = resolved.tiles.flatMap((t) => t.areas)[0];
    expect(sea.waterY).toBe(0);
    expect(sea.outer.some((p) => p.x === world.worldBounds.minX)).toBe(true);
    expect(sea.outer.some((p) => p.z === world.worldBounds.minZ)).toBe(true);
  });

  it('keeps river elevation strictly non-increasing downstream and flips with reverseFlow', () => {
    const pts: XZPt[] = [
      { x: 0, z: 0 },
      { x: 100, z: 0 },
      { x: 200, z: 0 },
      { x: 300, z: 0 },
      { x: 400, z: 0 },
    ];
    // Terrain has a hump in the middle
    const sampleH = (wx: number) => (wx === 200 ? 40 : 30 - wx * 0.05);
    const ys = computeManualRiverProfile(pts, sampleH, undefined, 8);
    for (let i = 1; i < ys.length; i++) {
      expect(ys[i]).toBeLessThanOrEqual(ys[i - 1] + 1e-6);
    }
    expect(ys[ys.length - 1]).toBeCloseTo(8, 5);

    const world = makeSyntheticWorld({
      gridSize: 2,
      tileSizeM: 1000,
      heightFn: (wx) => 20 - wx * 0.01,
    });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const docFwd = createEmptyWaterDoc(world);
    docFwd.shapes = [
      { id: 'r1', tool: 'line', kind: 'river', points: [toLL(-500, 0), toLL(500, 0)], widthM: 20 },
    ];
    const docRev = createEmptyWaterDoc(world);
    docRev.shapes = [
      {
        id: 'r1',
        tool: 'line',
        kind: 'river',
        points: [toLL(-500, 0), toLL(500, 0)],
        widthM: 20,
        reverseFlow: true,
      },
    ];
    const rFwd = resolveManualWorldWater(world, docFwd, 1).tiles.flatMap((t) => t.rivers)[0];
    const rRev = resolveManualWorldWater(world, docRev, 1).tiles.flatMap((t) => t.rivers)[0];
    expect(rFwd.pts[0].x).toBeLessThan(rFwd.pts[rFwd.pts.length - 1].x);
    expect(rRev.pts[0].x).toBeGreaterThan(rRev.pts[rRev.pts.length - 1].x);
    for (let i = 1; i < rRev.ys.length; i++) {
      expect(rRev.ys[i]).toBeLessThanOrEqual(rRev.ys[i - 1] + 1e-6);
    }

    const rMesh = buildExactRiverMeshData(rFwd);
    expect(rMesh.flow.every((f) => f > 0)).toBe(true);
  });

  it('trims river at lake shoreline, matches lake waterY, and carves deeper center than edge', () => {
    const world = makeSyntheticWorld({
      gridSize: 2,
      tileSizeM: 1000,
      heightFn: (wx) => (wx < 0 ? 10 : 18),
    });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'lake_1',
        tool: 'polygon',
        kind: 'lake',
        outer: [toLL(-600, -300), toLL(0, -300), toLL(0, 300), toLL(-600, 300)],
        holes: [
          [toLL(-400, -100), toLL(-200, -100), toLL(-200, 100), toLL(-400, 100)],
        ],
      },
      {
        id: 'riv_1',
        tool: 'line',
        kind: 'river',
        points: [toLL(600, 0), toLL(-300, 0)], // intentionally extends inside lake
        widthM: 24,
      },
    ];
    const resolved = resolveManualWorldWater(world, doc, 1);
    const lake = resolved.tiles.flatMap((t) => t.areas)[0];
    const river = resolved.tiles.flatMap((t) => t.rivers)[0];

    // River trimmed right at x = 0 shoreline, zero overlap inside lake
    const mouth = river.pts[river.pts.length - 1];
    expect(mouth.x).toBeCloseTo(0, 0);
    expect(river.ys[river.ys.length - 1]).toBeCloseTo(lake.waterY, 5);

    // Carving: deeper in open water than near shore, never raises terrain, respects island hole
    const idx = resolved.carveIndex!;
    const cutNearShore = computeWaterCarveDeltaIndexed(-5, 250, 10, idx);
    const cutOpenWater = computeWaterCarveDeltaIndexed(-100, 200, 10, idx);
    const cutIsland = computeWaterCarveDeltaIndexed(-300, 0, 10, idx);
    expect(cutOpenWater).toBeGreaterThan(cutNearShore);
    expect(cutNearShore).toBeGreaterThanOrEqual(0);
    expect(cutIsland).toBe(0);
  });

  it('splits large water mesh buffers across batches without dropping a single triangle', () => {
    // 4 disjoint triangles = 12 verts
    const makeTris = (nTris: number): ExactWaterMeshData => {
      const verts = nTris * 3;
      const pos = new Float32Array(verts * 3);
      const uv = new Float32Array(verts * 2);
      const shore = new Float32Array(verts);
      const flow = new Float32Array(verts);
      const idx = new Uint32Array(verts);
      for (let i = 0; i < verts; i++) idx[i] = i;
      return { pos, uv, shore, flow, idx };
    };

    const big = makeTris(10); // 30 verts
    const small = makeTris(2); // 6 verts
    const batches = splitWaterBuffersIntoBatches([big, small], 12); // max 4 tris per batch
    expect(batches.length).toBeGreaterThan(2);
    const totalTris = batches.reduce((acc, b) => acc + b.idx.length / 3, 0);
    expect(totalTris).toBe(12);
    for (const b of batches) {
      expect(b.pos.length / 3).toBeLessThanOrEqual(12);
    }
  });

  it('keeps >=98% of a manual lake and sea ABOVE final carved terrain even on steep sloped and bumpy ground', () => {
    // Ground slopes up from 5m to 50m with a huge 25m mound right inside the water
    const heightFn = (wx: number, wz: number) =>
      10 + (wx + 1000) * 0.015 + 25 * Math.exp(-((wx + 250) ** 2 + (wz - 50) ** 2) / (180 * 180));
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'lake_steep',
        tool: 'polygon',
        kind: 'lake',
        outer: [toLL(-550, -300), toLL(50, -300), toLL(50, 300), toLL(-550, 300)],
        holes: [],
      },
      {
        id: 'sea_bump',
        tool: 'polygon',
        kind: 'sea',
        outer: [toLL(-1200, -1100), toLL(-700, -1100), toLL(-700, -600), toLL(-1200, -600)],
        holes: [],
      },
    ];

    const resolved = resolveManualWorldWater(world, doc, 1);
    const idx = resolved.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);

    for (const area of resolved.tiles.flatMap((t) => t.areas)) {
      let minX = Infinity;
      let maxX = -Infinity;
      let minZ = Infinity;
      let maxZ = -Infinity;
      for (const p of area.outer) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.z < minZ) minZ = p.z;
        if (p.z > maxZ) maxZ = p.z;
      }
      let inside = 0;
      let above = 0;
      for (let iz = 0; iz < 32; iz++) {
        const wz = minZ + ((iz + 0.5) / 32) * (maxZ - minZ);
        for (let ix = 0; ix < 32; ix++) {
          const wx = minX + ((ix + 0.5) / 32) * (maxX - minX);
          if (!pointInRingXZ(wx, wz, area.outer)) continue;
          inside++;
          const baseH = sampleWorldHeight(world, wx, wz, 1)!;
          const finalH = sampleWorldHeight(world, wx, wz, 1, carveFn)!;
          expect(finalH).toBeLessThanOrEqual(baseH + 1e-6); // never raises terrain
          if (evalAreaSurfaceY(area, wx, wz) > finalH) above++;
        }
      }
      expect(inside).toBeGreaterThan(200);
      expect(above / inside).toBeGreaterThanOrEqual(0.98);
    }
  });

  it('slopes wide_river downstream, flips with reverseFlow, and keeps >=98% above carved bumpy terrain', () => {
    // Sloped valley from west (45m) to east (10m) with a 20m bump crossing the middle
    const heightFn = (wx: number, wz: number) =>
      27.5 - wx * 0.025 + Math.abs(wz) * 0.04 + 20 * Math.exp(-((wx + 50) ** 2) / (120 * 120));
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const outer = [
      toLL(-700, -110),
      toLL(700, -110),
      toLL(700, 110),
      toLL(-700, 110),
    ];

    const docFwd = createEmptyWaterDoc(world);
    docFwd.shapes = [{ id: 'wr', tool: 'polygon', kind: 'wide_river', outer, holes: [] }];
    const docRev = createEmptyWaterDoc(world);
    docRev.shapes = [
      { id: 'wr', tool: 'polygon', kind: 'wide_river', outer, holes: [], reverseFlow: true },
    ];

    const resFwd = resolveManualWorldWater(world, docFwd, 1);
    const wr = resFwd.tiles.flatMap((t) => t.areas)[0];
    expect(wr.slopeProfile).toBeDefined();
    const sp = wr.slopeProfile!;
    // Must strictly fall (never rise) downstream along the valley
    expect(sp.ys[0]).toBeGreaterThan(sp.ys[sp.ys.length - 1] + 5);
    for (let i = 1; i < sp.ys.length; i++) {
      expect(sp.ys[i]).toBeLessThanOrEqual(sp.ys[i - 1] + 1e-6);
    }

    // Mesh carries flow > 0 and slopes down the valley
    const mesh = buildExactAreaMeshData(wr);
    expect(mesh.flow.every((f) => f > 0)).toBe(true);
    expect(mesh.idx.length).toBeGreaterThan(0);

    // Flipping direction reverses flow axis direction
    const resRev = resolveManualWorldWater(world, docRev, 1);
    const wrRev = resRev.tiles.flatMap((t) => t.areas)[0];
    expect(wrRev.slopeProfile!.dirX * sp.dirX + wrRev.slopeProfile!.dirZ * sp.dirZ).toBeLessThan(-0.99);

    // >= 98% of interior wide_river points must sit above FINAL carved terrain
    const idx = resFwd.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);
    let inside = 0;
    let above = 0;
    for (let iz = 0; iz < 20; iz++) {
      const wz = -105 + ((iz + 0.5) / 20) * 210;
      for (let ix = 0; ix < 40; ix++) {
        const wx = -690 + ((ix + 0.5) / 40) * 1380;
        if (!pointInRingXZ(wx, wz, wr.outer)) continue;
        inside++;
        const finalH = sampleWorldHeight(world, wx, wz, 1, carveFn)!;
        if (evalAreaSurfaceY(wr, wx, wz) > finalH) above++;
      }
    }
    expect(inside).toBeGreaterThan(400);
    expect(above / inside).toBeGreaterThanOrEqual(0.98);
  });

  it('keeps >=98% of a line river above FINAL carved terrain across a steep DEM bump', () => {
    // Sloping terrain with a sharp 25m ridge bump right across the river channel
    const heightFn = (wx: number, wz: number) =>
      25 - wx * 0.015 + 25 * Math.exp(-((wx) ** 2 + wz ** 2) / (110 * 110));
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'riv_bump',
        tool: 'line',
        kind: 'river',
        points: [toLL(-700, 0), toLL(0, 0), toLL(700, 0)],
        widthM: 18,
      },
    ];

    const resolved = resolveManualWorldWater(world, doc, 1);
    const river = resolved.tiles.flatMap((t) => t.rivers)[0];
    const idx = resolved.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);

    let total = 0;
    let above = 0;
    for (let i = 0; i < river.pts.length; i++) {
      const p = river.pts[i];
      const wy = river.ys[i];
      for (const frac of [-0.9, -0.45, 0, 0.45, 0.9]) {
        const finalH = sampleWorldHeight(world, p.x, p.z + frac * river.halfWidthM, 1, carveFn)!;
        total++;
        if (wy > finalH) above++;
      }
    }
    expect(total).toBeGreaterThan(100);
    expect(above / total).toBeGreaterThanOrEqual(0.98);
    expect(BEACH_TEX_SIZE).toBeGreaterThanOrEqual(256);
  });

  it('raises low ground into real shoreline banks so no lake, river, or island edge hangs above terrain', () => {
    // Low plain at 2m sloping up to 14m; lake water sits around ~6-8m if low-shore biased,
    // so force a sea at 0m over -4m terrain AND a lake over mixed low/high terrain with an island.
    const heightFn = (wx: number, wz: number) =>
      wx < -400 ? -4 : 10 + (wx * 0.008) - Math.abs(wz) * 0.012;
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'sea_low',
        tool: 'polygon',
        kind: 'sea',
        outer: [toLL(-1200, -500), toLL(-500, -500), toLL(-500, 500), toLL(-1200, 500)],
        holes: [],
      },
      {
        id: 'lake_mix',
        tool: 'polygon',
        kind: 'lake',
        outer: [toLL(-200, -300), toLL(400, -300), toLL(400, 300), toLL(-200, 300)],
        holes: [
          [toLL(50, -60), toLL(150, -60), toLL(150, 60), toLL(50, 60)],
        ],
      },
    ];

    const resolved = resolveManualWorldWater(world, doc, 1);
    const idx = resolved.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);

    const sea = resolved.tiles.flatMap((t) => t.areas).find((a) => a.kind === 'sea')!;
    const lake = resolved.tiles.flatMap((t) => t.areas).find((a) => a.kind === 'lake')!;

    // Inland sea ground far below sea level (-4 m) is raised AT MOST 0.5 m (never builds a dike!)
    const inlandBankH = sampleWorldHeight(world, -492, 0, 1, carveFn)!;
    expect(inlandBankH).toBeLessThanOrEqual(-4 + 0.501);
    expect(inlandBankH).toBeGreaterThanOrEqual(-4);
    // World-border sea edge (x = -1198) stays OPEN (no artificial dike wall above 0m!)
    const borderSeaH = sampleWorldHeight(world, -1198, 0, 1, carveFn)!;
    expect(borderSeaH).toBeLessThan(0);

    // Every lake outer edge vertex & island center sits strictly >= lake.waterY (no hanging edge, no drowned island!)
    for (const p of lake.outer) {
      const h = sampleWorldHeight(world, p.x, p.z, 1, carveFn)!;
      expect(h).toBeGreaterThanOrEqual(lake.waterY);
    }
    const islandCenterH = sampleWorldHeight(world, 100, 0, 1, carveFn)!;
    expect(islandCenterH).toBeGreaterThan(lake.waterY);
  });

  it('never pushes a river far above the valley floor and embeds every river mesh edge inside a bank', () => {
    const heightFn = (wx: number, wz: number) =>
      12 - wx * 0.005 - 6 * Math.exp(-((wx + 100) ** 2) / (150 * 150)) + Math.abs(wz) * 0.004;
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });

    // Direct profile check: even if endAnchorY is accidentally 25m higher than the valley floor,
    // computeManualRiverProfile must NEVER lift the whole river sky-high.
    const pts = [
      { x: -400, z: 0 },
      { x: -200, z: 0 },
      { x: 0, z: 0 },
      { x: 200, z: 0 },
      { x: 400, z: 0 },
    ];
    const sampleH = (wx: number, wz: number) => sampleWorldHeight(world, wx, wz, 1);
    const ys = computeManualRiverProfile(pts, sampleH, undefined, 40);
    for (let i = 0; i < pts.length; i++) {
      const ground = sampleH(pts[i].x, pts[i].z)!;
      expect(ys[i]).toBeLessThanOrEqual(ground + 2.01);
      if (i > 0) expect(ys[i]).toBeLessThanOrEqual(ys[i - 1] + 1e-6);
    }

    // Full manual river over low valley dip: every rendered left/right bank edge vertex sits inside ground
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'riv_dip',
        tool: 'line',
        kind: 'river',
        points: [toLL(-600, 0), toLL(600, 0)],
        widthM: 20,
      },
    ];
    const resolved = resolveManualWorldWater(world, doc, 1);
    const river = resolved.tiles.flatMap((t) => t.rivers)[0];
    const idx = resolved.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);
    const rMesh = buildExactRiverMeshData(river);
    const vertCount = rMesh.pos.length / 3;
    let edgeChecked = 0;
    for (let i = 0; i < vertCount; i++) {
      if (i % 3 === 1) continue; // skip centerline vertex
      const vx = rMesh.pos[i * 3];
      const vy = rMesh.pos[i * 3 + 1];
      const vz = rMesh.pos[i * 3 + 2];
      const finalH = sampleWorldHeight(world, vx, vz, 1, carveFn)!;
      expect(finalH).toBeGreaterThanOrEqual(vy);
      edgeChecked++;
    }
    expect(edgeChecked).toBeGreaterThan(20);
  });

  it('smooths rivers and polygons with centripetal Catmull-Rom at ~4-6m spacing and prevents tight-bend pinching', () => {
    const rawRiver: XZPt[] = [
      { x: 0, z: 0 },
      { x: 80, z: 0 },
      { x: 80, z: 80 }, // sharp 90-degree bend
      { x: 160, z: 80 },
    ];
    const smoothed = smoothOpenCatmullRom(rawRiver, 5);
    expect(smoothed.length).toBeGreaterThan(35);
    for (let i = 1; i < smoothed.length; i++) {
      const step = Math.hypot(smoothed[i].x - smoothed[i - 1].x, smoothed[i].z - smoothed[i - 1].z);
      expect(step).toBeGreaterThan(1.5);
      expect(step).toBeLessThanOrEqual(6.2);
    }

    const rawPoly: XZPt[] = [
      { x: -60, z: -60 },
      { x: 60, z: -60 },
      { x: 60, z: 60 },
      { x: -60, z: 60 },
    ];
    const smoothRing = smoothClosedCatmullRom(rawPoly, 5);
    expect(smoothRing.length).toBeGreaterThan(75);
    for (let i = 0; i < smoothRing.length; i++) {
      const a = smoothRing[i];
      const b = smoothRing[(i + 1) % smoothRing.length];
      const step = Math.hypot(b.x - a.x, b.z - a.z);
      expect(step).toBeLessThanOrEqual(6.2);
    }

    // Tight bend river ribbon: zero inverted (negative Y-normal) triangles
    const mesh = buildExactRiverMeshData({
      id: 77,
      kind: 'river',
      pts: smoothed,
      ys: smoothed.map((_, i) => 10 - i * 0.05),
      halfWidthM: 22, // wider than bend turn radius to stress anti-pinch clamp!
      depthM: 2.5,
    });
    for (let t = 0; t < mesh.idx.length; t += 3) {
      const i0 = mesh.idx[t] * 3;
      const i1 = mesh.idx[t + 1] * 3;
      const i2 = mesh.idx[t + 2] * 3;
      const e1x = mesh.pos[i1] - mesh.pos[i0];
      const e1z = mesh.pos[i1 + 2] - mesh.pos[i0 + 2];
      const e2x = mesh.pos[i2] - mesh.pos[i0];
      const e2z = mesh.pos[i2 + 2] - mesh.pos[i0 + 2];
      // Signed XZ triangle area (cross Y component) must never invert
      const areaY = e1z * e2x - e1x * e2z;
      expect(areaY).toBeGreaterThan(-1e-4);
    }
  });

  it('carves river centres >=2m deep for swimming and lakes/seas deeper on FINAL carved terrain', () => {
    const heightFn = (wx: number, wz: number) =>
      20 - wx * 0.01 + 12 * Math.exp(-((wx - 50) ** 2 + wz ** 2) / (90 * 90));
    const world = makeSyntheticWorld({ gridSize: 2, tileSizeM: 1200, heightFn });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'riv_swim',
        tool: 'line',
        kind: 'river',
        points: [toLL(-500, 0), toLL(0, 40), toLL(500, -20)],
        widthM: 18,
      },
      {
        id: 'lake_swim',
        tool: 'polygon',
        kind: 'lake',
        outer: [toLL(-350, 250), toLL(150, 250), toLL(150, 700), toLL(-350, 700)],
        holes: [],
      },
      {
        id: 'sea_swim',
        tool: 'polygon',
        kind: 'sea',
        outer: [toLL(-1200, -1100), toLL(-600, -1100), toLL(-600, -500), toLL(-1200, -500)],
        holes: [],
      },
    ];

    const resolved = resolveManualWorldWater(world, doc, 1);
    const idx = resolved.carveIndex!;
    const carveFn = (wx: number, wz: number, baseH: number) =>
      computeWaterCarveDeltaIndexed(wx, wz, baseH, idx);

    // Every interior station of the river must be >= 2.0 m deep at the centreline
    const river = resolved.tiles.flatMap((t) => t.rivers)[0];
    for (let i = 2; i < river.pts.length - 2; i++) {
      const p = river.pts[i];
      const finalH = sampleWorldHeight(world, p.x, p.z, 1, carveFn)!;
      const depth = river.ys[i] - finalH;
      expect(depth).toBeGreaterThanOrEqual(2.0);
    }

    // Center of lake and sea must be deep enough to dive deeply
    const lake = resolved.tiles.flatMap((t) => t.areas).find((a) => a.kind === 'lake')!;
    const lakeCenterH = sampleWorldHeight(world, -100, 475, 1, carveFn)!;
    expect(lake.waterY - lakeCenterH).toBeGreaterThanOrEqual(4.0);

    const sea = resolved.tiles.flatMap((t) => t.areas).find((a) => a.kind === 'sea')!;
    const seaCenterH = sampleWorldHeight(world, -900, -800, 1, carveFn)!;
    expect(sea.waterY - seaCenterH).toBeGreaterThanOrEqual(8.0);
  });

  it('invalidates old cached worlds via WORLD_BAKE_VERSION and skips painting OSM water in manualMode', () => {
    expect(WORLD_BAKE_VERSION).toBeGreaterThanOrEqual(5);

    const world = makeSyntheticWorld({ fillWaterMask: 1, includeOsmWater: true });
    for (const t of world.tiles) {
      const d = t.imagery.naturalized.data;
      for (let i = 0; i < d.length; i += 4) {
        d[i] = 92;
        d[i + 1] = 118;
        d[i + 2] = 64;
        d[i + 3] = 255;
      }
    }
    polishWorldWaterAndCoastlines(world, { manualWaterMode: true });
    for (const t of world.tiles) {
      expect(t.waterMask.data.every((v) => v === 0)).toBe(true);
      // Imagery RGB pixels must remain completely untouched (zero painted blue/beach lines)
      expect(t.imagery.naturalized.data[0]).toBe(92);
      expect(t.imagery.naturalized.data[1]).toBe(118);
      expect(t.imagery.naturalized.data[2]).toBe(64);
    }
    expect(world.stats.waterRatio).toBe(0);
  });
});
