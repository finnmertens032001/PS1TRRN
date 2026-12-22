import { describe, expect, it } from 'vitest';
import { createWorldOrigin, worldToLatLon } from '../core/geo';
import {
  beachWidthNoiseFactor,
  computeWaterCarveDeltaIndexed,
  evalAreaSurfaceY,
  evalWaterFieldAt,
  MANUAL_MAX_RAISE_M,
  pointInRingXZ,
} from '../terrain/waterModel';
import {
  buildExactAreaMeshData,
  buildExactRiverMeshData,
  computeLowShoreLakeLevel,
  detectSelfIntersections,
  relaxTightRiverBends,
  resolveManualWorldWater,
} from '../waterEditor/manualResolver';
import { parseWaterDocJson } from '../waterEditor/storage';
import {
  createEmptyWaterDoc,
  type ManualLineWaterKind,
  type ManualPolygonWaterKind,
} from '../waterEditor/types';
import type { TileData, WorldData } from '../worldBake/types';
import { buildCellGeometry } from '../worldCells/cellMesh';
import { sampleWorldHeight, sliceWorldIntoCells } from '../worldCells/cellSlicer';

function makeWorld(heightFn: (wx: number, wz: number) => number, tileSizeM = 1000): WorldData {
  const gridSize = 2;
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
  const tiles: TileData[] = [];
  let gMin = Infinity;
  let gMax = -Infinity;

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
      if (minM < gMin) gMin = minM;
      if (maxM > gMax) gMax = maxM;
      tiles.push({
        key: `${gx},${gy}`,
        gridX: gx,
        gridY: gy,
        coord: { z: 13, x: gx, y: gy },
        bounds: { south: 46.9, north: 47.1, west: -122.1, east: -121.9 },
        heightmap: { width: hSize, height: hSize, heights, minM, maxM, isFallback: false },
        imagery: {
          width: 8,
          height: 8,
          naturalized: { width: 8, height: 8, data: new Uint8ClampedArray(8 * 8 * 4) },
          isFallback: false,
        },
        biomeMap: {
          width: 8,
          height: 8,
          mask: new Uint8Array(64),
          primaryBiome: 'grass',
          regionalBiome: 'temperate',
        },
        waterMask: { width: 8, height: 8, data: new Uint8Array(64) },
        features: {
          source: 'network',
          roads: [],
          water: [],
          coastlines: [],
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
          totalPixels: 64,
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
    version: 5,
    cacheKey: 'audit',
    center,
    zoom: 13,
    gridSize,
    origin,
    worldBounds,
    createdAt: 0,
    tiles,
    stats: {
      minElevationM: gMin,
      maxElevationM: gMax,
      waterRatio: 0,
      forestRatio: 0,
      osmTilesOk: tiles.length,
      osmTilesFallback: 0,
      demFallbackTiles: 0,
      imageryFallbackTiles: 0,
      totalFeatures: {
        roads: 0,
        water: 0,
        coastlines: 0,
        buildings: 0,
        areas: 0,
        agricultural: 0,
        railways: 0,
        woodland: 0,
      },
    },
  };
}

/** Exact barycentric triangle height on the ACTUAL cell BufferGeometry grid (matches buildCellGeometry winding). */
function sampleCellMeshTriangleY(
  geo: ReturnType<typeof buildCellGeometry>,
  cellMinX: number,
  cellMinZ: number,
  cellSizeM: number,
  segs: number,
  wx: number,
  wz: number,
): number | null {
  if (wx < cellMinX || wx > cellMinX + cellSizeM || wz < cellMinZ || wz > cellMinZ + cellSizeM) {
    return null;
  }
  const pos = geo.getAttribute('position');
  const rowVerts = segs + 1;
  const gx = Math.min(segs - 1e-6, Math.max(0, ((wx - cellMinX) / cellSizeM) * segs));
  const gz = Math.min(segs - 1e-6, Math.max(0, ((wz - cellMinZ) / cellSizeM) * segs));
  const ix = Math.floor(gx);
  const iz = Math.floor(gz);
  const fx = gx - ix;
  const fz = gz - iz;
  const a = iz * rowVerts + ix;
  const b = a + 1;
  const c = a + rowVerts;
  const d = c + 1;
  const yA = pos.getY(a);
  const yB = pos.getY(b);
  const yC = pos.getY(c);
  const yD = pos.getY(d);
  // Matches buildCellGeometry triangles: (a, c, b) and (b, c, d)
  if (fx + fz <= 1) {
    return yA + (yB - yA) * fx + (yC - yA) * fz;
  }
  return yD + (yC - yD) * (1 - fx) + (yB - yD) * (1 - fz);
}

describe('Water System Comprehensive Audit (A–F)', () => {
  it('A) hi-res cells keep local uv [0,1] and separate uvTile matching parent tile on every LOD', () => {
    const world = makeWorld((x, z) => 20 + Math.sin(x * 0.01) * 3 + Math.cos(z * 0.01) * 2);
    const grid = sliceWorldIntoCells(world, 250);
    const cell = grid.cells[Math.floor(grid.cells.length / 2)];
    for (const segs of [16, 32, 48, 64]) {
      const geo = buildCellGeometry(world, cell, segs, 1, true);
      const uv = geo.getAttribute('uv');
      const uvTile = geo.getAttribute('uvTile');
      expect(uvTile).toBeDefined();

      // Local corner (0,0) = north-west => uv=(0,1), uvTile=(u0, 1 - v0)
      expect(uv.getX(0)).toBeCloseTo(0, 5);
      expect(uv.getY(0)).toBeCloseTo(1, 5);
      expect(uvTile.getX(0)).toBeCloseTo(cell.u0, 5);
      expect(uvTile.getY(0)).toBeCloseTo(1 - cell.v0, 5);

      // Opposite corner (segs, segs) = south-east => uv=(1,0), uvTile=(u1, 1 - v1)
      const se = segs * (segs + 1) + segs;
      expect(uv.getX(se)).toBeCloseTo(1, 5);
      expect(uv.getY(se)).toBeCloseTo(0, 5);
      expect(uvTile.getX(se)).toBeCloseTo(cell.u1, 5);
      expect(uvTile.getY(se)).toBeCloseTo(1 - cell.v1, 5);
      geo.dispose();
    }
  });

  it('B) sets levels from lowest ground minus 0.5m, caps raises <=0.5m, and never lifts rivers to meet lakes', () => {
    const world = makeWorld((x, z) => {
      // High plateau lake site on the west (~25 m), lower valley river site on the east (~10 m)
      const plateau = x < -40 ? 25 : 10;
      return plateau + Math.sin(z * 0.02) * 1.5;
    });
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'high_lake',
        tool: 'polygon',
        kind: 'lake',
        outer: [toLL(-260, -140), toLL(-60, -140), toLL(-60, 140), toLL(-260, 140)],
        holes: [],
      },
      {
        id: 'low_river',
        tool: 'line',
        kind: 'river',
        widthM: 18,
        points: [toLL(-70, 0), toLL(220, 0)],
      },
    ];

    // Check low-shore helper directly
    const lakeMinY = computeLowShoreLakeLevel(
      [
        { x: -260, z: -140 },
        { x: -60, z: -140 },
        { x: -60, z: 140 },
        { x: -260, z: 140 },
      ],
      (wx, wz) => sampleWorldHeight(world, wx, wz, 1),
    );
    expect(lakeMinY).toBeLessThanOrEqual(25 - 1.5 - 0.5 + 0.05);

    const res = resolveManualWorldWater(world, doc, 1);
    const lake = res.tiles.flatMap((t) => t.areas)[0]!;
    const river = res.tiles.flatMap((t) => t.rivers)[0]!;
    const idx = res.carveIndex!;

    // River must NOT be lifted to the 25 m plateau lake! The river stays <= local ground - 0.5 m
    // and the HIGHER lake is lowered down to meet the river start (never lift the river!).
    const riverStartGround = sampleWorldHeight(world, river.pts[0].x, river.pts[0].z, 1)!;
    expect(river.ys[0]).toBeLessThanOrEqual(riverStartGround - 0.45);
    expect(river.ys[river.ys.length - 1]).toBeLessThan(12);
    expect(lake.waterY).toBeLessThan(20);
    expect(lake.waterY).toBeLessThanOrEqual(river.ys[0] + 0.02);

    // Every river station monotonically non-increasing
    for (let i = 1; i < river.ys.length; i++) {
      expect(river.ys[i]).toBeLessThanOrEqual(river.ys[i - 1] + 1e-6);
    }

    // Strict raise cap <= MANUAL_MAX_RAISE_M (0.5 m) everywhere
    for (let x = -350; x <= 350; x += 25) {
      for (let z = -220; z <= 220; z += 25) {
        const base = sampleWorldHeight(world, x, z, 1)!;
        const delta = computeWaterCarveDeltaIndexed(x, z, base, idx);
        const raise = -delta;
        expect(raise).toBeLessThanOrEqual(MANUAL_MAX_RAISE_M + 1e-4);
      }
    }

    // Deep cut warning emitted because lake was lowered > 8 m below plateau
    expect(res.warnings?.some((w) => w.code === 'deep_cut')).toBe(true);
  });

  it('B) lowers the higher river at a confluence and never lifts the lower one', () => {
    const world = makeWorld((x, z) => 20 - x * 0.01 + (z > 0 ? 4 : 0));
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      { id: 'main', tool: 'line', kind: 'river', widthM: 18, points: [toLL(-200, -10), toLL(200, -10)] },
      { id: 'trib', tool: 'line', kind: 'stream', widthM: 8, points: [toLL(0, 180), toLL(0, -10)] },
    ];
    const res = resolveManualWorldWater(world, doc, 1);
    const rivers = res.tiles.flatMap((t) => t.rivers);
    expect(rivers).toHaveLength(2);
    const main = rivers.find((r) => r.halfWidthM > 6)!;
    const trib = rivers.find((r) => r.halfWidthM <= 6)!;
    const midMain = main.ys[Math.floor(main.ys.length / 2)];
    const endTrib = trib.ys[trib.ys.length - 1];
    // At confluence, tributary meets mainstem height without lifting mainstem above valley floor
    expect(endTrib).toBeLessThanOrEqual(midMain + 0.05);
    expect(midMain).toBeLessThan(sampleWorldHeight(world, 0, -10, 1)!);
  });

  it('B/D) warns on high inland sea/ocean and self-intersecting polygon without crashing', () => {
    const world = makeWorld(() => 120);
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      {
        id: 'inland_sea',
        tool: 'polygon',
        kind: 'sea',
        outer: [toLL(-200, -150), toLL(200, -150), toLL(200, 150), toLL(-200, 150)],
        holes: [],
      },
      {
        id: 'bowtie',
        tool: 'polygon',
        kind: 'pond',
        outer: [toLL(300, -60), toLL(420, 60), toLL(420, -60), toLL(300, 60)],
        holes: [],
      },
    ];
    const res = resolveManualWorldWater(world, doc, 1);
    expect(res.warnings?.some((w) => w.code === 'high_inland_sea')).toBe(true);
    expect(res.warnings?.some((w) => w.code === 'self_intersection')).toBe(true);
    expect(
      detectSelfIntersections(
        [
          { x: 0, z: 0 },
          { x: 100, z: 100 },
          { x: 100, z: 0 },
          { x: 0, z: 100 },
        ],
        true,
      ),
    ).toBe(true);
    // Mesh builder does not crash or emit NaNs
    for (const a of res.tiles.flatMap((t) => t.areas)) {
      const m = buildExactAreaMeshData(a);
      for (let i = 0; i < m.pos.length; i++) expect(Number.isFinite(m.pos[i])).toBe(true);
    }
  });

  it('C) final cell mesh triangles stay below water across all 8 water types on flat, sloped, bumpy & steep terrain at relief 1.0 and 1.6', () => {
    const terrains: Array<[string, (x: number, z: number) => number]> = [
      ['flat', () => 12],
      ['sloped', (x, z) => 15 + x * 0.04 + z * 0.02],
      ['bumpy', (x, z) => 18 + Math.sin(x * 0.05) * 3.5 + Math.cos(z * 0.06) * 2.8],
      ['steep', (x) => 10 + Math.abs(x) * 0.09],
    ];
    const polyKinds: ManualPolygonWaterKind[] = ['lake', 'pond', 'sea', 'ocean', 'wide_river'];
    const lineKinds: ManualLineWaterKind[] = ['river', 'canal', 'stream'];

    for (const relief of [1.0, 1.6]) {
      for (const [, hFn] of terrains) {
        const world = makeWorld(hFn, 1000);
        const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
        const grid = sliceWorldIntoCells(world, 250);

        for (const kind of polyKinds) {
          const doc = createEmptyWaterDoc(world);
          doc.shapes = [
            {
              id: `p_${kind}`,
              tool: 'polygon',
              kind,
              outer: [toLL(-90, -70), toLL(90, -70), toLL(90, 70), toLL(-90, 70)],
              holes: [],
            },
          ];
          const res = resolveManualWorldWater(world, doc, relief);
          const idx = res.carveIndex!;
          const area = res.tiles.flatMap((t) => t.areas)[0]!;
          const carveFn = (wx: number, wz: number, bh: number) =>
            computeWaterCarveDeltaIndexed(wx, wz, bh, idx);

          const cell = grid.cells.find((c) => c.minX <= 0 && c.maxX >= 0 && c.minZ <= 0 && c.maxZ >= 0)!;
          const segs = 48;
          const geo = buildCellGeometry(world, cell, segs, relief, false, 18, 280, carveFn);

          let inside = 0;
          let belowWater = 0;
          for (let wx = -75; wx <= 75; wx += 15) {
            for (let wz = -55; wz <= 55; wz += 15) {
              if (!pointInRingXZ(wx, wz, area.outer)) continue;
              const triY = sampleCellMeshTriangleY(geo, cell.minX, cell.minZ, cell.sizeM, segs, wx, wz);
              if (triY === null) continue;
              inside++;
              if (triY < evalAreaSurfaceY(area, wx, wz) - 0.05) belowWater++;
            }
          }
          expect(inside).toBeGreaterThan(0);
          expect(belowWater / inside).toBeGreaterThanOrEqual(0.98);
          geo.dispose();
        }

        for (const kind of lineKinds) {
          const widthM = kind === 'stream' ? 6 : kind === 'canal' ? 12 : 18;
          const doc = createEmptyWaterDoc(world);
          doc.shapes = [
            {
              id: `l_${kind}`,
              tool: 'line',
              kind,
              widthM,
              points: [toLL(-120, -20), toLL(120, 20)],
            },
          ];
          const res = resolveManualWorldWater(world, doc, relief);
          const idx = res.carveIndex!;
          const river = res.tiles.flatMap((t) => t.rivers)[0]!;
          const carveFn = (wx: number, wz: number, bh: number) =>
            computeWaterCarveDeltaIndexed(wx, wz, bh, idx);

          const segs = 64;
          const cell = grid.cells.find((c) => c.minX <= 0 && c.maxX >= 0 && c.minZ <= 0 && c.maxZ >= 0)!;
          const geo = buildCellGeometry(world, cell, segs, relief, false, 18, 280, carveFn);

          let samples = 0;
          let belowWater = 0;
          for (let i = 2; i < river.pts.length - 2; i++) {
            const p = river.pts[i];
            const triY = sampleCellMeshTriangleY(geo, cell.minX, cell.minZ, cell.sizeM, segs, p.x, p.z);
            if (triY === null) continue;
            samples++;
            if (triY < river.ys[i] - 0.25) belowWater++;
          }
          expect(samples).toBeGreaterThan(0);
          expect(belowWater / samples).toBeGreaterThanOrEqual(0.98);
          geo.dispose();
        }
      }
    }
  });

  it('C/D) relaxes tight bends (radius < width) with zero inverted ribbon triangles and flows downstream', () => {
    const raw = [
      { x: -120, z: 0 },
      { x: 0, z: 0 },
      { x: 6, z: 24 },
      { x: -10, z: 28 },
      { x: 120, z: 30 },
    ];
    const relaxed = relaxTightRiverBends(raw, 28, 12);
    expect(relaxed[0]).toEqual(raw[0]);
    expect(relaxed[relaxed.length - 1]).toEqual(raw[raw.length - 1]);

    const mesh = buildExactRiverMeshData({
      id: 42,
      kind: 'river',
      pts: relaxed,
      ys: relaxed.map((_, i) => 10 - i * 0.1),
      halfWidthM: 14,
      depthM: 2.5,
    });
    // Every triangle normal faces upward (+Y) — zero folded/inverted triangles
    for (let i = 0; i < mesh.idx.length; i += 3) {
      const i0 = mesh.idx[i];
      const i1 = mesh.idx[i + 1];
      const i2 = mesh.idx[i + 2];
      const ax = mesh.pos[i1 * 3] - mesh.pos[i0 * 3];
      const az = mesh.pos[i1 * 3 + 2] - mesh.pos[i0 * 3 + 2];
      const bx = mesh.pos[i2 * 3] - mesh.pos[i0 * 3];
      const bz = mesh.pos[i2 * 3 + 2] - mesh.pos[i0 * 3 + 2];
      const ny = az * bx - ax * bz;
      expect(ny).toBeGreaterThan(0);
    }
    // UV v coordinate strictly increases downstream (matching -uWaterTime * flow scrolling)
    for (let row = 1; row < relaxed.length; row++) {
      expect(mesh.uv[(row * 3 + 1) * 2 + 1]).toBeGreaterThan(mesh.uv[((row - 1) * 3 + 1) * 2 + 1]);
    }
  });

  it('C/E/F) varies beach width naturally, detects narrow streams in shared field, and loads legacy v1 JSON', () => {
    const factors = new Set<number>();
    for (let x = 0; x < 300; x += 35) factors.add(Number(beachWidthNoiseFactor(x, x * 0.7).toFixed(2)));
    expect(factors.size).toBeGreaterThan(4);

    const world = makeWorld(() => 10);
    const toLL = (x: number, z: number) => worldToLatLon(x, z, world.origin);
    const doc = createEmptyWaterDoc(world);
    doc.shapes = [
      { id: 'tiny_stream', tool: 'line', kind: 'stream', widthM: 3, points: [toLL(-50, 0), toLL(50, 0)] },
    ];
    const res = resolveManualWorldWater(world, doc, 1);
    const f = evalWaterFieldAt(0, 0.5, res.carveIndex!, 20);
    expect(f).not.toBeNull();
    expect(f!.signedDistM).toBeLessThan(0);

    // Legacy v1 JSON (minimal fields) still loads cleanly
    const legacyJson = JSON.stringify({
      version: 1,
      locationKey: '47.0000,-122.0000|g2|z13',
      center: { lat: 47, lon: -122 },
      gridSize: 2,
      zoom: 13,
      shapes: [
        {
          id: 'old_lake',
          tool: 'polygon',
          kind: 'lake',
          outer: [toLL(-100, -100), toLL(100, -100), toLL(100, 100), toLL(-100, 100)],
          holes: [],
        },
      ],
    });
    const parsed = parseWaterDocJson(legacyJson);
    expect('doc' in parsed).toBe(true);
    if ('doc' in parsed) expect(parsed.doc.shapes).toHaveLength(1);
  });
});
