import { describe, expect, it } from 'vitest';
import { buildOverpassQuery, parseOverpassJson } from '../data/overpass';
import { HeightSampler } from '../terrain/heightSampler';
import { buildChunkGeometry } from '../terrain/meshBuilder';
import {
  WorldWaterRegistry,
  buildAreaCarveBody,
  buildRiverCarveBodies,
  buildSeaPolygonsFromCoastlinesXZ,
  computeChannelDepthM,
  computeWaterCarveDelta,
  defaultWaterWidthM,
  pointInRingXZ,
  signedAreaXZ,
  vectorizeWaterMaskXZ,
  type ResolvedWaterArea,
  type ResolvedWaterRiver,
} from '../terrain/waterModel';
import type { DemTile } from '../data/types';

function makeSlopeDem(minY: number, maxY: number, size = 32): DemTile {
  const heights = new Float32Array(size * size);
  for (let z = 0; z < size; z++) {
    for (let x = 0; x < size; x++) {
      heights[z * size + x] = minY + (x / (size - 1)) * (maxY - minY);
    }
  }
  return { key: '13/0/0', z: 13, x: 0, y: 0, width: size, height: size, heights, isFallback: false };
}

describe('overpass water coverage & waterModel', () => {
  it('queries coastlines, wetlands, riverbanks, reservoirs/basins, and water multipolygons', () => {
    const q = buildOverpassQuery({ south: 29.9, west: 31.1, north: 30.0, east: 31.2 });
    expect(q).toContain('coastline');
    expect(q).toContain('riverbank');
    expect(q).toContain('reservoir');
    expect(q).toContain('bay');
    expect(q).toContain('way["water"]');
    expect(q).toContain('pier');
    expect(q).toContain('marina');
    expect(q).not.toContain('wetland');
    expect(q).toContain('relation["type"="multipolygon"]["natural"~"^(water|bay|wood|scrub)$"]');
  });

  it('parses water multipolygons with inner islands, coastlines, and width tags', () => {
    const osm = parseOverpassJson('13/4000/3000', {
      elements: [
        {
          type: 'way',
          id: 101,
          tags: { waterway: 'river', width: '24 m' },
          geometry: [{ lat: 30.0, lon: 31.1 }, { lat: 30.01, lon: 31.1 }],
        },
        {
          type: 'way',
          id: 102,
          tags: { waterway: 'canal', width: '40 ft' },
          geometry: [{ lat: 30.0, lon: 31.12 }, { lat: 30.01, lon: 31.12 }],
        },
        {
          type: 'way',
          id: 103,
          tags: { natural: 'coastline' },
          geometry: [{ lat: 31.0, lon: 30.0 }, { lat: 31.0, lon: 30.1 }],
        },
        {
          type: 'relation',
          id: 500,
          tags: { type: 'multipolygon', natural: 'water', water: 'lake' },
          members: [
            {
              type: 'way',
              role: 'outer',
              geometry: [
                { lat: 0, lon: 0 },
                { lat: 0, lon: 0.1 },
                { lat: 0.1, lon: 0.1 },
                { lat: 0.1, lon: 0 },
                { lat: 0, lon: 0 },
              ],
            },
            {
              type: 'way',
              role: 'inner',
              geometry: [
                { lat: 0.03, lon: 0.03 },
                { lat: 0.03, lon: 0.06 },
                { lat: 0.06, lon: 0.06 },
                { lat: 0.06, lon: 0.03 },
                { lat: 0.03, lon: 0.03 },
              ],
            },
          ],
        },
      ],
    });

    expect(osm.water.length).toBe(3);
    expect(osm.water[0].kind).toBe('river');
    expect(osm.water[0].widthM).toBeCloseTo(24, 2);
    expect(osm.water[1].kind).toBe('canal');
    expect(osm.water[1].widthM).toBeCloseTo(40 * 0.3048, 2);
    expect(osm.water[2].isArea).toBe(true);
    expect(osm.water[2].innerPolygons?.length).toBe(1);
    expect(osm.coastlines?.length).toBe(1);
  });

  it('produces monotonically non-increasing river profiles and caches them across chunk borders', () => {
    const reg = new WorldWaterRegistry();
    const pts = [
      { x: 0, z: 0 },
      { x: 100, z: 0 },
      { x: 200, z: 0 },
      { x: 300, z: 0 },
      { x: 400, z: 0 },
    ];
    // Noisy terrain sloping generally down from 50m to 40m with a bump in the middle
    const sample = (wx: number) => 50 - wx * 0.025 + (wx === 200 ? 6 : 0);
    const prof = reg.resolveRiverProfile(777, pts, sample);
    expect(prof.ys.length).toBe(pts.length);
    for (let i = 1; i < prof.ys.length; i++) {
      expect(prof.ys[i]).toBeLessThanOrEqual(prof.ys[i - 1] + 1e-6);
    }

    // Reversed uphill input must reverse to run downhill and remain monotonic
    const uphillProf = reg.resolveRiverProfile(778, pts.slice().reverse(), sample);
    for (let i = 1; i < uphillProf.ys.length; i++) {
      expect(uphillProf.ys[i]).toBeLessThanOrEqual(uphillProf.ys[i - 1] + 1e-6);
    }

    // Same OSM ID returns identical cached profile (border continuity)
    const cachedAgain = reg.resolveRiverProfile(777, pts, () => 999);
    expect(cachedAgain.ys).toEqual(prof.ys);
  });

  it('sets lake level to median shore minus 0.15 m and sea level strictly at 0', () => {
    const reg = new WorldWaterRegistry();
    const shore = [100, 102, 105, 110, 115, 120, 130, 140];
    const lakeY = reg.resolveLakeLevel(42, 'lake', shore);
    expect(lakeY).toBeCloseTo(112.5 - 0.15, 2);
    // Border continuity across chunks
    expect(reg.resolveLakeLevel(42, 'lake', [500, 600])).toBeCloseTo(lakeY, 5);
    // Sea always at DEM 0
    expect(reg.resolveLakeLevel(99, 'sea', [12, 15, 20])).toBe(0);
  });

  it('keeps carved terrain mesh and HeightSampler.heightAt identical with water below banks', () => {
    const dem = makeSlopeDem(100, 120, 32);
    const river: ResolvedWaterRiver = {
      id: 1,
      kind: 'river',
      pts: [
        { x: 500, z: 0 },
        { x: 500, z: 1000 },
      ],
      ys: [109.6, 109.6],
      halfWidthM: defaultWaterWidthM('river') * 0.5,
      depthM: computeChannelDepthM(defaultWaterWidthM('river')),
    };
    const bodies = buildRiverCarveBodies(river);
    const carveFn = (wx: number, wz: number, baseH?: number) =>
      computeWaterCarveDelta(wx, wz, baseH ?? 110, bodies);

    const built = buildChunkGeometry('t/0/0', 0, 0, 1000, 64, dem, 4, 1, 110, carveFn);
    const sampler = new HeightSampler();
    sampler.register(built.grid);

    // Center of river (x=500, z=500) must sit below water surface 109.6
    const bedH = sampler.heightAt(500, 500)!;
    expect(bedH).toBeLessThan(109.6 - 1.0);

    // Distant bank (x=800, z=500) must remain uncarved and above water surface
    const bankH = sampler.heightAt(800, 500)!;
    expect(bankH).toBeGreaterThan(114);

    // Verify mesh vertex height directly matches HeightSampler at grid node (ix=32, iz=32 => x=500, z=500)
    const idx = 32 * 65 + 32;
    const meshY = (built.geometry.getAttribute('position').array as Float32Array)[idx * 3 + 1];
    expect(meshY).toBeCloseTo(bedH, 4);
  });

  it('keeps carved lake surface below surrounding banks', () => {
    const area: ResolvedWaterArea = {
      id: 10,
      kind: 'lake',
      waterY: 99.7,
      outer: [
        { x: 100, z: 100 },
        { x: 300, z: 100 },
        { x: 300, z: 300 },
        { x: 100, z: 300 },
        { x: 100, z: 100 },
      ],
      inners: [],
    };
    const bodies = [buildAreaCarveBody(area)];
    const centerDelta = computeWaterCarveDelta(200, 200, 100.2, bodies);
    const bankDelta = computeWaterCarveDelta(350, 200, 105, bodies);
    expect(100.2 - centerDelta).toBeLessThan(area.waterY);
    expect(bankDelta).toBe(0);
    expect(105 - bankDelta).toBeGreaterThan(area.waterY);
  });

  it('orients sea polygons using OSM coastline convention (land LEFT, water RIGHT)', () => {
    const bounds = { minX: 0, minZ: 0, maxX: 1000, maxZ: 1000 };
    // Coastline running North->South at x=500: in XZ (+X east, +Z south), LEFT is East (x>500), RIGHT (sea) is West (x<500)
    const ns = buildSeaPolygonsFromCoastlinesXZ(
      [[{ x: 500, z: -50 }, { x: 500, z: 1050 }]],
      bounds,
    );
    expect(ns.length).toBe(1);
    expect(signedAreaXZ(ns[0].outer)).toBeGreaterThan(0);
    expect(pointInRingXZ(200, 500, ns[0].outer)).toBe(true); // West = water
    expect(pointInRingXZ(800, 500, ns[0].outer)).toBe(false); // East = land

    // Coastline running South->North at x=500: LEFT is West (land), RIGHT (sea) is East (x>500)
    const sn = buildSeaPolygonsFromCoastlinesXZ(
      [[{ x: 500, z: 1050 }, { x: 500, z: -50 }]],
      bounds,
    );
    expect(sn.length).toBe(1);
    expect(pointInRingXZ(800, 500, sn[0].outer)).toBe(true); // East = water
    expect(pointInRingXZ(200, 500, sn[0].outer)).toBe(false); // West = land
  });

  it('vectorizes imagery water masks with vertex cap and excludes OSM-covered water', () => {
    const n = 64;
    const mask = new Uint8Array(n * n);
    for (let y = 16; y < 48; y++) {
      for (let x = 16; x < 48; x++) {
        mask[y * n + x] = 1;
      }
    }
    const bounds = { minX: 0, minZ: 0, maxX: 1000, maxZ: 1000 };
    const polys = vectorizeWaterMaskXZ(mask, n, n, bounds, null, 32, 200);
    expect(polys.length).toBeGreaterThan(0);
    const totalVerts = polys.reduce((s, p) => s + p.length, 0);
    expect(totalVerts).toBeLessThanOrEqual(200);
    expect(pointInRingXZ(500, 500, polys[0])).toBe(true);

    // When fully covered by osmWaterMask, no duplicate imagery polygon is generated
    const excluded = vectorizeWaterMaskXZ(mask, n, n, bounds, mask, 32, 200);
    expect(excluded.length).toBe(0);
  });
});
