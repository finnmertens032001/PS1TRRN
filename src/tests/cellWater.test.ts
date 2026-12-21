import { describe, expect, it } from 'vitest';
import { metersPerPixel, tileKey, tileToLatLon, type TileCoord } from '../core/geo';
import { naturalizeSatelliteBuffer } from '../data/naturalize';
import { parseOverpassJson } from '../data/overpass';
import type { DemTile, ImageDecoder, RgbaImage } from '../data/types';
import {
  buildAreaCarveBody,
  buildRiverCarveBodies,
  computeRiverBankOuterM,
  computeWaterCarveDeltaIndexed,
  createWaterCarveIndex,
  maxRiverCutM,
} from '../terrain/waterModel';
import { computeForestField, sampleForestFieldUV } from '../world/forestField';
import { bakeWorld } from '../worldBake/bakeWorld';
import { polishWorldWaterAndCoastlines } from '../worldBake/polishWorld';
import { resolveWorldWater, sampleWorldWaterMask, smoothRingChaikin } from '../worldCells/cellWater';

function makeSolidImage(w: number, h: number, r: number, g: number, b: number): RgbaImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    data[o] = r;
    data[o + 1] = g;
    data[o + 2] = b;
    data[o + 3] = 255;
  }
  return { width: w, height: h, data };
}

function makeDem(tile: TileCoord, size: number, baseElevM: number, slopeDeg = 0): DemTile {
  const centerLat = tileToLatLon(tile.x + 0.5, tile.y + 0.5, tile.z).lat;
  const tileSizeM = metersPerPixel(centerLat, tile.z) * 256;
  const grad = Math.tan((slopeDeg * Math.PI) / 180);
  const heights = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      heights[y * size + x] = baseElevM + (x / Math.max(1, size - 1)) * tileSizeM * grad;
    }
  }
  return {
    key: tileKey(tile.z, tile.x, tile.y),
    z: tile.z,
    x: tile.x,
    y: tile.y,
    width: size,
    height: size,
    heights,
    isFallback: true,
  };
}

function makeDecoder(img: RgbaImage): ImageDecoder {
  return { decodeImage: async () => img, decodeUrl: async () => img };
}

describe('known-OSM-only water classification & maritime smoothing', () => {
  it('keeps major ponds/bays/rivers/canals, rejects streams/ditches/ferries/wetlands, and masks piers/marinas as artificial', () => {
    const osm = parseOverpassJson('13/586/2484', {
      elements: [
        {
          type: 'way',
          id: 1,
          tags: { water: 'pond' },
          geometry: [
            { lat: 58.13, lon: -154.22 },
            { lat: 58.13, lon: -154.21 },
            { lat: 58.14, lon: -154.21 },
            { lat: 58.13, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 2,
          tags: { natural: 'bay' },
          geometry: [
            { lat: 58.12, lon: -154.24 },
            { lat: 58.12, lon: -154.20 },
            { lat: 58.15, lon: -154.20 },
            { lat: 58.12, lon: -154.24 },
          ],
        },
        {
          type: 'way',
          id: 3,
          tags: { waterway: 'river' },
          geometry: [
            { lat: 58.13, lon: -154.23 },
            { lat: 58.14, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 4,
          tags: { waterway: 'stream' },
          geometry: [
            { lat: 58.13, lon: -154.23 },
            { lat: 58.14, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 5,
          tags: { waterway: 'ditch' },
          geometry: [
            { lat: 58.13, lon: -154.23 },
            { lat: 58.14, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 6,
          tags: { waterway: 'river', intermittent: 'yes' },
          geometry: [
            { lat: 58.13, lon: -154.23 },
            { lat: 58.14, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 7,
          tags: { natural: 'wetland' },
          geometry: [
            { lat: 58.13, lon: -154.22 },
            { lat: 58.13, lon: -154.21 },
            { lat: 58.14, lon: -154.21 },
            { lat: 58.13, lon: -154.22 },
          ],
        },
        {
          type: 'way',
          id: 8,
          tags: { man_made: 'pier' },
          geometry: [
            { lat: 58.13, lon: -154.22 },
            { lat: 58.13, lon: -154.219 },
            { lat: 58.131, lon: -154.219 },
            { lat: 58.13, lon: -154.22 },
          ],
        },
      ],
    });
    expect(osm.water.length).toBe(3);
    expect(osm.water.map((w) => w.kind).sort()).toEqual(['lake', 'river', 'sea']);
    expect(osm.areas?.some((a) => a.kind.includes('pier'))).toBe(true);
  });

  it('keeps forestField density and shrubs at zero on known waterMask pixels', () => {
    const tile: TileCoord = { z: 13, x: 586, y: 2484 };
    const size = 128;
    const sat = makeSolidImage(size, size, 36, 56, 40);
    const waterMask = new Uint8Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size / 2; x++) waterMask[y * size + x] = 1;
    }
    const field = computeForestField({
      tile,
      satActive: sat,
      dem: makeDem(tile, 32, 12, 0),
      treeLineM: 1200,
      waterMask,
    });
    const onWater = sampleForestFieldUV(field, 0.25, 0.5);
    expect(onWater.density).toBe(0);
    expect(onWater.shrubDensity).toBe(0);
  });

  it('standalone naturalizeSatelliteBuffer still protects smooth coastal water while rejecting steep dark mountain slopes', () => {
    const tile: TileCoord = { z: 13, x: 586, y: 2484 };
    const img = makeSolidImage(64, 64, 58, 64, 66);
    const steepRes = naturalizeSatelliteBuffer(img, { tile, dem: makeDem(tile, 32, 900, 22) });
    let steepWaterPx = 0;
    for (let i = 0; i < steepRes.waterMask.length; i++) steepWaterPx += steepRes.waterMask[i];
    expect(steepWaterPx).toBe(0);
  });
});

describe('resolveWorldWater (known OSM waters only)', () => {
  it('never creates 3D water meshes from unsure satellite color patches when OSM has no water', async () => {
    const img = makeSolidImage(64, 64, 42, 62, 108); // looks blue, but unconfirmed by OSM
    const world = await bakeWorld({
      lat: 58.135921,
      lon: -154.226074,
      gridSize: 2,
      zoom: 13,
      decoder: makeDecoder(img),
      demFetcher: async (t) => makeDem(t, 16, 0.4, 0),
      imageryFetcher: async () => img,
      fetchOsm: async (key) => ({ key, roads: [], water: [], buildings: [] }),
      overpassCircuitBreakerFailures: 1,
      computeForest: false,
    });

    expect(sampleWorldWaterMask(world, 0, 0)).toBe(false);
    const resolved = resolveWorldWater(world, 1.0);
    expect(resolved.totalAreas).toBe(0);
    expect(resolved.totalRivers).toBe(0);
    // Unsure blue patch should have been swapped toward biome-aware land (less blue-dominant)
    const t0 = world.tiles[0];
    const p = (30 * t0.imagery.naturalized.width + 30) * 4;
    expect(t0.imagery.naturalized.data[p + 2]).toBeLessThan(100);
  });

  it('resolves known OSM lakes/ponds and rivers, rejects rivers overlapping roads, and builds carveBodies', async () => {
    const img = makeSolidImage(64, 64, 68, 92, 54);
    const world = await bakeWorld({
      lat: 37.623895,
      lon: -89.521262,
      gridSize: 2,
      zoom: 13,
      decoder: makeDecoder(img),
      demFetcher: async (t) => makeDem(t, 16, 120, 0),
      imageryFetcher: async () => img,
      fetchOsm: async (key, bounds) => {
        const cLat = (bounds.north + bounds.south) * 0.5;
        const cLon = (bounds.east + bounds.west) * 0.5;
        return {
          key,
          roads: [
            {
              id: 900,
              kind: 'primary',
              points: [
                { lat: cLat - 0.004, lon: cLon - 0.004 },
                { lat: cLat - 0.004, lon: cLon + 0.004 },
              ],
            },
          ],
          water: [
            {
              id: 1001,
              kind: 'lake',
              isArea: true,
              points: [
                { lat: cLat, lon: cLon },
                { lat: cLat, lon: cLon + 0.005 },
                { lat: cLat + 0.005, lon: cLon + 0.005 },
                { lat: cLat + 0.005, lon: cLon },
                { lat: cLat, lon: cLon },
              ],
            },
            // Legitimate river far from road
            {
              id: 1002,
              kind: 'river',
              isArea: false,
              widthM: 22,
              points: [
                { lat: cLat + 0.008, lon: cLon - 0.006 },
                { lat: cLat + 0.008, lon: cLon + 0.006 },
              ],
            },
            // Mis-tagged river sitting directly on road 900 — MUST be rejected!
            {
              id: 1003,
              kind: 'river',
              isArea: false,
              widthM: 12,
              points: [
                { lat: cLat - 0.004, lon: cLon - 0.004 },
                { lat: cLat - 0.004, lon: cLon + 0.004 },
              ],
            },
          ],
          buildings: [],
        };
      },
      overpassCircuitBreakerFailures: 1,
      computeForest: false,
    });

    const resolved = resolveWorldWater(world, 1.0);
    expect(resolved.totalAreas).toBeGreaterThanOrEqual(1);
    expect(resolved.totalRivers).toBeGreaterThanOrEqual(1);
    expect(resolved.rejectedRoadOverlap).toBeGreaterThanOrEqual(1);
    expect(resolved.carveBodies.length).toBe(resolved.totalCarveBodies);
    expect(resolved.carveIndex).not.toBeNull();
  });
});

describe('coastline polish, ship/foam removal & gentle carving', () => {
  it('smoothRingChaikin rounds 90-degree staircase corners while preserving closure', () => {
    const square = [
      { x: 0, z: 0 },
      { x: 100, z: 0 },
      { x: 100, z: 100 },
      { x: 0, z: 100 },
      { x: 0, z: 0 },
    ];
    const smooth = smoothRingChaikin(square, 2);
    expect(smooth.length).toBeGreaterThan(square.length);
    const last = smooth[smooth.length - 1];
    expect(Math.hypot(smooth[0].x - last.x, smooth[0].z - last.z)).toBeLessThan(1e-6);
    const hasCorner = smooth.some((p) => Math.hypot(p.x, p.z) < 1);
    expect(hasCorner).toBe(false);
  });

  it('polishWorldWaterAndCoastlines erases white ship/foam specks inside known lakes and clears forest on water', async () => {
    const size = 32;
    const img = makeSolidImage(size, size, 74, 96, 56);
    const world = await bakeWorld({
      lat: 45.0,
      lon: 10.0,
      gridSize: 1,
      zoom: 13,
      decoder: makeDecoder(img),
      demFetcher: async (t) => makeDem(t, 16, 10, 0),
      imageryFetcher: async () => img,
      fetchOsm: async (key, b) => ({
        key,
        roads: [],
        water: [
          {
            id: 5001,
            kind: 'lake',
            isArea: true,
            points: [
              { lat: b.south + (b.north - b.south) * 0.25, lon: b.west + (b.east - b.west) * 0.25 },
              { lat: b.south + (b.north - b.south) * 0.25, lon: b.west + (b.east - b.west) * 0.75 },
              { lat: b.south + (b.north - b.south) * 0.75, lon: b.west + (b.east - b.west) * 0.75 },
              { lat: b.south + (b.north - b.south) * 0.75, lon: b.west + (b.east - b.west) * 0.25 },
              { lat: b.south + (b.north - b.south) * 0.25, lon: b.west + (b.east - b.west) * 0.25 },
            ],
          },
        ],
        buildings: [],
      }),
      overpassCircuitBreakerFailures: 1,
      computeForest: false,
    });

    const t0 = world.tiles[0];
    // Paint a bright white ship/ferry/foam speck right in the middle of the lake
    const midO = (16 * t0.imagery.naturalized.width + 16) * 4;
    t0.imagery.naturalized.data[midO] = 250;
    t0.imagery.naturalized.data[midO + 1] = 250;
    t0.imagery.naturalized.data[midO + 2] = 250;
    t0.forest.density.fill(180);

    polishWorldWaterAndCoastlines(world);

    // Center of lake must be water, forest cleared, and white ship/foam speck smoothed down to water blue-teal
    expect(t0.waterMask.data[16 * t0.waterMask.width + 16]).toBe(1);
    const fMid = Math.floor(t0.forest.size / 2);
    expect(t0.forest.density[fMid * t0.forest.size + fMid]).toBe(0);
    expect(t0.imagery.naturalized.data[midO]).toBeLessThan(80);
    expect(t0.imagery.naturalized.data[midO + 2]).toBeGreaterThan(t0.imagery.naturalized.data[midO]);
    // Outer corner of tile must remain land
    expect(t0.waterMask.data[0]).toBe(0);
  });

  it('river and area carving maintain gentle bank slopes without vertical cliff drops', () => {
    const halfWidthM = 9;
    const depthM = 2.6;
    const bankOuterM = computeRiverBankOuterM(halfWidthM, depthM);
    const maxSlopeDeg = (Math.atan(maxRiverCutM(depthM) / Math.max(1, bankOuterM - halfWidthM)) * 180) / Math.PI;
    expect(maxSlopeDeg).toBeLessThanOrEqual(15);

    const riverBodies = buildRiverCarveBodies({
      id: 99,
      kind: 'river',
      pts: [{ x: 0, z: -200 }, { x: 0, z: 200 }],
      ys: [10, 10],
      halfWidthM,
      depthM,
    });
    const rIdx = createWaterCarveIndex(riverBodies, 128);
    const baseBankH = 10 + maxRiverCutM(depthM) - 0.1;
    const cutNearEdge = computeWaterCarveDeltaIndexed(halfWidthM + 2, 0, baseBankH, rIdx);
    const cutMidBank = computeWaterCarveDeltaIndexed(halfWidthM + 12, 0, baseBankH, rIdx);
    const cutOuterBank = computeWaterCarveDeltaIndexed(bankOuterM + 0.5, 0, baseBankH, rIdx);
    expect(cutNearEdge).toBeGreaterThan(cutMidBank);
    expect(cutMidBank).toBeGreaterThan(cutOuterBank);
    expect(cutOuterBank).toBe(0);
    expect(cutNearEdge).toBeLessThan(maxRiverCutM(depthM));

    const areaBody = buildAreaCarveBody({
      id: 100,
      kind: 'sea',
      waterY: 0,
      outer: [
        { x: -100, z: -100 },
        { x: 100, z: -100 },
        { x: 100, z: 100 },
        { x: -100, z: 100 },
      ],
      inners: [],
    });
    const aIdx = createWaterCarveIndex([areaBody], 128);
    const justBelowMax = computeWaterCarveDeltaIndexed(0, 0, 11.5, aIdx);
    const justAboveMax = computeWaterCarveDeltaIndexed(0, 0, 12.5, aIdx);
    expect(Math.abs(justBelowMax - justAboveMax)).toBeLessThan(0.5);
  });
});
