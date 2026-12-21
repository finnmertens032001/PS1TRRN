import { describe, expect, it } from 'vitest';
import {
  REGIONAL_BIOME_ZOOM,
  classifyRegionalBiome,
  fallbackRegionalBiomeFromLat,
  regionalTileForChunk,
} from '../data/regionalBiome';
import { naturalizeSatelliteBuffer } from '../data/naturalize';
import type { DemTile, OsmChunkData, RgbaImage } from '../data/types';
import { latLonToTileFloat, tileToLatLon, type TileCoord } from '../core/geo';
import { SPECIES_CONIFER, computeForestField, generateCellInstances, type ForestSample } from '../world/forestField';

function tileFor(lat: number, lon: number, z: number): TileCoord {
  const f = latLonToTileFloat(lat, lon, z);
  return { z, x: Math.floor(f.x), y: Math.floor(f.y) };
}

function latLonBounds(t: TileCoord) {
  const nw = tileToLatLon(t.x, t.y, t.z);
  const se = tileToLatLon(t.x + 1, t.y + 1, t.z);
  return { north: nw.lat, south: se.lat, west: nw.lon, east: se.lon };
}

function solidImg(size: number, r: number, g: number, b: number, jitter = 0): RgbaImage {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const j = jitter ? (((x * 17 + y * 31) % (jitter * 2 + 1)) - jitter) : 0;
      data[i] = Math.max(0, Math.min(255, r + j));
      data[i + 1] = Math.max(0, Math.min(255, g + j));
      data[i + 2] = Math.max(0, Math.min(255, b + j));
      data[i + 3] = 255;
    }
  }
  return { width: size, height: size, data };
}

function flatDem(elev: number, size = 32): DemTile {
  const heights = new Float32Array(size * size);
  heights.fill(elev);
  return { key: '13/0/0', z: 13, x: 0, y: 0, width: size, height: size, heights, isFallback: false };
}

describe('regionalBiome & arid forest gating', () => {
  it('shares a single low-zoom parent tile across adjacent z13 chunks', () => {
    const giza = tileFor(29.9765, 31.1314, 13);
    const parentA = regionalTileForChunk(giza, REGIONAL_BIOME_ZOOM);
    const parentB = regionalTileForChunk({ z: 13, x: giza.x + 1, y: giza.y }, REGIONAL_BIOME_ZOOM);
    expect(parentA).toEqual(parentB);
    expect(parentA.z).toBe(REGIONAL_BIOME_ZOOM);
  });

  it('classifies desert, temperate, boreal, and snow regional tiles accurately', () => {
    expect(classifyRegionalBiome(solidImg(32, 184, 158, 118, 6), 29.97).biome).toBe('arid');
    expect(classifyRegionalBiome(solidImg(32, 72, 128, 52, 8), 46.65).biome).toBe('temperate');
    expect(classifyRegionalBiome(solidImg(32, 34, 62, 38, 6), 61.5).biome).toBe('boreal');
    expect(classifyRegionalBiome(solidImg(32, 224, 228, 232, 3), 75.0).biome).toBe('snow');
  });

  it('provides latitude fallback when regional tile cannot be fetched', () => {
    expect(fallbackRegionalBiomeFromLat(29.97).biome).toBe('semi_arid');
    expect(fallbackRegionalBiomeFromLat(46.65).biome).toBe('temperate');
    expect(fallbackRegionalBiomeFromLat(62.0).biome).toBe('boreal');
    expect(fallbackRegionalBiomeFromLat(78.0).biome).toBe('snow');
  });

  it('naturalizes desert cities/fields to sand/rock tones, never green', () => {
    const tile = tileFor(29.9765, 31.1314, 13);
    const b = latLonBounds(tile);
    const img = solidImg(128, 172, 150, 114, 5);
    // Paint a gray urban grid patch in the middle
    for (let y = 32; y < 96; y++) {
      for (let x = 32; x < 96; x++) {
        const i = (y * 128 + x) * 4;
        const isRoad = x % 8 === 0 || y % 8 === 0;
        const v = isRoad ? 92 : 138;
        img.data[i] = v;
        img.data[i + 1] = v;
        img.data[i + 2] = v + 2;
      }
    }
    const midLat = (b.north + b.south) * 0.5;
    const midLon = (b.west + b.east) * 0.5;
    const dLat = (b.north - b.south) * 0.25;
    const dLon = (b.east - b.west) * 0.25;
    const osm: OsmChunkData = {
      key: `${tile.z}/${tile.x}/${tile.y}`,
      roads: [],
      water: [],
      buildings: [],
      areas: [
        {
          id: 1,
          kind: 'residential',
          polygon: [
            { lat: midLat - dLat, lon: midLon - dLon },
            { lat: midLat - dLat, lon: midLon + dLon },
            { lat: midLat + dLat, lon: midLon + dLon },
            { lat: midLat + dLat, lon: midLon - dLon },
            { lat: midLat - dLat, lon: midLon - dLon },
          ],
        },
      ],
    };

    const res = naturalizeSatelliteBuffer(img, {
      tile,
      dem: flatDem(65),
      osm,
      regionalBiome: 'arid',
      treeLineM: 1800,
    });

    let greenPixels = 0;
    let checked = 0;
    for (let y = 40; y < 88; y++) {
      for (let x = 40; x < 88; x++) {
        const i = (y * 128 + x) * 4;
        const r = res.image.data[i];
        const g = res.image.data[i + 1];
        const bVal = res.image.data[i + 2];
        const lum = r * 0.299 + g * 0.587 + bVal * 0.114;
        if (g > r + 6 && g > bVal + 6) greenPixels++;
        expect(lum).toBeGreaterThan(80);
        expect(lum).toBeLessThan(205);
        checked++;
      }
    }
    expect(greenPixels / checked).toBeLessThan(0.02);
  });

  it('prevents dense forest in desert tiles while preserving forest in green temperate tiles', () => {
    const gizaTile = tileFor(29.9765, 31.1314, 13);
    const desertRaw = solidImg(128, 174, 152, 118, 6);
    const rewildMask = new Uint8Array(128 * 128);
    // Simulate entire central city/farm zone being rewilded
    for (let y = 20; y < 108; y++) {
      for (let x = 20; x < 108; x++) {
        rewildMask[y * 128 + x] = 200;
      }
    }
    const desertField = computeForestField({
      tile: gizaTile,
      satRaw: desertRaw,
      satActive: solidImg(128, 60, 120, 50, 4), // even if post-nat had green tint, raw + arid must gate it!
      dem: flatDem(60),
      treeLineM: 1800,
      mask: rewildMask,
      regionalBiome: 'arid',
    });
    let desertSum = 0;
    for (let i = 0; i < desertField.density.length; i++) desertSum += desertField.density[i];
    expect(desertSum / desertField.density.length).toBeLessThan(5);

    const greenTile = tileFor(46.6535, 25.0293, 13);
    const greenRaw = solidImg(128, 42, 86, 36, 8);
    const greenField = computeForestField({
      tile: greenTile,
      satRaw: greenRaw,
      satActive: greenRaw,
      dem: flatDem(700),
      treeLineM: 1800,
      regionalBiome: 'temperate',
    });
    let greenSum = 0;
    for (let i = 0; i < greenField.density.length; i++) greenSum += greenField.density[i];
    expect(greenSum / greenField.density.length).toBeGreaterThan(100);
  });

  it('clamps generated tree and clump card sizes relative to height', () => {
    const mockSample = (): ForestSample => ({
      density: 1.0,
      species: SPECIES_CONIFER,
      heightM: 22,
      shrubDensity: 0.9,
    });

    const near = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 600,
      sampleAt: mockSample,
    });
    expect(near.length).toBeGreaterThan(0);
    for (const inst of near) {
      if (inst.isUndergrowth) {
        expect(inst.heightM).toBeLessThanOrEqual(2.8);
        expect(inst.widthM).toBeLessThanOrEqual(inst.heightM * 1.5 + 1e-4);
      } else {
        expect(inst.heightM).toBeLessThanOrEqual(32);
        expect(inst.widthM).toBeLessThanOrEqual(inst.heightM * 1.2 + 1e-4);
      }
    }

    const mid = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 128,
      band: 'mid',
      densityScale: 1.0,
      maxInstances: 400,
      sampleAt: mockSample,
    });
    expect(mid.length).toBeGreaterThan(0);
    for (const inst of mid) {
      expect(inst.heightM).toBeLessThanOrEqual(28);
      expect(inst.widthM).toBeLessThanOrEqual(inst.heightM * 1.48 + 1e-4);
    }
  });
});
