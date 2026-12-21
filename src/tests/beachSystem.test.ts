import { describe, expect, it } from 'vitest';
import type { AreaCarveBody, RiverCarveBody } from '../terrain/waterModel';
import {
  BEACH_PROFILES,
  buildBeachTextureData,
  classifyBeachEnvironment,
  estimateTempC,
  sampleBeachBufferAlpha,
} from '../world/beachSystem';

describe('beachSystem', () => {
  it('orders estimated temperatures from equator to arctic and lowers with altitude', () => {
    const equator = estimateTempC(0, 0);
    const giza = estimateTempC(30, 60);
    const temperate = estimateTempC(45, 50);
    const borealCoast = estimateTempC(64.35, 5);
    const borealAlpine = estimateTempC(64.35, 900);
    const arctic = estimateTempC(78, 0);

    expect(equator).toBeGreaterThan(giza);
    expect(giza).toBeGreaterThan(temperate);
    expect(temperate).toBeGreaterThan(borealCoast);
    expect(borealCoast).toBeGreaterThan(borealAlpine);
    expect(borealCoast).toBeGreaterThan(0); // open Nordic coast stays unfrozen
    expect(borealAlpine).toBeLessThan(0);
    expect(arctic).toBeLessThan(-1.5);
  });

  it('keeps northern boreal winter coast above freezing so open-water shores are pebble/stone', () => {
    const tempDec = estimateTempC(64.35, 5, 11);
    const type = classifyBeachEnvironment({
      waterKind: 'sea',
      regionalBiome: 'boreal',
      tempC: tempDec,
      elevationM: 5,
      slopeDeg: 3,
      treeLineM: 1200,
    });
    expect(type).toBe('pebble');
  });

  it('classifies each beach type based on biome, temperature, elevation, slope, and water kind', () => {
    expect(
      classifyBeachEnvironment({
        waterKind: 'sea',
        regionalBiome: 'temperate',
        tempC: 26,
        elevationM: 0,
        slopeDeg: 2,
        treeLineM: 1800,
      }),
    ).toBe('warm_sand');

    expect(
      classifyBeachEnvironment({
        waterKind: 'lake',
        regionalBiome: 'temperate',
        tempC: 14,
        elevationM: 100,
        slopeDeg: 3,
        treeLineM: 1800,
      }),
    ).toBe('sand');

    expect(
      classifyBeachEnvironment({
        waterKind: 'river',
        regionalBiome: 'arid',
        tempC: 21,
        elevationM: 60,
        slopeDeg: 2,
        treeLineM: 2200,
      }),
    ).toBe('arid_sand');

    expect(
      classifyBeachEnvironment({
        waterKind: 'wetland',
        regionalBiome: 'temperate',
        tempC: 16,
        elevationM: 20,
        slopeDeg: 1,
        treeLineM: 1800,
      }),
    ).toBe('mud');

    expect(
      classifyBeachEnvironment({
        waterKind: 'river',
        regionalBiome: 'temperate',
        tempC: 14,
        elevationM: 80,
        slopeDeg: 3,
        treeLineM: 1800,
      }),
    ).toBe('mud');

    expect(
      classifyBeachEnvironment({
        waterKind: 'river',
        regionalBiome: 'temperate',
        tempC: 10,
        elevationM: 700,
        slopeDeg: 5,
        treeLineM: 1800,
      }),
    ).toBe('pebble');

    expect(
      classifyBeachEnvironment({
        waterKind: 'sea',
        regionalBiome: 'boreal',
        tempC: 4,
        elevationM: 2,
        slopeDeg: 10,
        treeLineM: 1200,
      }),
    ).toBe('stone');

    expect(
      classifyBeachEnvironment({
        waterKind: 'lake',
        regionalBiome: 'temperate',
        tempC: 15,
        elevationM: 300,
        slopeDeg: 20,
        treeLineM: 1800,
      }),
    ).toBe('stone');

    expect(
      classifyBeachEnvironment({
        waterKind: 'lake',
        regionalBiome: 'snow',
        tempC: -4,
        elevationM: 400,
        slopeDeg: 4,
        treeLineM: 1200,
      }),
    ).toBe('ice');

    expect(
      classifyBeachEnvironment({
        waterKind: 'lake',
        regionalBiome: 'temperate',
        tempC: 4,
        elevationM: 1750,
        slopeDeg: 4,
        treeLineM: 1800,
      }),
    ).toBe('ice');
  });

  it('paints dry and darker wet shore pixels around a sea shoreline and leaves inland clear', () => {
    // Sea covers x in [0, 80], z in [0, 160]; land lies at x > 80
    const seaBody: AreaCarveBody = {
      kind: 'area',
      id: 1,
      waterKind: 'sea',
      waterY: 0,
      maxDepthM: 6,
      maxCutM: 6,
      bankFalloffM: 24,
      outer: [
        { x: 0, z: 0 },
        { x: 80, z: 0 },
        { x: 80, z: 160 },
        { x: 0, z: 160 },
      ],
      inners: [],
      minX: 0,
      maxX: 80,
      minZ: 0,
      maxZ: 160,
    };

    const texSize = 64;
    const sizeM = 160;
    const rgba = buildBeachTextureData({
      bodies: [seaBody],
      minX: 0,
      minZ: 0,
      sizeM,
      sampleBaseH: (wx) => (wx <= 80 ? 0 : Math.min(8, (wx - 80) * 0.08)),
      sampleSlopeDeg: () => 2.5,
      regionalBiome: 'temperate',
      latitude: 42,
      treeLineM: 1800,
      texSize,
    });

    const pxAt = (wx: number, wz: number) => {
      const ix = Math.floor((wx / sizeM) * texSize);
      const iz = Math.floor((wz / sizeM) * texSize);
      const off = (iz * texSize + ix) * 4;
      return { r: rgba[off], g: rgba[off + 1], b: rgba[off + 2], a: rgba[off + 3] };
    };

    const wetShore = pxAt(81, 80);
    const dryShore = pxAt(91, 80);
    const farInland = pxAt(150, 80);
    const deepWater = pxAt(20, 80);

    expect(wetShore.a).toBeGreaterThan(200);
    expect(dryShore.a).toBeGreaterThan(100);
    // Wet shore right at waterline is visibly darker than dry sand further inland
    const wetLum = wetShore.r + wetShore.g + wetShore.b;
    const dryLum = dryShore.r + dryShore.g + dryShore.b;
    expect(wetLum).toBeLessThan(dryLum);

    expect(farInland.a).toBe(0);
    expect(deepWater.a).toBe(0);

    // Warm sand profile should be warmer/brighter than mud profile
    expect(BEACH_PROFILES.warm_sand.dryRgb[0]).toBeGreaterThan(BEACH_PROFILES.mud.dryRgb[0]);
  });

  it('paints banks along a river carve body and suppresses beaches on vertical cliffs', () => {
    const river: RiverCarveBody = {
      kind: 'river',
      id: 2,
      ax: 80,
      az: 0,
      ay: 10,
      bx: 80,
      bz: 160,
      by: 10,
      halfWidthM: 6,
      bankOuterM: 14,
      depthM: 2.5,
    };

    const gentle = buildBeachTextureData({
      bodies: [river],
      minX: 0,
      minZ: 0,
      sizeM: 160,
      sampleBaseH: () => 10.5,
      sampleSlopeDeg: () => 2,
      regionalBiome: 'arid',
      latitude: 30,
      treeLineM: 2200,
      texSize: 32,
    });

    const bankAlpha = sampleBeachBufferAlpha(gentle, 32, 90 / 160, 0.5);
    const inlandAlpha = sampleBeachBufferAlpha(gentle, 32, 150 / 160, 0.5);
    expect(bankAlpha).toBeGreaterThan(0.5);
    expect(inlandAlpha).toBe(0);

    // Way above water level (uncarved cliff top at x=100, outside bankOuterM=14) -> beach suppressed
    const highCliff = buildBeachTextureData({
      bodies: [river],
      minX: 0,
      minZ: 0,
      sizeM: 160,
      sampleBaseH: () => 30,
      sampleSlopeDeg: () => 25,
      regionalBiome: 'arid',
      latitude: 30,
      treeLineM: 2200,
      texSize: 32,
    });
    expect(sampleBeachBufferAlpha(highCliff, 32, 100 / 160, 0.5)).toBe(0);
  });

  it('paints beach and clears tree belt on sloped carved coastlines', () => {
    const seaBody: AreaCarveBody = {
      kind: 'area',
      id: 3,
      waterKind: 'sea',
      waterY: 0,
      maxDepthM: 6,
      maxCutM: 6,
      bankFalloffM: 24,
      outer: [
        { x: 0, z: 0 },
        { x: 60, z: 0 },
        { x: 60, z: 160 },
        { x: 0, z: 160 },
      ],
      inners: [],
      minX: 0,
      maxX: 60,
      minZ: 0,
      maxZ: 160,
    };

    const coastal = buildBeachTextureData({
      bodies: [seaBody],
      minX: 0,
      minZ: 0,
      sizeM: 160,
      // Sloped coastal bank rising above sea level (~19 deg bank, within capped sea carve range)
      sampleBaseH: (wx) => (wx <= 60 ? 0 : Math.min(20, (wx - 60) * 0.35)),
      sampleSlopeDeg: () => 12,
      regionalBiome: 'temperate',
      latitude: 51.43,
      treeLineM: 1800,
      texSize: 64,
    });

    // At 6 m and 14 m inland from waterline, beach alpha stays high enough to paint sand/pebbles and inhibit trees (> 0.14)
    expect(sampleBeachBufferAlpha(coastal, 64, 66 / 160, 0.5)).toBeGreaterThan(0.5);
    expect(sampleBeachBufferAlpha(coastal, 64, 74 / 160, 0.5)).toBeGreaterThan(0.14);
    // High hilltop far inland stays clear
    expect(sampleBeachBufferAlpha(coastal, 64, 130 / 160, 0.5)).toBe(0);
  });

  it('samples alpha buffer accurately with bilinear interpolation', () => {
    const buf = new Uint8Array(2 * 2 * 4);
    buf[3] = 0; // (0,0)
    buf[7] = 255; // (1,0)
    buf[11] = 0; // (0,1)
    buf[15] = 255; // (1,1)

    expect(sampleBeachBufferAlpha(buf, 2, 0, 0)).toBeCloseTo(0);
    expect(sampleBeachBufferAlpha(buf, 2, 1, 0)).toBeCloseTo(1);
    expect(sampleBeachBufferAlpha(buf, 2, 0.5, 0.5)).toBeCloseTo(0.5, 2);
  });
});
