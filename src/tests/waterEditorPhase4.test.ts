import { describe, expect, it } from 'vitest';
import type { AreaCarveBody } from '../terrain/waterModel';
import {
  buildBeachTextureData,
  classifyBeachEnvironment,
  sampleBeachBufferAlpha,
} from '../world/beachSystem';

describe('waterEditor Phase 4 beaches', () => {
  it('always assigns stone (rock), never sand or mud, on steep shores regardless of biome or type', () => {
    expect(
      classifyBeachEnvironment({
        waterKind: 'sea',
        regionalBiome: 'arid',
        tempC: 30,
        elevationM: 5,
        slopeDeg: 18,
        treeLineM: 2200,
      }),
    ).toBe('stone');

    expect(
      classifyBeachEnvironment({
        waterKind: 'lake',
        regionalBiome: 'temperate',
        tempC: 24,
        elevationM: 20,
        slopeDeg: 22,
        treeLineM: 1800,
      }),
    ).toBe('stone');

    expect(
      classifyBeachEnvironment({
        waterKind: 'wetland',
        regionalBiome: 'temperate',
        tempC: 16,
        elevationM: 10,
        slopeDeg: 19,
        treeLineM: 1800,
      }),
    ).toBe('stone');
  });

  it('generates shore pixels around both outer banks and interior islands of manual lakes', () => {
    const lakeWithIsland: AreaCarveBody = {
      kind: 'area',
      id: 10,
      waterKind: 'lake',
      waterY: 5,
      maxDepthM: 4,
      maxCutM: 8,
      bankFalloffM: 20,
      outer: [
        { x: 40, z: 40 },
        { x: 200, z: 40 },
        { x: 200, z: 200 },
        { x: 40, z: 200 },
      ],
      inners: [
        [
          { x: 100, z: 100 },
          { x: 140, z: 100 },
          { x: 140, z: 140 },
          { x: 100, z: 140 },
        ],
      ],
      minX: 40,
      maxX: 200,
      minZ: 40,
      maxZ: 200,
    };

    const buf = buildBeachTextureData({
      bodies: [lakeWithIsland],
      minX: 0,
      minZ: 0,
      sizeM: 240,
      sampleBaseH: () => 5.5,
      sampleSlopeDeg: () => 3,
      regionalBiome: 'temperate',
      latitude: 45,
      treeLineM: 1800,
      texSize: 64,
    });

    // Outer shore just outside x=200 should be painted
    expect(sampleBeachBufferAlpha(buf, 64, 206 / 240, 120 / 240)).toBeGreaterThan(0.5);
    // Island shoreline inside the hole (x=104, z=120) should also be painted
    expect(sampleBeachBufferAlpha(buf, 64, 104 / 240, 120 / 240)).toBeGreaterThan(0.4);
    // Far deep water (x=70, z=120 -> 30m from every shore) stays transparent
    expect(sampleBeachBufferAlpha(buf, 64, 70 / 240, 120 / 240)).toBe(0);
    // Far inland corner stays transparent
    expect(sampleBeachBufferAlpha(buf, 64, 2 / 240, 2 / 240)).toBe(0);
  });
});
