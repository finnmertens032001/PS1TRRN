import { describe, expect, it } from 'vitest';
import { extractEdgeStrip, stylizeSatelliteBuffer } from '../data/satStyle';
import type { RgbaImage } from '../data/types';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import { chebyshevTileDistance } from '../terrain/chunkManager';

function makePatternImage(w: number, h: number, seed: number): RgbaImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      data[i] = (x * 7 + y * 3 + seed * 31) & 255;
      data[i + 1] = (x * 5 + y * 11 + seed * 17) & 255;
      data[i + 2] = (x * 3 + y * 13 + seed * 43) & 255;
      data[i + 3] = 255;
    }
  }
  return { width: w, height: h, data };
}

describe('extractEdgeStrip visual parity', () => {
  it('produces byte-identical stylize output to full neighbor buffers', () => {
    const center = makePatternImage(64, 64, 1);
    const north = makePatternImage(64, 64, 2);
    const south = makePatternImage(64, 64, 3);
    const west = makePatternImage(64, 64, 4);
    const east = makePatternImage(64, 64, 5);

    const fullResult = stylizeSatelliteBuffer(
      center,
      32,
      EARTHY_TERRAIN_PALETTE,
      0.28,
      0.14,
      { north, south, west, east },
    );

    const stripResult = stylizeSatelliteBuffer(
      center,
      32,
      EARTHY_TERRAIN_PALETTE,
      0.28,
      0.14,
      {
        north: extractEdgeStrip(north, 'north', 32),
        south: extractEdgeStrip(south, 'south', 32),
        west: extractEdgeStrip(west, 'west', 32),
        east: extractEdgeStrip(east, 'east', 32),
      },
    );

    expect(extractEdgeStrip(north, 'north', 32).height).toBe(1);
    expect(extractEdgeStrip(south, 'south', 32).height).toBe(1);
    expect(extractEdgeStrip(west, 'west', 32).width).toBe(1);
    expect(extractEdgeStrip(east, 'east', 32).width).toBe(1);
    expect(stripResult.data).toEqual(fullResult.data);
  });
});

describe('chebyshevTileDistance', () => {
  it('computes max axis distance and wraps horizontally across antimeridian', () => {
    expect(chebyshevTileDistance({ z: 13, x: 100, y: 200 }, { z: 13, x: 100, y: 200 })).toBe(0);
    expect(chebyshevTileDistance({ z: 13, x: 100, y: 200 }, { z: 13, x: 101, y: 201 })).toBe(1);
    expect(chebyshevTileDistance({ z: 13, x: 100, y: 200 }, { z: 13, x: 102, y: 200 })).toBe(2);
    expect(chebyshevTileDistance({ z: 13, x: 0, y: 200 }, { z: 13, x: 8191, y: 201 })).toBe(1);
  });
});
