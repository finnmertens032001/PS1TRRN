import { describe, expect, it } from 'vitest';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import {
  DETAIL_ATLAS_LAYOUT,
  DETAIL_ATLAS_SIZE,
  DETAIL_TILE_SIZE,
  computeTileLinearMeanLuma,
  generateDetailTileBuffer,
  packAtlas2x2,
  type DetailTileKind,
} from '../textures/groundDetail';

const ALL_KINDS: DetailTileKind[] = [
  ...DETAIL_ATLAS_LAYOUT.meadowAtlas,
  ...DETAIL_ATLAS_LAYOUT.earthAtlas,
  ...DETAIL_ATLAS_LAYOUT.forestDetailAtlas,
];

function paletteKeySet(): Set<string> {
  return new Set(EARTHY_TERRAIN_PALETTE.map(([r, g, b]) => `${r},${g},${b}`));
}

describe('groundDetail', () => {
  it('enforces retro texture size limits', () => {
    expect(DETAIL_TILE_SIZE).toBeLessThanOrEqual(128);
    expect(DETAIL_ATLAS_SIZE).toBeLessThanOrEqual(256);
    expect(DETAIL_ATLAS_SIZE).toBe(DETAIL_TILE_SIZE * 2);
  });

  it('generates deterministic, opaque, palette-quantized tiles with texture variance', () => {
    const allowed = paletteKeySet();
    for (const kind of ALL_KINDS) {
      const a = generateDetailTileBuffer(kind, 64);
      const b = generateDetailTileBuffer(kind, 64);
      expect(a.length).toBe(64 * 64 * 4);
      expect(a).toEqual(b);

      const seen = new Set<string>();
      for (let i = 0; i < a.length; i += 4) {
        expect(a[i + 3]).toBe(255);
        const key = `${a[i]},${a[i + 1]},${a[i + 2]}`;
        expect(allowed.has(key)).toBe(true);
        seen.add(key);
      }
      // Every tile should contain multiple distinct palette tones (not flat fill)
      expect(seen.size).toBeGreaterThanOrEqual(4);

      const mean = computeTileLinearMeanLuma(a);
      expect(mean).toBeGreaterThan(0.01);
      expect(mean).toBeLessThan(0.9);
    }
  });

  it('packs 4 tiles into a 2x2 atlas at exact quadrant offsets', () => {
    const tileSize = 16;
    const mk = (r: number, g: number, b: number) => {
      const buf = new Uint8ClampedArray(tileSize * tileSize * 4);
      for (let i = 0; i < buf.length; i += 4) {
        buf[i] = r;
        buf[i + 1] = g;
        buf[i + 2] = b;
        buf[i + 3] = 255;
      }
      return buf;
    };
    const atlas = packAtlas2x2([mk(10, 0, 0), mk(0, 20, 0), mk(0, 0, 30), mk(40, 40, 0)], tileSize);
    const atlasSize = tileSize * 2;
    expect(atlas.length).toBe(atlasSize * atlasSize * 4);
    const px = (x: number, y: number) => {
      const i = (y * atlasSize + x) * 4;
      return [atlas[i], atlas[i + 1], atlas[i + 2], atlas[i + 3]];
    };
    expect(px(0, 0)).toEqual([10, 0, 0, 255]);
    expect(px(tileSize, 0)).toEqual([0, 20, 0, 255]);
    expect(px(0, tileSize)).toEqual([0, 0, 30, 255]);
    expect(px(tileSize, tileSize)).toEqual([40, 40, 0, 255]);
  });

  it('clamps oversized tile requests to DETAIL_TILE_SIZE', () => {
    const buf = generateDetailTileBuffer('shortGrass', 512);
    expect(buf.length).toBe(DETAIL_TILE_SIZE * DETAIL_TILE_SIZE * 4);
  });
});
