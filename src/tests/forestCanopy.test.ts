import { describe, expect, it } from 'vitest';
import { ditherBufferToPalette } from '../style/dither';
import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import { computeCanopyLinearMeanLuma, fillForestCanopyBuffer } from '../textures/ground';

function srgbToLinear(c: number): number {
  const s = c / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

describe('forestCanopy relief texture', () => {
  it('generates deterministic, opaque, palette-quantized irregular crown relief', () => {
    const size = 128;
    const a = new Uint8ClampedArray(size * size * 4);
    const b = new Uint8ClampedArray(size * size * 4);
    fillForestCanopyBuffer(a, size);
    fillForestCanopyBuffer(b, size);
    expect(a).toEqual(b);

    ditherBufferToPalette(a, size, size, EARTHY_TERRAIN_PALETTE, 0.35, 26);
    const allowed = new Set(EARTHY_TERRAIN_PALETTE.map(([r, g, b]) => `${r},${g},${b}`));
    const seen = new Set<string>();
    for (let i = 0; i < a.length; i += 4) {
      expect(a[i + 3]).toBe(255);
      const key = `${a[i]},${a[i + 1]},${a[i + 2]}`;
      expect(allowed.has(key)).toBe(true);
      seen.add(key);
    }
    // Irregular crowns with sunlit tops, dark gaps, and birch/larch accents span many tones
    expect(seen.size).toBeGreaterThanOrEqual(10);
  });

  it('normalizes linear relief luminance around 1.0 with healthy contrast', () => {
    const size = 128;
    const buf = new Uint8ClampedArray(size * size * 4);
    fillForestCanopyBuffer(buf, size);
    ditherBufferToPalette(buf, size, size, EARTHY_TERRAIN_PALETTE, 0.35, 26);
    const mean = computeCanopyLinearMeanLuma(buf);
    expect(mean).toBeGreaterThan(0.05);
    expect(mean).toBeLessThan(0.5);

    let relSum = 0;
    let relMin = Infinity;
    let relMax = -Infinity;
    const px = size * size;
    for (let i = 0; i < buf.length; i += 4) {
      const luma =
        0.2126 * srgbToLinear(buf[i]) +
        0.7152 * srgbToLinear(buf[i + 1]) +
        0.0722 * srgbToLinear(buf[i + 2]);
      const rel = luma / mean;
      relSum += rel;
      if (rel < relMin) relMin = rel;
      if (rel > relMax) relMax = rel;
    }
    expect(relSum / px).toBeCloseTo(1.0, 2);
    expect(relMax - relMin).toBeGreaterThan(0.6);
  });

  it('wraps seamlessly across opposite edges', () => {
    const size = 128;
    const buf = new Uint8ClampedArray(size * size * 4);
    fillForestCanopyBuffer(buf, size);
    const edgeDiff = (i1: number, i2: number) =>
      Math.abs(buf[i1] - buf[i2]) + Math.abs(buf[i1 + 1] - buf[i2 + 1]) + Math.abs(buf[i1 + 2] - buf[i2 + 2]);
    let lrSum = 0;
    let tbSum = 0;
    for (let i = 0; i < size; i++) {
      lrSum += edgeDiff((i * size + 0) * 4, (i * size + (size - 1)) * 4);
      tbSum += edgeDiff(i * 4, ((size - 1) * size + i) * 4);
    }
    // Average RGB Manhattan diff across wrapped borders stays low (no hard seam)
    expect(lrSum / size).toBeLessThan(45);
    expect(tbSum / size).toBeLessThan(45);
  });
});
