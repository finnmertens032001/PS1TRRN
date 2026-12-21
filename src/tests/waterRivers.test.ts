import { describe, expect, it } from 'vitest';
import {
  buildRiverCarveBodies,
  computeChannelDepthM,
  computeWaterCarveDelta,
  defaultRiverMaxBelowGroundM,
  isotonicNonIncreasing,
  maxRiverCutM,
  medianFilter5,
  WorldWaterRegistry,
  type XZPt,
} from '../terrain/waterModel';
import { clampRiverRibbonBankOffset } from '../world/water';

function makeStraightRiverPts(count: number, stepM = 40): XZPt[] {
  const pts: XZPt[] = [];
  for (let i = 0; i < count; i++) {
    pts.push({ x: i * stepM, z: 0 });
  }
  return pts;
}

function measureMaxRiverCut(
  pts: ReadonlyArray<XZPt>,
  ys: ReadonlyArray<number>,
  widthM: number,
  sampleH: (wx: number, wz: number) => number,
): number {
  const halfW = widthM * 0.5;
  const depthM = computeChannelDepthM(widthM);
  const bodies = buildRiverCarveBodies({
    id: 1,
    kind: 'river',
    pts: pts.slice(),
    ys: ys.slice(),
    halfWidthM: halfW,
    depthM,
  });
  const maxX = Math.max(...pts.map((p) => p.x));
  const corridor = Math.max(halfW * 2.5, bodies[0].bankOuterM + 6);
  let maxCut = 0;
  for (let x = 0; x <= maxX; x += 20) {
    for (let z = -corridor; z <= corridor; z += 2) {
      const cut = computeWaterCarveDelta(x, z, sampleH(x, z), bodies);
      if (cut > maxCut) maxCut = cut;
    }
  }
  return maxCut;
}

describe('River robust profile, carve caps & ribbon bank clamping', () => {
  it('keeps flat valley 1% grade 18 m river max cut around 3.6 m or less', () => {
    const reg = new WorldWaterRegistry();
    const pts = makeStraightRiverPts(12, 40);
    const widthM = 18;
    const sampleH = (x: number) => 100 - x * 0.01;
    const prof = reg.resolveRiverProfile(10, pts, sampleH, widthM * 0.5);
    expect(prof.pending).toBe(false);
    expect(prof.coverage).toBe(1);
    const maxCut = measureMaxRiverCut(prof.pts, prof.ys, widthM, sampleH);
    expect(maxCut).toBeGreaterThan(2.5);
    expect(maxCut).toBeLessThanOrEqual(3.8);
  });

  it('caps 18 m river on a 30 deg cross-slope to max cut <= 5 m', () => {
    const reg = new WorldWaterRegistry();
    const pts = makeStraightRiverPts(12, 40);
    const widthM = 18;
    const grad = Math.tan((30 * Math.PI) / 180);
    const sampleH = (x: number, z: number) => 100 - x * 0.01 + z * grad;
    const prof = reg.resolveRiverProfile(11, pts, sampleH, widthM * 0.5);
    expect(prof.pending).toBe(false);
    const maxCut = measureMaxRiverCut(prof.pts, prof.ys, widthM, sampleH);
    expect(maxCut).toBeLessThanOrEqual(5.0);
  });

  it('caps 60 m river on a 20 deg cross-slope to max cut <= 7 m', () => {
    const reg = new WorldWaterRegistry();
    const pts = makeStraightRiverPts(12, 40);
    const widthM = 60;
    const grad = Math.tan((20 * Math.PI) / 180);
    const sampleH = (x: number, z: number) => 100 - x * 0.01 + z * grad;
    const prof = reg.resolveRiverProfile(12, pts, sampleH, widthM * 0.5);
    expect(prof.pending).toBe(false);
    const maxCut = measureMaxRiverCut(prof.pts, prof.ys, widthM, sampleH);
    expect(maxCut).toBeLessThanOrEqual(7.0);
  });

  it('survives 2-3 bad samples 150 m low without digging a trench or exceeding RIVER_MAX_BELOW_GROUND_M', () => {
    const reg = new WorldWaterRegistry();
    const pts = makeStraightRiverPts(16, 40);
    const widthM = 18;
    const halfW = widthM * 0.5;
    const depthM = computeChannelDepthM(widthM);
    const maxBelow = defaultRiverMaxBelowGroundM(halfW);

    // 2 bad samples (completely eliminated by window-5 median)
    const sample2 = (x: number) => {
      const base = 100 - x * 0.01;
      if (x === 240 || x === 280) return base - 150;
      return base;
    };
    const prof2 = reg.resolveRiverProfile(13, pts, sample2, halfW);
    expect(prof2.pending).toBe(false);
    for (let i = 0; i < prof2.pts.length; i++) {
      const g = sample2(prof2.pts[i].x);
      expect(g - prof2.ys[i]).toBeLessThanOrEqual(maxBelow + 1e-4);
    }
    const maxCut2 = measureMaxRiverCut(prof2.pts, prof2.ys, widthM, sample2);
    expect(maxCut2).toBeLessThanOrEqual(maxRiverCutM(depthM) + 1e-4);
    expect(maxCut2).toBeLessThanOrEqual(depthM + 1.0 + 1e-4);

    // 3 consecutive bad samples (caught by isotonic + RIVER_MAX_BELOW_GROUND_M clamp + carve cap)
    const sample3 = (x: number) => {
      const base = 100 - x * 0.01;
      if (x === 240 || x === 280 || x === 320) return base - 150;
      return base;
    };
    const prof3 = reg.resolveRiverProfile(14, pts, sample3, halfW);
    expect(prof3.pending).toBe(false);
    for (let i = 0; i < prof3.pts.length; i++) {
      const g = sample3(prof3.pts[i].x);
      expect(g - prof3.ys[i]).toBeLessThanOrEqual(maxBelow + 1e-4);
    }
    const maxCut3 = measureMaxRiverCut(prof3.pts, prof3.ys, widthM, sample3);
    expect(maxCut3).toBeLessThanOrEqual(depthM + 1.0 + 1e-4);

    // Verify downstream profile recovers cleanly (not dragged down to -50 m)
    const lastG = sample3(prof3.pts[prof3.pts.length - 1].x);
    expect(prof3.ys[prof3.ys.length - 1]).toBeGreaterThan(lastG - maxBelow - 0.1);
  });

  it('marks rivers with < 70% valid samples pending, does not cache, and resolves once complete', () => {
    const reg = new WorldWaterRegistry();
    const pts = makeStraightRiverPts(10, 40);
    const halfW = 9;

    // Only 5/10 valid -> pending
    const partial = reg.resolveRiverProfile(
      15,
      pts,
      (x) => (x < 200 ? 100 - x * 0.01 : null),
      halfW,
    );
    expect(partial.pending).toBe(true);
    expect(partial.coverage).toBeCloseTo(0.5, 4);
    expect(partial.ys.length).toBe(0);

    // 8/10 valid -> resolves via gap interpolation, NOT permanently cached (coverage < 1)
    const nearComplete = reg.resolveRiverProfile(
      15,
      pts,
      (x) => (x === 160 || x === 200 ? null : 100 - x * 0.01),
      halfW,
    );
    expect(nearComplete.pending).toBe(false);
    expect(nearComplete.coverage).toBeCloseTo(0.8, 4);

    // Complete with different elevations -> MUST recompute (not serve stale nearComplete)
    const full = reg.resolveRiverProfile(
      15,
      pts,
      (x) => 140 - x * 0.01,
      halfW,
    );
    expect(full.pending).toBe(false);
    expect(full.coverage).toBe(1);
    expect(full.ys[0]).toBeGreaterThan(130);

    // Subsequent call with identical signature uses cached complete profile
    const cached = reg.resolveRiverProfile(15, pts, () => 50, halfW);
    expect(cached.ys).toEqual(full.ys);
  });

  it.each([10, 20, 30])('pulls ribbon bank vertices inward so hang <= 0.5 m on a %i deg cross-slope', (slopeDeg) => {
    const halfW = 9;
    const grad = Math.tan((slopeDeg * Math.PI) / 180);
    const centerGround = 100;
    const waterY = centerGround - 0.35;
    const sampleH = (_wx: number, wz: number) => centerGround + wz * grad;

    // Downhill bank (-Z) must pull inward so waterY - ground <= 0.5 m
    const leftOff = clampRiverRibbonBankOffset(0, 0, waterY, 0, -1, halfW, sampleH);
    const leftGround = sampleH(0, -leftOff);
    expect(waterY - leftGround).toBeLessThanOrEqual(0.5 + 1e-3);
    expect(leftOff).toBeLessThan(halfW);

    // Uphill bank (+Z) is above water, so leave it completely untouched at halfW
    const rightOff = clampRiverRibbonBankOffset(0, 0, waterY, 0, 1, halfW, sampleH);
    expect(rightOff).toBe(halfW);
  });

  it('medianFilter5 and isotonicNonIncreasing behave correctly on isolated dips', () => {
    expect(medianFilter5([10, 10, -100, 10, 10])).toEqual([10, 10, 10, 10, 10]);
    const iso = isotonicNonIncreasing([10, 9, 4, 8, 7]);
    for (let i = 1; i < iso.length; i++) {
      expect(iso[i]).toBeLessThanOrEqual(iso[i - 1] + 1e-6);
    }
    // PAV pools [4,8,7] -> mean 6.333, never drops whole tail to 4
    expect(iso[4]).toBeGreaterThan(6.0);
  });
});
