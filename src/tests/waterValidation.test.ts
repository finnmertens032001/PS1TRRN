import { describe, expect, it } from 'vitest';
import { metersPerPixel, tileToLatLon } from '../core/geo';
import { naturalizeSatelliteBuffer } from '../data/naturalize';
import type { DemTile, RgbaImage } from '../data/types';
import {
  analyzeWaterPolygon,
  buildAreaCarveBody,
  buildConformingAreaMeshXZ,
  buildRiverCarveBodies,
  computePolygonSignature,
  computeStableImageryWaterId,
  computeWaterCarveDelta,
  findAreaSpillLevel,
  WorldWaterRegistry,
  type XZPt,
} from '../terrain/waterModel';

function makeRectRing(cx: number, cz: number, halfW: number, halfH: number, segsPerSide = 12): XZPt[] {
  const pts: XZPt[] = [];
  for (let i = 0; i < segsPerSide; i++) {
    pts.push({ x: cx - halfW + (2 * halfW * i) / segsPerSide, z: cz - halfH });
  }
  for (let i = 0; i < segsPerSide; i++) {
    pts.push({ x: cx + halfW, z: cz - halfH + (2 * halfH * i) / segsPerSide });
  }
  for (let i = 0; i < segsPerSide; i++) {
    pts.push({ x: cx + halfW - (2 * halfW * i) / segsPerSide, z: cz + halfH });
  }
  for (let i = 0; i < segsPerSide; i++) {
    pts.push({ x: cx - halfW, z: cz + halfH - (2 * halfH * i) / segsPerSide });
  }
  return pts;
}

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

function makeDemWithSlope(size: number, tileSizeM: number, baseElevM: number, slopeDeg: number): DemTile {
  const heights = new Float32Array(size * size);
  const grad = Math.tan((slopeDeg * Math.PI) / 180);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const xm = (x / Math.max(1, size - 1)) * tileSizeM;
      heights[y * size + x] = baseElevM + xm * grad;
    }
  }
  return {
    key: '13/4600/2900',
    z: 13,
    x: 4600,
    y: 2900,
    width: size,
    height: size,
    heights,
    isFallback: true,
  };
}

describe('Task A: DEM-gated imagery water classification', () => {
  const tile = { z: 13, x: 4600, y: 2900 };
  const centerLat = tileToLatLon(tile.x + 0.5, tile.y + 0.5, tile.z).lat;
  const tileSizeM = metersPerPixel(centerLat, tile.z) * 256;

  it('rejects dark-blue smooth imagery on a 25 deg DEM slope', () => {
    const img = makeSolidImage(64, 64, 20, 35, 80);
    const dem = makeDemWithSlope(64, tileSizeM, 300, 25);
    const res = naturalizeSatelliteBuffer(img, { tile, dem });
    let waterPx = 0;
    for (let i = 0; i < res.waterMask.length; i++) waterPx += res.waterMask[i];
    expect(waterPx).toBe(0);
  });

  it('keeps dark-blue smooth imagery on a flat DEM as water', () => {
    const img = makeSolidImage(64, 64, 20, 35, 80);
    const dem = makeDemWithSlope(64, tileSizeM, 300, 0);
    const res = naturalizeSatelliteBuffer(img, { tile, dem });
    let waterPx = 0;
    for (let i = 0; i < res.waterMask.length; i++) waterPx += res.waterMask[i];
    expect(waterPx).toBeGreaterThan(0);
  });
});

describe('Task B: analyzeWaterPolygon', () => {
  it('rejects an imagery patch on a 15 deg slope', () => {
    const ring = makeRectRing(0, 0, 50, 50);
    const grad = Math.tan((15 * Math.PI) / 180);
    const res = analyzeWaterPolygon(ring, (x) => 100 + x * grad, { kind: 'imagery' });
    expect(res.valid).toBe(false);
    expect(res.pending).toBe(false);
    expect(res.steep).toBe(true);
    expect(res.reason === 'high_shore_spread' || res.reason === 'high_interior_slope').toBe(true);
  });

  it('accepts a flat lake and sets level to median shore minus 0.15 m', () => {
    const ring = makeRectRing(0, 0, 50, 50);
    const res = analyzeWaterPolygon(ring, () => 100, { kind: 'imagery' });
    expect(res.valid).toBe(true);
    expect(res.pending).toBe(false);
    expect(res.steep).toBe(false);
    expect(res.level).toBeCloseTo(99.85, 4);
    expect(res.coverage).toBe(1);
  });

  it('returns pending when coverage is low', () => {
    const ring = makeRectRing(0, 0, 50, 50);
    const res = analyzeWaterPolygon(ring, (x) => (x < 0 ? 100 : null), { kind: 'lake' });
    expect(res.pending).toBe(true);
    expect(res.valid).toBe(false);
    expect(res.coverage).toBeLessThan(0.7);
  });
});

describe('Task C: WorldWaterRegistry signature & stable imagery IDs', () => {
  it('invalidates cached lake level when polygon signature changes and ignores partial coverage cache writes', () => {
    const reg = new WorldWaterRegistry();
    const ringA = makeRectRing(0, 0, 50, 50);
    const ringB = makeRectRing(40, 0, 60, 60);
    const sigA = computePolygonSignature(ringA);
    const sigB = computePolygonSignature(ringB);
    expect(sigA).not.toBe(sigB);

    const lvlA = reg.resolveLakeLevel(42, 'lake', [100, 100, 100], { sig: sigA, coverage: 1.0 });
    expect(lvlA).toBeCloseTo(99.85, 4);

    // Same signature returns cached level even with different shore array
    const cached = reg.resolveLakeLevel(42, 'lake', [200, 200, 200], { sig: sigA, coverage: 1.0 });
    expect(cached).toBeCloseTo(lvlA, 4);

    // Partial coverage with new signature does NOT poison cache
    const partial = reg.resolveLakeLevel(42, 'lake', [150, 150, 150], { sig: sigB, coverage: 0.75 });
    expect(partial).toBeCloseTo(149.85, 4);

    // Full coverage with new signature updates cache to the new geometry's level
    const updated = reg.resolveLakeLevel(42, 'lake', [120, 120, 120], { sig: sigB, coverage: 1.0 });
    expect(updated).toBeCloseTo(119.85, 4);
    expect(reg.getLakeLevel(42)).toBeCloseTo(119.85, 4);
  });

  it('produces a stable imagery ID across minor re-vectorization shifts', () => {
    const ring1 = makeRectRing(100, -200, 50, 40, 8);
    // Shift vertices slightly (~1 m) and change vertex count (12 segments per side)
    const ring2 = makeRectRing(101.2, -199.1, 51, 39.5, 12);
    const id1 = computeStableImageryWaterId('13/4600/2900', ring1);
    const id2 = computeStableImageryWaterId('13/4600/2900', ring2);
    expect(id1).toBeLessThan(-2_000_000);
    expect(id1).toBe(id2);
  });
});

describe('Task D: area carve caps', () => {
  it('caps carving on a 25 deg slope so no wall exceeds 3 m', () => {
    const ring = makeRectRing(0, 0, 50, 50);
    const grad = Math.tan((25 * Math.PI) / 180);
    const sampleH = (x: number) => 200 + x * grad;
    const analysis = analyzeWaterPolygon(ring, sampleH, { kind: 'lake' });
    expect(analysis.valid).toBe(true);
    expect(analysis.steep).toBe(true);

    const body = buildAreaCarveBody(
      { id: 99, kind: 'lake', waterY: analysis.level, outer: ring, inners: [] },
      { steep: analysis.steep },
    );
    expect(body.maxCutM).toBeLessThanOrEqual(2.5);

    let maxDelta = 0;
    for (let z = -90; z <= 90; z += 5) {
      for (let x = -90; x <= 90; x += 5) {
        const d = computeWaterCarveDelta(x, z, sampleH(x), [body]);
        if (d > maxDelta) maxDelta = d;
      }
    }
    expect(maxDelta).toBeLessThanOrEqual(3.0);
  });

  it('still carves a recessed bowl for a flat lake with bank wall <= ~2.5 m', () => {
    const ring = makeRectRing(0, 0, 50, 50);
    const body = buildAreaCarveBody({
      id: 100,
      kind: 'lake',
      waterY: 99.85,
      outer: ring,
      inners: [],
    });
    const centerDelta = computeWaterCarveDelta(0, 0, 100, [body]);
    expect(centerDelta).toBeGreaterThan(0.5);
    expect(centerDelta).toBeLessThanOrEqual(5.0);

    // Check outside shore bank drop across 1 m steps stays well-behaved
    const shoreDelta = computeWaterCarveDelta(50.5, 0, 100, [body]);
    expect(shoreDelta).toBeLessThanOrEqual(2.1);
  });
});

describe('Follow-up 1-5: conforming area water, spill level, slicing & river bank clamp', () => {
  it.each([5, 15, 25])('leaves no plate edge hanging > 0.5 m over a drop on a %i deg slope', (slopeDeg) => {
    const ring = makeRectRing(0, 0, 60, 60, 12);
    const grad = Math.tan((slopeDeg * Math.PI) / 180);
    const sampleH = (x: number) => 200 + x * grad;
    const mesh = buildConformingAreaMeshXZ(
      { id: 200 + slopeDeg, kind: 'lake', waterY: 199.85, outer: ring, inners: [] },
      sampleH,
      { cellSizeM: 14, maxVerts: 4000 },
    );
    expect(mesh.isFlat).toBe(false);
    // Any emitted triangle vertex sitting on an exposed edge (shore < 0.16) must never hang > 0.5 m
    for (let i = 0; i < mesh.pos.length / 3; i++) {
      if (mesh.shore[i] >= 0.16) continue;
      const x = mesh.pos[i * 3];
      const y = mesh.pos[i * 3 + 1];
      const z = mesh.pos[i * 3 + 2];
      const h = sampleH(x);
      expect(y - h).toBeLessThanOrEqual(0.5 + 1e-3);
    }
    // Check boundary of spill-clamped level as well
    const spill = findAreaSpillLevel(ring, [], 199.85, sampleH, { cellSizeM: 14 });
    expect(spill.spilled).toBe(true);
    expect(spill.level).toBeLessThan(199.85);
  });

  it('lowers water level to pour height for a bowl lake with a low outlet notch', () => {
    const ring = makeRectRing(0, 0, 60, 60, 12);
    // Bowl bottom at 96 m, rim at 105 m, except an outlet notch around x=+60, z=0 dipping to 100.5 m
    const sampleH = (x: number, z: number) => {
      const r = Math.hypot(x, z);
      const base = 96 + Math.min(9, (r / 52) * 9);
      const notch = Math.exp(-((x - 60) * (x - 60) + z * z) / 260) * 5.0;
      return base - notch;
    };
    const spill = findAreaSpillLevel(ring, [], 104.5, sampleH, { cellSizeM: 12 });
    expect(spill.spilled).toBe(true);
    expect(spill.contained).toBe(true);
    expect(spill.level).toBeLessThan(102.0);
    expect(spill.level).toBeGreaterThan(96.5);

    const mesh = buildConformingAreaMeshXZ(
      { id: 301, kind: 'lake', waterY: 104.5, outer: ring, inners: [] },
      sampleH,
      { cellSizeM: 12, maxVerts: 4000 },
    );
    expect(mesh.contained).toBe(true);
    expect(mesh.spilled).toBe(true);
    expect(mesh.idx.length).toBeGreaterThan(0);
    expect(mesh.level).toBeLessThan(102.0);
    for (let i = 0; i < mesh.pos.length / 3; i++) {
      if (mesh.shore[i] >= 0.16) continue;
      const x = mesh.pos[i * 3];
      const y = mesh.pos[i * 3 + 1];
      const z = mesh.pos[i * 3 + 2];
      expect(y - sampleH(x, z)).toBeLessThanOrEqual(0.5 + 1e-3);
    }
  });

  it('slices large sloped riverbank polygons into ~128 m monotonic cells', () => {
    const ring = makeRectRing(200, 0, 200, 40, 16);
    // Gentle valley descending 6 m from x=0 to x=400 with slight bank dip
    const sampleH = (x: number, z: number) => 106 - x * 0.015 + Math.abs(z) * 0.02;
    const mesh = buildConformingAreaMeshXZ(
      { id: 302, kind: 'riverbank', waterY: 102.85, outer: ring, inners: [] },
      sampleH,
      { cellSizeM: 14, maxVerts: 4000 },
    );
    expect(mesh.isFlat).toBe(false);
    expect(mesh.sliced).toBe(true);
    expect(mesh.sliceCount).toBeGreaterThan(1);
    expect(mesh.idx.length).toBeGreaterThan(0);
    for (let i = 0; i < mesh.pos.length / 3; i++) {
      if (mesh.shore[i] >= 0.16) continue;
      const x = mesh.pos[i * 3];
      const y = mesh.pos[i * 3 + 1];
      const z = mesh.pos[i * 3 + 2];
      expect(y - sampleH(x, z)).toBeLessThanOrEqual(0.5 + 1e-3);
    }
  });

  it('keeps flat-lake and sea cases unchanged (isFlat: true)', () => {
    const ring = makeRectRing(0, 0, 50, 50, 12);
    const flatLake = buildConformingAreaMeshXZ(
      { id: 401, kind: 'lake', waterY: 99.85, outer: ring, inners: [] },
      () => 100,
      { cellSizeM: 14 },
    );
    expect(flatLake.isFlat).toBe(true);
    expect(flatLake.contained).toBe(true);
    expect(flatLake.spilled).toBe(false);
    expect(flatLake.level).toBeCloseTo(99.85, 4);

    const sea = buildConformingAreaMeshXZ(
      { id: 402, kind: 'sea', waterY: 0, outer: ring, inners: [] },
      () => -5,
      { cellSizeM: 14 },
    );
    expect(sea.isFlat).toBe(true);
    expect(sea.contained).toBe(true);
    expect(sea.level).toBe(0);
  });

  it('determines river flow direction from full DEM trend even with an endpoint spike', () => {
    const reg = new WorldWaterRegistry();
    // 6-point river running uphill in input order, BUT with a bridge spike at the last point
    // so naive end-to-start difference would be wrong/negative while full DEM slopes strongly uphill (+12.5 m).
    const pts: XZPt[] = [
      { x: 0, z: 0 },
      { x: 100, z: 0 },
      { x: 200, z: 0 },
      { x: 300, z: 0 },
      { x: 400, z: 0 },
      { x: 500, z: 0 },
    ];
    const valleySample = (x: number) => {
      const along = 100 + x * 0.025; // rises +12.5 m along x
      const spike = x === 500 ? -16 : 0; // misleading endpoint drop
      return along + spike;
    };
    const halfW = 10;
    const prof = reg.resolveRiverProfile(888, pts, valleySample, halfW);
    expect(prof.pending).toBe(false);
    // Must reverse so flow starts at x=500 (high end of overall trend) toward x=0 (low end)
    expect(prof.pts[0].x).toBe(500);
    expect(prof.pts[prof.pts.length - 1].x).toBe(0);
    const carveBodies = buildRiverCarveBodies({
      id: 888,
      kind: 'river',
      pts: prof.pts,
      ys: prof.ys,
      halfWidthM: halfW,
      depthM: 2.5,
    });
    expect(carveBodies.length).toBe(pts.length - 1);
    expect(carveBodies[0].bankOuterM - halfW).toBeGreaterThanOrEqual(
      (2.5 + 1.0) / Math.tan((35 * Math.PI) / 180) - 1e-4,
    );
  });
});
