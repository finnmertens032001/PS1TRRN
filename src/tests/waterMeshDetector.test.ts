import { describe, expect, it } from 'vitest';
import { WaterMeshDetector } from '../world/waterMeshDetector';

function makeQuadMesh(minX: number, minZ: number, maxX: number, maxZ: number, yA: number, yB = yA) {
  // Slopes along Z from yA (minZ) to yB (maxZ)
  const positions = new Float32Array([
    minX, yA, minZ,
    maxX, yA, minZ,
    minX, yB, maxZ,
    maxX, yB, maxZ,
  ]);
  const indices = new Uint32Array([0, 2, 1, 1, 2, 3]);
  return { positions, indices };
}

describe('WaterMeshDetector', () => {
  it('detects points inside water mesh triangles with interpolated surface height', () => {
    const det = new WaterMeshDetector(64);
    const quad = makeQuadMesh(0, 0, 100, 200, 20, 10);
    const bounds = det.setChunkMesh('c0', quad.positions, quad.indices);

    expect(bounds).toEqual({ minX: 0, minZ: 0, maxX: 100, maxZ: 200 });
    expect(det.getTriangleCount()).toBe(2);

    const hit = det.detectWaterAt(50, 100, 14, 0);
    expect(hit).not.toBeNull();
    expect(hit!.inside).toBe(true);
    expect(hit!.waterY).toBeCloseTo(15, 3);
    expect(det.getWaterHeightAt(50, 100)).toBeCloseTo(15, 3);

    // Dry point well outside
    expect(det.isOnWaterMesh(150, 100, 15, 3)).toBe(false);
    expect(det.getWaterHeightAt(150, 100)).toBeNull();
  });

  it('inhibits vegetation within the shoreline margin around a water mesh', () => {
    const det = new WaterMeshDetector(64);
    const quad = makeQuadMesh(100, 100, 200, 200, 5);
    det.setChunkMesh('lake', quad.positions, quad.indices);

    // 2 m outside east edge -> blocked for tree margin (3 m), allowed for undergrowth (1.5 m)
    expect(det.isOnWaterMesh(202, 150, 5.2, 3.0)).toBe(true);
    expect(det.isOnWaterMesh(202, 150, 5.2, 1.5)).toBe(false);
    // 4 m outside -> allowed for trees
    expect(det.isOnWaterMesh(204, 150, 5.2, 3.0)).toBe(false);
  });

  it('ignores water meshes far below high cliffs/overhangs while catching submerged/shoreline ground', () => {
    const det = new WaterMeshDetector(64);
    const quad = makeQuadMesh(0, 0, 100, 100, 0);
    det.setChunkMesh('sea', quad.positions, quad.indices);

    // Submerged (-2 m) and near-shore (+1.0 m) are inhibited
    expect(det.isOnWaterMesh(50, 50, -2, 3)).toBe(true);
    expect(det.isOnWaterMesh(50, 50, 1.0, 3)).toBe(true);
    // High plateau (+30 m) is NOT inhibited
    expect(det.isOnWaterMesh(50, 50, 30, 3)).toBe(false);
    // Sloped coastal bank (+4 m, 10 m outside edge) IS inhibited with beach setback (margin 14 m, maxAboveWaterM 6.5 m)
    expect(det.isOnWaterMesh(110, 50, 4.0, 14.0, 6.5)).toBe(true);
    // High clifftop (+25 m, 10 m outside edge) stays allowed
    expect(det.isOnWaterMesh(110, 50, 25.0, 14.0, 6.5)).toBe(false);
  });

  it('cleanly updates, removes, and clears chunk meshes in the spatial index', () => {
    const det = new WaterMeshDetector(64);
    const q1 = makeQuadMesh(0, 0, 80, 80, 12);
    const q2 = makeQuadMesh(80, 0, 160, 80, 12);
    det.setChunkMesh('a', q1.positions, q1.indices);
    det.setChunkMesh('b', q2.positions, q2.indices);
    expect(det.getTriangleCount()).toBe(4);
    expect(det.isOnWaterMesh(40, 40, 10, 0)).toBe(true);
    expect(det.isOnWaterMesh(120, 40, 10, 0)).toBe(true);

    // Remove chunk 'a' — chunk 'b' stays intact
    const removedBounds = det.removeChunk('a');
    expect(removedBounds).toEqual({ minX: 0, minZ: 0, maxX: 80, maxZ: 80 });
    expect(det.getTriangleCount()).toBe(2);
    expect(det.isOnWaterMesh(40, 40, 10, 0)).toBe(false);
    expect(det.isOnWaterMesh(120, 40, 10, 0)).toBe(true);

    det.clear();
    expect(det.getTriangleCount()).toBe(0);
    expect(det.isOnWaterMesh(120, 40, 10, 0)).toBe(false);
  });
});
