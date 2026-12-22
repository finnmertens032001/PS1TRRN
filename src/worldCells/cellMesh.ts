/**
 * Three.js geometry builders for ~256 m world cells with continuous cross-tile
 * seam heights/normals, LOD skirts (preventing T-junction cracks), and a void
 * drop-off wall framing the hard 5x5 world border.
 */

import * as THREE from 'three';
import type { WorldBoundsM, WorldData } from '../worldBake/types';
import { sampleWorldHeight, sampleWorldNormal } from './cellSlicer';
import type { CellSpec } from './types';

function elevationColor(h: number): [number, number, number] {
  // Subtle PSX-friendly neutral vertex tint (imagery carries the true color)
  const snow = Math.max(0, Math.min(1, (h - 1750) / 500));
  const v = 0.96 + snow * 0.08;
  return [v, v, Math.min(1.05, v + snow * 0.03)];
}

/**
 * Builds BufferGeometry for a single cell centered at local (0, 0, 0) in X/Z
 * (world position = cell.centerX, 0, cell.centerZ).
 * When `useLocalUv` is true (hi-res per-cell texture), UVs span [0, 1];
 * otherwise UVs map to the cell's exact sub-rect inside its parent z13 tile texture.
 */
export function buildCellGeometry(
  world: WorldData,
  cell: CellSpec,
  segments: number,
  reliefScale: number,
  useLocalUv: boolean,
  skirtDepthM = 18,
  borderDropM = 280,
  carveFn?: (wx: number, wz: number, baseH: number) => number,
): THREE.BufferGeometry {
  const seg = Math.max(2, Math.round(segments));
  const rowVerts = seg + 1;
  const gridVerts = rowVerts * rowVerts;
  const skirtVerts = rowVerts * 4;
  const totalVerts = gridVerts + skirtVerts;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const uvTiles = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);

  const du = cell.u1 - cell.u0;
  const dv = cell.v1 - cell.v0;

  for (let iz = 0; iz <= seg; iz++) {
    const tz = iz / seg;
    const wz = cell.minZ + tz * cell.sizeM;
    const lz = wz - cell.centerZ;
    // Note: Canvas/DataTexture flipY=true expects v=1 at north (minZ) and v=0 at south (maxZ)
    const vTile = 1 - (cell.v0 + dv * tz);
    const vTex = useLocalUv ? 1 - tz : vTile;

    for (let ix = 0; ix <= seg; ix++) {
      const tx = ix / seg;
      const wx = cell.minX + tx * cell.sizeM;
      const lx = wx - cell.centerX;
      const uTile = cell.u0 + du * tx;
      const uTex = useLocalUv ? tx : uTile;

      const h = sampleWorldHeight(world, wx, wz, reliefScale, carveFn) ?? 0;
      const n = sampleWorldNormal(world, wx, wz, reliefScale, 8, carveFn);
      const [cr, cg, cb] = elevationColor(h);

      const vi = iz * rowVerts + ix;
      positions[vi * 3] = lx;
      positions[vi * 3 + 1] = h;
      positions[vi * 3 + 2] = lz;
      normals[vi * 3] = n.nx;
      normals[vi * 3 + 1] = n.ny;
      normals[vi * 3 + 2] = n.nz;
      uvs[vi * 2] = uTex;
      uvs[vi * 2 + 1] = vTex;
      uvTiles[vi * 2] = uTile;
      uvTiles[vi * 2 + 1] = vTile;
      colors[vi * 3] = cr;
      colors[vi * 3 + 1] = cg;
      colors[vi * 3 + 2] = cb;
    }
  }

  // Indices: main grid + 4 downward edge skirts (deeper along world outer border)
  const mainTris = seg * seg * 2;
  const skirtTris = seg * 4 * 2;
  const indices = new Uint32Array((mainTris + skirtTris) * 3);
  let ptr = 0;

  for (let iz = 0; iz < seg; iz++) {
    for (let ix = 0; ix < seg; ix++) {
      const a = iz * rowVerts + ix;
      const b = a + 1;
      const c = a + rowVerts;
      const d = c + 1;
      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = d;
    }
  }

  // Helper to copy a grid edge vertex downward into the skirt ring
  let skirtCursor = gridVerts;
  const addSkirtEdge = (
    topIdxAt: (i: number) => number,
    dropM: number,
    flipWinding: boolean,
  ) => {
    const start = skirtCursor;
    for (let i = 0; i <= seg; i++) {
      const ti = topIdxAt(i);
      const si = skirtCursor++;
      positions[si * 3] = positions[ti * 3];
      positions[si * 3 + 1] = positions[ti * 3 + 1] - dropM;
      positions[si * 3 + 2] = positions[ti * 3 + 2];
      normals[si * 3] = normals[ti * 3];
      normals[si * 3 + 1] = normals[ti * 3 + 1];
      normals[si * 3 + 2] = normals[ti * 3 + 2];
      uvs[si * 2] = uvs[ti * 2];
      uvs[si * 2 + 1] = uvs[ti * 2 + 1];
      uvTiles[si * 2] = uvTiles[ti * 2];
      uvTiles[si * 2 + 1] = uvTiles[ti * 2 + 1];
      const dark = dropM > skirtDepthM ? 0.25 : 0.72;
      colors[si * 3] = colors[ti * 3] * dark;
      colors[si * 3 + 1] = colors[ti * 3 + 1] * dark;
      colors[si * 3 + 2] = colors[ti * 3 + 2] * dark;
    }
    for (let i = 0; i < seg; i++) {
      const t0 = topIdxAt(i);
      const t1 = topIdxAt(i + 1);
      const s0 = start + i;
      const s1 = start + i + 1;
      if (flipWinding) {
        indices[ptr++] = t0;
        indices[ptr++] = t1;
        indices[ptr++] = s0;
        indices[ptr++] = t1;
        indices[ptr++] = s1;
        indices[ptr++] = s0;
      } else {
        indices[ptr++] = t0;
        indices[ptr++] = s0;
        indices[ptr++] = t1;
        indices[ptr++] = t1;
        indices[ptr++] = s0;
        indices[ptr++] = s1;
      }
    }
  };

  addSkirtEdge((i) => i, cell.borderEdges.north ? borderDropM : skirtDepthM, false);
  addSkirtEdge((i) => seg * rowVerts + i, cell.borderEdges.south ? borderDropM : skirtDepthM, true);
  addSkirtEdge((i) => i * rowVerts, cell.borderEdges.west ? borderDropM : skirtDepthM, true);
  addSkirtEdge((i) => i * rowVerts + seg, cell.borderEdges.east ? borderDropM : skirtDepthM, false);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('uvTile', new THREE.BufferAttribute(uvTiles, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  return geo;
}

/**
 * Builds a subtle outer void apron fading around the hard perimeter of the 5x5 world
 * so nothing exists beyond the border (fog + void drop).
 */
export function buildBorderVoidGroup(
  bounds: WorldBoundsM,
  voidColor = 0x050608,
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'world-border-void';
  const mat = new THREE.MeshBasicMaterial({
    color: voidColor,
    side: THREE.DoubleSide,
    fog: true,
  });

  const apronDepth = 9000;
  const dropY = -260;
  const makeApron = (w: number, d: number, x: number, z: number) => {
    const geo = new THREE.PlaneGeometry(w, d);
    geo.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, dropY, z);
    group.add(m);
  };

  const cx = (bounds.minX + bounds.maxX) * 0.5;
  const cz = (bounds.minZ + bounds.maxZ) * 0.5;
  const fullW = bounds.widthM + apronDepth * 2;
  makeApron(fullW, apronDepth, cx, bounds.minZ - apronDepth * 0.5);
  makeApron(fullW, apronDepth, cx, bounds.maxZ + apronDepth * 0.5);
  makeApron(apronDepth, bounds.depthM, bounds.minX - apronDepth * 0.5, cz);
  makeApron(apronDepth, bounds.depthM, bounds.maxX + apronDepth * 0.5, cz);
  return group;
}
