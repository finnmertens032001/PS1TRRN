/**
 * Three.js DataTexture factories for bounded-world z13 tile maps and
 * per-cell hi-res imagery crops (used inside the player's hi-res radius).
 */

import * as THREE from 'three';
import type { TileData } from '../worldBake/types';
import type { CellSpec } from './types';

export function makeTileSatTexture(tile: TileData): THREE.DataTexture {
  const img = tile.imagery.stylized ?? tile.imagery.naturalized;
  const tex = new THREE.DataTexture(
    new Uint8Array(img.data),
    img.width,
    img.height,
    THREE.RGBAFormat,
  );
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function makeForestDensityTexture(tile: TileData): THREE.DataTexture {
  const sz = tile.forest.size;
  const tex = new THREE.DataTexture(tile.forest.density, sz, sz, THREE.RedFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function makeWaterBedTexture(tile: TileData): THREE.DataTexture {
  const wm = tile.waterMask;
  const tex = new THREE.DataTexture(wm.data, wm.width, wm.height, THREE.RedFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function makeManualWaterBedTexture(buf: Uint8Array, size: number): THREE.DataTexture {
  const tex = new THREE.DataTexture(buf, size, size, THREE.RedFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/** Crops a crisp per-cell sub-texture from the parent tile's naturalized imagery. */
export function makeCellHiResTexture(tile: TileData, cell: CellSpec): THREE.DataTexture {
  const src = tile.imagery.naturalized;
  const x0 = Math.max(0, Math.floor(cell.u0 * src.width));
  const x1 = Math.min(src.width, Math.max(x0 + 1, Math.ceil(cell.u1 * src.width)));
  const y0 = Math.max(0, Math.floor(cell.v0 * src.height));
  const y1 = Math.min(src.height, Math.max(y0 + 1, Math.ceil(cell.v1 * src.height)));
  const cw = x1 - x0;
  const ch = y1 - y0;
  const buf = new Uint8Array(cw * ch * 4);
  const rowBytes = cw * 4;
  for (let y = 0; y < ch; y++) {
    const srcStart = ((y0 + y) * src.width + x0) * 4;
    buf.set(src.data.subarray(srcStart, srcStart + rowBytes), y * rowBytes);
  }
  const tex = new THREE.DataTexture(buf, cw, ch, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}
