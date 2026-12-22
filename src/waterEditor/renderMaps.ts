/**
 * Offscreen north-up map builders for the Water Editor:
 * - Satellite mosaic (stitched from tile naturalized imagery)
 * - Hillshaded elevation / height view (NW sun + muted hypsometric ramp + subtle contour lines)
 */

import type { WorldData } from '../worldBake/types';
import { sampleWorldHeight } from '../worldCells/cellSlicer';

export interface EditorBaseMaps {
  satellite: HTMLCanvasElement;
  height: HTMLCanvasElement;
  widthPx: number;
  heightPx: number;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/** Muted earthy elevation ramp matching the PS1 aesthetic (sRGB 0..255). */
function hypsometricColor(t: number, hM: number): [number, number, number] {
  if (hM <= 0.1) {
    // Lowland/below sea level hint
    return [46, 62, 74];
  }
  const stops: ReadonlyArray<[number, number, number, number]> = [
    [0.0, 62, 88, 60],
    [0.2, 92, 114, 72],
    [0.45, 134, 128, 86],
    [0.7, 138, 112, 86],
    [0.88, 152, 146, 138],
    [1.0, 214, 218, 222],
  ];
  const ct = t < 0 ? 0 : t > 1 ? 1 : t;
  for (let i = 1; i < stops.length; i++) {
    if (ct <= stops[i][0]) {
      const a = stops[i - 1];
      const b = stops[i];
      const u = (ct - a[0]) / Math.max(1e-6, b[0] - a[0]);
      return [
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
        a[3] + (b[3] - a[3]) * u,
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

function pickContourStepM(rangeM: number): number {
  if (rangeM <= 40) return 5;
  if (rangeM <= 120) return 10;
  if (rangeM <= 320) return 25;
  if (rangeM <= 800) return 50;
  if (rangeM <= 1800) return 100;
  return 200;
}

export function buildEditorBaseMaps(world: WorldData, maxSizePx = 1280): EditorBaseMaps {
  const gs = world.gridSize;
  const firstImg = world.tiles[0]?.imagery.naturalized;
  const srcTileW = firstImg?.width ?? 256;
  const tilePx = Math.max(64, Math.min(256, Math.floor(maxSizePx / gs), srcTileW));
  const widthPx = tilePx * gs;
  const heightPx = tilePx * gs;

  // 1. North-up stitched satellite imagery
  const satellite = document.createElement('canvas');
  satellite.width = widthPx;
  satellite.height = heightPx;
  const satCtx = satellite.getContext('2d')!;
  const satOut = satCtx.createImageData(widthPx, heightPx);
  const sData = satOut.data;

  for (let gy = 0; gy < gs; gy++) {
    for (let gx = 0; gx < gs; gx++) {
      const tile = world.tiles[gy * gs + gx];
      if (!tile) continue;
      const src = tile.imagery.naturalized;
      for (let py = 0; py < tilePx; py++) {
        const sy = Math.min(src.height - 1, Math.floor(((py + 0.5) * src.height) / tilePx));
        const rowOff = (gy * tilePx + py) * widthPx + gx * tilePx;
        for (let px = 0; px < tilePx; px++) {
          const sx = Math.min(src.width - 1, Math.floor(((px + 0.5) * src.width) / tilePx));
          const si = (sy * src.width + sx) * 4;
          const di = (rowOff + px) * 4;
          sData[di] = src.data[si];
          sData[di + 1] = src.data[si + 1];
          sData[di + 2] = src.data[si + 2];
          sData[di + 3] = 255;
        }
      }
    }
  }
  satCtx.putImageData(satOut, 0, 0);

  // 2. North-up hillshaded heightmap (capped at 640px for fast generation, crisp when scaled)
  const hTilePx = Math.min(128, tilePx);
  const hW = hTilePx * gs;
  const hH = hTilePx * gs;
  const height = document.createElement('canvas');
  height.width = hW;
  height.height = hH;
  const hCtx = height.getContext('2d')!;
  const hOut = hCtx.createImageData(hW, hH);
  const hData = hOut.data;

  const b = world.worldBounds;
  const elevBuf = new Float32Array(hW * hH);
  let minH = Infinity;
  let maxH = -Infinity;

  for (let py = 0; py < hH; py++) {
    const wz = b.minZ + ((py + 0.5) / hH) * b.depthM;
    for (let px = 0; px < hW; px++) {
      const wx = b.minX + ((px + 0.5) / hW) * b.widthM;
      const h = sampleWorldHeight(world, wx, wz, 1) ?? 0;
      elevBuf[py * hW + px] = h;
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
    }
  }

  const rangeM = Math.max(1, maxH - minH);
  const cellXM = b.widthM / hW;
  const cellZM = b.depthM / hH;
  const contourStep = pickContourStepM(rangeM);
  // NW sun direction (normalized)
  const lx = -0.58;
  const ly = -0.58;
  const lz = 0.57;

  for (let py = 0; py < hH; py++) {
    const y0 = Math.max(0, py - 1);
    const y1 = Math.min(hH - 1, py + 1);
    for (let px = 0; px < hW; px++) {
      const x0 = Math.max(0, px - 1);
      const x1 = Math.min(hW - 1, px + 1);
      const h = elevBuf[py * hW + px];
      const dzdx = (elevBuf[py * hW + x1] - elevBuf[py * hW + x0]) / ((x1 - x0) * cellXM || 1);
      const dzdy = (elevBuf[y1 * hW + px] - elevBuf[y0 * hW + px]) / ((y1 - y0) * cellZM || 1);
      const invLen = 1 / Math.max(1e-6, Math.hypot(-dzdx * 2.2, -dzdy * 2.2, 1));
      const nx = -dzdx * 2.2 * invLen;
      const ny = -dzdy * 2.2 * invLen;
      const nz = invLen;
      const ndl = Math.max(0, nx * lx + ny * ly + nz * lz);
      const shade = 0.52 + ndl * 0.68;

      const t = (h - minH) / rangeM;
      const [cr, cg, cb] = hypsometricColor(t, h);

      // Subtle contour line highlighting
      const band = Math.floor(h / contourStep);
      const contour =
        (px + 1 < hW && Math.floor(elevBuf[py * hW + px + 1] / contourStep) !== band) ||
        (py + 1 < hH && Math.floor(elevBuf[(py + 1) * hW + px] / contourStep) !== band);
      const cMul = contour ? 0.78 : 1.0;

      const di = (py * hW + px) * 4;
      hData[di] = clampByte(cr * shade * cMul);
      hData[di + 1] = clampByte(cg * shade * cMul);
      hData[di + 2] = clampByte(cb * shade * cMul);
      hData[di + 3] = 255;
    }
  }
  hCtx.putImageData(hOut, 0, 0);

  return { satellite, height, widthPx, heightPx };
}
