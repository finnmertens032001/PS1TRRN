/**
 * Procedural gritty ground textures & neutral tiling grime detail overlay.
 * Variants (grass, dirt, mud, gravel, snow, rock, sand) derive from shared noise
 * generators + palette tints so startup stays well under 1 second.
 */

import * as THREE from 'three';
import { hash2D, tileableNoise2D } from '../core/noise';
import { EARTHY_TERRAIN_PALETTE, STONE_PALETTE } from '../style/palettes';
import { fillGroundBiomeBuffer, GROUND_BIOME_PRESETS, type GroundBiomeId } from './groundData';
import { applyGrime, finalizePixelTexture, makeCanvas, makeNearestTexture } from './texUtils';

export interface GroundTextureSet {
  grimeOverlay: THREE.CanvasTexture;
  forestCanopy: THREE.CanvasTexture;
  forestFloor: THREE.CanvasTexture;
  grass: THREE.CanvasTexture;
  dirt: THREE.CanvasTexture;
  mud: THREE.CanvasTexture;
  gravel: THREE.CanvasTexture;
  snow: THREE.CanvasTexture;
  rock: THREE.CanvasTexture;
  sand: THREE.CanvasTexture;
  stoneFloor: THREE.CanvasTexture;
  dispose: () => void;
}

function buildGrimeOverlay(size = 128): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const coarse = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, 201);
      const med = tileableNoise2D((x / size) * 16, (y / size) * 16, 16, 16, 307);
      const fine = hash2D(x, y, 409);
      const crack = Math.abs(tileableNoise2D((x / size) * 12, (y / size) * 12, 12, 12, 511) - 0.5) < 0.03 ? -0.18 : 0;
      const lum = Math.max(0.56, Math.min(1.0, 0.8 + (coarse - 0.5) * 0.24 + (med - 0.5) * 0.2 + (fine - 0.5) * 0.14 + crack));
      d[idx] = Math.round(lum * 252);
      d[idx + 1] = Math.round(lum * 246);
      d[idx + 2] = Math.round(lum * 234);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, true, true);
}

function buildBiomeGround(biome: GroundBiomeId, size = 128): THREE.CanvasTexture {
  const preset = GROUND_BIOME_PRESETS[biome];
  const palette = preset.useStonePalette ? STONE_PALETTE : EARTHY_TERRAIN_PALETTE;
  const { canvas, ctx } = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  fillGroundBiomeBuffer(img.data, size, biome);
  applyGrime(img.data, size, size, preset.seed + 71, 0.3);
  ctx.putImageData(img, 0, 0);
  return finalizePixelTexture(canvas, ctx, palette, 0.45, 42, true);
}

function buildStoneFloor(size = 128): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const tile = 32;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const gx = Math.floor(x / tile);
      const gy = Math.floor(y / tile);
      const lx = x % tile;
      const ly = y % tile;
      const edge = lx < 2 || ly < 2 || lx > tile - 2 || ly > tile - 2;
      const mossMask = tileableNoise2D((x / size) * 8, (y / size) * 8, 8, 8, 601);
      const slabVar = (hash2D(gx, gy, 613) - 0.5) * 24;
      const grit = (tileableNoise2D((x / size) * 16, (y / size) * 16, 16, 16, 619) - 0.5) * 32;
      const bevel = (lx < 4 || ly < 4) && !edge ? 16 : (lx > tile - 5 || ly > tile - 5) && !edge ? -18 : 0;
      const base = edge ? 30 : 78 + slabVar + grit + bevel;
      const moss = edge && mossMask > 0.48 ? 22 : mossMask > 0.72 ? 12 : 0;
      d[idx] = Math.max(0, Math.min(255, base - moss * 0.4));
      d[idx + 1] = Math.max(0, Math.min(255, base - 4 + moss));
      d[idx + 2] = Math.max(0, Math.min(255, base - 10 - moss * 0.5));
      d[idx + 3] = 255;
    }
  }
  applyGrime(d, size, size, 631, 0.35);
  ctx.putImageData(img, 0, 0);
  return finalizePixelTexture(canvas, ctx, STONE_PALETTE, 0.5, 40, true);
}

function srgbByteToLinear(c: number): number {
  const s = c / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

/** Average Rec.709 linear luminance of an sRGB RGBA buffer (used for ~1.0 relief normalization). */
export function computeCanopyLinearMeanLuma(data: Uint8ClampedArray): number {
  const pixels = data.length / 4;
  if (pixels === 0) return 0.2;
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) {
    sum +=
      0.2126 * srgbByteToLinear(data[i]) +
      0.7152 * srgbByteToLinear(data[i + 1]) +
      0.0722 * srgbByteToLinear(data[i + 2]);
  }
  return Math.max(0.01, sum / pixels);
}

function clampCanopyByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function stampCanopyLobe(
  data: Uint8ClampedArray,
  size: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  angle: number,
  r: number,
  g: number,
  b: number,
  alpha: number,
): void {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const bound = Math.ceil(Math.max(rx, ry)) + 1;
  const inv = 1 - alpha;
  for (let dy = -bound; dy <= bound; dy++) {
    for (let dx = -bound; dx <= bound; dx++) {
      // Slightly organic wobble so clumps never read as neat geometric ellipses
      const lx = dx * cos + dy * sin;
      const ly = -dx * sin + dy * cos;
      const qx = lx / rx;
      const qy = ly / ry;
      const distSq = qx * qx + qy * qy;
      if (distSq > 1.0) continue;
      const edge = distSq > 0.72 ? (1.0 - distSq) / 0.28 : 1.0;
      const a = alpha * edge;
      const ai = 1 - a;
      const wx = ((Math.round(cx + dx) % size) + size) % size;
      const wy = ((Math.round(cy + dy) % size) + size) % size;
      const idx = (wy * size + wx) * 4;
      data[idx] = clampCanopyByte(data[idx] * ai + r * a);
      data[idx + 1] = clampCanopyByte(data[idx + 1] * ai + g * a);
      data[idx + 2] = clampCanopyByte(data[idx + 2] * ai + b * a);
      data[idx + 3] = 255;
      void inv;
    }
  }
}

/**
 * Generates a tileable irregular clustered tree-crown relief buffer (128x128 max).
 * Balanced around mid-bright tones with sunlit tops, shaded inter-crown gaps,
 * and sparse birch/larch accents, quantized to EARTHY_TERRAIN_PALETTE.
 */
export function fillForestCanopyBuffer(data: Uint8ClampedArray, size = 128): void {
  // 1. Mid-tone isotropic canopy mat (no black base holes)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const coarse = tileableNoise2D((x / size) * 5, (y / size) * 5, 5, 5, 7403);
      const med = tileableNoise2D((x / size) * 11, (y / size) * 11, 11, 11, 7417);
      const fine = tileableNoise2D((x / size) * 23, (y / size) * 23, 23, 23, 7433);
      const grit = (hash2D(x, y, 7451) - 0.5) * 16;
      const shade = (coarse - 0.5) * 32 + (med - 0.5) * 26 + (fine - 0.5) * 20 + grit;
      data[idx] = clampCanopyByte(78 + shade * 0.85);
      data[idx + 1] = clampCanopyByte(96 + shade);
      data[idx + 2] = clampCanopyByte(56 + shade * 0.65);
      data[idx + 3] = 255;
    }
  }

  // 2. Irregular overlapping crown clusters (multi-lobe clumps, varying size/aspect/angle)
  const clusterCount = 74;
  for (let i = 0; i < clusterCount; i++) {
    const cx = hash2D(i, 1, 7457) * size;
    const cy = hash2D(i, 2, 7459) * size;
    const baseRad = 3.6 + hash2D(i, 3, 7477) * 5.8;
    const speciesRoll = hash2D(i, 4, 7481);
    const isBirchLarch = speciesRoll > 0.86;
    const isDarkGap = speciesRoll < 0.2;
    const lobes = 3 + Math.floor(hash2D(i, 5, 7487) * 4);

    // Subtle inter-crown shadow trough on lower-right side
    stampCanopyLobe(
      data,
      size,
      cx + 1.8,
      cy + 2.2,
      baseRad * 1.12,
      baseRad * 0.92,
      hash2D(i, 6, 7489) * Math.PI,
      42,
      54,
      32,
      0.42,
    );

    // Overlapping irregular sub-lobes forming an uneven crown silhouette
    for (let k = 0; k < lobes; k++) {
      const ang = hash2D(i, k * 3 + 10, 7499) * Math.PI * 2;
      const off = (0.25 + hash2D(i, k * 3 + 11, 7507) * 0.65) * baseRad;
      const lx = cx + Math.cos(ang) * off;
      const ly = cy + Math.sin(ang) * off;
      const rx = baseRad * (0.45 + hash2D(i, k * 3 + 12, 7517) * 0.45);
      const ry = baseRad * (0.38 + hash2D(i, k * 3 + 13, 7523) * 0.45);
      const rot = hash2D(i, k * 3 + 14, 7529) * Math.PI;
      const tone = hash2D(i, k * 3 + 15, 7537);

      let br = 82 + tone * 26;
      let bg = 104 + tone * 30;
      let bb = 58 + tone * 16;
      if (isBirchLarch) {
        br = 128 + tone * 24;
        bg = 136 + tone * 22;
        bb = 78 + tone * 18;
      } else if (isDarkGap) {
        br = 46 + tone * 16;
        bg = 60 + tone * 20;
        bb = 34 + tone * 12;
      }
      stampCanopyLobe(data, size, lx, ly, rx, ry, rot, br, bg, bb, 0.72);
    }

    // Sunlit top-left irregular crown tuft highlight
    if (!isDarkGap) {
      stampCanopyLobe(
        data,
        size,
        cx - baseRad * 0.28,
        cy - baseRad * 0.28,
        baseRad * 0.46,
        baseRad * 0.36,
        hash2D(i, 9, 7541) * Math.PI,
        isBirchLarch ? 162 : 122,
        isBirchLarch ? 156 : 142,
        isBirchLarch ? 96 : 78,
        0.58,
      );
    }
  }

  applyGrime(data, size, size, 7477, 0.2);
}

function buildForestCanopyTexture(size = 128): THREE.CanvasTexture {
  const safeSize = Math.min(Math.max(32, Math.round(size)), 128);
  const { canvas, ctx } = makeCanvas(safeSize, safeSize);
  const img = ctx.createImageData(safeSize, safeSize);
  fillForestCanopyBuffer(img.data, safeSize);
  ctx.putImageData(img, 0, 0);
  const tex = finalizePixelTexture(canvas, ctx, EARTHY_TERRAIN_PALETTE, 0.35, 26, true);
  // Store exact linear mean luminance of the quantized canvas so shader relief averages ~1.0
  const quantized = ctx.getImageData(0, 0, safeSize, safeSize).data;
  tex.userData.meanLuma = computeCanopyLinearMeanLuma(quantized);
  return tex;
}

function buildForestFloorTexture(size = 128): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const humus = tileableNoise2D((x / size) * 6, (y / size) * 6, 6, 6, 7507);
      const moss = tileableNoise2D((x / size) * 10, (y / size) * 10, 10, 10, 7517);
      const needle = hash2D(x, y, 7523);
      const isMoss = moss > 0.58;
      const r = isMoss ? 34 + humus * 18 + needle * 10 : 44 + humus * 20 + needle * 12;
      const g = isMoss ? 52 + moss * 24 + needle * 8 : 38 + humus * 16 + needle * 8;
      const b = isMoss ? 24 + humus * 8 : 22 + humus * 10 + needle * 6;
      d[idx] = Math.round(r);
      d[idx + 1] = Math.round(g);
      d[idx + 2] = Math.round(b);
      d[idx + 3] = 255;
    }
  }
  applyGrime(d, size, size, 7537, 0.35);
  ctx.putImageData(img, 0, 0);
  return finalizePixelTexture(canvas, ctx, EARTHY_TERRAIN_PALETTE, 0.4, 28, true);
}

export function createGroundTextures(): GroundTextureSet {
  const grimeOverlay = buildGrimeOverlay(128);
  const forestCanopy = buildForestCanopyTexture(128);
  const forestFloor = buildForestFloorTexture(128);
  const grass = buildBiomeGround('grass');
  const dirt = buildBiomeGround('dirt');
  const mud = buildBiomeGround('mud');
  const gravel = buildBiomeGround('gravel');
  const snow = buildBiomeGround('snow');
  const rock = buildBiomeGround('rock');
  const sand = buildBiomeGround('sand');
  const stoneFloor = buildStoneFloor(128);

  return {
    grimeOverlay,
    forestCanopy,
    forestFloor,
    grass,
    dirt,
    mud,
    gravel,
    snow,
    rock,
    sand,
    stoneFloor,
    dispose: () => {
      grimeOverlay.dispose();
      forestCanopy.dispose();
      forestFloor.dispose();
      grass.dispose();
      dirt.dispose();
      mud.dispose();
      gravel.dispose();
      snow.dispose();
      rock.dispose();
      sand.dispose();
      stoneFloor.dispose();
    },
  };
}
