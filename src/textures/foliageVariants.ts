/**
 * Biome-specific PS1 foliage card builders (exact same 4x oversample -> nearest downscale ->
 * palette dither -> strict 0/255 alpha-cut workflow as src/textures/foliage.ts).
 */

import * as THREE from 'three';
import { hash1D } from '../core/noise';
import { ditherBufferToPalette } from '../style/dither';
import { TREE_FOLIAGE_PALETTE, WOOD_PALETTE, type RGB } from '../style/palettes';
import { makeCanvas, makeNearestTexture } from './texUtils';

const BIRCH_FOLIAGE_PALETTE: ReadonlyArray<RGB> = [
  ...TREE_FOLIAGE_PALETTE,
  [48, 44, 38],   // birch knot / dark bark band
  [118, 114, 104], // shaded birch bark
  [148, 144, 134], // muted pale birch bark (never pure white)
];

const BARK_FOLIAGE_PALETTE: ReadonlyArray<RGB> = [
  ...TREE_FOLIAGE_PALETTE,
  ...WOOD_PALETTE,
];

const SNOW_FOLIAGE_PALETTE: ReadonlyArray<RGB> = [
  ...TREE_FOLIAGE_PALETTE,
  [52, 36, 24],    // dark bark
  [74, 52, 34],    // warm bark
  [48, 44, 38],    // birch knot
  [88, 96, 102],   // cool snow shadow
  [126, 130, 128], // shaded frost / snow underside
  [154, 150, 140], // muted snow midtone
  [178, 174, 164], // soft sunlit snow (never pure white)
];

function pickLeaf(roll: number): string {
  if (roll > 0.94) return 'rgb(82,96,42)';
  if (roll > 0.80) return 'rgb(60,84,36)';
  if (roll > 0.48) return 'rgb(48,56,26)';
  if (roll > 0.22) return 'rgb(36,60,36)';
  return 'rgb(36,36,12)';
}

function pickBrightLeaf(roll: number): string {
  if (roll > 0.82) return 'rgb(82,96,42)';
  if (roll > 0.50) return 'rgb(60,84,36)';
  if (roll > 0.24) return 'rgb(60,60,36)';
  return 'rgb(48,56,26)';
}

function downscaleToPalette(
  hi: HTMLCanvasElement,
  outW: number,
  outH: number,
  palette: ReadonlyArray<RGB>,
): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(outW, outH);
  const src = hi.getContext('2d')!.getImageData(0, 0, hi.width, hi.height).data;
  const out = ctx.createImageData(outW, outH);
  const dst = out.data;
  const sx = hi.width / outW;
  const sy = hi.height / outH;

  for (let y = 0; y < outH; y++) {
    const srcY = Math.min(hi.height - 1, Math.floor(y * sy));
    for (let x = 0; x < outW; x++) {
      const srcX = Math.min(hi.width - 1, Math.floor(x * sx));
      const si = (srcY * hi.width + srcX) * 4;
      const di = (y * outW + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  ditherBufferToPalette(dst, outW, outH, palette, 0.35, 28);
  ctx.putImageData(out, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

/** Slender pale-barked birch with airy drooping olive-gold crown. */
export function buildBirchWithBarkTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Slender curving pale trunk painted directly on the card
  ctx.lineCap = 'round';
  for (let y = Math.floor(h * 0.22); y < h; y += 8) {
    const f = y / h;
    const sway = Math.sin(f * 3.1) * 14;
    const tw = 10 + f * 18;
    ctx.fillStyle = y > h * 0.85 ? 'rgb(118,114,104)' : 'rgb(148,144,134)';
    ctx.fillRect(cx + sway - tw * 0.5, y, tw, 12);
    if (hash1D(y, 1811) > 0.62) {
      ctx.fillStyle = 'rgb(48,44,38)';
      ctx.fillRect(cx + sway - tw * 0.45, y + 2, tw * (0.45 + hash1D(y, 1823) * 0.45), 6);
    }
  }

  // Secondary pale upper forks
  ctx.strokeStyle = 'rgb(118,114,104)';
  ctx.lineWidth = 7;
  for (let b = 0; b < 4; b++) {
    const side = b % 2 === 0 ? -1 : 1;
    const by = h * (0.28 + b * 0.10);
    ctx.beginPath();
    ctx.moveTo(cx, by);
    ctx.lineTo(cx + side * (55 + b * 12), by - 55);
    ctx.stroke();
  }

  // Airy birch leaf clusters
  for (let i = 0; i < 36; i++) {
    const a = hash1D(i * 23, 1801) * Math.PI * 2;
    const rad = Math.sqrt(hash1D(i * 41, 1807)) * w * 0.31;
    const lx = cx + Math.cos(a) * rad * 0.96;
    const ly = h * 0.36 + Math.sin(a) * rad * 1.48;
    const baseR = w * (0.075 + hash1D(i * 59, 1819) * 0.05);
    for (let k = 0; k < 12; k++) {
      const ka = hash1D(i * 101 + k * 7, 1831) * Math.PI * 2;
      const kd = hash1D(i * 73 + k * 13, 1843) * baseR;
      const shade = hash1D(i * 137 + k * 29, 1861) + (ly < h * 0.32 ? 0.12 : -0.06);
      ctx.fillStyle = pickBrightLeaf(Math.max(0, Math.min(1, shade)));
      ctx.beginPath();
      ctx.ellipse(lx + Math.cos(ka) * kd, ly + Math.sin(ka) * kd, 15, 11, ka, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleToPalette(hi, outW, outH, BIRCH_FOLIAGE_PALETTE);
}

/** Narrow towering alpine/boreal spruce with steep downward-swept dark boughs. */
export function buildSpruceTallTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const tiers = 18;

  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const yBase = h * (0.05 + frac * 0.88);
    const halfSpan = w * (0.04 + Math.pow(frac, 0.92) * 0.30);

    ctx.fillStyle = t < 4 ? 'rgb(36,60,36)' : 'rgb(22,26,12)';
    ctx.beginPath();
    ctx.moveTo(cx, yBase - 54);
    ctx.lineTo(cx - halfSpan * 0.82, yBase + 38);
    ctx.lineTo(cx + halfSpan * 0.82, yBase + 38);
    ctx.closePath();
    ctx.fill();

    const branches = 14 + Math.floor(frac * 18);
    for (let b = 0; b < branches; b++) {
      const side = b % 2 === 0 ? -1 : 1;
      const r1 = hash1D(t * 71 + b * 17, 3109);
      const r2 = hash1D(t * 43 + b * 29, 3119);
      const bx = cx + side * halfSpan * (0.18 + r1 * 0.86);
      const by = yBase + 14 + r2 * 38;
      ctx.fillStyle = pickLeaf(hash1D(t * 19 + b * 37, 3137) - frac * 0.14);
      ctx.beginPath();
      ctx.moveTo(cx, yBase - 26);
      ctx.lineTo(bx + side * 14, by + 22);
      ctx.lineTo(bx - side * 18, by - 4);
      ctx.closePath();
      ctx.fill();
    }
  }
  return downscaleToPalette(hi, outW, outH, TREE_FOLIAGE_PALETTE);
}

/** Scots / Mediterranean pine with crooked visible upper bark & broad flat crown. */
export function buildPineTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Crooked warm bark trunk and spreading top branches
  ctx.strokeStyle = 'rgb(96,68,44)';
  ctx.lineWidth = 30;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(cx + 8, h);
  ctx.quadraticCurveTo(cx - 24, h * 0.62, cx + 6, h * 0.30);
  ctx.stroke();
  ctx.strokeStyle = 'rgb(74,52,34)';
  ctx.lineWidth = 14;
  for (let b = 0; b < 5; b++) {
    const side = b % 2 === 0 ? -1 : 1;
    const by = h * (0.28 + b * 0.055);
    ctx.beginPath();
    ctx.moveTo(cx, by);
    ctx.quadraticCurveTo(cx + side * 80, by - 20, cx + side * (115 + b * 14), by - 55);
    ctx.stroke();
  }

  // Broad irregular flat-topped pine needle pads
  const pads = 18;
  for (let i = 0; i < pads; i++) {
    const r1 = hash1D(i * 31, 3203);
    const r2 = hash1D(i * 53, 3217);
    const px = cx + (r1 - 0.5) * w * 0.72;
    const py = h * (0.14 + r2 * 0.24);
    const rx = 56 + r1 * 38;
    const ry = 22 + r2 * 16;
    for (let k = 0; k < 10; k++) {
      const ka = hash1D(i * 97 + k * 11, 3229) * Math.PI * 2;
      const kd = hash1D(i * 61 + k * 17, 3251);
      ctx.fillStyle = pickLeaf(hash1D(i * 19 + k * 41, 3271) + (py < h * 0.22 ? 0.1 : -0.14));
      ctx.beginPath();
      ctx.ellipse(px + Math.cos(ka) * rx * kd * 0.65, py + Math.sin(ka) * ry * kd * 0.6, 28, 13, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleToPalette(hi, outW, outH, BARK_FOLIAGE_PALETTE);
}

/** Massive wide ancient oak with heavy layered crown lobes & deep lower shade. */
export function buildGiantOakTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const cy = h * 0.44;

  // Heavy lower trunk base
  ctx.fillStyle = 'rgb(74,52,34)';
  ctx.fillRect(cx - 28, h * 0.62, 56, h * 0.38);

  // Broad billowing oak lobes
  for (let i = 0; i < 48; i++) {
    const a = hash1D(i * 29, 3307) * Math.PI * 2;
    const rad = Math.sqrt(hash1D(i * 47, 3319)) * w * 0.40;
    const lx = cx + Math.cos(a) * rad * 1.08;
    const ly = cy + Math.sin(a) * rad * 0.78;
    const baseR = w * (0.095 + hash1D(i * 61, 3331) * 0.065);
    for (let k = 0; k < 12; k++) {
      const ka = hash1D(i * 89 + k * 13, 3343) * Math.PI * 2;
      const kd = hash1D(i * 59 + k * 19, 3359) * baseR;
      const y = ly + Math.sin(ka) * kd;
      const shade = hash1D(i * 113 + k * 23, 3371) + (y > cy + 28 ? -0.26 : 0.08);
      ctx.fillStyle = pickLeaf(Math.max(0, Math.min(1, shade)));
      ctx.beginPath();
      ctx.ellipse(lx + Math.cos(ka) * kd, y, 22, 14, ka, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleToPalette(hi, out, out, BARK_FOLIAGE_PALETTE);
}

/** Tall slender columnar Lombardy/aspen poplar with dense feathery leaf tufts (no egg blobs). */
export function buildPoplarTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Slender straight bark trunk up through the core
  ctx.fillStyle = 'rgb(74,52,34)';
  ctx.fillRect(cx - 12, h * 0.45, 24, h * 0.55);

  // Dark inner core silhouette so crown reads solid with zero floating sky gaps
  const rows = 26;
  for (let r = 0; r < rows; r++) {
    const f = r / (rows - 1);
    const y = h * (0.06 + f * 0.78);
    const env = Math.sin(Math.pow(f, 0.74) * Math.PI) * w * 0.19;
    const rx = Math.max(10, env * (0.85 + hash1D(r * 19, 3401) * 0.25));
    ctx.fillStyle = f > 0.55 ? 'rgb(36,36,12)' : 'rgb(36,60,36)';
    ctx.beginPath();
    ctx.ellipse(cx + (hash1D(r * 31, 3403) - 0.5) * 14, y, rx, 26, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Dense overlapping small serrated leaf tufts sculpting a feathery upward silhouette
  const tufts = 165;
  for (let i = 0; i < tufts; i++) {
    const f = hash1D(i * 23, 3407);
    const y = h * (0.04 + f * 0.81);
    const env = Math.sin(Math.pow(f, 0.74) * Math.PI) * w * 0.23;
    const offset = (hash1D(i * 41, 3413) - 0.5) * 2;
    const x = cx + offset * env;
    const edge = Math.abs(offset);
    const shade =
      hash1D(i * 79, 3463) +
      (offset < -0.15 ? 0.12 : -0.10) +
      (f < 0.28 ? 0.12 : -0.08) +
      (edge > 0.65 ? 0.10 : -0.08);
    ctx.fillStyle = pickBrightLeaf(Math.max(0, Math.min(1, shade)));
    const sz = 12 + hash1D(i * 59, 3433) * 14;
    ctx.beginPath();
    ctx.moveTo(x, y - sz * 1.35);
    ctx.lineTo(x - sz * 0.82, y + sz * 0.15);
    ctx.lineTo(x - sz * 0.28, y + sz * 0.85);
    ctx.lineTo(x + sz * 0.35, y + sz * 0.72);
    ctx.lineTo(x + sz * 0.85, y + sz * 0.05);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleToPalette(hi, outW, outH, BARK_FOLIAGE_PALETTE);
}

/** Graceful weeping willow with arched dome and long drooping leaf curtains. */
export function buildWillowTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Trunk base visible inside lower curtain gaps
  ctx.fillStyle = 'rgb(74,52,34)';
  ctx.fillRect(cx - 22, h * 0.48, 44, h * 0.52);

  // Upper arching canopy dome
  for (let i = 0; i < 28; i++) {
    const r1 = hash1D(i * 31, 3511);
    const r2 = hash1D(i * 47, 3517);
    const lx = cx + (r1 - 0.5) * w * 0.72;
    const ly = h * (0.14 + r2 * 0.24);
    ctx.fillStyle = pickBrightLeaf(r2 + 0.08);
    ctx.beginPath();
    ctx.ellipse(lx, ly, 42, 26, (r1 - 0.5) * 0.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Hanging vertical weeping tendrils
  ctx.lineCap = 'round';
  for (let s = 0; s < 42; s++) {
    const r1 = hash1D(s * 23, 3527);
    const r2 = hash1D(s * 59, 3539);
    const startX = cx + (r1 - 0.5) * w * 0.80;
    const archFactor = 1 - Math.abs(r1 - 0.5) * 1.4;
    const startY = h * (0.18 + (1 - archFactor) * 0.14);
    const endY = h * (0.72 + r2 * 0.24);
    ctx.strokeStyle = pickLeaf(r2 + (startX < cx ? 0.14 : -0.14));
    ctx.lineWidth = 10 + r1 * 8;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.quadraticCurveTo(startX + (r1 - 0.5) * 28, (startY + endY) * 0.5, startX + (r2 - 0.5) * 20, endY);
    ctx.stroke();
  }
  return downscaleToPalette(hi, out, out, BARK_FOLIAGE_PALETTE);
}

/** Curved slender ringed palm trunk topped by radiating arched palm fronds. */
export function buildPalmTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const topX = cx + 22;
  const topY = h * 0.22;

  // Curved ringed palm trunk
  for (let s = 0; s <= 36; s++) {
    const t = s / 36;
    const px = cx - 22 + Math.sin(t * 1.55) * 44;
    const py = h * (0.99 - t * 0.77);
    const tw = 28 - t * 10;
    ctx.fillStyle = s % 2 === 0 ? 'rgb(96,68,44)' : 'rgb(74,52,34)';
    ctx.fillRect(px - tw * 0.5, py - 12, tw, 24);
  }

  // Radiating arched palm fronds
  const fronds = 10;
  for (let i = 0; i < fronds; i++) {
    const ang = -Math.PI * 0.92 + (i / (fronds - 1)) * Math.PI * 1.84;
    const len = 175 + hash1D(i * 29, 3607) * 48;
    const endX = topX + Math.cos(ang) * len;
    const endY = topY + Math.sin(ang) * len * 0.52 + 88;
    const ctrlX = (topX + endX) * 0.5;
    const ctrlY = Math.min(topY, endY) - 68;

    ctx.strokeStyle = pickBrightLeaf(hash1D(i * 43, 3617) + (ang < 0 ? 0.14 : -0.06));
    ctx.lineWidth = 14;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(topX, topY);
    ctx.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
    ctx.stroke();

    // Jagged leaflets hanging off each frond spine
    for (let k = 1; k < 14; k++) {
      const f = k / 14;
      const fx = (1 - f) * (1 - f) * topX + 2 * (1 - f) * f * ctrlX + f * f * endX;
      const fy = (1 - f) * (1 - f) * topY + 2 * (1 - f) * f * ctrlY + f * f * endY;
      ctx.strokeStyle = pickLeaf(hash1D(i * 61 + k * 7, 3623));
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(fx + Math.cos(ang) * 14, fy + 26 + f * 18);
      ctx.stroke();
    }
  }
  return downscaleToPalette(hi, outW, outH, BARK_FOLIAGE_PALETTE);
}

/** Wide flat dryland/savanna acacia umbrella canopy with splayed branches. */
export function buildAcaciaTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Slender splayed dark-bark trunk & V-branches
  ctx.strokeStyle = 'rgb(52,36,24)';
  ctx.lineCap = 'round';
  ctx.lineWidth = 18;
  ctx.beginPath();
  ctx.moveTo(cx, h);
  ctx.lineTo(cx - 4, h * 0.58);
  ctx.stroke();

  ctx.lineWidth = 10;
  for (let b = 0; b < 5; b++) {
    const f = b / 4;
    const tx = w * (0.14 + f * 0.72);
    ctx.beginPath();
    ctx.moveTo(cx - 4, h * 0.60);
    ctx.quadraticCurveTo((cx + tx) * 0.5, h * 0.44, tx, h * 0.28);
    ctx.stroke();
  }

  // Flat broad umbrella canopy shelves
  for (let i = 0; i < 30; i++) {
    const r1 = hash1D(i * 37, 3701);
    const r2 = hash1D(i * 53, 3719);
    const lx = w * (0.08 + r1 * 0.84);
    const ly = h * (0.18 + r2 * 0.14);
    const rx = 38 + r1 * 28;
    const ry = 10 + r2 * 8;
    ctx.fillStyle = pickLeaf(r2 + (ly < h * 0.24 ? 0.12 : -0.14));
    ctx.beginPath();
    ctx.ellipse(lx, ly, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  return downscaleToPalette(hi, out, out, BARK_FOLIAGE_PALETTE);
}

/** Heavy snow-laden alpine spruce with dark drooping boughs capped by muted snow shelves. */
export function buildSnowSpruceTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const tiers = 14;

  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const yBase = h * (0.08 + frac * 0.80);
    const halfSpan = w * (0.06 + Math.pow(frac, 0.85) * 0.40);

    // Dark evergreen bough underside
    ctx.fillStyle = t < 3 ? 'rgb(36,60,36)' : 'rgb(22,26,12)';
    ctx.beginPath();
    ctx.moveTo(cx, yBase - 48 - frac * 14);
    ctx.lineTo(cx - halfSpan * 0.86, yBase + 34);
    ctx.lineTo(cx + halfSpan * 0.86, yBase + 34);
    ctx.closePath();
    ctx.fill();

    // Jagged green needle tips hanging beneath snow
    const branches = 14 + Math.floor(frac * 18);
    for (let b = 0; b < branches; b++) {
      const side = b % 2 === 0 ? -1 : 1;
      const r1 = hash1D(t * 73 + b * 17, 4111);
      const r2 = hash1D(t * 41 + b * 29, 4127);
      const bx = cx + side * halfSpan * (0.14 + r1 * 0.88);
      const by = yBase + 6 + r2 * 28;
      ctx.fillStyle = pickLeaf(hash1D(t * 19 + b * 37, 4139) - frac * 0.14);
      ctx.beginPath();
      ctx.moveTo(cx, yBase - 24);
      ctx.lineTo(bx + side * 12, by + 22);
      ctx.lineTo(bx - side * 16, by);
      ctx.closePath();
      ctx.fill();
    }

    // Thick layered muted snow cap resting along the top slope of each tier
    const puffs = 7 + Math.floor(frac * 9);
    for (let p = 0; p < puffs; p++) {
      const pf = p / Math.max(1, puffs - 1) * 2 - 1;
      const r = hash1D(t * 53 + p * 19, 4153);
      const px = cx + pf * halfSpan * (0.72 + r * 0.16);
      const py = yBase - 26 + Math.abs(pf) * 28 + (r - 0.5) * 10;
      const rx = 20 + frac * 14 + r * 10;
      const ry = 10 + r * 7;
      ctx.fillStyle = r > 0.72 ? 'rgb(126,130,128)' : 'rgb(88,96,102)';
      ctx.beginPath();
      ctx.ellipse(px, py + 5, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = r > 0.40 ? 'rgb(178,174,164)' : 'rgb(154,150,140)';
      ctx.beginPath();
      ctx.ellipse(px, py, rx * 0.9, ry * 0.8, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleToPalette(hi, outW, outH, SNOW_FOLIAGE_PALETTE);
}

/** Snow-dusted mountain pine with gnarled bark limbs and broad snow-pillowed pads. */
export function buildSnowPineTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  ctx.strokeStyle = 'rgb(74,52,34)';
  ctx.lineWidth = 30;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(cx + 6, h);
  ctx.quadraticCurveTo(cx - 20, h * 0.62, cx + 4, h * 0.30);
  ctx.stroke();
  ctx.strokeStyle = 'rgb(52,36,24)';
  ctx.lineWidth = 14;
  for (let b = 0; b < 5; b++) {
    const side = b % 2 === 0 ? -1 : 1;
    const by = h * (0.28 + b * 0.058);
    ctx.beginPath();
    ctx.moveTo(cx, by);
    ctx.quadraticCurveTo(cx + side * 78, by - 18, cx + side * (112 + b * 14), by - 50);
    ctx.stroke();
  }

  for (let i = 0; i < 16; i++) {
    const r1 = hash1D(i * 31, 4201);
    const r2 = hash1D(i * 53, 4219);
    const px = cx + (r1 - 0.5) * w * 0.72;
    const py = h * (0.14 + r2 * 0.24);
    const rx = 56 + r1 * 36;
    const ry = 22 + r2 * 14;
    // Dark green pad underneath
    for (let k = 0; k < 8; k++) {
      const ka = hash1D(i * 97 + k * 11, 4229) * Math.PI * 2;
      const kd = hash1D(i * 61 + k * 17, 4241);
      ctx.fillStyle = pickLeaf(hash1D(i * 19 + k * 41, 4253) - 0.12);
      ctx.beginPath();
      ctx.ellipse(px + Math.cos(ka) * rx * kd * 0.6, py + 8 + Math.sin(ka) * ry * kd * 0.5, 28, 13, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    // Snow pillow perched atop the pine pad
    ctx.fillStyle = 'rgb(126,130,128)';
    ctx.beginPath();
    ctx.ellipse(px, py - 2, rx * 0.76, ry * 0.62, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = r2 > 0.35 ? 'rgb(178,174,164)' : 'rgb(154,150,140)';
    ctx.beginPath();
    ctx.ellipse(px - 6, py - 8, rx * 0.62, ry * 0.48, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  return downscaleToPalette(hi, outW, outH, SNOW_FOLIAGE_PALETTE);
}

/** Winter frosted pale-bark birch with delicate twigs and sparse rime/snow tufts. */
export function buildSnowBirchTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;

  // Slender frosted birch stem
  for (let y = Math.floor(h * 0.22); y < h; y += 8) {
    const f = y / h;
    const sway = Math.sin(f * 3.1) * 14;
    const tw = 10 + f * 18;
    ctx.fillStyle = y > h * 0.85 ? 'rgb(126,130,128)' : 'rgb(154,150,140)';
    ctx.fillRect(cx + sway - tw * 0.5, y, tw, 12);
    if (hash1D(y, 4311) > 0.62) {
      ctx.fillStyle = 'rgb(48,44,38)';
      ctx.fillRect(cx + sway - tw * 0.45, y + 2, tw * (0.45 + hash1D(y, 4323) * 0.45), 6);
    }
  }

  // Frosty upper branch twigs
  ctx.lineCap = 'round';
  for (let b = 0; b < 8; b++) {
    const side = b % 2 === 0 ? -1 : 1;
    const by = h * (0.20 + b * 0.068);
    const len = 72 + hash1D(b * 29, 4337) * 58;
    ctx.strokeStyle = 'rgb(88,96,102)';
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(cx, by);
    ctx.quadraticCurveTo(cx + side * len * 0.5, by - 44, cx + side * len, by - 12);
    ctx.stroke();

    // Fine frost rim sitting atop twig
    ctx.strokeStyle = 'rgb(178,174,164)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(cx + side * 12, by - 10);
    ctx.quadraticCurveTo(cx + side * len * 0.5, by - 48, cx + side * len * 0.92, by - 18);
    ctx.stroke();
  }

  // Sparse frosted crown tufts so birch silhouettes read crisp against winter skies
  for (let i = 0; i < 34; i++) {
    const a = hash1D(i * 23, 4357) * Math.PI * 2;
    const rad = Math.sqrt(hash1D(i * 41, 4363)) * w * 0.28;
    const lx = cx + Math.cos(a) * rad * 0.92;
    const ly = h * 0.34 + Math.sin(a) * rad * 1.40;
    const shade = hash1D(i * 59, 4373);
    ctx.fillStyle = shade > 0.55 ? 'rgb(178,174,164)' : shade > 0.25 ? 'rgb(154,150,140)' : 'rgb(88,96,102)';
    ctx.beginPath();
    ctx.ellipse(lx, ly, 15 + shade * 10, 9 + shade * 6, a, 0, Math.PI * 2);
    ctx.fill();
  }
  return downscaleToPalette(hi, outW, outH, SNOW_FOLIAGE_PALETTE);
}
