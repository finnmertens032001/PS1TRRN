/**
 * Web Worker running pure pixel + OSM naturalization, PSX tile stylization,
 * and forest field computation off the main thread.
 * Uses transferable ArrayBuffers so 1024x1024 tiles stay zero-copy fast.
 */

import { EARTHY_TERRAIN_PALETTE } from '../style/palettes';
import { computeForestField, type ForestField, type ForestFieldOptions } from '../world/forestField';
import { naturalizeSatelliteBuffer, type NaturalizeOptions, type NaturalizeResult } from './naturalize';
import { stylizeSatelliteBuffer, type SatNeighbors } from './satStyle';
import type { RgbaImage } from './types';

export interface NaturalizeJobRequest {
  id: number;
  kind: 'naturalize';
  image: RgbaImage;
  opts: NaturalizeOptions;
}

export interface StylizeJobRequest {
  id: number;
  kind: 'stylize';
  image: RgbaImage;
  outSize: number;
  ditherStrength: number;
  desaturate: number;
  neighbors?: SatNeighbors;
}

export interface ForestJobRequest {
  id: number;
  kind: 'forest';
  opts: ForestFieldOptions;
}

export type NaturalizeWorkerRequest =
  | NaturalizeJobRequest
  | StylizeJobRequest
  | ForestJobRequest;

export interface NaturalizeWorkerResponse {
  id: number;
  kind: 'naturalize' | 'stylize' | 'forest';
  result?: NaturalizeResult;
  styled?: RgbaImage;
  forest?: ForestField;
  error?: string;
}

const ctx = self as unknown as {
  onmessage: ((ev: MessageEvent<NaturalizeWorkerRequest>) => void) | null;
  postMessage: (msg: NaturalizeWorkerResponse, transfer?: Transferable[]) => void;
};

ctx.onmessage = (ev: MessageEvent<NaturalizeWorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.kind === 'stylize') {
      const styled = stylizeSatelliteBuffer(
        msg.image,
        msg.outSize,
        EARTHY_TERRAIN_PALETTE,
        msg.ditherStrength,
        msg.desaturate,
        msg.neighbors,
      );
      ctx.postMessage({ id: msg.id, kind: 'stylize', styled }, [styled.data.buffer]);
      return;
    }
    if (msg.kind === 'forest') {
      const forest = computeForestField(msg.opts);
      ctx.postMessage(
        { id: msg.id, kind: 'forest', forest },
        [
          forest.density.buffer,
          forest.species.buffer,
          forest.heightScale.buffer,
          forest.shrubDensity.buffer,
        ],
      );
      return;
    }
    const result = naturalizeSatelliteBuffer(msg.image, msg.opts);
    ctx.postMessage(
      { id: msg.id, kind: 'naturalize', result },
      [result.image.data.buffer, result.mask.buffer, result.waterMask.buffer],
    );
  } catch (err) {
    ctx.postMessage({
      id: msg.id,
      kind: msg.kind ?? 'naturalize',
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
