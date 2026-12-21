/**
 * Optional `?perf=1` loading instrumentation.
 * Zero allocations and zero timing calls when disabled.
 */

export interface ChunkPerfEntry {
  stylizeCount: number;
  stylizeMs: number;
  forestCount: number;
  forestMs: number;
  renatCount: number;
  renatMs: number;
}

export interface PerfSummary {
  totalLoadMs: number;
  maxFrameMs: number;
  z15Requests: number;
  stylizeCalls: number;
  stylizeTotalMs: number;
  forestCalls: number;
  forestTotalMs: number;
  renatCalls: number;
  renatTotalMs: number;
  chunkCount: number;
  maxRestylesPerChunk: number;
  perChunk: Record<string, ChunkPerfEntry>;
}

export function isPerfQueryEnabled(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return new URLSearchParams(window.location.search).get('perf') === '1';
  } catch {
    return false;
  }
}

export class PerfTracker {
  private loadStartMs = 0;
  private finished = false;
  private maxFrameMs = 0;
  private z15Requests = 0;
  private stylizeCalls = 0;
  private stylizeTotalMs = 0;
  private forestCalls = 0;
  private forestTotalMs = 0;
  private renatCalls = 0;
  private renatTotalMs = 0;
  private perChunk = new Map<string, ChunkPerfEntry>();

  constructor() {
    this.reset();
  }

  private entry(key: string): ChunkPerfEntry {
    let e = this.perChunk.get(key);
    if (!e) {
      e = {
        stylizeCount: 0,
        stylizeMs: 0,
        forestCount: 0,
        forestMs: 0,
        renatCount: 0,
        renatMs: 0,
      };
      this.perChunk.set(key, e);
    }
    return e;
  }

  reset(): void {
    this.loadStartMs = performance.now();
    this.finished = false;
    this.maxFrameMs = 0;
    this.z15Requests = 0;
    this.stylizeCalls = 0;
    this.stylizeTotalMs = 0;
    this.forestCalls = 0;
    this.forestTotalMs = 0;
    this.renatCalls = 0;
    this.renatTotalMs = 0;
    this.perChunk.clear();
  }

  recordFrame(frameMs: number): void {
    if (this.finished) return;
    if (frameMs > this.maxFrameMs) this.maxFrameMs = frameMs;
  }

  recordStylize(chunkKey: string, durationMs: number): void {
    this.stylizeCalls += 1;
    this.stylizeTotalMs += durationMs;
    const e = this.entry(chunkKey);
    e.stylizeCount += 1;
    e.stylizeMs += durationMs;
  }

  recordForest(chunkKey: string, durationMs: number): void {
    this.forestCalls += 1;
    this.forestTotalMs += durationMs;
    const e = this.entry(chunkKey);
    e.forestCount += 1;
    e.forestMs += durationMs;
  }

  recordRenaturalize(chunkKey: string, durationMs: number): void {
    this.renatCalls += 1;
    this.renatTotalMs += durationMs;
    const e = this.entry(chunkKey);
    e.renatCount += 1;
    e.renatMs += durationMs;
  }

  recordZ15Requests(count: number): void {
    this.z15Requests += count;
  }

  finishIfPending(): PerfSummary | null {
    if (this.finished) return null;
    this.finished = true;
    const totalLoadMs = performance.now() - this.loadStartMs;
    let maxRestylesPerChunk = 0;
    const perChunkObj: Record<string, ChunkPerfEntry> = {};
    for (const [k, v] of this.perChunk.entries()) {
      perChunkObj[k] = {
        stylizeCount: v.stylizeCount,
        stylizeMs: Number(v.stylizeMs.toFixed(1)),
        forestCount: v.forestCount,
        forestMs: Number(v.forestMs.toFixed(1)),
        renatCount: v.renatCount,
        renatMs: Number(v.renatMs.toFixed(1)),
      };
      if (v.stylizeCount > maxRestylesPerChunk) maxRestylesPerChunk = v.stylizeCount;
    }
    const summary: PerfSummary = {
      totalLoadMs: Number(totalLoadMs.toFixed(1)),
      maxFrameMs: Number(this.maxFrameMs.toFixed(1)),
      z15Requests: this.z15Requests,
      stylizeCalls: this.stylizeCalls,
      stylizeTotalMs: Number(this.stylizeTotalMs.toFixed(1)),
      forestCalls: this.forestCalls,
      forestTotalMs: Number(this.forestTotalMs.toFixed(1)),
      renatCalls: this.renatCalls,
      renatTotalMs: Number(this.renatTotalMs.toFixed(1)),
      chunkCount: this.perChunk.size,
      maxRestylesPerChunk,
      perChunk: perChunkObj,
    };
    console.info(
      `[perf] Load complete in ${summary.totalLoadMs}ms | maxFrame=${summary.maxFrameMs}ms | z15Req=${summary.z15Requests} | stylize=${summary.stylizeCalls} (${summary.stylizeTotalMs}ms, max ${summary.maxRestylesPerChunk}/chunk) | forest=${summary.forestCalls} (${summary.forestTotalMs}ms) | renat=${summary.renatCalls} (${summary.renatTotalMs}ms) | chunks=${summary.chunkCount}`,
      summary,
    );
    return summary;
  }
}
