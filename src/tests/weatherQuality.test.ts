import { describe, expect, it } from 'vitest';
import { QualityGuard } from '../core/quality';
import { WeatherSystem } from '../world/weather';

describe('WeatherSystem', () => {
  it('drifts wind direction, gusts, and cloud offset around base coverage', () => {
    const w = new WeatherSystem(0.4);
    const s0 = w.getState();
    expect(s0.cloudCoverage).toBeCloseTo(0.4, 2);
    for (let i = 0; i < 60; i++) w.update(0.25);
    const s1 = w.getState();
    expect(Math.hypot(s1.windDirX, s1.windDirZ)).toBeCloseTo(1.0, 4);
    expect(s1.cloudCoverage).toBeGreaterThanOrEqual(0.12);
    expect(s1.cloudCoverage).toBeLessThanOrEqual(0.82);
    expect(Math.hypot(s1.cloudOffsetX, s1.cloudOffsetZ)).toBeGreaterThan(10);
  });

  it('respects explicit tuning coverage override', () => {
    const w = new WeatherSystem(0.4);
    w.setCoverageOverride(0.75);
    const s = w.update(0.5);
    expect(s.cloudCoverage).toBeCloseTo(0.75, 4);
  });
});

describe('QualityGuard extended fallback order', () => {
  it('sheds life -> cloud detail -> shadows -> draw radius -> resolution', () => {
    const q = new QualityGuard(2, 50, 0.5, 'REAL', 2);
    const feedLowFps = () => {
      for (let i = 0; i < 20; i++) {
        const res = q.sample(0.05, true); // 20 FPS < 50 threshold
        if (res) return res;
      }
      return null;
    };

    const s1 = feedLowFps();
    expect(s1?.lifeEnabled).toBe(false);

    const s2 = feedLowFps();
    expect(s2?.cloudDetailLevel).toBe(1);

    const s3 = feedLowFps();
    expect(s3?.cloudDetailLevel).toBe(0);

    const s4 = feedLowFps();
    expect(s4?.shadowMode).toBe('BLOB');

    const s5 = feedLowFps();
    expect(s5?.shadowMode).toBe('OFF');

    const s6 = feedLowFps();
    expect(s6?.drawRadius).toBe(1);

    const s7 = feedLowFps();
    expect(s7?.resScale).toBeLessThan(1.0);
  });

  it('never degrades quality or accumulates belowTimer while loading', () => {
    const q = new QualityGuard(2, 45, 3, 'BLOB', 2, 1);
    for (let i = 0; i < 300; i++) {
      // 10 FPS (0.1 s/frame) for 30 s while loading
      expect(q.sample(0.1, true, true)).toBeNull();
    }
    const state = q.getState();
    expect(state.tier).toBe(0);
    expect(state.lifeEnabled).toBe(true);
    expect(state.drawRadius).toBe(2);
    expect(state.shadowMode).toBe('BLOB');
    expect(state.cloudDetailLevel).toBe(2);
    expect(state.resScale).toBe(1.0);

    // Turning off loading must not immediately shed from stale timer
    expect(q.sample(0.1, true, false)).toBeNull();
    expect(q.getState().tier).toBe(0);
  });

  it('degrades after sustained low fps when not loading and recovers step by step on sustained good fps', () => {
    const q = new QualityGuard(2, 45, 1.0, 'BLOB', 2, 1);

    // Helper: advance simulated time at fixed fps
    const advance = (seconds: number, fps: number, loading = false) => {
      const dt = 1 / fps;
      const steps = Math.ceil(seconds / dt);
      const events = [];
      for (let i = 0; i < steps; i++) {
        const ev = q.sample(dt, true, loading);
        if (ev) events.push(ev);
      }
      return events;
    };

    // Shed step-by-step until drawRadius drops to 1 (life, cloud 1, cloud 0, shadow OFF, drawRadius 1)
    let guard = 0;
    while (q.getState().drawRadius > 1 && guard++ < 40) {
      advance(0.5, 20);
    }
    expect(q.getState().drawRadius).toBe(1);
    expect(q.getState().lifeEnabled).toBe(false);
    expect(q.getState().shadowMode).toBe('OFF');

    // Recovery should NOT happen while loading
    expect(advance(30, 60, true)).toHaveLength(0);
    expect(q.getState().drawRadius).toBe(1);

    // With drawRadius at the top of the recovery stack, 12s of 60 FPS is not yet enough (needs 20s)
    const tooSoon = advance(12, 60, false);
    expect(tooSoon).toHaveLength(0);
    expect(q.getState().drawRadius).toBe(1);

    // After enough sustained 60 FPS, drawRadius restores first
    const restoredRadius = advance(10, 60, false);
    expect(restoredRadius.some((s) => s.drawRadius === 2)).toBe(true);

    // Continue at 60 FPS until all tiers recover back to initial values without exceeding them
    advance(90, 60, false);
    const finalState = q.getState();
    expect(finalState.tier).toBe(0);
    expect(finalState.drawRadius).toBe(2);
    expect(finalState.resScale).toBe(1.0);
    expect(finalState.lifeEnabled).toBe(true);
    expect(finalState.cloudDetailLevel).toBe(2);
    expect(finalState.shadowMode).toBe('BLOB');
    expect(finalState.waterQuality).toBe(1);
    expect(finalState.forestDensityScale).toBe(1.0);
    expect(finalState.forestRadiusScale).toBe(1.0);
  });

  it('prevents oscillation under borderline FPS and enforces cooldown after recovery', () => {
    const q = new QualityGuard(2, 45, 1.0, 'BLOB', 2, 1);
    const run = (seconds: number, fps: number) => {
      const dt = 1 / fps;
      const steps = Math.ceil(seconds / dt);
      let changes = 0;
      for (let i = 0; i < steps; i++) {
        if (q.sample(dt, true, false)) changes += 1;
      }
      return changes;
    };

    // Trigger 1 step down (life off) — ~0.4s to update avgFps + 1.0s holdSeconds
    expect(run(1.8, 20)).toBe(1);
    expect(q.getState().lifeEnabled).toBe(false);

    // Borderline 50 FPS (between threshold 45 and recovery 55) must not oscillate
    expect(run(25, 50)).toBe(0);
    expect(q.getState().lifeEnabled).toBe(false);

    // Recover at 60 FPS (~10.5s)
    expect(run(12, 60)).toBe(1);
    expect(q.getState().lifeEnabled).toBe(true);

    // Immediately after recovery, cooldown (4s) blocks rapid re-shedding
    expect(run(2.5, 20)).toBe(0);
    expect(q.getState().lifeEnabled).toBe(true);
  });
});
