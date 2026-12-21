/**
 * Automatic quality fallback tracker.
 * Shed order (cheapest visual impact first):
 *   1. Life effects (birds/particles/mist/smoke) -> OFF (gently trims forest density)
 *   2. Cloud detail (2 -> 1 -> 0)
 *   3. Shadows (REAL -> BLOB -> OFF) (trims forest density & ring radius)
 *   4. Draw distance radius (further trims forest density & radius)
 *   5. Internal framebuffer resolution
 *   6. Extra forest density/radius shed if FPS stays low
 */

import type { ShadowMode } from '../config';

export interface QualityState {
  drawRadius: number;
  resScale: number;
  lifeEnabled: boolean;
  cloudDetailLevel: 0 | 1 | 2;
  shadowMode: ShadowMode;
  forestDensityScale: number;
  forestRadiusScale: number;
  waterQuality: 0 | 1 | 2;
  avgFps: number;
  tier: number;
}

interface QualitySnapshot {
  drawRadius: number;
  resScale: number;
  lifeEnabled: boolean;
  cloudDetailLevel: 0 | 1 | 2;
  shadowMode: ShadowMode;
  forestDensityScale: number;
  forestRadiusScale: number;
  waterQuality: 0 | 1 | 2;
}

export class QualityGuard {
  private readonly initialRadius: number;
  private readonly initialShadowMode: ShadowMode;
  private readonly initialCloudDetail: 0 | 1 | 2;
  private readonly initialWaterQuality: 0 | 1 | 2;
  private readonly thresholdFps: number;
  private readonly recoveryFps: number;
  private readonly holdSeconds: number;
  private readonly recoveryHoldSeconds = 10.0;
  private readonly radiusRecoveryHoldSeconds = 20.0;
  private readonly cooldownSeconds = 4.0;
  private drawRadius: number;
  private resScale = 1.0;
  private lifeEnabled = true;
  private cloudDetailLevel: 0 | 1 | 2;
  private shadowMode: ShadowMode;
  private forestDensityScale = 1.0;
  private forestRadiusScale = 1.0;
  private waterQuality: 0 | 1 | 2;
  private tier = 0;
  private belowTimer = 0;
  private aboveTimer = 0;
  private cooldownTimer = 0;
  private loading = false;
  private accumTime = 0;
  private accumFrames = 0;
  private avgFps = 60;
  private history: QualitySnapshot[] = [];

  constructor(
    initialRadius: number,
    thresholdFps: number,
    holdSeconds: number,
    initialShadowMode: ShadowMode = 'BLOB',
    initialCloudDetail: 0 | 1 | 2 = 2,
    initialWaterQuality: 0 | 1 | 2 = 1,
  ) {
    this.initialRadius = Math.max(1, Math.round(initialRadius));
    this.initialShadowMode = initialShadowMode;
    this.initialCloudDetail = initialCloudDetail;
    this.initialWaterQuality = initialWaterQuality;
    this.drawRadius = this.initialRadius;
    this.shadowMode = initialShadowMode;
    this.cloudDetailLevel = initialCloudDetail;
    this.waterQuality = initialWaterQuality;
    this.thresholdFps = thresholdFps;
    this.recoveryFps = Math.max(thresholdFps + 10, 55);
    this.holdSeconds = holdSeconds;
  }

  setLoading(loading: boolean): void {
    this.loading = loading;
    if (loading) {
      this.belowTimer = 0;
      this.aboveTimer = 0;
    }
  }

  private snapshot(): QualitySnapshot {
    return {
      drawRadius: this.drawRadius,
      resScale: this.resScale,
      lifeEnabled: this.lifeEnabled,
      cloudDetailLevel: this.cloudDetailLevel,
      shadowMode: this.shadowMode,
      forestDensityScale: this.forestDensityScale,
      forestRadiusScale: this.forestRadiusScale,
      waterQuality: this.waterQuality,
    };
  }

  /**
   * Feed frame delta in seconds. Returns updated state ONLY when a quality step occurs.
   */
  sample(dtSeconds: number, enabled: boolean, isLoading?: boolean): QualityState | null {
    if (dtSeconds <= 0 || dtSeconds > 1.0) return null;
    if (isLoading !== undefined) this.loading = isLoading;

    this.accumTime += dtSeconds;
    this.accumFrames += 1;

    if (this.accumTime >= 0.4) {
      this.avgFps = this.accumFrames / this.accumTime;
      this.accumTime = 0;
      this.accumFrames = 0;
    }

    if (!enabled || this.loading) {
      this.belowTimer = 0;
      this.aboveTimer = 0;
      return null;
    }

    if (this.cooldownTimer > 0) {
      this.cooldownTimer = Math.max(0, this.cooldownTimer - dtSeconds);
      this.belowTimer = 0;
      this.aboveTimer = 0;
      return null;
    }

    if (this.avgFps < this.thresholdFps) {
      this.aboveTimer = Math.max(0, this.aboveTimer - dtSeconds);
      this.belowTimer += dtSeconds;
      if (this.belowTimer >= this.holdSeconds) {
        this.belowTimer = 0;
        if (this.lifeEnabled) {
          this.history.push(this.snapshot());
          this.lifeEnabled = false;
          this.forestDensityScale = Math.min(this.forestDensityScale, 0.85);
          if (this.waterQuality > 1) this.waterQuality = 1;
          this.tier += 1;
          return this.getState();
        }
        if (this.cloudDetailLevel > 0) {
          this.history.push(this.snapshot());
          this.cloudDetailLevel = (this.cloudDetailLevel - 1) as 0 | 1 | 2;
          if (this.cloudDetailLevel === 0) this.waterQuality = 0;
          this.tier += 1;
          return this.getState();
        }
        if (this.shadowMode === 'REAL') {
          this.history.push(this.snapshot());
          this.shadowMode = 'BLOB';
          this.forestDensityScale = Math.min(this.forestDensityScale, 0.78);
          this.tier += 1;
          return this.getState();
        }
        if (this.shadowMode === 'BLOB') {
          this.history.push(this.snapshot());
          this.shadowMode = 'OFF';
          this.forestDensityScale = Math.min(this.forestDensityScale, 0.68);
          this.forestRadiusScale = Math.min(this.forestRadiusScale, 0.85);
          this.tier += 1;
          return this.getState();
        }
        if (this.drawRadius > 1) {
          this.history.push(this.snapshot());
          this.drawRadius -= 1;
          this.forestDensityScale = Math.min(this.forestDensityScale, 0.55);
          this.forestRadiusScale = Math.min(this.forestRadiusScale, 0.72);
          this.waterQuality = 0;
          this.tier += 1;
          return this.getState();
        }
        if (this.resScale > 0.65) {
          this.history.push(this.snapshot());
          this.resScale = Math.max(0.625, Number((this.resScale - 0.125).toFixed(3)));
          this.tier += 1;
          return this.getState();
        }
        if (this.forestDensityScale > 0.35) {
          this.history.push(this.snapshot());
          this.forestDensityScale = Math.max(0.35, Number((this.forestDensityScale - 0.15).toFixed(2)));
          this.forestRadiusScale = Math.max(0.55, Number((this.forestRadiusScale - 0.12).toFixed(2)));
          this.tier += 1;
          return this.getState();
        }
      }
    } else if (this.history.length > 0 && this.avgFps >= this.recoveryFps) {
      this.belowTimer = Math.max(0, this.belowTimer - dtSeconds);
      this.aboveTimer += dtSeconds;
      const next = this.history[this.history.length - 1];
      const holdNeeded = next.drawRadius > this.drawRadius
        ? this.radiusRecoveryHoldSeconds
        : this.recoveryHoldSeconds;
      if (this.aboveTimer >= holdNeeded) {
        this.history.pop();
        this.drawRadius = Math.min(this.initialRadius, next.drawRadius);
        this.resScale = Math.min(1.0, next.resScale);
        this.lifeEnabled = next.lifeEnabled;
        this.cloudDetailLevel = Math.min(this.initialCloudDetail, next.cloudDetailLevel) as 0 | 1 | 2;
        this.shadowMode = next.shadowMode;
        this.forestDensityScale = Math.min(1.0, next.forestDensityScale);
        this.forestRadiusScale = Math.min(1.0, next.forestRadiusScale);
        this.waterQuality = Math.min(this.initialWaterQuality, next.waterQuality) as 0 | 1 | 2;
        this.tier = Math.max(0, this.tier - 1);
        this.aboveTimer = 0;
        this.belowTimer = 0;
        this.cooldownTimer = this.cooldownSeconds;
        return this.getState();
      }
    } else {
      this.belowTimer = Math.max(0, this.belowTimer - dtSeconds * 0.5);
      this.aboveTimer = Math.max(0, this.aboveTimer - dtSeconds * 0.5);
    }

    return null;
  }

  reset(initialRadius?: number, shadowMode?: ShadowMode, cloudDetail?: 0 | 1 | 2, waterQuality?: 0 | 1 | 2): void {
    this.drawRadius = Math.max(1, Math.round(initialRadius ?? this.initialRadius));
    this.resScale = 1.0;
    this.lifeEnabled = true;
    this.cloudDetailLevel = cloudDetail ?? this.initialCloudDetail;
    this.shadowMode = shadowMode ?? this.initialShadowMode;
    this.waterQuality = waterQuality ?? this.initialWaterQuality;
    this.forestDensityScale = 1.0;
    this.forestRadiusScale = 1.0;
    this.tier = 0;
    this.belowTimer = 0;
    this.aboveTimer = 0;
    this.cooldownTimer = 0;
    this.loading = false;
    this.history.length = 0;
    this.accumTime = 0;
    this.accumFrames = 0;
    this.avgFps = 60;
  }

  getState(): QualityState {
    return {
      drawRadius: this.drawRadius,
      resScale: this.resScale,
      lifeEnabled: this.lifeEnabled,
      cloudDetailLevel: this.cloudDetailLevel,
      shadowMode: this.shadowMode,
      forestDensityScale: this.forestDensityScale,
      forestRadiusScale: this.forestRadiusScale,
      waterQuality: this.waterQuality,
      avgFps: this.avgFps,
      tier: this.tier,
    };
  }
}
