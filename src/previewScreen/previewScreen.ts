/**
 * Preview screen overlay & orbit-camera diorama controller:
 * 1. Loading bar during bake (or instant cache load notice)
 * 2. Low-res orbit-camera diorama of the entire 5x5 world (rendered via the main
 *    WebGLRenderer + LowResTarget + PostProcessPass — zero extra GL contexts)
 * 3. Stats panel: elevation range, water %, forest %, world size, cache/OSM source
 * 4. Click-to-pick spawn point on diorama + "Enter world" button
 */

import * as THREE from 'three';
import { parseCoordinates } from '../core/geo';
import { clamp } from '../core/math';
import type { PostProcessPass } from '../style/postProcess';
import type { LowResTarget } from '../style/renderTarget';
import type { BakeProgress, WorldData } from '../worldBake/types';
import { WorldDiorama, type PickedSpawn } from './dioramaBuilder';

export interface PreviewScreenCallbacks {
  onLoadCoords: (lat: number, lon: number, forceRebake: boolean) => void;
  onEnterWorld: (world: WorldData, spawn: PickedSpawn) => void;
  onCancel?: () => void;
}

export type PreviewPhase = 'hidden' | 'loading' | 'preview';

export class PreviewScreen {
  private readonly root: HTMLElement;
  private readonly host: HTMLElement;
  private readonly cb: PreviewScreenCallbacks;
  private readonly camera: THREE.PerspectiveCamera;

  private readonly loadingPanel: HTMLElement;
  private readonly progressBar: HTMLElement;
  private readonly progressText: HTMLElement;
  private readonly progressPct: HTMLElement;
  private readonly hudOverlay: HTMLElement;
  private readonly statsEl: HTMLElement;
  private readonly spawnEl: HTMLElement;
  private readonly sourceBadge: HTMLElement;
  private readonly coordInput: HTMLInputElement;
  private readonly errEl: HTMLElement;
  private readonly enterBtn: HTMLButtonElement;

  private phase: PreviewPhase = 'hidden';
  private world: WorldData | null = null;
  private diorama: WorldDiorama | null = null;
  private spawn: PickedSpawn | null = null;

  private yaw = 0.65;
  private pitch = 0.62;
  private radius = 108;
  private dragging = false;
  private pointerMoved = false;
  private downX = 0;
  private downY = 0;
  private lastX = 0;
  private lastY = 0;
  private lastStats = { tris: 0, calls: 0 };

  constructor(host: HTMLElement, aspect: number, cb: PreviewScreenCallbacks) {
    this.host = host;
    this.cb = cb;
    this.camera = new THREE.PerspectiveCamera(44, aspect, 0.5, 420);
    this.updateOrbitCamera();

    this.root = document.createElement('div');
    this.root.className = 'pointer-events-none fixed inset-0 z-20 hidden flex-col justify-between p-3 font-mono text-[11px] text-[#dcd4c0]';
    host.appendChild(this.root);

    // Top bar (coordinate picker + source badge)
    const topBar = document.createElement('div');
    topBar.className = 'flex flex-wrap items-center justify-between gap-2';

    const leftBox = document.createElement('div');
    leftBox.className = 'pointer-events-auto flex flex-wrap items-center gap-1.5 border border-[#5f5848] bg-[#171511]/95 px-2.5 py-1.5';
    const title = document.createElement('span');
    title.className = 'mr-1 font-bold uppercase tracking-wider text-[#e8be78]';
    title.textContent = 'RTW-PSX World';
    this.coordInput = document.createElement('input');
    this.coordInput.type = 'text';
    this.coordInput.placeholder = 'Paste lat, lon from Google Maps';
    this.coordInput.className = 'w-56 border border-[#4f483b] bg-[#0f0e0b] px-2 py-1 text-[11px] text-[#e6dec9] placeholder-[#756e5f] focus:border-[#d8a760] focus:outline-none';
    this.coordInput.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') this.submitCoords(false);
    });
    const loadBtn = this.makeBtn('Bake 5x5', () => this.submitCoords(false), true);
    const rebakeBtn = this.makeBtn('Re-bake', () => this.submitCoords(true), false);
    this.errEl = document.createElement('span');
    this.errEl.className = 'hidden text-[#d97862]';
    leftBox.append(title, this.coordInput, loadBtn, rebakeBtn, this.errEl);

    this.sourceBadge = document.createElement('div');
    this.sourceBadge.className = 'border border-[#5f5848] bg-[#171511]/95 px-2.5 py-1 text-[10px] uppercase tracking-wider text-[#c7bfa8]';
    this.sourceBadge.textContent = '5x5 z13 (~17 km)';
    topBar.append(leftBox, this.sourceBadge);

    // Loading bar panel (centered)
    this.loadingPanel = document.createElement('div');
    this.loadingPanel.className = 'pointer-events-auto mx-auto hidden w-full max-w-md border border-[#7c6138] bg-[#14120e]/95 p-4';
    const loadTitle = document.createElement('div');
    loadTitle.className = 'mb-2 flex items-center justify-between text-[11px] uppercase tracking-wider text-[#e8be78]';
    const loadLabel = document.createElement('span');
    loadLabel.textContent = 'Baking bounded 5x5 world...';
    this.progressPct = document.createElement('span');
    this.progressPct.className = 'tabular-nums';
    this.progressPct.textContent = '0%';
    loadTitle.append(loadLabel, this.progressPct);

    const barTrack = document.createElement('div');
    barTrack.className = 'h-3 w-full border border-[#5f5848] bg-[#0b0a08]';
    this.progressBar = document.createElement('div');
    this.progressBar.className = 'h-full w-0 bg-[#d8a760] transition-[width] duration-150';
    barTrack.appendChild(this.progressBar);

    this.progressText = document.createElement('div');
    this.progressText.className = 'mt-2 text-[10px] text-[#aba28d]';
    this.progressText.textContent = 'Checking cache...';
    this.loadingPanel.append(loadTitle, barTrack, this.progressText);

    // Preview stats + Enter world dock (bottom)
    this.hudOverlay = document.createElement('div');
    this.hudOverlay.className = 'hidden flex-col items-center gap-2';

    const hint = document.createElement('div');
    hint.className = 'border border-[#474236] bg-[#14120e]/88 px-2.5 py-0.5 text-[10px] text-[#aba28d]';
    hint.textContent = 'Drag to orbit · Scroll to zoom · Click terrain to pick spawn point';

    const dock = document.createElement('div');
    dock.className = 'pointer-events-auto flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 border border-[#5f5848] bg-[#171511]/95 px-3 py-2';

    const statsWrap = document.createElement('div');
    statsWrap.className = 'flex flex-col gap-0.5';
    this.statsEl = document.createElement('div');
    this.statsEl.className = 'text-[11px] tabular-nums text-[#e6dec9]';
    this.spawnEl = document.createElement('div');
    this.spawnEl.className = 'text-[10px] tabular-nums text-[#c7bfa8]';
    statsWrap.append(this.statsEl, this.spawnEl);

    const actions = document.createElement('div');
    actions.className = 'flex items-center gap-2';
    this.enterBtn = this.makeBtn('Enter world', () => {
      if (this.world && this.spawn) this.cb.onEnterWorld(this.world, this.spawn);
    }, true);
    this.enterBtn.className += ' px-4 py-1.5 text-[11px] font-bold';
    actions.append(this.enterBtn);

    dock.append(statsWrap, actions);
    this.hudOverlay.append(hint, dock);

    this.root.append(topBar, this.loadingPanel, this.hudOverlay);

    // Orbit + click-to-pick events on the canvas container
    this.host.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    this.host.addEventListener('wheel', this.onWheel, { passive: false });
  }

  private makeBtn(label: string, onClick: () => void, accent: boolean): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.className = accent
      ? 'cursor-pointer border border-[#a98448] bg-[#362916] px-2.5 py-1 text-[10px] uppercase tracking-wider text-[#f2cf8e] hover:bg-[#49381f]'
      : 'cursor-pointer border border-[#544d3e] bg-[#221f19] px-2.5 py-1 text-[10px] uppercase tracking-wider text-[#d8d0be] hover:bg-[#312c22]';
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      onClick();
    });
    return b;
  }

  private submitCoords(forceRebake: boolean): void {
    const parsed = parseCoordinates(this.coordInput.value);
    if (!parsed) {
      this.errEl.textContent = 'Invalid lat, lon';
      this.errEl.classList.remove('hidden');
      return;
    }
    this.errEl.classList.add('hidden');
    this.cb.onLoadCoords(parsed.lat, parsed.lon, forceRebake);
  }

  get isActive(): boolean {
    return this.phase !== 'hidden';
  }

  getPhase(): PreviewPhase {
    return this.phase;
  }

  getLastRenderStats(): { tris: number; calls: number } {
    return this.lastStats;
  }

  setAspect(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  showLoading(lat: number, lon: number): void {
    this.phase = 'loading';
    this.coordInput.value = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
    this.errEl.classList.add('hidden');
    this.root.classList.remove('hidden');
    this.root.classList.add('flex');
    this.loadingPanel.classList.remove('hidden');
    this.hudOverlay.classList.add('hidden');
    this.hudOverlay.classList.remove('flex');
    this.progressBar.style.width = '2%';
    this.progressPct.textContent = '0%';
    this.progressText.textContent = 'Checking IndexedDB cache...';
    this.sourceBadge.textContent = 'LOADING...';
  }

  setProgress(p: BakeProgress): void {
    const pct = Math.round(clamp(p.fraction, 0, 1) * 100);
    this.progressBar.style.width = `${Math.max(2, pct)}%`;
    this.progressPct.textContent = `${pct}%`;
    this.progressText.textContent = p.message;
  }

  showWorld(world: WorldData, fromCache: boolean): void {
    this.diorama?.dispose();
    this.world = world;
    this.diorama = new WorldDiorama(world);
    this.spawn = this.diorama.setSpawnWorld(
      (world.worldBounds.minX + world.worldBounds.maxX) * 0.5,
      (world.worldBounds.minZ + world.worldBounds.maxZ) * 0.5,
    );

    this.phase = 'preview';
    this.root.classList.remove('hidden');
    this.root.classList.add('flex');
    this.loadingPanel.classList.add('hidden');
    this.hudOverlay.classList.remove('hidden');
    this.hudOverlay.classList.add('flex');

    const st = world.stats;
    const kmW = (world.worldBounds.widthM / 1000).toFixed(1);
    const kmD = (world.worldBounds.depthM / 1000).toFixed(1);
    this.statsEl.textContent =
      `Elev ${Math.round(st.minElevationM)}–${Math.round(st.maxElevationM)} m · ` +
      `Water ${(st.waterRatio * 100).toFixed(1)}% · ` +
      `Forest ${(st.forestRatio * 100).toFixed(1)}% · ` +
      `${kmW}×${kmD} km`;

    const osmNote = st.osmTilesFallback > 0
      ? `OSM ${st.osmTilesOk}/${world.tiles.length}`
      : `OSM ${st.osmTilesOk}/${world.tiles.length}`;
    this.sourceBadge.textContent = fromCache
      ? `CACHED · ${osmNote}`
      : `BAKED · ${osmNote}`;
    this.sourceBadge.className = fromCache
      ? 'border border-[#6d8f52] bg-[#182113]/95 px-2.5 py-1 text-[10px] uppercase tracking-wider text-[#b9df92]'
      : 'border border-[#7c6138] bg-[#241d12]/95 px-2.5 py-1 text-[10px] uppercase tracking-wider text-[#e8be78]';

    this.updateSpawnReadout();
    this.updateOrbitCamera();
  }

  hide(): void {
    this.phase = 'hidden';
    this.root.classList.add('hidden');
    this.root.classList.remove('flex');
    this.loadingPanel.classList.add('hidden');
    this.hudOverlay.classList.add('hidden');
    this.hudOverlay.classList.remove('flex');
  }

  private updateSpawnReadout(): void {
    if (!this.spawn) return;
    this.spawnEl.textContent =
      `Spawn: ${this.spawn.lat.toFixed(5)}, ${this.spawn.lon.toFixed(5)} · ${Math.round(this.spawn.wy)} m`;
  }

  private updateOrbitCamera(): void {
    const cosP = Math.cos(this.pitch);
    const x = Math.sin(this.yaw) * cosP * this.radius;
    const y = Math.sin(this.pitch) * this.radius;
    const z = Math.cos(this.yaw) * cosP * this.radius;
    this.camera.position.set(x, y, z);
    this.camera.lookAt(0, 2, 0);
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (this.phase !== 'preview') return;
    const target = e.target as HTMLElement | null;
    if (target?.closest('button, input')) return;
    this.dragging = true;
    this.pointerMoved = false;
    this.downX = this.lastX = e.clientX;
    this.downY = this.lastY = e.clientY;
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (!this.dragging || this.phase !== 'preview') return;
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    if (Math.hypot(e.clientX - this.downX, e.clientY - this.downY) > 5) {
      this.pointerMoved = true;
    }
    this.yaw -= dx * 0.008;
    this.pitch = clamp(this.pitch + dy * 0.007, 0.22, 1.42);
    this.updateOrbitCamera();
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    if (!this.dragging) return;
    this.dragging = false;
    if (this.phase !== 'preview' || this.pointerMoved || !this.diorama) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest('button, input')) return;
    const rect = this.host.getBoundingClientRect();
    const ndcX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ndcY = -(((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
    const picked = this.diorama.pickSpawn(ndcX, ndcY, this.camera);
    if (picked) {
      this.spawn = picked;
      this.updateSpawnReadout();
    }
  };

  private readonly onWheel = (e: WheelEvent): void => {
    if (this.phase !== 'preview') return;
    e.preventDefault();
    this.radius = clamp(this.radius + e.deltaY * 0.08, 42, 185);
    this.updateOrbitCamera();
  };

  render(
    renderer: THREE.WebGLRenderer,
    lowRes: LowResTarget,
    post: PostProcessPass,
    elapsed: number,
  ): void {
    if (this.phase !== 'preview' || !this.diorama) {
      renderer.setRenderTarget(lowRes.target);
      renderer.setClearColor(0x0d0c0a, 1);
      renderer.clear();
      post.setFrameExposure(1.0);
      post.render(renderer, renderer.domElement.width, renderer.domElement.height);
      this.lastStats = { tris: 0, calls: 0 };
      return;
    }
    this.diorama.update(elapsed);
    post.setTime(elapsed);
    post.setFrameExposure(1.12);
    renderer.setRenderTarget(lowRes.target);
    renderer.clear();
    renderer.render(this.diorama.scene, this.camera);
    this.lastStats = {
      tris: renderer.info.render.triangles,
      calls: renderer.info.render.calls,
    };
    post.render(renderer, renderer.domElement.width, renderer.domElement.height);
  }

  dispose(): void {
    this.host.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.host.removeEventListener('wheel', this.onWheel);
    this.diorama?.dispose();
    this.root.remove();
  }
}
