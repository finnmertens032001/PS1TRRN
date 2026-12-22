/**
 * Phase 1 Manual Water Editor:
 * - Strictly north-up top-down 2D Canvas view of the full baked 5x5 world
 * - Smooth cursor-centered zoom & pan
 * - Satellite (default) / Hillshaded Height view toggle
 * - Polygon tool (lake, pond, sea, ocean, wide_river) with holes/islands
 * - Line tool (river, canal, stream) with adjustable width (m) and flow-direction flip
 * - Select, drag vertex, insert midpoint vertex, delete vertex, delete shape, change type
 * - Undo/Redo stack (deep-cloned snapshots)
 * - Lat/Lon storage with per-location localStorage autosave + JSON export/import
 */

import { CONFIG } from '../config';
import { latLonToWorld, parseCoordinates, worldToLatLon, type LatLon } from '../core/geo';
import { clamp } from '../core/math';
import type { WorldData } from '../worldBake/types';
import { sampleWorldHeight } from '../worldCells/cellSlicer';
import { HistoryStack } from './history';
import { analyzeWaterDocWarnings, computeWideRiverAxis } from './manualResolver';
import { buildEditorBaseMaps, type EditorBaseMaps } from './renderMaps';
import { loadWaterDoc, parseWaterDocJson, saveWaterDoc, serializeWaterDoc } from './storage';
import {
  extractOsmSuggestions,
  guessPolygonWaterKind,
  runMagicWand,
  type OsmWaterSuggestion,
  type RgbaBuffer,
} from './smartSelect';
import {
  approxLineLengthM,
  approxPolygonAreaM2,
  cloneShapes,
  createEmptyWaterDoc,
  createShapeId,
  DEFAULT_LINE_WIDTH_M,
  formatArea,
  formatLength,
  isLineShape,
  isPolygonShape,
  LINE_WATER_KINDS,
  locationKeyForWorld,
  POLYGON_WATER_KINDS,
  WATER_KIND_COLORS,
  WATER_KIND_LABELS,
  type LineWaterShape,
  type ManualLineWaterKind,
  type ManualPolygonWaterKind,
  type ManualWaterShape,
  type PolygonWaterShape,
  type WaterEditorDocument,
} from './types';

export type EditorTool = 'select' | 'polygon' | 'line' | 'hole' | 'wand';
export type EditorBaseLayer = 'satellite' | 'height';

export interface WaterEditorCallbacks {
  onLoadCoords: (lat: number, lon: number, forceRebake: boolean) => void;
  onGenerate: (world: WorldData, doc: WaterEditorDocument) => void;
}

interface VertexRef {
  shapeId: string;
  /** -1 = polygon outer ring, >= 0 = polygon hole index, -2 = line points */
  ringIndex: number;
  pointIndex: number;
}

interface MidpointRef {
  shapeId: string;
  ringIndex: number;
  insertIndex: number;
  x: number;
  z: number;
}

interface ScreenPt {
  x: number;
  y: number;
}

interface XZPt {
  x: number;
  z: number;
}

function pointInRing(px: number, pz: number, ring: ReadonlyArray<XZPt>): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i].x;
    const zi = ring[i].z;
    const xj = ring[j].x;
    const zj = ring[j].z;
    if ((zi > pz) !== (zj > pz) && px < ((xj - xi) * (pz - zi)) / (zj - zi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function distSqToSeg(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  let t = 0;
  if (lenSq > 1e-6) {
    t = clamp(((px - ax) * abx + (py - ay) * aby) / lenSq, 0, 1);
  }
  const dx = px - (ax + abx * t);
  const dy = py - (ay + aby * t);
  return dx * dx + dy * dy;
}

export class WaterEditor {
  private readonly host: HTMLElement;
  private readonly cb: WaterEditorCallbacks;
  private readonly root: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly canvasWrap: HTMLElement;

  // Top bar elements
  private readonly coordInput: HTMLInputElement;
  private readonly errEl: HTMLElement;
  private readonly sourceBadge: HTMLElement;
  private readonly satBtn: HTMLButtonElement;
  private readonly heightBtn: HTMLButtonElement;
  private readonly undoBtn: HTMLButtonElement;
  private readonly redoBtn: HTMLButtonElement;
  private readonly fileInput: HTMLInputElement;

  // Tool bar elements
  private readonly toolBtns: Record<EditorTool, HTMLButtonElement>;
  private readonly osmHintsBtn: HTMLButtonElement;
  private readonly polyKindSelect: HTMLSelectElement;
  private readonly lineKindSelect: HTMLSelectElement;
  private readonly widthWrap: HTMLElement;
  private readonly widthSlider: HTMLInputElement;
  private readonly widthLabel: HTMLElement;
  private readonly wandWrap: HTMLElement;
  private readonly wandTolSlider: HTMLInputElement;
  private readonly wandTolLabel: HTMLElement;
  private readonly wandPreviewBar: HTMLElement;
  private readonly wandPreviewKindSelect: HTMLSelectElement;
  private readonly wandPreviewMeta: HTMLElement;

  // Inspector elements
  private readonly warningsEl: HTMLElement;
  private readonly inspectorBody: HTMLElement;
  private readonly shapeListEl: HTMLElement;
  private readonly saveBadge: HTMLElement;
  private readonly cursorEl: HTMLElement;
  private readonly hintEl: HTMLElement;
  private readonly scaleLabel: HTMLElement;
  private readonly scaleBar: HTMLElement;

  private active = false;
  private world: WorldData | null = null;
  private maps: EditorBaseMaps | null = null;
  private doc: WaterEditorDocument | null = null;
  private history = new HistoryStack<ManualWaterShape[]>([], cloneShapes, 60);

  private tool: EditorTool = 'select';
  private baseLayer: EditorBaseLayer = 'satellite';
  private activePolyKind: ManualPolygonWaterKind = 'lake';
  private activeLineKind: ManualLineWaterKind = 'river';
  private activeLineWidthM = DEFAULT_LINE_WIDTH_M.river;

  private selectedShapeId: string | null = null;
  private selectedVertex: VertexRef | null = null;
  private draftPoints: LatLon[] = [];
  private hoverWorld: XZPt | null = null;
  private hoverScreen: ScreenPt | null = null;
  private saveTimer: number | null = null;
  private resizeObs: ResizeObserver | null = null;

  // Phase 3 smart selection state
  private satRgba: RgbaBuffer | null = null;
  private showOsmHints = true;
  private osmSuggestions: OsmWaterSuggestion[] = [];
  private wandTolerance = 24;
  private wandSeedUV: { u: number; v: number } | null = null;
  private wandPreview: PolygonWaterShape | null = null;
  private wandPreviewPx = 0;

  // View transform: world XZ (meters) -> canvas CSS pixels
  private viewCenterX = 0;
  private viewCenterZ = 0;
  private pxPerMeter = 0.05;
  private viewW = 800;
  private viewH = 600;
  private dpr = 1;

  // Interaction state
  private panning = false;
  private panStartX = 0;
  private panStartY = 0;
  private panOriginCenterX = 0;
  private panOriginCenterZ = 0;
  private spaceDown = false;
  private draggingVertex: VertexRef | null = null;
  private dragBeforeSnapshot: ManualWaterShape[] | null = null;
  private dragMoved = false;

  private toastMsg: string | null = null;
  private toastUntilMs = 0;

  constructor(host: HTMLElement, cb: WaterEditorCallbacks) {
    this.host = host;
    this.cb = cb;

    this.root = document.createElement('div');
    this.root.className =
      'fixed inset-0 z-30 hidden flex-col bg-[#0d0c0a] font-mono text-[11px] text-[#dcd4c0] select-none';
    this.root.dataset.testid = 'water-editor';

    // ---------------- TOP BAR ----------------
    const topBar = document.createElement('div');
    topBar.className =
      'flex flex-wrap items-center justify-between gap-2 border-b border-[#5f5848] bg-[#171511] px-2.5 py-1.5';

    const leftTop = document.createElement('div');
    leftTop.className = 'flex flex-wrap items-center gap-1.5';
    const title = document.createElement('span');
    title.className = 'mr-1 font-bold uppercase tracking-wider text-[#e8be78]';
    title.textContent = 'Water Editor';
    this.coordInput = document.createElement('input');
    this.coordInput.type = 'text';
    this.coordInput.placeholder = 'lat, lon';
    this.coordInput.className =
      'w-48 border border-[#4f483b] bg-[#0f0e0b] px-2 py-1 text-[11px] text-[#e6dec9] placeholder-[#756e5f] focus:border-[#d8a760] focus:outline-none';
    this.coordInput.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') this.submitCoords(false);
    });
    const loadBtn = this.makeBtn('Load', () => this.submitCoords(false));
    this.errEl = document.createElement('span');
    this.errEl.className = 'hidden text-[10px] text-[#d97862]';
    this.sourceBadge = document.createElement('span');
    this.sourceBadge.className =
      'border border-[#474236] bg-[#110f0c] px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-[#aba28d]';
    this.sourceBadge.textContent = '5x5';
    leftTop.append(title, this.coordInput, loadBtn, this.sourceBadge, this.errEl);

    const midTop = document.createElement('div');
    midTop.className = 'flex items-center gap-1';
    this.satBtn = this.makeBtn('Satellite', () => this.setBaseLayer('satellite'));
    this.heightBtn = this.makeBtn('Height', () => this.setBaseLayer('height'));
    const sep1 = this.makeSep();
    const zoomInBtn = this.makeBtn('+', () => this.zoomBy(1.35));
    const zoomOutBtn = this.makeBtn('−', () => this.zoomBy(1 / 1.35));
    const fitBtn = this.makeBtn('Fit', () => this.fitView());
    midTop.append(this.satBtn, this.heightBtn, sep1, zoomOutBtn, zoomInBtn, fitBtn);

    const rightTop = document.createElement('div');
    rightTop.className = 'flex flex-wrap items-center gap-1.5';
    this.undoBtn = this.makeBtn('Undo', () => this.undo());
    this.redoBtn = this.makeBtn('Redo', () => this.redo());
    const exportBtn = this.makeBtn('Export JSON', () => this.exportJson());
    const importBtn = this.makeBtn('Import JSON', () => this.fileInput.click());
    this.fileInput = document.createElement('input');
    this.fileInput.type = 'file';
    this.fileInput.accept = 'application/json,.json';
    this.fileInput.className = 'hidden';
    this.fileInput.addEventListener('change', () => this.handleImportFile());
    const clearBtn = this.makeBtn('Clear', () => this.clearAllShapes());
    const genBtn = this.makeBtn('Generate', () => this.handleGenerate(), true);
    genBtn.className += ' px-3.5 py-1 font-bold';
    genBtn.dataset.testid = 'water-editor-generate';
    rightTop.append(this.undoBtn, this.redoBtn, this.makeSep(), exportBtn, importBtn, clearBtn, genBtn, this.fileInput);

    topBar.append(leftTop, midTop, rightTop);

    // ---------------- TOOL STRIP ----------------
    const toolBar = document.createElement('div');
    toolBar.className =
      'flex flex-wrap items-center justify-between gap-2 border-b border-[#474236] bg-[#14120e] px-2.5 py-1';

    const toolGroup = document.createElement('div');
    toolGroup.className = 'flex flex-wrap items-center gap-1';
    this.toolBtns = {
      select: this.makeBtn('Select (V)', () => this.setTool('select')),
      polygon: this.makeBtn('Polygon (P)', () => this.setTool('polygon')),
      line: this.makeBtn('Line (L)', () => this.setTool('line')),
      hole: this.makeBtn('Island / Hole (H)', () => this.setTool('hole')),
      wand: this.makeBtn('Magic Wand (W)', () => this.setTool('wand')),
    };
    this.toolBtns.select.dataset.testid = 'tool-select';
    this.toolBtns.polygon.dataset.testid = 'tool-polygon';
    this.toolBtns.line.dataset.testid = 'tool-line';
    this.toolBtns.hole.dataset.testid = 'tool-hole';
    this.toolBtns.wand.dataset.testid = 'tool-wand';
    this.osmHintsBtn = this.makeBtn('OSM Hints: ON', () => {
      this.showOsmHints = !this.showOsmHints;
      this.updateOsmHintsBtn();
      this.render();
    });

    this.polyKindSelect = document.createElement('select');
    this.polyKindSelect.className =
      'border border-[#4f483b] bg-[#0f0e0b] px-1.5 py-0.5 text-[10px] text-[#e6dec9] focus:border-[#d8a760] focus:outline-none';
    for (const k of POLYGON_WATER_KINDS) {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = WATER_KIND_LABELS[k];
      this.polyKindSelect.appendChild(opt);
    }
    this.polyKindSelect.addEventListener('change', () => {
      this.activePolyKind = this.polyKindSelect.value as ManualPolygonWaterKind;
      const sel = this.getSelectedShape();
      if (sel && isPolygonShape(sel)) {
        this.mutateShapes((shapes) => {
          const target = shapes.find((s) => s.id === sel.id);
          if (target && isPolygonShape(target)) target.kind = this.activePolyKind;
        });
      }
      this.render();
    });

    this.lineKindSelect = document.createElement('select');
    this.lineKindSelect.className =
      'hidden border border-[#4f483b] bg-[#0f0e0b] px-1.5 py-0.5 text-[10px] text-[#e6dec9] focus:border-[#d8a760] focus:outline-none';
    for (const k of LINE_WATER_KINDS) {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = WATER_KIND_LABELS[k];
      this.lineKindSelect.appendChild(opt);
    }
    this.lineKindSelect.addEventListener('change', () => {
      const next = this.lineKindSelect.value as ManualLineWaterKind;
      this.activeLineKind = next;
      const sel = this.getSelectedShape();
      if (sel && isLineShape(sel)) {
        this.mutateShapes((shapes) => {
          const target = shapes.find((s) => s.id === sel.id);
          if (target && isLineShape(target)) target.kind = next;
        });
      } else {
        this.activeLineWidthM = DEFAULT_LINE_WIDTH_M[next];
        this.widthSlider.value = String(this.activeLineWidthM);
        this.widthLabel.textContent = `${this.activeLineWidthM} m`;
      }
      this.render();
    });

    this.widthWrap = document.createElement('div');
    this.widthWrap.className = 'hidden items-center gap-1.5 pl-1 text-[10px] text-[#c7bfa8]';
    const wlTitle = document.createElement('span');
    wlTitle.textContent = 'Width';
    this.widthSlider = document.createElement('input');
    this.widthSlider.type = 'range';
    this.widthSlider.min = '2';
    this.widthSlider.max = '200';
    this.widthSlider.step = '1';
    this.widthSlider.value = String(this.activeLineWidthM);
    this.widthSlider.className = 'w-24 accent-[#d8a760]';
    this.widthLabel = document.createElement('span');
    this.widthLabel.className = 'w-10 tabular-nums text-[#e6dec9]';
    this.widthLabel.textContent = `${this.activeLineWidthM} m`;
    this.widthSlider.addEventListener('input', () => {
      const w = Number(this.widthSlider.value);
      this.activeLineWidthM = w;
      this.widthLabel.textContent = `${w} m`;
      const sel = this.getSelectedShape();
      if (sel && isLineShape(sel)) {
        sel.widthM = w;
        this.scheduleAutosave();
        this.refreshInspector();
      }
      this.render();
    });
    this.widthSlider.addEventListener('change', () => {
      const sel = this.getSelectedShape();
      if (sel && isLineShape(sel)) {
        const w = Number(this.widthSlider.value);
        this.mutateShapes((shapes) => {
          const target = shapes.find((s) => s.id === sel.id);
          if (target && isLineShape(target)) target.widthM = w;
        });
      }
    });
    this.widthWrap.append(wlTitle, this.widthSlider, this.widthLabel);

    // Magic wand tolerance + accept/cancel preview bar
    this.wandWrap = document.createElement('div');
    this.wandWrap.className = 'hidden items-center gap-1.5 pl-1 text-[10px] text-[#c7bfa8]';
    const wtTitle = document.createElement('span');
    wtTitle.textContent = 'Tol';
    this.wandTolSlider = document.createElement('input');
    this.wandTolSlider.type = 'range';
    this.wandTolSlider.min = '4';
    this.wandTolSlider.max = '80';
    this.wandTolSlider.step = '1';
    this.wandTolSlider.value = String(this.wandTolerance);
    this.wandTolSlider.className = 'w-20 accent-[#76c8f2]';
    this.wandTolLabel = document.createElement('span');
    this.wandTolLabel.className = 'w-6 tabular-nums text-[#e6dec9]';
    this.wandTolLabel.textContent = String(this.wandTolerance);
    this.wandTolSlider.addEventListener('input', () => {
      this.wandTolerance = Number(this.wandTolSlider.value);
      this.wandTolLabel.textContent = String(this.wandTolerance);
      if (this.wandSeedUV) this.runWandAtUV(this.wandSeedUV.u, this.wandSeedUV.v);
    });
    this.wandWrap.append(wtTitle, this.wandTolSlider, this.wandTolLabel);

    this.wandPreviewBar = document.createElement('div');
    this.wandPreviewBar.className =
      'hidden items-center gap-1.5 border border-[#5a9ec4] bg-[#13222b] px-2 py-0.5 text-[10px] text-[#c6ebff]';
    this.wandPreviewMeta = document.createElement('span');
    this.wandPreviewMeta.textContent = 'Preview';
    this.wandPreviewKindSelect = document.createElement('select');
    this.wandPreviewKindSelect.className =
      'border border-[#4f7c99] bg-[#0f181f] px-1 py-0.5 text-[10px] text-[#e6f4ff] focus:outline-none';
    for (const k of POLYGON_WATER_KINDS) {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = WATER_KIND_LABELS[k];
      this.wandPreviewKindSelect.appendChild(opt);
    }
    this.wandPreviewKindSelect.addEventListener('change', () => {
      if (this.wandPreview) {
        this.wandPreview.kind = this.wandPreviewKindSelect.value as ManualPolygonWaterKind;
        this.render();
      }
    });
    const acceptWandBtn = this.makeBtn('Accept', () => this.acceptWandPreview(), true);
    acceptWandBtn.dataset.testid = 'wand-accept';
    const cancelWandBtn = this.makeBtn('Cancel', () => this.clearWandPreview());
    this.wandPreviewBar.append(
      this.wandPreviewMeta,
      this.wandPreviewKindSelect,
      acceptWandBtn,
      cancelWandBtn,
    );

    toolGroup.append(
      this.toolBtns.select,
      this.toolBtns.polygon,
      this.toolBtns.line,
      this.toolBtns.hole,
      this.toolBtns.wand,
      this.makeSep(),
      this.osmHintsBtn,
      this.makeSep(),
      this.polyKindSelect,
      this.lineKindSelect,
      this.widthWrap,
      this.wandWrap,
      this.wandPreviewBar,
    );

    this.saveBadge = document.createElement('div');
    this.saveBadge.className = 'text-[10px] uppercase tracking-wider text-[#9db888]';
    this.saveBadge.textContent = '0 shapes · Autosave ready';
    toolBar.append(toolGroup, this.saveBadge);

    // ---------------- MAIN WORKSPACE ----------------
    const main = document.createElement('div');
    main.className = 'relative flex min-h-0 flex-1 overflow-hidden';

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'relative min-w-0 flex-1 overflow-hidden bg-[#0a0907]';
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'block h-full w-full cursor-crosshair';
    this.ctx = this.canvas.getContext('2d')!;
    this.canvasWrap.appendChild(this.canvas);

    // North arrow badge (top-left of canvas)
    const northBadge = document.createElement('div');
    northBadge.className =
      'pointer-events-none absolute top-2.5 left-2.5 border border-[#5f5848] bg-[#14120e]/90 px-1.5 py-1 text-center text-[10px] font-bold leading-none text-[#e8be78]';
    northBadge.innerHTML = '<div>▲</div><div>N</div>';
    this.canvasWrap.appendChild(northBadge);

    // Scale bar (bottom-left of canvas)
    const scaleWrap = document.createElement('div');
    scaleWrap.className =
      'pointer-events-none absolute bottom-2.5 left-2.5 flex flex-col gap-0.5 border border-[#5f5848] bg-[#14120e]/90 px-2 py-1 text-[10px] text-[#dcd4c0]';
    this.scaleLabel = document.createElement('div');
    this.scaleLabel.className = 'tabular-nums';
    this.scaleLabel.textContent = '1 km';
    this.scaleBar = document.createElement('div');
    this.scaleBar.className = 'h-1.5 border-x border-b border-[#e8be78]';
    this.scaleBar.style.width = '80px';
    scaleWrap.append(this.scaleLabel, this.scaleBar);
    this.canvasWrap.appendChild(scaleWrap);

    // Inspector sidebar (right)
    const sidebar = document.createElement('div');
    sidebar.className =
      'flex w-64 shrink-0 flex-col border-l border-[#5f5848] bg-[#171511] text-[10px]';

    this.warningsEl = document.createElement('div');
    this.warningsEl.className =
      'hidden border-b border-[#7c5c2e] bg-[#2a1f10] px-2.5 py-1.5 text-[10px] leading-snug text-[#f5cc82]';

    const inspHeader = document.createElement('div');
    inspHeader.className =
      'border-b border-[#474236] px-2.5 py-1.5 font-bold uppercase tracking-wider text-[#e8be78]';
    inspHeader.textContent = 'Selection';
    this.inspectorBody = document.createElement('div');
    this.inspectorBody.className = 'border-b border-[#474236] p-2.5 text-[#c7bfa8]';

    const listHeader = document.createElement('div');
    listHeader.className =
      'border-b border-[#474236] px-2.5 py-1.5 font-bold uppercase tracking-wider text-[#e8be78]';
    listHeader.textContent = 'Shapes';
    this.shapeListEl = document.createElement('div');
    this.shapeListEl.className = 'min-h-0 flex-1 overflow-y-auto p-1.5';

    sidebar.append(this.warningsEl, inspHeader, this.inspectorBody, listHeader, this.shapeListEl);
    main.append(this.canvasWrap, sidebar);

    // ---------------- BOTTOM STATUS BAR ----------------
    const bottomBar = document.createElement('div');
    bottomBar.className =
      'flex flex-wrap items-center justify-between gap-2 border-t border-[#5f5848] bg-[#14120e] px-2.5 py-1 text-[10px] text-[#aba28d]';
    this.hintEl = document.createElement('div');
    this.cursorEl = document.createElement('div');
    this.cursorEl.className = 'tabular-nums text-[#dcd4c0]';
    this.cursorEl.textContent = '—';
    bottomBar.append(this.hintEl, this.cursorEl);

    this.root.append(topBar, toolBar, main, bottomBar);
    this.host.appendChild(this.root);

    // Events
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    this.canvas.addEventListener('contextmenu', this.onContextMenu);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObs = new ResizeObserver(() => this.resizeCanvas());
      this.resizeObs.observe(this.canvasWrap);
    }

    this.updateToolButtons();
    this.updateBaseLayerButtons();
    this.updateUndoRedoButtons();
  }

  private makeBtn(label: string, onClick: () => void, accent = false): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.className = accent
      ? 'cursor-pointer border border-[#a98448] bg-[#362916] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#f2cf8e] hover:bg-[#49381f] disabled:cursor-not-allowed disabled:opacity-40'
      : 'cursor-pointer border border-[#544d3e] bg-[#221f19] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#d8d0be] hover:bg-[#312c22] disabled:cursor-not-allowed disabled:opacity-40';
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      onClick();
    });
    return b;
  }

  private makeSep(): HTMLElement {
    const d = document.createElement('div');
    d.className = 'mx-0.5 h-4 w-px bg-[#474236]';
    return d;
  }

  get isActive(): boolean {
    return this.active;
  }

  getDocument(): WaterEditorDocument | null {
    return this.doc
      ? { ...this.doc, shapes: cloneShapes(this.history.current) }
      : null;
  }

  open(world: WorldData, fromCache?: boolean): void {
    this.world = world;
    this.maps = buildEditorBaseMaps(world);
    const sCtx = this.maps.satellite.getContext('2d');
    if (sCtx) {
      const imgData = sCtx.getImageData(0, 0, this.maps.satellite.width, this.maps.satellite.height);
      this.satRgba = { width: imgData.width, height: imgData.height, data: imgData.data };
    } else {
      this.satRgba = null;
    }
    this.osmSuggestions = extractOsmSuggestions(world);
    this.clearWandPreview(false);

    const locKey = locationKeyForWorld(world);
    const saved = loadWaterDoc(locKey);
    const initialDoc = saved ?? createEmptyWaterDoc(world);
    this.doc = {
      ...initialDoc,
      locationKey: locKey,
      center: { lat: world.center.lat, lon: world.center.lon },
      gridSize: world.gridSize,
      zoom: world.zoom,
    };
    this.history.reset(this.doc.shapes);
    this.selectedShapeId = null;
    this.selectedVertex = null;
    this.draftPoints = [];
    this.tool = 'select';
    this.baseLayer = 'satellite';
    this.updateOsmHintsBtn();

    this.coordInput.value = `${world.center.lat.toFixed(6)}, ${world.center.lon.toFixed(6)}`;
    this.errEl.classList.add('hidden');
    const kmW = (world.worldBounds.widthM / 1000).toFixed(1);
    const kmD = (world.worldBounds.depthM / 1000).toFixed(1);
    this.sourceBadge.textContent = `${kmW}×${kmD} km${fromCache ? ' · cached' : ''}`;

    this.active = true;
    this.root.classList.remove('hidden');
    this.root.classList.add('flex');
    document.body.dataset.mode = 'water-editor';

    this.resizeCanvas();
    this.fitView();
    this.updateToolButtons();
    this.updateBaseLayerButtons();
    this.updateUndoRedoButtons();
    this.refreshWarnings();
    this.refreshInspector();
    this.refreshShapeList();
    this.updateSaveBadge(saved ? `Loaded ${saved.shapes.length} saved` : '0 shapes');
    this.render();
  }

  hide(): void {
    this.active = false;
    this.draftPoints = [];
    this.draggingVertex = null;
    this.panning = false;
    this.root.classList.add('hidden');
    this.root.classList.remove('flex');
  }

  private resizeCanvas(): void {
    const rect = this.canvasWrap.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width));
    const h = Math.max(100, Math.floor(rect.height));
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.viewW = w;
    this.viewH = h;
    this.canvas.width = Math.floor(w * this.dpr);
    this.canvas.height = Math.floor(h * this.dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.updateScaleBar();
    this.render();
  }

  private fitView(): void {
    if (!this.world) return;
    const b = this.world.worldBounds;
    this.viewCenterX = (b.minX + b.maxX) * 0.5;
    this.viewCenterZ = (b.minZ + b.maxZ) * 0.5;
    const pad = 0.94;
    this.pxPerMeter = Math.min((this.viewW * pad) / b.widthM, (this.viewH * pad) / b.depthM);
    this.updateScaleBar();
    this.render();
  }

  private zoomBy(factor: number, anchorX = this.viewW * 0.5, anchorY = this.viewH * 0.5): void {
    if (!this.world) return;
    const before = this.screenToWorld(anchorX, anchorY);
    const minZoom = Math.min(this.viewW, this.viewH) / (this.world.worldBounds.widthM * 2.5);
    this.pxPerMeter = clamp(this.pxPerMeter * factor, Math.max(0.004, minZoom), 4.0);
    const after = this.screenToWorld(anchorX, anchorY);
    this.viewCenterX += before.x - after.x;
    this.viewCenterZ += before.z - after.z;
    this.updateScaleBar();
    this.render();
  }

  private worldToScreen(wx: number, wz: number): ScreenPt {
    return {
      x: (wx - this.viewCenterX) * this.pxPerMeter + this.viewW * 0.5,
      y: (wz - this.viewCenterZ) * this.pxPerMeter + this.viewH * 0.5,
    };
  }

  private screenToWorld(sx: number, sy: number): XZPt {
    return {
      x: (sx - this.viewW * 0.5) / this.pxPerMeter + this.viewCenterX,
      z: (sy - this.viewH * 0.5) / this.pxPerMeter + this.viewCenterZ,
    };
  }

  private latLonToScreen(p: LatLon): ScreenPt {
    if (!this.world) return { x: 0, y: 0 };
    const w = latLonToWorld(p.lat, p.lon, this.world.origin);
    return this.worldToScreen(w.x, w.z);
  }

  private screenToLatLon(sx: number, sy: number): LatLon | null {
    if (!this.world) return null;
    const w = this.screenToWorld(sx, sy);
    return worldToLatLon(w.x, w.z, this.world.origin);
  }

  private setBaseLayer(layer: EditorBaseLayer): void {
    this.baseLayer = layer;
    this.updateBaseLayerButtons();
    this.render();
  }

  private updateBaseLayerButtons(): void {
    const styleActive = (btn: HTMLButtonElement, on: boolean) => {
      btn.className = on
        ? 'cursor-pointer border border-[#a98448] bg-[#362916] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#f2cf8e]'
        : 'cursor-pointer border border-[#544d3e] bg-[#221f19] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#d8d0be] hover:bg-[#312c22]';
    };
    styleActive(this.satBtn, this.baseLayer === 'satellite');
    styleActive(this.heightBtn, this.baseLayer === 'height');
  }

  private updateOsmHintsBtn(): void {
    const cnt = this.osmSuggestions.length;
    this.osmHintsBtn.textContent = `OSM Hints: ${this.showOsmHints ? 'ON' : 'OFF'}${cnt > 0 ? ` (${cnt})` : ''}`;
    this.osmHintsBtn.className = this.showOsmHints
      ? 'cursor-pointer border border-[#5f8ba8] bg-[#16232c] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#9cd4f5]'
      : 'cursor-pointer border border-[#544d3e] bg-[#221f19] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#d8d0be] hover:bg-[#312c22]';
  }

  private setTool(next: EditorTool): void {
    if (next === 'hole') {
      const sel = this.getSelectedShape();
      if (!sel || !isPolygonShape(sel)) {
        this.showToast('Select a polygon shape first to add an island/hole');
        return;
      }
    }
    if (next !== 'wand') {
      this.clearWandPreview(false);
    }
    this.tool = next;
    this.draftPoints = [];
    this.updateToolButtons();
    this.render();
  }

  private updateToolButtons(): void {
    const sel = this.getSelectedShape();
    const isPolyContext =
      this.tool === 'polygon' || this.tool === 'hole' || (this.tool === 'select' && sel && isPolygonShape(sel));
    const isLineContext =
      this.tool === 'line' || (this.tool === 'select' && sel && isLineShape(sel));
    const isWand = this.tool === 'wand';

    (Object.keys(this.toolBtns) as EditorTool[]).forEach((t) => {
      const on = this.tool === t;
      this.toolBtns[t].className = on
        ? 'cursor-pointer border border-[#a98448] bg-[#362916] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#f2cf8e]'
        : 'cursor-pointer border border-[#544d3e] bg-[#221f19] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#d8d0be] hover:bg-[#312c22]';
    });

    this.polyKindSelect.classList.toggle('hidden', !isPolyContext);
    this.lineKindSelect.classList.toggle('hidden', !isLineContext);
    this.widthWrap.classList.toggle('hidden', !isLineContext);
    this.widthWrap.classList.toggle('flex', Boolean(isLineContext));
    this.wandWrap.classList.toggle('hidden', !isWand);
    this.wandWrap.classList.toggle('flex', isWand);
    this.wandPreviewBar.classList.toggle('hidden', !this.wandPreview);
    this.wandPreviewBar.classList.toggle('flex', Boolean(this.wandPreview));

    if (sel && isPolygonShape(sel)) {
      this.polyKindSelect.value = sel.kind;
    } else {
      this.polyKindSelect.value = this.activePolyKind;
    }
    if (sel && isLineShape(sel)) {
      this.lineKindSelect.value = sel.kind;
      this.widthSlider.value = String(Math.round(sel.widthM));
      this.widthLabel.textContent = `${Math.round(sel.widthM)} m`;
    } else {
      this.lineKindSelect.value = this.activeLineKind;
      this.widthSlider.value = String(Math.round(this.activeLineWidthM));
      this.widthLabel.textContent = `${Math.round(this.activeLineWidthM)} m`;
    }

    this.canvas.style.cursor = this.tool === 'select' ? 'default' : 'crosshair';

    if (this.tool === 'select') {
      this.hintEl.textContent =
        'Click shape to select · Click faint OSM outline to accept · Drag point to move · Right-click point to delete · Drag empty to pan';
    } else if (this.tool === 'polygon') {
      this.hintEl.textContent =
        'Click to add corners · Click first point, double-click, or Enter to finish · Esc to cancel';
    } else if (this.tool === 'line') {
      this.hintEl.textContent =
        'Click upstream → downstream · Double-click or Enter to finish · Adjust width slider · Esc to cancel';
    } else if (this.tool === 'wand') {
      this.hintEl.textContent =
        'Click water on satellite image to flood fill across tiles · Tune tolerance · Click Accept to add editable polygon';
    } else {
      this.hintEl.textContent =
        'Click inside selected polygon to trace an island/hole · Double-click or Enter to close · Esc to cancel';
    }
  }

  private getSelectedShape(): ManualWaterShape | null {
    if (!this.selectedShapeId) return null;
    return this.history.current.find((s) => s.id === this.selectedShapeId) ?? null;
  }

  private mutateShapes(mutator: (draft: ManualWaterShape[]) => void): void {
    const next = cloneShapes(this.history.current);
    mutator(next);
    this.history.push(next);
    this.onShapesChanged();
  }

  private onShapesChanged(): void {
    if (this.doc) {
      this.doc.shapes = cloneShapes(this.history.current);
    }
    this.updateUndoRedoButtons();
    this.updateToolButtons();
    this.refreshWarnings();
    this.refreshInspector();
    this.refreshShapeList();
    this.scheduleAutosave();
    this.render();
  }

  private updateUndoRedoButtons(): void {
    this.undoBtn.disabled = !this.history.canUndo;
    this.redoBtn.disabled = !this.history.canRedo;
  }

  private undo(): void {
    const res = this.history.undo();
    if (!res) return;
    if (this.selectedShapeId && !res.some((s) => s.id === this.selectedShapeId)) {
      this.selectedShapeId = null;
      this.selectedVertex = null;
    }
    this.onShapesChanged();
  }

  private redo(): void {
    const res = this.history.redo();
    if (!res) return;
    if (this.selectedShapeId && !res.some((s) => s.id === this.selectedShapeId)) {
      this.selectedShapeId = null;
      this.selectedVertex = null;
    }
    this.onShapesChanged();
  }

  private scheduleAutosave(): void {
    if (!this.doc) return;
    if (this.saveTimer !== null) window.clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => {
      this.saveTimer = null;
      this.saveNow();
    }, 250);
  }

  private saveNow(): boolean {
    if (!this.doc) return false;
    this.doc.shapes = cloneShapes(this.history.current);
    this.doc.updatedAt = Date.now();
    const ok = saveWaterDoc(this.doc);
    this.updateSaveBadge(
      ok
        ? `${this.doc.shapes.length} shape${this.doc.shapes.length === 1 ? '' : 's'} · Saved`
        : `${this.doc.shapes.length} shapes · Storage unavailable`,
    );
    return ok;
  }

  private updateSaveBadge(text: string): void {
    this.saveBadge.textContent = text;
  }

  private showToast(msg: string): void {
    this.toastMsg = msg;
    this.toastUntilMs = performance.now() + 2600;
    this.render();
    window.setTimeout(() => {
      if (performance.now() >= this.toastUntilMs) {
        this.toastMsg = null;
        this.render();
      }
    }, 2700);
  }

  private submitCoords(forceRebake: boolean): void {
    const parsed = parseCoordinates(this.coordInput.value);
    if (!parsed) {
      this.errEl.textContent = 'Invalid lat, lon';
      this.errEl.classList.remove('hidden');
      return;
    }
    this.errEl.classList.add('hidden');
    this.saveNow();
    this.cb.onLoadCoords(parsed.lat, parsed.lon, forceRebake);
  }

  private exportJson(): void {
    const doc = this.getDocument();
    if (!doc) return;
    const json = serializeWaterDoc(doc);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const latTag = doc.center.lat.toFixed(4);
    const lonTag = doc.center.lon.toFixed(4);
    a.download = `water-${latTag}-${lonTag}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    this.showToast(`Exported ${doc.shapes.length} shape(s)`);
  }

  private handleImportFile(): void {
    const file = this.fileInput.files?.[0];
    this.fileInput.value = '';
    if (!file || !this.doc) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result ?? '');
      const res = parseWaterDocJson(text, {
        locationKey: this.doc!.locationKey,
        center: this.doc!.center,
        gridSize: this.doc!.gridSize,
        zoom: this.doc!.zoom,
      });
      if ('error' in res) {
        this.showToast(`Import failed: ${res.error}`);
        return;
      }
      this.selectedShapeId = null;
      this.selectedVertex = null;
      this.draftPoints = [];
      this.history.push(cloneShapes(res.doc.shapes));
      this.onShapesChanged();
      this.saveNow();
      this.showToast(`Imported ${res.doc.shapes.length} shape(s)`);
    };
    reader.readAsText(file);
  }

  private clearAllShapes(): void {
    if (this.history.current.length === 0) return;
    this.selectedShapeId = null;
    this.selectedVertex = null;
    this.draftPoints = [];
    this.history.push([]);
    this.onShapesChanged();
    this.showToast('Cleared all shapes');
  }

  private handleGenerate(): void {
    if (!this.world || !this.doc) return;
    if (this.draftPoints.length > 0) this.finishDraft();
    this.saveNow();
    const outDoc = this.getDocument()!;
    this.cb.onGenerate(this.world, outDoc);
  }

  private finishDraft(): void {
    if (this.tool === 'polygon') {
      if (this.draftPoints.length < 3) {
        this.showToast('Polygon needs at least 3 points');
        return;
      }
      const id = createShapeId('poly');
      const shape: PolygonWaterShape = {
        id,
        tool: 'polygon',
        kind: this.activePolyKind,
        outer: this.draftPoints.map((p) => ({ lat: p.lat, lon: p.lon })),
        holes: [],
      };
      this.draftPoints = [];
      this.selectedShapeId = id;
      this.selectedVertex = null;
      this.mutateShapes((shapes) => {
        shapes.push(shape);
      });
      this.setTool('select');
      return;
    }

    if (this.tool === 'line') {
      if (this.draftPoints.length < 2) {
        this.showToast('Line needs at least 2 points');
        return;
      }
      const id = createShapeId('line');
      const shape: LineWaterShape = {
        id,
        tool: 'line',
        kind: this.activeLineKind,
        points: this.draftPoints.map((p) => ({ lat: p.lat, lon: p.lon })),
        widthM: this.activeLineWidthM,
      };
      this.draftPoints = [];
      this.selectedShapeId = id;
      this.selectedVertex = null;
      this.mutateShapes((shapes) => {
        shapes.push(shape);
      });
      this.setTool('select');
      return;
    }

    if (this.tool === 'hole') {
      const sel = this.getSelectedShape();
      if (!sel || !isPolygonShape(sel)) {
        this.draftPoints = [];
        this.setTool('select');
        return;
      }
      if (this.draftPoints.length < 3) {
        this.showToast('Island/hole needs at least 3 points');
        return;
      }
      const holePts = this.draftPoints.map((p) => ({ lat: p.lat, lon: p.lon }));
      const targetId = sel.id;
      this.draftPoints = [];
      this.mutateShapes((shapes) => {
        const target = shapes.find((s) => s.id === targetId);
        if (target && isPolygonShape(target)) {
          target.holes.push(holePts);
        }
      });
      this.setTool('select');
    }
  }

  private getRingPoints(shape: ManualWaterShape, ringIndex: number): LatLon[] | null {
    if (isLineShape(shape)) return ringIndex === -2 ? shape.points : null;
    if (ringIndex === -1) return shape.outer;
    return shape.holes[ringIndex] ?? null;
  }

  private hitTestVertex(sx: number, sy: number, shapeFilterId?: string): VertexRef | null {
    const shapes = this.history.current;
    const hitR = 9;
    const hitRSq = hitR * hitR;
    // Check selected shape first
    const ordered = shapeFilterId
      ? shapes.filter((s) => s.id === shapeFilterId)
      : [
          ...shapes.filter((s) => s.id === this.selectedShapeId),
          ...shapes.filter((s) => s.id !== this.selectedShapeId),
        ];

    for (const s of ordered) {
      if (isPolygonShape(s)) {
        for (let i = 0; i < s.outer.length; i++) {
          const p = this.latLonToScreen(s.outer[i]);
          const dx = p.x - sx;
          const dy = p.y - sy;
          if (dx * dx + dy * dy <= hitRSq) {
            return { shapeId: s.id, ringIndex: -1, pointIndex: i };
          }
        }
        for (let hi = 0; hi < s.holes.length; hi++) {
          const h = s.holes[hi];
          for (let i = 0; i < h.length; i++) {
            const p = this.latLonToScreen(h[i]);
            const dx = p.x - sx;
            const dy = p.y - sy;
            if (dx * dx + dy * dy <= hitRSq) {
              return { shapeId: s.id, ringIndex: hi, pointIndex: i };
            }
          }
        }
      } else {
        for (let i = 0; i < s.points.length; i++) {
          const p = this.latLonToScreen(s.points[i]);
          const dx = p.x - sx;
          const dy = p.y - sy;
          if (dx * dx + dy * dy <= hitRSq) {
            return { shapeId: s.id, ringIndex: -2, pointIndex: i };
          }
        }
      }
    }
    return null;
  }

  private getSelectedMidpoints(): MidpointRef[] {
    const sel = this.getSelectedShape();
    if (!sel || !this.world) return [];
    const out: MidpointRef[] = [];
    const pushRing = (pts: ReadonlyArray<LatLon>, ringIndex: number, closed: boolean) => {
      const n = pts.length;
      const count = closed ? n : n - 1;
      for (let i = 0; i < count; i++) {
        const a = this.latLonToScreen(pts[i]);
        const b = this.latLonToScreen(pts[(i + 1) % n]);
        if (Math.hypot(b.x - a.x, b.y - a.y) < 22) continue;
        const mw = this.screenToWorld((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
        out.push({ shapeId: sel.id, ringIndex, insertIndex: i + 1, x: mw.x, z: mw.z });
      }
    };
    if (isPolygonShape(sel)) {
      pushRing(sel.outer, -1, true);
      sel.holes.forEach((h, hi) => pushRing(h, hi, true));
    } else {
      pushRing(sel.points, -2, false);
    }
    return out;
  }

  private hitTestMidpoint(sx: number, sy: number): MidpointRef | null {
    const mids = this.getSelectedMidpoints();
    for (const m of mids) {
      const p = this.worldToScreen(m.x, m.z);
      if (Math.hypot(p.x - sx, p.y - sy) <= 8) return m;
    }
    return null;
  }

  private hitTestShape(sx: number, sy: number): ManualWaterShape | null {
    if (!this.world) return null;
    const w = this.screenToWorld(sx, sy);
    const shapes = this.history.current;

    // Test top-most (last drawn) first; prioritize lines slightly so narrow rivers stay easy to pick
    for (let i = shapes.length - 1; i >= 0; i--) {
      const s = shapes[i];
      if (isLineShape(s)) {
        const halfPx = Math.max(8, (s.widthM * this.pxPerMeter) * 0.5 + 4);
        const halfPxSq = halfPx * halfPx;
        for (let k = 0; k < s.points.length - 1; k++) {
          const a = this.latLonToScreen(s.points[k]);
          const b = this.latLonToScreen(s.points[k + 1]);
          if (distSqToSeg(sx, sy, a.x, a.y, b.x, b.y) <= halfPxSq) return s;
        }
      }
    }

    for (let i = shapes.length - 1; i >= 0; i--) {
      const s = shapes[i];
      if (isPolygonShape(s)) {
        const outerW = s.outer.map((p) => latLonToWorld(p.lat, p.lon, this.world!.origin));
        if (!pointInRing(w.x, w.z, outerW)) continue;
        // Also allow selecting even if clicking inside a hole? Skip hole only if another shape sits under it.
        return s;
      }
    }
    return null;
  }

  private deleteVertex(ref: VertexRef): void {
    const s = this.history.current.find((sh) => sh.id === ref.shapeId);
    if (!s) return;
    const pts = this.getRingPoints(s, ref.ringIndex);
    if (!pts) return;
    const minPts = isLineShape(s) ? 2 : 3;
    if (pts.length <= minPts) {
      if (ref.ringIndex >= 0) {
        // Delete hole if reduced below 3 vertices
        this.mutateShapes((shapes) => {
          const target = shapes.find((sh) => sh.id === ref.shapeId);
          if (target && isPolygonShape(target)) target.holes.splice(ref.ringIndex, 1);
        });
        this.selectedVertex = null;
        return;
      }
      this.showToast(`Minimum ${minPts} points required`);
      return;
    }
    this.mutateShapes((shapes) => {
      const target = shapes.find((sh) => sh.id === ref.shapeId);
      if (!target) return;
      const ring = this.getRingPoints(target, ref.ringIndex);
      if (ring && ring.length > minPts) ring.splice(ref.pointIndex, 1);
    });
    this.selectedVertex = null;
  }

  private deleteSelectedShape(): void {
    if (!this.selectedShapeId) return;
    const id = this.selectedShapeId;
    this.selectedShapeId = null;
    this.selectedVertex = null;
    this.mutateShapes((shapes) => {
      const idx = shapes.findIndex((s) => s.id === id);
      if (idx >= 0) shapes.splice(idx, 1);
    });
  }

  private flipSelectedRiverFlow(): void {
    const sel = this.getSelectedShape();
    if (!sel) return;
    if (!isLineShape(sel) && !(isPolygonShape(sel) && sel.kind === 'wide_river')) return;
    const id = sel.id;
    this.mutateShapes((shapes) => {
      const target = shapes.find((s) => s.id === id);
      if (target && (isLineShape(target) || (isPolygonShape(target) && target.kind === 'wide_river'))) {
        target.reverseFlow = !target.reverseFlow;
      }
    });
    this.showToast('Flipped river flow direction');
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (!this.active || !this.world) return;
    const rect = this.canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;

    // Middle mouse, right-drag in non-vertex spot, or Space+drag => pan
    if (e.button === 1 || this.spaceDown) {
      this.startPan(e.clientX, e.clientY);
      return;
    }

    if (e.button === 2) {
      if (this.tool === 'select') {
        const hitV = this.hitTestVertex(sx, sy);
        if (hitV) {
          this.deleteVertex(hitV);
          return;
        }
      } else if (this.draftPoints.length > 0) {
        this.draftPoints.pop();
        this.render();
        return;
      }
      this.startPan(e.clientX, e.clientY);
      return;
    }

    if (e.button !== 0) return;

    if (this.tool === 'wand') {
      const w = this.screenToWorld(sx, sy);
      const b = this.world.worldBounds;
      const u = (w.x - b.minX) / b.widthM;
      const v = (w.z - b.minZ) / b.depthM;
      if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {
        this.wandSeedUV = { u, v };
        this.runWandAtUV(u, v);
      }
      return;
    }

    if (this.tool === 'polygon' || this.tool === 'line' || this.tool === 'hole') {
      // Close polygon/hole when clicking near first point
      if ((this.tool === 'polygon' || this.tool === 'hole') && this.draftPoints.length >= 3) {
        const first = this.latLonToScreen(this.draftPoints[0]);
        if (Math.hypot(first.x - sx, first.y - sy) <= 12) {
          this.finishDraft();
          return;
        }
      }
      const ll = this.screenToLatLon(sx, sy);
      if (ll) {
        this.draftPoints.push(ll);
        this.render();
      }
      return;
    }

    // SELECT tool
    if (this.selectedShapeId) {
      const hitMid = this.hitTestMidpoint(sx, sy);
      if (hitMid) {
        const ll = this.screenToLatLon(sx, sy);
        if (ll) {
          this.mutateShapes((shapes) => {
            const target = shapes.find((s) => s.id === hitMid.shapeId);
            if (!target) return;
            const ring = this.getRingPoints(target, hitMid.ringIndex);
            if (ring) ring.splice(hitMid.insertIndex, 0, ll);
          });
          this.selectedVertex = {
            shapeId: hitMid.shapeId,
            ringIndex: hitMid.ringIndex,
            pointIndex: hitMid.insertIndex,
          };
          this.render();
        }
        return;
      }
    }

    const hitV = this.hitTestVertex(sx, sy);
    if (hitV) {
      this.selectedShapeId = hitV.shapeId;
      this.selectedVertex = hitV;
      this.draggingVertex = hitV;
      this.dragBeforeSnapshot = cloneShapes(this.history.current);
      this.dragMoved = false;
      this.updateToolButtons();
      this.refreshInspector();
      this.refreshShapeList();
      this.render();
      return;
    }

    const hitShape = this.hitTestShape(sx, sy);
    if (hitShape) {
      this.selectedShapeId = hitShape.id;
      this.selectedVertex = null;
      this.updateToolButtons();
      this.refreshInspector();
      this.refreshShapeList();
      this.render();
      return;
    }

    // Clicking a faint OSM suggestion accepts it into an editable manual shape
    if (this.showOsmHints) {
      const hitOsmIdx = this.hitTestOsmSuggestion(sx, sy);
      if (hitOsmIdx >= 0) {
        this.acceptOsmSuggestion(hitOsmIdx);
        return;
      }
    }

    // Drag on empty area pans smoothly
    this.startPan(e.clientX, e.clientY);
  };

  private startPan(clientX: number, clientY: number): void {
    this.panning = true;
    this.panStartX = clientX;
    this.panStartY = clientY;
    this.panOriginCenterX = this.viewCenterX;
    this.panOriginCenterZ = this.viewCenterZ;
    this.canvas.style.cursor = 'grabbing';
  }

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (!this.active || !this.world) return;
    const rect = this.canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    this.hoverScreen = { x: sx, y: sy };
    this.hoverWorld = this.screenToWorld(sx, sy);

    // Update cursor lat/lon + elevation readout
    const ll = worldToLatLon(this.hoverWorld.x, this.hoverWorld.z, this.world.origin);
    const h = sampleWorldHeight(this.world, this.hoverWorld.x, this.hoverWorld.z, 1);
    const hText = h !== null ? ` · ${h.toFixed(1)} m` : '';
    this.cursorEl.textContent = `${ll.lat.toFixed(5)}, ${ll.lon.toFixed(5)}${hText}`;

    if (this.panning) {
      const dx = e.clientX - this.panStartX;
      const dy = e.clientY - this.panStartY;
      this.viewCenterX = this.panOriginCenterX - dx / this.pxPerMeter;
      this.viewCenterZ = this.panOriginCenterZ - dy / this.pxPerMeter;
      this.render();
      return;
    }

    if (this.draggingVertex) {
      const shape = this.history.current.find((s) => s.id === this.draggingVertex!.shapeId);
      const ring = shape ? this.getRingPoints(shape, this.draggingVertex.ringIndex) : null;
      if (ring && ring[this.draggingVertex.pointIndex]) {
        ring[this.draggingVertex.pointIndex] = ll;
        this.dragMoved = true;
        this.render();
      }
      return;
    }

    if (this.draftPoints.length > 0) {
      this.render();
    }
  };

  private readonly onPointerUp = (): void => {
    if (this.panning) {
      this.panning = false;
      this.canvas.style.cursor = this.tool === 'select' ? 'default' : 'crosshair';
    }
    if (this.draggingVertex) {
      if (this.dragMoved && this.dragBeforeSnapshot) {
        const after = cloneShapes(this.history.current);
        this.history.commitTransition(this.dragBeforeSnapshot, after);
        this.dragBeforeSnapshot = null;
        this.onShapesChanged();
      } else {
        this.dragBeforeSnapshot = null;
      }
      this.draggingVertex = null;
      this.dragMoved = false;
    }
  };

  private readonly onDoubleClick = (e: MouseEvent): void => {
    if (!this.active) return;
    if (this.tool === 'polygon' || this.tool === 'line' || this.tool === 'hole') {
      e.preventDefault();
      // Remove duplicate point added by the second click of dblclick
      if (this.draftPoints.length > (this.tool === 'line' ? 2 : 3)) {
        this.draftPoints.pop();
      }
      this.finishDraft();
    }
  };

  private readonly onWheel = (e: WheelEvent): void => {
    if (!this.active) return;
    e.preventDefault();
    const rect = this.canvas.getBoundingClientRect();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    this.zoomBy(factor, e.clientX - rect.left, e.clientY - rect.top);
  };

  private readonly onContextMenu = (e: MouseEvent): void => {
    if (!this.active) return;
    e.preventDefault();
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (!this.active) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (e.code === 'Space') {
      this.spaceDown = true;
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.code === 'KeyZ') {
      e.preventDefault();
      if (e.shiftKey) this.redo();
      else this.undo();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.code === 'KeyY') {
      e.preventDefault();
      this.redo();
      return;
    }
    if (e.code === 'KeyV') this.setTool('select');
    else if (e.code === 'KeyP') this.setTool('polygon');
    else if (e.code === 'KeyL') this.setTool('line');
    else if (e.code === 'KeyH') this.setTool('hole');
    else if (e.code === 'KeyW') this.setTool('wand');
    else if (e.code === 'KeyF') this.fitView();
    else if (e.code === 'Enter') {
      if (this.wandPreview) this.acceptWandPreview();
      else if (this.draftPoints.length > 0) this.finishDraft();
    } else if (e.code === 'Escape') {
      if (this.wandPreview) {
        this.clearWandPreview();
      } else if (this.draftPoints.length > 0) {
        this.draftPoints = [];
        this.render();
      } else if (this.tool !== 'select') {
        this.setTool('select');
      } else {
        this.selectedShapeId = null;
        this.selectedVertex = null;
        this.refreshInspector();
        this.refreshShapeList();
        this.render();
      }
    } else if (e.code === 'Delete' || e.code === 'Backspace') {
      if (this.selectedVertex) {
        e.preventDefault();
        this.deleteVertex(this.selectedVertex);
      } else if (this.selectedShapeId) {
        e.preventDefault();
        this.deleteSelectedShape();
      }
    }
  };

  private readonly onKeyUp = (e: KeyboardEvent): void => {
    if (e.code === 'Space') this.spaceDown = false;
  };

  private updateScaleBar(): void {
    const candidates = [50, 100, 200, 500, 1000, 2000, 5000, 10000];
    let bestM = 1000;
    for (const m of candidates) {
      const px = m * this.pxPerMeter;
      if (px >= 50 && px <= 140) {
        bestM = m;
        break;
      }
      if (px < 50) bestM = m;
    }
    const px = Math.max(24, Math.min(180, Math.round(bestM * this.pxPerMeter)));
    this.scaleBar.style.width = `${px}px`;
    this.scaleLabel.textContent = bestM >= 1000 ? `${bestM / 1000} km` : `${bestM} m`;
  }

  private refreshWarnings(): void {
    this.warningsEl.innerHTML = '';
    if (!this.world || !this.doc || this.history.current.length === 0) {
      this.warningsEl.classList.add('hidden');
      return;
    }
    const relief = CONFIG.ENABLE_RELIEF_BOOST ? CONFIG.RELIEF_BOOST_SCALE : 1;
    const warnings = analyzeWaterDocWarnings(
      this.world,
      { ...this.doc, shapes: this.history.current },
      relief,
    );
    if (warnings.length === 0) {
      this.warningsEl.classList.add('hidden');
      return;
    }
    this.warningsEl.classList.remove('hidden');
    for (const w of warnings.slice(0, 6)) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className =
        'mb-1 block w-full cursor-pointer text-left text-[10px] text-[#f5cc82] hover:text-[#ffe6b0] last:mb-0';
      btn.textContent = `⚠ ${w.message}`;
      btn.addEventListener('click', () => {
        this.selectedShapeId = w.shapeId;
        this.selectedVertex = null;
        this.refreshInspector();
        this.refreshShapeList();
        this.render();
      });
      this.warningsEl.appendChild(btn);
    }
    if (warnings.length > 6) {
      const more = document.createElement('div');
      more.className = 'text-[9px] text-[#d6a95c]';
      more.textContent = `+${warnings.length - 6} more warning(s)`;
      this.warningsEl.appendChild(more);
    }
  }

  private refreshInspector(): void {
    this.inspectorBody.innerHTML = '';
    const sel = this.getSelectedShape();
    if (!sel) {
      const p = document.createElement('div');
      p.className = 'text-[#8e8675]';
      p.textContent = 'No shape selected. Pick Polygon or Line to draw water, or click an existing shape.';
      this.inspectorBody.appendChild(p);
      return;
    }

    const row = (label: string, val: string) => {
      const d = document.createElement('div');
      d.className = 'mb-1 flex items-center justify-between gap-2';
      const l = document.createElement('span');
      l.className = 'text-[#9e9684]';
      l.textContent = label;
      const v = document.createElement('span');
      v.className = 'tabular-nums text-[#ece4d0]';
      v.textContent = val;
      d.append(l, v);
      this.inspectorBody.appendChild(d);
    };

    const typeRow = document.createElement('div');
    typeRow.className = 'mb-2 flex items-center justify-between gap-2';
    const typeLbl = document.createElement('span');
    typeLbl.className = 'text-[#9e9684]';
    typeLbl.textContent = 'Type';
    const selEl = document.createElement('select');
    selEl.className =
      'border border-[#4f483b] bg-[#0f0e0b] px-1.5 py-0.5 text-[10px] text-[#e6dec9] focus:border-[#d8a760] focus:outline-none';
    const kinds = isPolygonShape(sel) ? POLYGON_WATER_KINDS : LINE_WATER_KINDS;
    for (const k of kinds) {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = WATER_KIND_LABELS[k];
      if (sel.kind === k) opt.selected = true;
      selEl.appendChild(opt);
    }
    selEl.addEventListener('change', () => {
      const id = sel.id;
      const nextKind = selEl.value;
      this.mutateShapes((shapes) => {
        const target = shapes.find((s) => s.id === id);
        if (!target) return;
        if (isPolygonShape(target)) target.kind = nextKind as ManualPolygonWaterKind;
        else target.kind = nextKind as ManualLineWaterKind;
      });
    });
    typeRow.append(typeLbl, selEl);
    this.inspectorBody.appendChild(typeRow);

    if (isPolygonShape(sel)) {
      const area = approxPolygonAreaM2(sel.outer);
      const holeArea = sel.holes.reduce((acc, h) => acc + approxPolygonAreaM2(h), 0);
      row('Area', formatArea(Math.max(0, area - holeArea)));
      row('Points', String(sel.outer.length));
      row('Islands/holes', String(sel.holes.length));
      if (sel.kind === 'wide_river') {
        row('Flow', sel.reverseFlow ? 'Reversed (up-axis)' : 'Auto downhill');
        const flipBtn = this.makeBtn('Flip flow direction', () => this.flipSelectedRiverFlow());
        flipBtn.className += ' mt-1.5 w-full';
        this.inspectorBody.appendChild(flipBtn);
      }

      const addHoleBtn = this.makeBtn('Add island / hole', () => this.setTool('hole'));
      addHoleBtn.className += ' mt-1.5 w-full';
      this.inspectorBody.appendChild(addHoleBtn);

      if (sel.holes.length > 0) {
        sel.holes.forEach((_, hi) => {
          const hRow = document.createElement('div');
          hRow.className = 'mt-1 flex items-center justify-between border border-[#474236] bg-[#110f0c] px-1.5 py-0.5';
          const lbl = document.createElement('span');
          lbl.textContent = `Island #${hi + 1}`;
          const rm = this.makeBtn('Remove', () => {
            const id = sel.id;
            this.mutateShapes((shapes) => {
              const target = shapes.find((s) => s.id === id);
              if (target && isPolygonShape(target)) target.holes.splice(hi, 1);
            });
          });
          hRow.append(lbl, rm);
          this.inspectorBody.appendChild(hRow);
        });
      }
    } else {
      row('Length', formatLength(approxLineLengthM(sel.points)));
      row('Width', `${Math.round(sel.widthM)} m`);
      row('Points', String(sel.points.length));
      row('Flow', sel.reverseFlow ? 'Reversed (end→start)' : 'Normal (start→end)');

      const wWrap = document.createElement('div');
      wWrap.className = 'mt-1.5 flex items-center gap-1.5';
      const wSlider = document.createElement('input');
      wSlider.type = 'range';
      wSlider.min = '2';
      wSlider.max = '200';
      wSlider.value = String(Math.round(sel.widthM));
      wSlider.className = 'flex-1 accent-[#d8a760]';
      wSlider.addEventListener('input', () => {
        sel.widthM = Number(wSlider.value);
        this.widthSlider.value = wSlider.value;
        this.widthLabel.textContent = `${wSlider.value} m`;
        this.scheduleAutosave();
        this.render();
      });
      wSlider.addEventListener('change', () => {
        const w = Number(wSlider.value);
        const id = sel.id;
        this.mutateShapes((shapes) => {
          const target = shapes.find((s) => s.id === id);
          if (target && isLineShape(target)) target.widthM = w;
        });
      });
      wWrap.appendChild(wSlider);
      this.inspectorBody.appendChild(wWrap);

      const flipBtn = this.makeBtn('Flip flow direction', () => this.flipSelectedRiverFlow());
      flipBtn.className += ' mt-1.5 w-full';
      this.inspectorBody.appendChild(flipBtn);
    }

    const delBtn = this.makeBtn('Delete shape', () => this.deleteSelectedShape());
    delBtn.className =
      'mt-2 w-full cursor-pointer border border-[#7c4538] bg-[#2a1714] px-2 py-0.5 text-[10px] uppercase tracking-wider text-[#f0a592] hover:bg-[#3a201b]';
    this.inspectorBody.appendChild(delBtn);
  }

  private refreshShapeList(): void {
    this.shapeListEl.innerHTML = '';
    const shapes = this.history.current;
    if (shapes.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'px-1.5 py-2 text-[#7e7767]';
      empty.textContent = 'No manual water shapes yet.';
      this.shapeListEl.appendChild(empty);
      return;
    }

    shapes.forEach((s, i) => {
      const item = document.createElement('div');
      const isSel = s.id === this.selectedShapeId;
      item.className = isSel
        ? 'mb-1 flex cursor-pointer items-center justify-between border border-[#a98448] bg-[#2e2416] px-2 py-1 text-[#f2cf8e]'
        : 'mb-1 flex cursor-pointer items-center justify-between border border-[#3a362d] bg-[#14120e] px-2 py-1 text-[#d4cbb7] hover:border-[#6a6250]';

      const left = document.createElement('div');
      left.className = 'flex items-center gap-1.5 truncate';
      const swatch = document.createElement('span');
      swatch.className = 'inline-block h-2.5 w-2.5 shrink-0 border border-black/50';
      swatch.style.background = WATER_KIND_COLORS[s.kind].stroke;
      const lbl = document.createElement('span');
      lbl.className = 'truncate';
      const meta = isPolygonShape(s)
        ? s.holes.length > 0
          ? ` (${s.holes.length} isl)`
          : ''
        : ` (${Math.round(s.widthM)}m)`;
      lbl.textContent = `${i + 1}. ${WATER_KIND_LABELS[s.kind]}${meta}`;
      left.append(swatch, lbl);

      item.addEventListener('click', () => {
        this.selectedShapeId = s.id;
        this.selectedVertex = null;
        this.updateToolButtons();
        this.refreshInspector();
        this.refreshShapeList();
        this.render();
      });
      item.appendChild(left);
      this.shapeListEl.appendChild(item);
    });
  }

  private render(): void {
    if (!this.active || !this.world || !this.maps) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // Background
    ctx.fillStyle = '#090806';
    ctx.fillRect(0, 0, this.viewW, this.viewH);

    // Base map image (north-up)
    const b = this.world.worldBounds;
    const nw = this.worldToScreen(b.minX, b.minZ);
    const se = this.worldToScreen(b.maxX, b.maxZ);
    const img = this.baseLayer === 'satellite' ? this.maps.satellite : this.maps.height;
    ctx.imageSmoothingEnabled = this.pxPerMeter < 0.25;
    ctx.drawImage(img, nw.x, nw.y, se.x - nw.x, se.y - nw.y);

    // Subtle tile grid (5x5 z13 borders)
    ctx.strokeStyle = 'rgba(232, 190, 120, 0.14)';
    ctx.lineWidth = 1;
    const gs = this.world.gridSize;
    for (let i = 0; i <= gs; i++) {
      const gx = b.minX + (b.widthM * i) / gs;
      const gz = b.minZ + (b.depthM * i) / gs;
      const px = this.worldToScreen(gx, b.minZ).x;
      const py = this.worldToScreen(b.minX, gz).y;
      ctx.beginPath();
      ctx.moveTo(px, nw.y);
      ctx.lineTo(px, se.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(nw.x, py);
      ctx.lineTo(se.x, py);
      ctx.stroke();
    }

    // Outer world border
    ctx.strokeStyle = 'rgba(232, 190, 120, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(nw.x, nw.y, se.x - nw.x, se.y - nw.y);

    // Faint clickable OSM water suggestions (never auto-generated into 3D water)
    if (this.showOsmHints && this.osmSuggestions.length > 0) {
      this.drawOsmSuggestions(ctx);
    }

    // Render all manual shapes
    const shapes = this.history.current;
    for (const s of shapes) {
      const isSel = s.id === this.selectedShapeId;
      if (isPolygonShape(s)) this.drawPolygonShape(ctx, s, isSel);
      else this.drawLineShape(ctx, s, isSel);
    }

    // Magic wand preview (must accept to keep)
    if (this.wandPreview) {
      this.drawWandPreview(ctx, this.wandPreview);
    }

    // Selected shape midpoint handles & vertex handles
    const sel = this.getSelectedShape();
    if (sel && this.tool === 'select') {
      const mids = this.getSelectedMidpoints();
      ctx.fillStyle = 'rgba(20, 18, 14, 0.85)';
      ctx.strokeStyle = '#f2cf8e';
      ctx.lineWidth = 1;
      for (const m of mids) {
        const p = this.worldToScreen(m.x, m.z);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      this.drawShapeHandles(ctx, sel);
    }

    // Draft preview while drawing
    if (this.draftPoints.length > 0) {
      this.drawDraft(ctx);
    }

    // Toast banner inside canvas
    if (this.toastMsg && performance.now() < this.toastUntilMs) {
      ctx.font = '11px ui-monospace, monospace';
      const tw = ctx.measureText(this.toastMsg).width;
      const bx = (this.viewW - tw) * 0.5 - 10;
      ctx.fillStyle = 'rgba(23, 21, 17, 0.94)';
      ctx.strokeStyle = '#a98448';
      ctx.lineWidth = 1;
      ctx.fillRect(bx, 12, tw + 20, 22);
      ctx.strokeRect(bx, 12, tw + 20, 22);
      ctx.fillStyle = '#f2cf8e';
      ctx.fillText(this.toastMsg, bx + 10, 27);
    }

    ctx.restore();
  }

  private runWandAtUV(u: number, v: number): void {
    if (!this.world || !this.satRgba) return;
    const res = runMagicWand(this.satRgba, this.world, u, v, {
      tolerance: this.wandTolerance,
    });
    if (!res) {
      this.clearWandPreview(false);
      this.showToast('No coherent water region found at click (try adjusting tolerance)');
      return;
    }
    // Refine guessed type using DEM median elevation along the contour when available
    const outerXZ = res.shape.outer.map((p) => latLonToWorld(p.lat, p.lon, this.world!.origin));
    const hs: number[] = [];
    const step = Math.max(1, Math.floor(outerXZ.length / 20));
    for (let i = 0; i < outerXZ.length; i += step) {
      const h = sampleWorldHeight(this.world, outerXZ[i].x, outerXZ[i].z, 1);
      if (h !== null && Number.isFinite(h)) hs.push(h);
    }
    if (hs.length > 0) {
      hs.sort((a, b) => a - b);
      res.shape.kind = guessPolygonWaterKind(outerXZ, this.world.worldBounds, hs[Math.floor(hs.length * 0.5)]);
    }
    this.wandPreview = res.shape;
    this.wandPreviewPx = res.pixelCount;
    this.wandPreviewKindSelect.value = res.shape.kind;
    this.wandPreviewMeta.textContent = `Wand (${res.shape.outer.length} pts${res.shape.holes.length > 0 ? `, ${res.shape.holes.length} isl` : ''})`;
    this.updateToolButtons();
    this.render();
  }

  private acceptWandPreview(): void {
    if (!this.wandPreview) return;
    const accepted: PolygonWaterShape = {
      ...this.wandPreview,
      id: createShapeId('wand'),
      outer: this.wandPreview.outer.map((p) => ({ lat: p.lat, lon: p.lon })),
      holes: this.wandPreview.holes.map((h) => h.map((p) => ({ lat: p.lat, lon: p.lon }))),
    };
    const pxNote = this.wandPreviewPx;
    this.clearWandPreview(false);
    this.selectedShapeId = accepted.id;
    this.selectedVertex = null;
    this.mutateShapes((shapes) => {
      shapes.push(accepted);
    });
    this.setTool('select');
    this.showToast(`Added ${WATER_KIND_LABELS[accepted.kind]} (${pxNote} px)`);
  }

  private clearWandPreview(rerender = true): void {
    this.wandPreview = null;
    this.wandSeedUV = null;
    this.wandPreviewPx = 0;
    this.updateToolButtons();
    if (rerender) this.render();
  }

  private hitTestOsmSuggestion(sx: number, sy: number): number {
    if (!this.world) return -1;
    const w = this.screenToWorld(sx, sy);
    for (let i = this.osmSuggestions.length - 1; i >= 0; i--) {
      const s = this.osmSuggestions[i].shape;
      if (isLineShape(s)) {
        const halfPx = Math.max(8, s.widthM * this.pxPerMeter * 0.5 + 4);
        const halfPxSq = halfPx * halfPx;
        for (let k = 0; k < s.points.length - 1; k++) {
          const a = this.latLonToScreen(s.points[k]);
          const b = this.latLonToScreen(s.points[k + 1]);
          if (distSqToSeg(sx, sy, a.x, a.y, b.x, b.y) <= halfPxSq) return i;
        }
      } else {
        const outerW = s.outer.map((p) => latLonToWorld(p.lat, p.lon, this.world!.origin));
        if (pointInRing(w.x, w.z, outerW)) return i;
      }
    }
    return -1;
  }

  private acceptOsmSuggestion(idx: number): void {
    const sug = this.osmSuggestions[idx];
    if (!sug) return;
    const copy = cloneShapes([sug.shape])[0];
    copy.id = createShapeId('osm');
    this.osmSuggestions.splice(idx, 1);
    this.updateOsmHintsBtn();
    this.selectedShapeId = copy.id;
    this.selectedVertex = null;
    this.mutateShapes((shapes) => {
      shapes.push(copy);
    });
    this.showToast(`Accepted ${sug.label}`);
  }

  private drawOsmSuggestions(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    ctx.setLineDash([6, 5]);
    for (const sug of this.osmSuggestions) {
      const s = sug.shape;
      if (isPolygonShape(s)) {
        ctx.beginPath();
        s.outer.forEach((pt, idx) => {
          const p = this.latLonToScreen(pt);
          if (idx === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        ctx.closePath();
        for (const h of s.holes) {
          h.forEach((pt, idx) => {
            const p = this.latLonToScreen(pt);
            if (idx === 0) ctx.moveTo(p.x, p.y);
            else ctx.lineTo(p.x, p.y);
          });
          ctx.closePath();
        }
        ctx.fillStyle = 'rgba(130, 195, 235, 0.14)';
        ctx.fill('evenodd');
        ctx.strokeStyle = 'rgba(160, 215, 248, 0.48)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      } else if (s.points.length >= 2) {
        ctx.beginPath();
        s.points.forEach((pt, idx) => {
          const p = this.latLonToScreen(pt);
          if (idx === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        ctx.strokeStyle = 'rgba(150, 210, 245, 0.45)';
        ctx.lineWidth = Math.max(2, s.widthM * this.pxPerMeter);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private drawWandPreview(ctx: CanvasRenderingContext2D, s: PolygonWaterShape): void {
    ctx.save();
    ctx.beginPath();
    s.outer.forEach((pt, idx) => {
      const p = this.latLonToScreen(pt);
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    for (const h of s.holes) {
      h.forEach((pt, idx) => {
        const p = this.latLonToScreen(pt);
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.closePath();
    }
    ctx.fillStyle = 'rgba(92, 214, 255, 0.34)';
    ctx.fill('evenodd');
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = '#9fe8ff';
    ctx.lineWidth = 2.0;
    ctx.stroke();
    ctx.restore();
  }

  private drawPolygonShape(ctx: CanvasRenderingContext2D, s: PolygonWaterShape, isSel: boolean): void {
    const col = WATER_KIND_COLORS[s.kind];
    ctx.beginPath();
    s.outer.forEach((pt, idx) => {
      const p = this.latLonToScreen(pt);
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();

    for (const hole of s.holes) {
      hole.forEach((pt, idx) => {
        const p = this.latLonToScreen(pt);
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.closePath();
    }

    ctx.fillStyle = col.fill;
    ctx.fill('evenodd');

    ctx.strokeStyle = isSel ? '#f2cf8e' : col.stroke;
    ctx.lineWidth = isSel ? 2.2 : 1.5;
    ctx.stroke();

    // Emphasize hole/island outlines with subtle dashed amber/parchment stroke
    if (s.holes.length > 0) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = isSel ? '#ffe2a6' : '#dcd4c0';
      ctx.lineWidth = 1.2;
      for (const hole of s.holes) {
        ctx.beginPath();
        hole.forEach((pt, idx) => {
          const p = this.latLonToScreen(pt);
          if (idx === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        ctx.closePath();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw directional valley flow arrows inside wide_river polygons
    if (s.kind === 'wide_river' && this.world && s.outer.length >= 3) {
      const outerXZ = s.outer.map((pt) => latLonToWorld(pt.lat, pt.lon, this.world!.origin));
      const world = this.world;
      const sampleH = (wx: number, wz: number) => sampleWorldHeight(world, wx, wz, 1);
      const axis = computeWideRiverAxis(outerXZ, sampleH, Boolean(s.reverseFlow));
      const span = axis.sMax - axis.sMin;
      if (span > 40) {
        ctx.save();
        ctx.fillStyle = isSel ? '#f2cf8e' : '#e6f4ff';
        for (const frac of [0.28, 0.5, 0.72]) {
          const sPos = axis.sMin + span * frac;
          const wx = axis.originX + axis.dirX * sPos;
          const wz = axis.originZ + axis.dirZ * sPos;
          const p = this.latLonToScreen(worldToLatLon(wx, wz, world.origin));
          const ang = Math.atan2(axis.dirZ, axis.dirX);
          const sz = 7;
          ctx.save();
          ctx.translate(p.x, p.y);
          ctx.rotate(ang);
          ctx.beginPath();
          ctx.moveTo(sz, 0);
          ctx.lineTo(-sz * 0.7, -sz * 0.65);
          ctx.lineTo(-sz * 0.3, 0);
          ctx.lineTo(-sz * 0.7, sz * 0.65);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
        ctx.restore();
      }
    }
  }

  private drawLineShape(ctx: CanvasRenderingContext2D, s: LineWaterShape, isSel: boolean): void {
    if (s.points.length < 2) return;
    const col = WATER_KIND_COLORS[s.kind];
    const widthPx = Math.max(3, s.widthM * this.pxPerMeter);

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.beginPath();
    s.points.forEach((pt, idx) => {
      const p = this.latLonToScreen(pt);
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });

    if (isSel) {
      ctx.strokeStyle = '#f2cf8e';
      ctx.lineWidth = widthPx + 4;
      ctx.stroke();
    }

    ctx.strokeStyle = col.fill;
    ctx.lineWidth = widthPx;
    ctx.stroke();

    ctx.strokeStyle = isSel ? '#ffe6ad' : col.stroke;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Directional flow arrows
    const pts = s.reverseFlow ? [...s.points].reverse() : s.points;
    ctx.fillStyle = isSel ? '#f2cf8e' : '#e6f4ff';
    for (let i = 0; i < pts.length - 1; i++) {
      const a = this.latLonToScreen(pts[i]);
      const b = this.latLonToScreen(pts[i + 1]);
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 24) continue;
      const mx = (a.x + b.x) * 0.5;
      const my = (a.y + b.y) * 0.5;
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      const sz = clamp(Math.min(7, len * 0.18), 4, 8);
      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(ang);
      ctx.beginPath();
      ctx.moveTo(sz, 0);
      ctx.lineTo(-sz * 0.7, -sz * 0.65);
      ctx.lineTo(-sz * 0.3, 0);
      ctx.lineTo(-sz * 0.7, sz * 0.65);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }

  private drawShapeHandles(ctx: CanvasRenderingContext2D, s: ManualWaterShape): void {
    const drawPt = (pt: LatLon, isSelectedVert: boolean) => {
      const p = this.latLonToScreen(pt);
      ctx.fillStyle = isSelectedVert ? '#e86f52' : '#f2cf8e';
      ctx.strokeStyle = '#14120e';
      ctx.lineWidth = 1.5;
      ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
      ctx.strokeRect(p.x - 4, p.y - 4, 8, 8);
    };
    const sv = this.selectedVertex;
    if (isPolygonShape(s)) {
      s.outer.forEach((pt, i) =>
        drawPt(pt, Boolean(sv && sv.shapeId === s.id && sv.ringIndex === -1 && sv.pointIndex === i)),
      );
      s.holes.forEach((h, hi) =>
        h.forEach((pt, i) =>
          drawPt(pt, Boolean(sv && sv.shapeId === s.id && sv.ringIndex === hi && sv.pointIndex === i)),
        ),
      );
    } else {
      s.points.forEach((pt, i) =>
        drawPt(pt, Boolean(sv && sv.shapeId === s.id && sv.ringIndex === -2 && sv.pointIndex === i)),
      );
    }
  }

  private drawDraft(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    const isLine = this.tool === 'line';
    const pts = this.draftPoints.map((p) => this.latLonToScreen(p));
    if (isLine) {
      ctx.strokeStyle = WATER_KIND_COLORS[this.activeLineKind].fill;
      ctx.lineWidth = Math.max(3, this.activeLineWidthM * this.pxPerMeter);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      if (this.hoverScreen) ctx.lineTo(this.hoverScreen.x, this.hoverScreen.y);
      ctx.stroke();
    } else {
      ctx.beginPath();
      pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      if (this.hoverScreen) ctx.lineTo(this.hoverScreen.x, this.hoverScreen.y);
      if (pts.length >= 2) {
        ctx.closePath();
        ctx.fillStyle = this.tool === 'hole' ? 'rgba(20, 18, 14, 0.45)' : WATER_KIND_COLORS[this.activePolyKind].fill;
        ctx.fill();
      }
    }

    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    if (this.hoverScreen) ctx.lineTo(this.hoverScreen.x, this.hoverScreen.y);
    ctx.strokeStyle = '#f2cf8e';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    pts.forEach((p, i) => {
      ctx.fillStyle = i === 0 && !isLine ? '#9ed978' : '#f2cf8e';
      ctx.strokeStyle = '#14120e';
      ctx.lineWidth = 1.5;
      ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
      ctx.strokeRect(p.x - 4, p.y - 4, 8, 8);
    });
    ctx.restore();
  }

  dispose(): void {
    if (this.saveTimer !== null) window.clearTimeout(this.saveTimer);
    this.resizeObs?.disconnect();
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('dblclick', this.onDoubleClick);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.canvas.removeEventListener('contextmenu', this.onContextMenu);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    this.root.remove();
  }
}
