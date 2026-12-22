import { describe, expect, it } from 'vitest';
import { HistoryStack } from '../waterEditor/history';
import {
  deleteWaterDoc,
  loadWaterDoc,
  parseWaterDocJson,
  saveWaterDoc,
  serializeWaterDoc,
  type StorageLike,
} from '../waterEditor/storage';
import {
  approxLineLengthM,
  approxPolygonAreaM2,
  cloneShapes,
  createEmptyWaterDoc,
  type ManualWaterShape,
} from '../waterEditor/types';

function makeMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (k) => map.get(k) ?? null,
    setItem: (k, v) => {
      map.set(k, v);
    },
    removeItem: (k) => {
      map.delete(k);
    },
  };
}

describe('waterEditor Phase 1', () => {
  it('supports undo, redo, branching, and commitTransition without aliasing', () => {
    const start: ManualWaterShape[] = [
      {
        id: 'p1',
        tool: 'polygon',
        kind: 'lake',
        outer: [
          { lat: 52.0, lon: 4.0 },
          { lat: 52.0, lon: 4.01 },
          { lat: 52.01, lon: 4.01 },
        ],
        holes: [],
      },
    ];
    const h = new HistoryStack(start, cloneShapes, 5);
    const dragged = cloneShapes(start);
    if (dragged[0].tool === 'polygon') dragged[0].outer[0].lat = 52.005;

    h.commitTransition(start, dragged);
    expect(h.canUndo).toBe(true);
    expect(h.canRedo).toBe(false);

    const undone = h.undo()!;
    expect(undone[0].tool === 'polygon' && undone[0].outer[0].lat).toBe(52.0);
    expect(h.canRedo).toBe(true);

    const redone = h.redo()!;
    expect(redone[0].tool === 'polygon' && redone[0].outer[0].lat).toBe(52.005);

    // Push after undo clears redo branch
    h.undo();
    h.push([]);
    expect(h.canRedo).toBe(false);
    expect(h.current.length).toBe(0);
  });

  it('round-trips polygons with holes and lines with width & reverseFlow through JSON and storage', () => {
    const storage = makeMemoryStorage();
    const doc = createEmptyWaterDoc({
      center: { lat: 47.6062, lon: -122.3321 },
      gridSize: 5,
      zoom: 13,
    });
    doc.shapes = [
      {
        id: 'lake_1',
        tool: 'polygon',
        kind: 'lake',
        outer: [
          { lat: 47.61, lon: -122.34 },
          { lat: 47.61, lon: -122.32 },
          { lat: 47.60, lon: -122.32 },
          { lat: 47.60, lon: -122.34 },
        ],
        holes: [
          [
            { lat: 47.606, lon: -122.333 },
            { lat: 47.606, lon: -122.329 },
            { lat: 47.603, lon: -122.331 },
          ],
        ],
      },
      {
        id: 'river_1',
        tool: 'line',
        kind: 'river',
        points: [
          { lat: 47.62, lon: -122.33 },
          { lat: 47.61, lon: -122.33 },
        ],
        widthM: 32,
        reverseFlow: true,
      },
    ];

    expect(saveWaterDoc(doc, storage)).toBe(true);
    const loaded = loadWaterDoc(doc.locationKey, storage);
    expect(loaded).not.toBeNull();
    expect(loaded!.shapes).toHaveLength(2);
    expect(loaded!.shapes[0]).toEqual(doc.shapes[0]);
    expect(loaded!.shapes[1]).toEqual(doc.shapes[1]);

    const parsed = parseWaterDocJson(serializeWaterDoc(doc));
    expect('doc' in parsed).toBe(true);
    if ('doc' in parsed) {
      expect(parsed.doc.shapes).toEqual(doc.shapes);
    }

    deleteWaterDoc(doc.locationKey, storage);
    expect(loadWaterDoc(doc.locationKey, storage)).toBeNull();
  });

  it('rejects malformed JSON and invalid water shapes cleanly', () => {
    expect('error' in parseWaterDocJson('{not json')).toBe(true);
    expect('error' in parseWaterDocJson('{}')).toBe(true);
    expect(
      'error' in
        parseWaterDocJson(
          JSON.stringify({
            shapes: [{ id: 'bad', tool: 'polygon', kind: 'lake', outer: [{ lat: 0, lon: 0 }] }],
          }),
        ),
    ).toBe(true);
  });

  it('computes reasonable approx polygon area and line length from lat/lon', () => {
    // ~1 km x ~1 km square at equator
    const d = 1000 / 111320;
    const area = approxPolygonAreaM2([
      { lat: 0, lon: 0 },
      { lat: 0, lon: d },
      { lat: d, lon: d },
      { lat: d, lon: 0 },
    ]);
    expect(area).toBeGreaterThan(950_000);
    expect(area).toBeLessThan(1_050_000);

    const len = approxLineLengthM([
      { lat: 0, lon: 0 },
      { lat: 0, lon: d },
    ]);
    expect(len).toBeGreaterThan(980);
    expect(len).toBeLessThan(1020);
  });
});
