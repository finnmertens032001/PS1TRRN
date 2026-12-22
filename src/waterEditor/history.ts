/**
 * Generic immutable undo/redo history stack with deep clone isolation.
 * ZERO DOM or Three.js imports.
 */

export class HistoryStack<T> {
  private readonly past: T[] = [];
  private readonly future: T[] = [];
  private present: T;
  private readonly clone: (value: T) => T;
  private readonly maxEntries: number;

  constructor(initial: T, clone: (value: T) => T, maxEntries = 60) {
    this.clone = clone;
    this.maxEntries = Math.max(2, maxEntries);
    this.present = this.clone(initial);
  }

  get current(): T {
    return this.present;
  }

  get canUndo(): boolean {
    return this.past.length > 0;
  }

  get canRedo(): boolean {
    return this.future.length > 0;
  }

  get undoDepth(): number {
    return this.past.length;
  }

  get redoDepth(): number {
    return this.future.length;
  }

  push(next: T): T {
    this.past.push(this.clone(this.present));
    if (this.past.length > this.maxEntries) {
      this.past.shift();
    }
    this.future.length = 0;
    this.present = this.clone(next);
    return this.present;
  }

  commitTransition(previous: T, next: T): T {
    this.past.push(this.clone(previous));
    if (this.past.length > this.maxEntries) {
      this.past.shift();
    }
    this.future.length = 0;
    this.present = this.clone(next);
    return this.present;
  }

  undo(): T | null {
    if (this.past.length === 0) return null;
    this.future.push(this.clone(this.present));
    this.present = this.past.pop()!;
    return this.clone(this.present);
  }

  redo(): T | null {
    if (this.future.length === 0) return null;
    this.past.push(this.clone(this.present));
    this.present = this.future.pop()!;
    return this.clone(this.present);
  }

  reset(initial: T): void {
    this.past.length = 0;
    this.future.length = 0;
    this.present = this.clone(initial);
  }
}
