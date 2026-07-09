// =============================================================================
// Engine Registry — Modular Engine Registration
// =============================================================================
// To add a new engine:
//   1. Create a class implementing IEngine
//   2. Call engineRegistry.register(new MyEngine())
//   3. Done — AI Combined Engine automatically includes it
//
// The registry is a singleton shared across the server process.
// =============================================================================

import type { IEngine, EngineOutput, Color } from './types';

class EngineRegistry {
  private engines: Map<string, IEngine> = new Map();

  /** Register a new engine. If an engine with the same ID exists, it's replaced. */
  register(engine: IEngine): void {
    if (this.engines.has(engine.id)) {
      console.warn(`[EngineRegistry] Engine "${engine.id}" already registered — replacing.`);
    }
    this.engines.set(engine.id, engine);
    console.log(`[EngineRegistry] Registered engine: ${engine.id} (${engine.name})`);
  }

  /** Unregister an engine by ID. */
  unregister(engineId: string): void {
    this.engines.delete(engineId);
  }

  /** Get an engine by ID. */
  get(engineId: string): IEngine | undefined {
    return this.engines.get(engineId);
  }

  /** Get all registered engines. */
  getAll(): IEngine[] {
    return [...this.engines.values()];
  }

  /** Get all engine IDs. */
  getIds(): string[] {
    return [...this.engines.keys()];
  }

  /**
   * Run all engines in parallel and collect their outputs.
   * Engines that return null (not enough data) are skipped.
   */
  predictAll(spins: number[]): { output: EngineOutput; engine: IEngine }[] {
    const results: { output: EngineOutput; engine: IEngine }[] = [];
    for (const engine of this.engines.values()) {
      try {
        const output = engine.predict(spins);
        if (output) {
          results.push({ output, engine });
        }
      } catch (e) {
        console.error(`[EngineRegistry] Engine "${engine.id}" predict failed:`, e);
      }
    }
    return results;
  }

  /**
   * Feed an outcome to all engines for learning.
   */
  learnAll(actualColor: Color | null, predictions: Record<string, Color>): void {
    for (const engine of this.engines.values()) {
      const predictedColor = predictions[engine.id];
      if (!predictedColor) continue;
      const wasCorrect = actualColor !== null && predictedColor === actualColor;
      engine.learn(actualColor, predictedColor, wasCorrect);
    }
  }

  /** Reset all engines. */
  resetAll(): void {
    for (const engine of this.engines.values()) {
      engine.reset();
    }
  }

  /** Get stats from all engines. */
  getAllStats(): Record<string, import('./types').EngineStats> {
    const stats: Record<string, import('./types').EngineStats> = {};
    for (const engine of this.engines.values()) {
      stats[engine.id] = engine.getStats();
    }
    return stats;
  }

  /** Number of registered engines. */
  get count(): number {
    return this.engines.size;
  }
}

/** Singleton instance shared across the server process. */
export const engineRegistry = new EngineRegistry();
