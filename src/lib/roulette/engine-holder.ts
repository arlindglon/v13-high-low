// =============================================================================
// Engine Holder — Single source of truth for the in-process RouletteEngine
// =============================================================================
// Both `/api/roulette/route.ts` and `/api/roulette/route-helpers.ts` (the
// latter is also imported by `/api/spin/route.ts`) need access to the SAME
// in-process RouletteEngine instance and its cached state. Previously each
// file declared its OWN `let sharedEngine: RouletteEngine | null = null`
// module-level variable, which meant `/api/roulette` and `/api/spin` had TWO
// DIVERGENT engines living in the same Node.js process — spins entered via
// one endpoint were invisible to the other until a full DB replay.
//
// This file centralises ALL shared mutable engine state in a single object.
// Both route files import `engineState` and mutate its fields directly, so
// every endpoint sees the same engine, spin count, session id, and init
// promise. This is an isolation fix (one engine per PROCESS, not per route
// file) and complements the per-instance SQLite DB isolation.
// =============================================================================

import type { RouletteEngine } from './engine';
import type { BetAction, CombinedPrediction } from '@/lib/engines/types';

/**
 * The shape returned by `finalPredictionEngine.predict(...)`. Mirrored here so
 * `prevEnsembleResult` can be strongly typed without importing the singleton
 * instance (which would pull the entire engine graph into a type-only import).
 */
export type EnsembleResult = {
  combined: CombinedPrediction;
  betAction: BetAction;
  betLabel: string;
} | null;

/**
 * SINGLE shared mutable engine state for the whole process.
 * Both `/api/roulette` and `/api/spin` read and write these fields.
 */
export const engineState: {
  /** The shared RouletteEngine singleton (null until first init). */
  sharedEngine: RouletteEngine | null;
  /** True once the engine has been built/restored for the current session. */
  sharedEngineLoaded: boolean;
  /** How many historical spins the engine has already replayed. */
  sharedEngineSpinCount: number;
  /** The sessionId the current sharedEngine was built for. */
  sharedEngineSessionId: string | null;
  /** In-flight init promise (dedupes concurrent getOrCreateEngine calls). */
  engineInitPromise: Promise<RouletteEngine> | null;
  /**
   * The ensemble prediction computed for the PREVIOUS spin, kept so the next
   * spin can run miss-pattern error analysis on the ACTUAL outputs that
   * produced the failed prediction. Owned by `/api/roulette/route.ts`.
   */
  prevEnsembleResult: EnsembleResult;
  /** In-memory key/value settings cache (mirrors DB Settings table). */
  memorySettings: Map<string, string>;
} = {
  sharedEngine: null,
  sharedEngineLoaded: false,
  sharedEngineSpinCount: 0,
  sharedEngineSessionId: null,
  engineInitPromise: null,
  prevEnsembleResult: null,
  memorySettings: new Map<string, string>(),
};

/**
 * Reset the cached engine singleton + init bookkeeping. Used whenever the
 * underlying session changes (session switch, clear, delete, import, range
 * delete) so the next request rebuilds the engine fresh.
 *
 * NOTE: This intentionally does NOT clear `memorySettings` (those persist
 * across engine rebuilds) nor `prevEnsembleResult` (the next spin may still
 * need to analyze the prior miss). Callers can clear those explicitly.
 */
export function resetEngineState(): void {
  engineState.sharedEngine = null;
  engineState.sharedEngineLoaded = false;
  engineState.sharedEngineSpinCount = 0;
  engineState.sharedEngineSessionId = null;
  engineState.engineInitPromise = null;
}
