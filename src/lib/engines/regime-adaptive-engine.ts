// =============================================================================
// Regime-Adaptive Engine — Adapts strategy weights to the CURRENT market regime
// =============================================================================
// PROBLEM: A single fixed-weight ensemble fails because roulette sequences move
// through different "regimes" — strong trends, tight alternation, choppy/random
// patches, reversal points. A system that wins in trends (streak-follow) loses
// in alternation; a system that wins in alternation (oscillation) loses in trends.
// A fixed blend is wrong ~half the time.
//
// SOLUTION: Detect the current regime from the recent color history, then weight
// each prediction system by its RECENT ACCURACY IN THAT REGIME (EMA-smoothed).
// Systems that have been right in the current kind of sequence get more vote
// weight; systems that have been wrong get less. This makes the engine ADAPT to
// whatever the wheel is doing right now.
//
// This is a self-contained, persistent (in-memory) learner. It is called from
// RouletteEngine.weightedVote() to adjust each system's contribution, and from
// RouletteEngine.learn()/addSpin() to record outcomes.
// =============================================================================

import type { Color } from '@/lib/roulette/types';

// ===== Regime types =====
export type Regime =
  | 'TREND_LOW'    // strong sustained LOW streak
  | 'TREND_HIGH'   // strong sustained HIGH streak
  | 'ALTERNATING'  // L-H-L-H tight flip-flop
  | 'CHOPPY'       // mixed, no clear pattern, high entropy
  | 'REVERSING'    // recent direction just changed
  | 'COLD';        // not enough data (< 4 spins)

// ===== Per-system EMA accuracy tracker, broken down by regime =====
// Keyed by `${regime}:${systemName}`. Value = { ema, samples }.
// EMA = exponential moving average of wasCorrect (1/0), so 0..1.
//   alpha = 0.35 → recent outcomes matter most, but history still counts.
//   samples < MIN_SAMPLES → cold-start → fall back to PRIOR.
interface RegimeStat {
  ema: number;
  samples: number;
}

const ALPHA = 0.35;             // EMA smoothing (recent-heavy)
const MIN_SAMPLES = 4;          // need ≥4 outcomes before trusting regime stat
const PRIOR = 0.5;              // cold-start weight (neutral)
const REGIME_BONUS = 1.0;       // multiplier applied on top of EMA weight
const MIN_WEIGHT = 0.3;         // floor: never fully silence a system
const MAX_WEIGHT = 2.2;         // cap: never let one system dominate totally

export class RegimeAdaptiveEngine {
  private stats = new Map<string, RegimeStat>();
  private lastRegime: Regime = 'COLD';
  private lastDirection: Color | null = null;

  /**
   * Classify the current regime from recent bettable colors.
   * Uses the last ~10 colors. Returns COLD if < 4 colors available.
   */
  detectRegime(colors: Color[]): Regime {
    if (colors.length < 4) return 'COLD';
    const recent = colors.slice(-10);
    const last = recent[recent.length - 1];

    // 1. REVERSING: direction just changed (last 2 are same, but the 3-5 before were opposite)
    if (recent.length >= 5) {
      const last2 = recent.slice(-2);
      const prev3 = recent.slice(-5, -2);
      if (last2[0] === last2[1] && prev3.every(c => c !== last2[0])) {
        return 'REVERSING';
      }
    }

    // 2. ALTERNATING: last 4+ strictly flip L-H-L-H or H-L-H-L
    let alt = true;
    for (let i = 1; i < recent.length; i++) {
      if (recent[i] === recent[i - 1]) { alt = false; break; }
    }
    if (alt && recent.length >= 4) return 'ALTERNATING';

    // 3. TREND: current streak length
    let run = 1;
    for (let i = recent.length - 2; i >= 0; i--) {
      if (recent[i] === last) run++; else break;
    }
    if (run >= 3) {
      return last === 'low' ? 'TREND_LOW' : 'TREND_HIGH';
    }

    // 4. CHOPPY: no clear pattern (mixed short runs)
    return 'CHOPPY';
  }

  /**
   * Get the adaptive weight for a system in the current regime.
   * Returns a multiplier in [MIN_WEIGHT, MAX_WEIGHT].
   * During cold-start (few samples), returns ~1.0 (neutral) so the engine
   * falls back to its normal meta-learner weighting.
   */
  weight(systemName: string, regime: Regime): number {
    const key = `${regime}:${systemName}`;
    const s = this.stats.get(key);
    if (!s || s.samples < MIN_SAMPLES) {
      return 1.0; // cold-start: neutral
    }
    // ema is in [0,1]. Map to weight: 0.5 → 1.0, 1.0 → MAX, 0.0 → MIN.
    // Linear: weight = 1.0 + (ema - 0.5) * 2 * (MAX_WEIGHT - 1.0), clamped.
    const w = 1.0 + (s.ema - 0.5) * 2 * (MAX_WEIGHT - 1.0) * REGIME_BONUS;
    return Math.max(MIN_WEIGHT, Math.min(MAX_WEIGHT, w));
  }

  /**
   * Record an outcome for a system in a regime.
   * Called after each spin resolves.
   */
  record(regime: Regime, systemName: string, wasCorrect: boolean): void {
    const key = `${regime}:${systemName}`;
    const s = this.stats.get(key);
    const val = wasCorrect ? 1 : 0;
    if (!s) {
      this.stats.set(key, { ema: val, samples: 1 });
    } else {
      s.ema = ALPHA * val + (1 - ALPHA) * s.ema;
      s.samples += 1;
    }
  }

  /**
   * Batch-record an outcome for multiple systems at once (convenience).
   * `results` = map of systemName → wasCorrect.
   */
  recordBatch(regime: Regime, results: Record<string, boolean>): void {
    for (const [sys, ok] of Object.entries(results)) {
      this.record(regime, sys, ok);
    }
  }

  /** Current regime (cached from last detection). */
  get currentRegime(): Regime { return this.lastRegime; }

  /** Update cached regime (call once per prediction cycle). */
  setCurrentRegime(regime: Regime): void { this.lastRegime = regime; }

  /** Get a human-readable summary for debugging / UI. */
  getSummary(regime: Regime): { system: string; weight: number; ema: number; samples: number }[] {
    const out: { system: string; weight: number; ema: number; samples: number }[] = [];
    for (const [key, s] of this.stats.entries()) {
      if (!key.startsWith(`${regime}:`)) continue;
      const sys = key.split(':')[1];
      out.push({ system: sys, weight: this.weight(sys, regime), ema: s.ema, samples: s.samples });
    }
    return out.sort((a, b) => b.weight - a.weight);
  }

  /** Reset all learned stats (used on history clear). */
  reset(): void {
    this.stats.clear();
    this.lastRegime = 'COLD';
    this.lastDirection = null;
  }
}

/** Singleton instance shared across the process. */
export const regimeAdaptive = new RegimeAdaptiveEngine();
