// =============================================================================
// Meta Learner — Trend-First Dynamic Weighting
// =============================================================================
// TREND-FIRST POLICY:
//   Priority: Trend > Recent Data > Momentum > Current Pattern > History
//
// Weights are driven by:
//   1. TREND ALIGNMENT (40%) — Does the engine's prediction match the current trend?
//   2. RECENT ACCURACY (25%) — Last 10/20/50 spin accuracy (NOT last 100)
//   3. MOMENTUM ALIGNMENT (15%) — Does the engine follow the momentum?
//   4. CONTEXT PERFORMANCE (10%) — How well in this context type?
//   5. PRECISION/RECALL (5%) — F1 bonus
//   6. STREAK (5%) — Current correct streak
//
// History (old data) has MINIMAL influence. The system adapts to what's
// happening RIGHT NOW, not what happened hundreds of spins ago.
// =============================================================================

import type { IEngine, EngineStats, MetaLearnerAnalysis, ContextVector, Color } from './types';
import { WEIGHT_CONFIG } from './types';
import { getColor } from '../roulette/types';
import { trendAnalyzer, type TrendAnalysis } from './trend-analyzer';
import { db } from '@/lib/db';

class MetaLearner {
  /** History of (context, engineId, wasCorrect) for context-based learning */
  private contextHistory: { context: ContextVector; engineId: string; wasCorrect: boolean }[] = [];
  /** Per-context performance: contextKey → engineId → { wins, total } */
  private contextPerformance: Map<string, Map<string, { wins: number; total: number }>> = new Map();
  /** Prediction counter (for weight update interval) */
  private predictionCount = 0;
  /** Last computed weights (engineId → weight) */
  private currentWeights: Map<string, number> = new Map();
  /** Last trend analysis (for trend-first weighting) */
  private lastTrendAnalysis: TrendAnalysis | null = null;
  /** Recent engine predictions (for trend alignment scoring) */
  private recentEnginePredictions: Map<string, Color> = new Map();
  /** Whether persisted context performance has been loaded from DB */
  private persistedLoaded = false;
  /** Load in progress (avoid duplicate loads) */
  private loadPromise: Promise<void> | null = null;

  /**
   * Load persisted context performance from the SystemPerformance DB table.
   * This survives server restarts so learning isn't wiped on dev reloads.
   * Safe to call multiple times — only loads once.
   */
  async loadPersisted(): Promise<void> {
    if (this.persistedLoaded) return;
    if (this.loadPromise) return this.loadPromise;
    this.loadPromise = this._doLoad().finally(() => { this.persistedLoaded = true; });
    return this.loadPromise;
  }

  private async _doLoad(): Promise<void> {
    try {
      const rows = await db.systemPerformance.findMany({ take: 2000 });
      for (const row of rows) {
        // contextKey format: "entropy|streak|gap|winRate" (matches contextKey() method)
        let ctxMap = this.contextPerformance.get(row.contextKey);
        if (!ctxMap) {
          ctxMap = new Map();
          this.contextPerformance.set(row.contextKey, ctxMap);
        }
        ctxMap.set(row.systemName, { wins: row.wins, total: row.total });
        this.predictionCount += row.total;
      }
      if (rows.length > 0) {
        console.log(`[MetaLearner] Loaded ${rows.length} persisted context-performance rows from DB`);
      }
    } catch (e) {
      // DB may not be ready on first call — non-fatal
      console.error('[MetaLearner] loadPersisted failed (non-fatal):', e);
    }
  }

  /**
   * Build a context vector from spin history.
   */
  buildContext(spins: number[], consecutiveMisses: number = 0): ContextVector {
    const colors: Color[] = spins.map(s => getColor(s)).filter(c => c !== 'green') as Color[];
    const n = colors.length;
    const recent = colors.slice(-20);
    const wins = recent.filter(c => c === 'low').length;
    const recentWinRate = recent.length > 0 ? wins / recent.length : 0.5;
    // Entropy
    const totalR = recent.filter(c => c === 'low').length;
    const p = totalR / Math.max(1, recent.length);
    const entropy = p > 0 && p < 1 ? -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p)) : 0;
    // Streak
    let streakLength = 0;
    let streakColor: 'low' | 'high' | 'none' = 'none';
    if (colors.length > 0) {
      const last = colors[colors.length - 1];
      streakColor = last;
      streakLength = 1;
      for (let i = colors.length - 2; i >= 0; i--) {
        if (colors[i] === last) streakLength++;
        else break;
      }
    }
    // Gaps
    let gapLow = 0, gapHigh = 0;
    for (let i = colors.length - 1; i >= 0; i--) {
      if (colors[i] === 'low') break;
      gapLow++;
    }
    for (let i = colors.length - 1; i >= 0; i--) {
      if (colors[i] === 'high') break;
      gapHigh++;
    }
    return {
      recentWinRate,
      entropy,
      streakLength,
      streakColor,
      gapLow,
      gapHigh,
      totalSpins: n,
      consecutiveMisses,
    };
  }

  /**
   * Quantize a context into a key for lookup.
   * This groups similar contexts together so the Meta Learner can learn
   * which engine is best in each context type.
   */
  private contextKey(ctx: ContextVector): string {
    const entropyBucket = ctx.entropy > 0.95 ? 'high' : ctx.entropy > 0.8 ? 'med' : 'low';
    const streakBucket = ctx.streakLength >= 4 ? 'long' : ctx.streakLength >= 2 ? 'short' : 'none';
    const gapBucket = Math.max(ctx.gapLow, ctx.gapHigh) >= 4 ? 'big' : 'small';
    const winRateBucket = ctx.recentWinRate > 0.6 ? 'high' : ctx.recentWinRate < 0.4 ? 'low' : 'mid';
    return `${entropyBucket}|${streakBucket}|${gapBucket}|${winRateBucket}`;
  }

  /**
   * Compute recommended weights using TREND-FIRST POLICY.
   *
   * Weight = 40% Trend Alignment + 25% Recent Accuracy + 15% Momentum Alignment
   *        + 10% Context Performance + 5% F1 + 5% Streak
   *
   * @param engines - All registered engines
   * @param ctx - Current context vector
   * @param spins - Full spin history (for trend analysis)
   * @param enginePredictions - Current predictions from each engine (for trend alignment)
   */
  computeWeights(
    engines: IEngine[],
    ctx: ContextVector,
    spins?: number[],
    enginePredictions?: Record<string, Color>,
  ): MetaLearnerAnalysis {
    const ctxKey = this.contextKey(ctx);
    const recentPerformance: Record<string, number> = {};
    const recommendedWeights: Record<string, number> = {};
    let bestEngine = '';
    let bestScore = -1;

    // ===== Analyze current trend =====
    let trend: TrendAnalysis | null = null;
    if (spins && spins.length >= 5) {
      trend = trendAnalyzer.analyze(spins);
      this.lastTrendAnalysis = trend;
    }

    // Raw scores per engine
    const rawScores: Record<string, number> = {};

    for (const engine of engines) {
      const stats = engine.getStats();
      // Use last100Accuracy as recent (but we'll weight it less)
      const recentAcc = stats.last100Accuracy;
      recentPerformance[engine.id] = recentAcc;

      let score = 0;

      // ===== 1. TREND ALIGNMENT (40%) — Does this engine match the current trend? =====
      if (trend && enginePredictions && enginePredictions[engine.id]) {
        const enginePred = enginePredictions[engine.id];
        const trendPred = trend.trendPrediction;
        const aligns = enginePred === trendPred;
        // Strong trend + alignment = high score; strong trend + no alignment = low score
        const trendScore = aligns ? trend.strength : (1 - trend.strength) * 0.3;
        score += 0.40 * trendScore;
      } else {
        // No trend data — neutral
        score += 0.40 * 0.5;
      }

      // ===== 2. RECENT ACCURACY (25%) — Focus on last 10/20, NOT last 100 =====
      // Weight recent accuracy more heavily. Use fallbacks if fields missing.
      const last20 = stats.last20Accuracy ?? stats.last100Accuracy ?? 0.5;
      const last50 = stats.last50Accuracy ?? stats.last100Accuracy ?? 0.5;
      const last100 = stats.last100Accuracy ?? 0.5;
      const recentScore = last100 * 0.2 + last20 * 0.5 + last50 * 0.3;
      score += 0.25 * recentScore;

      // ===== 3. MOMENTUM ALIGNMENT (15%) =====
      if (trend) {
        const enginePred = enginePredictions?.[engine.id];
        if (enginePred) {
          // Positive momentum = LOW, negative = HIGH
          const momentumAligns = (trend.momentumValue > 0 && enginePred === 'low') ||
                                  (trend.momentumValue < 0 && enginePred === 'high');
          const momentumStrength = Math.min(1, Math.abs(trend.momentumValue) * 2);
          score += 0.15 * (momentumAligns ? momentumStrength : (1 - momentumStrength) * 0.3);
        } else {
          score += 0.15 * 0.5;
        }
      } else {
        score += 0.15 * 0.5;
      }

      // ===== 4. CONTEXT PERFORMANCE (10%) =====
      const ctxPerf = this.contextPerformance.get(ctxKey)?.get(engine.id);
      if (ctxPerf && ctxPerf.total >= 3) {
        const ctxAcc = ctxPerf.wins / ctxPerf.total;
        score += 0.10 * ctxAcc;
      } else {
        score += 0.10 * 0.5; // neutral
      }

      // ===== 5. PRECISION/RECALL F1 (5%) =====
      const f1 = stats.precision + stats.recall > 0
        ? (2 * stats.precision * stats.recall) / (stats.precision + stats.recall)
        : 0;
      score += 0.05 * f1;

      // ===== 6. STREAK (5%) =====
      if (stats.streak >= 3) {
        score += 0.05 * Math.min(1, stats.streak / 5);
      } else {
        score += 0.05 * 0.2;
      }

      // ===== TREND WEIGHT MULTIPLIER =====
      // If the trend is strong and this engine aligns, boost its score
      if (trend && enginePredictions?.[engine.id] === trend.trendPrediction) {
        score *= trend.weightMultiplier;
      } else if (trend && enginePredictions?.[engine.id] !== trend.trendPrediction) {
        score *= (2 - trend.weightMultiplier); // penalize non-aligning engines
      }

      rawScores[engine.id] = Math.max(0.01, score);
      if (score > bestScore) {
        bestScore = score;
        bestEngine = engine.id;
      }
    }

    // Normalize raw scores to weights
    const totalScore = Object.values(rawScores).reduce((a, b) => a + b, 0) || 1;
    for (const engine of engines) {
      let weight = rawScores[engine.id] / totalScore;
      weight = Math.max(WEIGHT_CONFIG.minWeight, Math.min(WEIGHT_CONFIG.maxWeight, weight));
      recommendedWeights[engine.id] = weight;
    }

    // Re-normalize after clamping
    const totalWeight = Object.values(recommendedWeights).reduce((a, b) => a + b, 0) || 1;
    for (const id of Object.keys(recommendedWeights)) {
      recommendedWeights[id] = recommendedWeights[id] / totalWeight;
    }

    const trendInfo = trend
      ? ` | Trend: ${trend.type} (${trend.strengthLabel})`
      : '';
    const analysis: MetaLearnerAnalysis = {
      bestEngine,
      contextKey: ctxKey,
      recentPerformance,
      recommendedWeights,
      analysis: `Best: ${bestEngine} (${(recentPerformance[bestEngine] * 100).toFixed(0)}%) | Context: ${ctxKey}${trendInfo}`,
      context: ctx,
    };

    return analysis;
  }

  /**
   * Get the last trend analysis (for UI/display).
   */
  getLastTrendAnalysis(): TrendAnalysis | null {
    return this.lastTrendAnalysis;
  }

  /**
   * Record an outcome for context-based learning.
   * Called after each spin is evaluated.
   * NOW PERSISTS to the SystemPerformance DB table so learning survives restarts.
   */
  recordOutcome(ctx: ContextVector, engineId: string, wasCorrect: boolean): void {
    const ctxKey = this.contextKey(ctx);
    // Update context history
    this.contextHistory.push({ context: ctx, engineId, wasCorrect });
    if (this.contextHistory.length > WEIGHT_CONFIG.metaLearnerWindow * 3) {
      this.contextHistory.shift();
    }
    // Update context-specific performance (in-memory)
    let ctxMap = this.contextPerformance.get(ctxKey);
    if (!ctxMap) {
      ctxMap = new Map();
      this.contextPerformance.set(ctxKey, ctxMap);
    }
    let perf = ctxMap.get(engineId);
    if (!perf) {
      perf = { wins: 0, total: 0 };
      ctxMap.set(engineId, perf);
    }
    perf.total++;
    if (wasCorrect) perf.wins++;

    this.predictionCount++;

    // ===== PERSIST to DB (fire-and-forget) =====
    // Upsert so the row accumulates wins/total across server restarts.
    // emaWinRate is updated as a simple win rate (wins/total).
    const newEma = perf.wins / perf.total;
    db.systemPerformance.upsert({
      where: { systemName_contextKey: { systemName: engineId, contextKey: ctxKey } },
      create: {
        systemName: engineId,
        contextKey: ctxKey,
        wins: perf.wins,
        total: perf.total,
        emaWinRate: newEma,
      },
      update: {
        wins: perf.wins,
        total: perf.total,
        emaWinRate: newEma,
      },
    }).catch((e) => {
      // Non-fatal — learning still works in-memory
      console.error('[MetaLearner] persist failed (non-fatal):', e);
    });
  }

  /**
   * Check if weights should be updated (every N predictions).
   */
  shouldUpdateWeights(): boolean {
    return this.predictionCount % WEIGHT_CONFIG.updateInterval === 0 && this.predictionCount > 0;
  }

  /** Get the current weights map. */
  getWeights(): Map<string, number> {
    return this.currentWeights;
  }

  /** Get context performance for debugging/UI. */
  getContextPerformance(): Record<string, Record<string, { wins: number; total: number; rate: number }>> {
    const result: Record<string, Record<string, { wins: number; total: number; rate: number }>> = {};
    for (const [ctxKey, engineMap] of this.contextPerformance) {
      result[ctxKey] = {};
      for (const [engineId, perf] of engineMap) {
        result[ctxKey][engineId] = {
          wins: perf.wins,
          total: perf.total,
          rate: perf.total > 0 ? perf.wins / perf.total : 0,
        };
      }
    }
    return result;
  }

  /** Total predictions recorded. */
  get predictionTotal(): number {
    return this.predictionCount;
  }

  reset(): void {
    this.contextHistory = [];
    this.contextPerformance.clear();
    this.predictionCount = 0;
    this.currentWeights.clear();
    this.lastTrendAnalysis = null;
    this.recentEnginePredictions.clear();
  }
}

/** Singleton instance shared across the server process. */
export const metaLearner = new MetaLearner();
