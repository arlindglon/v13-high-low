// =============================================================================
// AI Combined Engine — Weighted Ensemble Voting
// =============================================================================
// Does NOT simply average outputs. Performs weighted voting:
//
//   LOW_SCORE   = Σ(engine_low_confidence × engine_weight)
//   HIGH_SCORE = Σ(engine_high_confidence × engine_weight)
//
// Winner becomes the AI Combined Prediction.
// Weights come from the Meta Learner (dynamic, based on recent performance).
// =============================================================================

import type { IEngine, EngineOutput, CombinedPrediction, MetaLearnerAnalysis, ContextVector, Color } from './types';
import { AGREEMENT_CONFIG } from './types';
import { engineRegistry } from './engine-registry';
import { metaLearner } from './meta-learner';

class AICombinedEngine {
  /**
   * Run all registered engines, compute weighted scores, and produce a combined prediction.
   *
   * @param spins - Spin history (chronological)
   * @param consecutiveMisses - Current consecutive miss count (for context)
   * @returns CombinedPrediction or null if no engines produced output
   */
  predict(spins: number[], consecutiveMisses: number = 0): CombinedPrediction | null {
    const engines = engineRegistry.getAll();
    if (engines.length === 0) return null;

    // Step 1: Build context vector
    const context = metaLearner.buildContext(spins, consecutiveMisses);

    // Step 2: Run all engines FIRST (need their predictions for trend alignment)
    const engineResults = engineRegistry.predictAll(spins);
    if (engineResults.length === 0) return null;

    const engineOutputs: EngineOutput[] = engineResults.map(r => r.output);

    // Step 3: Collect engine predictions for trend-first weighting
    const enginePredictions: Record<string, Color> = {};
    for (const { engine, output } of engineResults) {
      enginePredictions[engine.id] = output.color;
    }

    // Step 4: Get TREND-FIRST dynamic weights from Meta Learner
    // Pass spins + engine predictions so Meta Learner can do trend alignment
    const metaAnalysis = metaLearner.computeWeights(engines, context, spins, enginePredictions);

    // Step 5: Apply weights to engines (update their stored weight for stats)
    for (const { engine, output } of engineResults) {
      const weight = metaAnalysis.recommendedWeights[engine.id] ?? (1 / engines.length);
      output.engineId = engine.id;
      if ('setWeight' in engine && typeof (engine as { setWeight: (w: number) => void }).setWeight === 'function') {
        (engine as { setWeight: (w: number) => void }).setWeight(weight);
      }
    }

    // Step 6: Compute LOW_SCORE and HIGH_SCORE
    // NOTE: Removed the aggressive TREND BOOST that doubled-down on trends.
    // DB audit proved trend-following at medium confidence = 0% accuracy.
    // Trend influence now comes ONLY from the Meta Learner weights (already applied),
    // not from an additional score injection. This stops over-betting reversing trends.
    let lowScore = 0;
    let highScore = 0;
    const engineWeights: Record<string, number> = {};

    const trendAnalysis = metaLearner.getLastTrendAnalysis();

    for (const { engine, output } of engineResults) {
      const weight = metaAnalysis.recommendedWeights[engine.id] ?? (1 / engines.length);
      engineWeights[engine.id] = weight;

      const lowConf = output.color === 'low' ? output.confidence : (1 - output.confidence);
      const highConf = output.color === 'high' ? output.confidence : (1 - output.confidence);

      lowScore += lowConf * weight;
      highScore += highConf * weight;
    }

    // Step 7: Mild trend signal (reduced from 30% → 10% to avoid reversal losses).
    // Only inject trend signal when trend is STRONG and NOT changing — this prevents
    // the system from betting on trends that are about to reverse.
    if (trendAnalysis && trendAnalysis.strength >= 0.55 && !trendAnalysis.isChanging) {
      const trendWeight = trendAnalysis.strength * 0.10; // was 0.30 — halved then halved again
      if (trendAnalysis.trendPrediction === 'low') {
        lowScore += trendWeight * trendAnalysis.trendConfidence;
      } else {
        highScore += trendWeight * trendAnalysis.trendConfidence;
      }
    }

    // Step 8: Determine winner
    const total = lowScore + highScore || 1;
    const prediction: Color = lowScore >= highScore ? 'low' : 'high';
    let confidence = Math.max(lowScore, highScore) / total;

    // If trend is changing, reduce confidence (uncertainty)
    if (trendAnalysis?.isChanging) {
      confidence *= 0.8;
    }

    // ===== Step 8b: ENGINE AGREEMENT — the KEY confidence calibration =====
    // Count engines predicting the winning color. This makes confidence REFLECT
    // genuine ensemble agreement instead of just score ratio.
    //   - All 3 agree → boost confidence (BET becomes reachable)
    //   - 2/3 agree  → keep confidence
    //   - Split (no majority) → penalize confidence (forces SKIP)
    const agreeing = engineOutputs.filter(eo => eo.color === prediction).length;
    const totalEngines = engineOutputs.length || 1;
    const hasMajority = agreeing >= Math.max(2, Math.ceil(totalEngines / 2));
    const fullAgreement = agreeing === totalEngines && totalEngines >= 2;

    if (fullAgreement) {
      confidence *= AGREEMENT_CONFIG.fullAgreementBoost;  // 1.18x
    } else if (!hasMajority) {
      confidence *= AGREEMENT_CONFIG.splitPenalty;          // 0.65x → forces SKIP
    }

    // ===== Step 8c: STREAK-AWARE CONFIDENCE (TREND-FOLLOW) =====
    // Real roulette is memoryless, so a streak is NOT more likely to break.
    // The old logic DAMPENED confidence on long streaks (anticipating reversal)
    // which caused systematic misses when the streak continued (~50% of the time).
    // Now: when the prediction ALIGNS with an active streak, give a small BOOST
    // (reward trend-following). When it does NOT align, leave confidence unchanged.
    if (trendAnalysis) {
      const streakLen = trendAnalysis.streak.length;
      const streakColor = trendAnalysis.streak.color;
      const aligns = streakColor === prediction;
      if (aligns && streakLen >= 4) {
        confidence *= streakLen >= 6 ? 1.10 : 1.05;  // reward aligned streak
      }
    }

    return {
      prediction,
      confidence: Math.max(0.3, Math.min(0.95, confidence)),
      lowScore,
      highScore,
      engineOutputs,
      engineWeights,
      metaLearnerAnalysis: metaAnalysis,
      timestamp: new Date().toISOString(),
    };
  }

  /**
   * Feed an outcome to all engines for learning + record context for Meta Learner.
   */
  learn(
    spins: number[],
    actualColor: Color | null,
    enginePredictions: Record<string, Color>,
    consecutiveMisses: number = 0,
  ): void {
    // Build context for this spin
    const context = metaLearner.buildContext(spins, consecutiveMisses);

    // Feed outcome to each engine + record context performance
    for (const [engineId, predictedColor] of Object.entries(enginePredictions)) {
      const wasCorrect = actualColor !== null && predictedColor === actualColor;
      // Record in Meta Learner for context-based learning
      metaLearner.recordOutcome(context, engineId, wasCorrect);
    }

    // Feed to all engines for their own learning
    engineRegistry.learnAll(actualColor, enginePredictions);
  }

  /**
   * Get stats from all engines + Meta Learner analysis.
   */
  getFullStats(): {
    engines: Record<string, import('./types').EngineStats>;
    metaLearner: {
      predictionTotal: number;
      contextPerformance: Record<string, Record<string, { wins: number; total: number; rate: number }>>;
    };
  } {
    return {
      engines: engineRegistry.getAllStats(),
      metaLearner: {
        predictionTotal: metaLearner.predictionTotal,
        contextPerformance: metaLearner.getContextPerformance(),
      },
    };
  }
}

/** Singleton instance shared across the server process. */
export const aiCombinedEngine = new AICombinedEngine();
