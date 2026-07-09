// =============================================================================
// Final Prediction Engine — Full Pipeline Orchestrator
// =============================================================================
// Orchestrates the complete prediction pipeline:
//
//   Spin History
//        ↓
//   Feature Engineering (inside each engine)
//        ↓
//   ┌──────────┬──────────┬──────────┐
//   │ Roulette │ XGBoost  │ Pattern  │  ← 3 independent engines
//   └────┬─────┴────┬─────┴────┬─────┘
//        ↓          ↓          ↓
//   Meta Learner (dynamic weights based on context + recent performance)
//        ↓
//   AI Combined Engine (weighted voting: LOW_SCORE vs HIGH_SCORE)
//        ↓
//   Confidence Gate (BET / BET_MEDIUM / WAIT / SKIP)
//        ↓
//   Survivor X (BET WIN → keep, BET MISS → invert)  ← client-side
//        ↓
//   Final Prediction
//
// The server runs everything up to and including the Confidence Gate.
// The client applies Survivor X (since SX is a browser-side 83-model ensemble).
// The client then POSTs the final result back for the /api/final-prediction API.
// =============================================================================

import type {
  CombinedPrediction,
  BetAction,
  FinalPredictionResult,
  SXDecision,
  Color,
} from './types';
import { aiCombinedEngine } from './ai-combined-engine';
import { confidenceGate } from './confidence-gate';
import { engineRegistry } from './engine-registry';

class FinalPredictionEngine {
  /**
   * Run the full server-side pipeline (up to Confidence Gate).
   * The client will apply Survivor X after this.
   *
   * @param spins - Spin history (chronological)
   * @param consecutiveMisses - Current miss streak
   * @returns Combined prediction + bet action, or null
   */
  predict(spins: number[], consecutiveMisses: number = 0): {
    combined: CombinedPrediction;
    betAction: BetAction;
    betLabel: string;
  } | null {
    // Step 1-4: Run engines → Meta Learner → AI Combined
    const combined = aiCombinedEngine.predict(spins, consecutiveMisses);
    if (!combined) return null;

    // Step 5: Confidence Gate
    const gateResult = confidenceGate.evaluate(combined);

    return {
      combined,
      betAction: gateResult.action,
      betLabel: gateResult.label,
    };
  }

  /**
   * Apply Survivor X to produce the FINAL prediction.
   * This is called client-side (SX runs in the browser) but the logic is here
   * so it can also be used server-side if SX decision is provided.
   *
   * Rule:
   *   SX = BET WIN  → keep AI Combined color
   *   SX = BET MISS → invert AI Combined color
   *   SX = WAIT/SKIP → keep color, but action = WAIT/SKIP
   */
  applySurvivorX(
    combined: CombinedPrediction,
    betAction: BetAction,
    sxDecision: SXDecision,
  ): FinalPredictionResult {
    const originalColor = combined.prediction;
    let finalColor: Color = originalColor;
    let inverted = false;

    if (sxDecision === 'BET MISS') {
      // Invert the prediction
      finalColor = originalColor === 'low' ? 'high' : 'low';
      inverted = true;
    }
    // BET WIN → keep original color
    // WAIT/SKIP → keep color but action stays as-is

    // If SX says WAIT/SKIP, downgrade the action
    let finalAction = betAction;
    if (sxDecision === 'WAIT' || sxDecision === 'SKIP') {
      finalAction = sxDecision === 'WAIT' ? 'WAIT' : 'SKIP';
    }

    const source = inverted
      ? `AI↔ + SX:BET MISS (inverted ${originalColor}→${finalColor})`
      : sxDecision === 'BET WIN'
        ? `AI + SX:BET WIN`
        : `AI only (SX ${sxDecision})`;

    return {
      finalColor,
      confidence: combined.confidence,
      betAction: finalAction,
      aiCombined: combined,
      survivorXDecision: sxDecision,
      inverted,
      originalColor,
      source,
      timestamp: new Date().toISOString(),
    };
  }

  /**
   * Feed an outcome back to all engines for learning.
   * Called after each spin is evaluated.
   */
  learn(
    spins: number[],
    actualColor: Color | null,
    enginePredictions: Record<string, Color>,
    consecutiveMisses: number = 0,
  ): void {
    aiCombinedEngine.learn(spins, actualColor, enginePredictions, consecutiveMisses);
  }

  /**
   * Get the full stats from all engines + Meta Learner.
   */
  getStats() {
    return aiCombinedEngine.getFullStats();
  }

  /**
   * Get the list of registered engine IDs (for UI).
   */
  getEngineIds(): string[] {
    return engineRegistry.getIds();
  }

  /**
   * Get the number of registered engines.
   */
  get engineCount(): number {
    return engineRegistry.count;
  }
}

/** Singleton instance shared across the server process. */
export const finalPredictionEngine = new FinalPredictionEngine();
