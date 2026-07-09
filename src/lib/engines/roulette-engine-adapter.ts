// =============================================================================
// Roulette Engine Adapter
// =============================================================================
// Wraps the existing RouletteEngine (src/lib/roulette/engine.ts) as an IEngine.
// This adapter extracts the engine's combined prediction and converts it to
// the standard EngineOutput format.
// =============================================================================

import type { IEngine, EngineOutput, EngineStats, Color } from './types';
import { getColor } from '../roulette/types';

// We import the RouletteEngine lazily to avoid circular dependencies.
// The adapter holds a reference to the shared engine instance.
import type { RouletteEngine as RE } from '../roulette/engine';

export class RouletteEngineAdapter implements IEngine {
  readonly id = 'roulette';
  readonly name = 'Roulette Engine';
  readonly description = 'Half-based prediction: 12+ systems (Pattern, Markov, Bayesian, Gap, Streak, Hot, Recovery, AdaptiveLearner)';

  private engine: RE;
  // Stats tracking
  private totalPredictions = 0;
  private correctPredictions = 0;
  private truePositives = 0;  // predicted LOW, actual LOW
  private falsePositives = 0; // predicted LOW, actual not LOW
  private falseNegatives = 0; // predicted HIGH, actual LOW
  private trueNegatives = 0;  // predicted HIGH, actual HIGH
  private streak = 0;
  private bestStreak = 0;
  private recentResults: boolean[] = []; // last 100 (true = correct)
  private weight = 0.33; // initial weight (will be updated by Meta Learner)
  private weightHistory: { timestamp: string; weight: number; accuracy: number }[] = [];
  private emaAccuracy = 0.5; // exponential moving average

  constructor(engine: RE) {
    this.engine = engine;
  }

  predict(spins: number[]): EngineOutput | null {
    if (spins.length < 4) return null;
    // Use the engine's current prediction (already computed from addSpin)
    const prediction = this.engine.getCurrentPrediction();
    if (!prediction) return null;

    const color: Color = prediction.combined.color;
    const confidence = prediction.combined.confidence;
    const source = prediction.combined.source || 'ensemble-fusion';
    const patternType = prediction.patternType;

    return {
      engineId: this.id,
      engineName: this.name,
      color,
      confidence,
      explanation: `Roulette Engine: ${patternType} (conf ${(confidence * 100).toFixed(0)}%) — ${source}`,
      timestamp: new Date().toISOString(),
    };
  }

  learn(actualColor: Color | null, predictedColor: Color, wasCorrect: boolean): void {
    this.totalPredictions++;
    if (wasCorrect) {
      this.correctPredictions++;
      this.streak++;
      this.bestStreak = Math.max(this.bestStreak, this.streak);
    } else {
      this.streak = 0;
    }
    // Precision/recall tracking (LOW = positive class)
    if (predictedColor === 'low') {
      if (actualColor === 'low') this.truePositives++;
      else this.falsePositives++;
    } else {
      if (actualColor === 'low') this.falseNegatives++;
      else this.trueNegatives++;
    }
    // Recent results (last 100)
    this.recentResults.push(wasCorrect);
    if (this.recentResults.length > 100) this.recentResults.shift();
    // EMA accuracy
    this.emaAccuracy = this.emaAccuracy * (1 - 0.1) + (wasCorrect ? 1 : 0) * 0.1;
  }

  getStats(): EngineStats {
    const accuracy = this.totalPredictions > 0 ? this.correctPredictions / this.totalPredictions : 0;
    const precision = (this.truePositives + this.falsePositives) > 0
      ? this.truePositives / (this.truePositives + this.falsePositives) : 0;
    const recall = (this.truePositives + this.falseNegatives) > 0
      ? this.truePositives / (this.truePositives + this.falseNegatives) : 0;
    const last10 = this.recentResults.slice(-10);
    const last20 = this.recentResults.slice(-20);
    const last50 = this.recentResults.slice(-50);
    const last100 = this.recentResults.slice(-100);
    return {
      engineId: this.id,
      totalPredictions: this.totalPredictions,
      correctPredictions: this.correctPredictions,
      accuracy,
      precision,
      recall,
      streak: this.streak,
      bestStreak: this.bestStreak,
      last100Accuracy: last100.length > 0 ? last100.filter(Boolean).length / last100.length : 0,
      last50Accuracy: last50.length > 0 ? last50.filter(Boolean).length / last50.length : 0,
      last20Accuracy: last20.length > 0 ? last20.filter(Boolean).length / last20.length : 0,
      last10Accuracy: last10.length > 0 ? last10.filter(Boolean).length / last10.length : 0,
      weight: this.weight,
      weightHistory: this.weightHistory,
    };
  }

  /** Update this engine's weight (called by Meta Learner). */
  setWeight(weight: number): void {
    this.weight = weight;
    this.weightHistory.push({
      timestamp: new Date().toISOString(),
      weight,
      accuracy: this.emaAccuracy,
    });
    if (this.weightHistory.length > 50) this.weightHistory.shift();
  }

  reset(): void {
    this.totalPredictions = 0;
    this.correctPredictions = 0;
    this.truePositives = 0;
    this.falsePositives = 0;
    this.falseNegatives = 0;
    this.trueNegatives = 0;
    this.streak = 0;
    this.bestStreak = 0;
    this.recentResults = [];
    this.weight = 0.33;
    this.weightHistory = [];
    this.emaAccuracy = 0.5;
  }
}
