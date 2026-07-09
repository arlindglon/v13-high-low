// =============================================================================
// XGBoost Engine Adapter
// =============================================================================
// Wraps the XGBoostEngine (src/lib/xgboost-engine.ts) as an IEngine.
// Returns prediction, probability, confidence, and feature importance.
// =============================================================================

import type { IEngine, EngineOutput, EngineStats, Color } from './types';
import { xgboostEngine } from '../xgboost-engine';

export class XGBoostEngineAdapter implements IEngine {
  readonly id = 'xgboost';
  readonly name = 'XGBoost ML';
  readonly description = '59-feature logistic regression with ensemble (60% XGB + 25% due + 15% momentum)';

  // Stats tracking
  private totalPredictions = 0;
  private correctPredictions = 0;
  private truePositives = 0;
  private falsePositives = 0;
  private falseNegatives = 0;
  private trueNegatives = 0;
  private streak = 0;
  private bestStreak = 0;
  private recentResults: boolean[] = [];
  private weight = 0.33;
  private weightHistory: { timestamp: string; weight: number; accuracy: number }[] = [];
  private emaAccuracy = 0.5;

  predict(spins: number[]): EngineOutput | null {
    const pred = xgboostEngine.predictEnsemble(spins);
    if (!pred) return null;

    return {
      engineId: this.id,
      engineName: this.name,
      color: pred.color,
      confidence: pred.confidence,
      probability: pred.rawProbabilities.low,
      explanation: `XGBoost: ${pred.color.toUpperCase()} (${(pred.confidence * 100).toFixed(0)}%) — LOW ${(pred.rawProbabilities.low * 100).toFixed(0)}% / HIGH ${(pred.rawProbabilities.high * 100).toFixed(0)}%`,
      featureImportance: pred.topFeatures,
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
    if (predictedColor === 'low') {
      if (actualColor === 'low') this.truePositives++;
      else this.falsePositives++;
    } else {
      if (actualColor === 'low') this.falseNegatives++;
      else this.trueNegatives++;
    }
    this.recentResults.push(wasCorrect);
    if (this.recentResults.length > 100) this.recentResults.shift();
    this.emaAccuracy = this.emaAccuracy * (1 - 0.1) + (wasCorrect ? 1 : 0) * 0.1;
    // Also feed the underlying XGBoost engine for its own online learning
    xgboostEngine.lastSpinsForTraining = [];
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
    xgboostEngine.reset();
  }
}
