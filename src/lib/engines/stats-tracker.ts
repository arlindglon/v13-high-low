// =============================================================================
// Engine Stats Tracker — Shared helper for all engine adapters
// =============================================================================
// Provides trend-first statistics tracking:
//   - Recent accuracy windows (last 10/20/50/100)
//   - Precision/Recall/F1
//   - Streak tracking
//   - Trend-aware confidence boost
//
// All engine adapters use this to ensure consistent stats.
// =============================================================================

import type { Color } from '../types';
import { trendAnalyzer, type TrendAnalysis } from '../trend-analyzer';

export class StatsTracker {
  private totalPredictions = 0;
  private correctPredictions = 0;
  private truePositives = 0;  // predicted LOW, actual LOW
  private falsePositives = 0; // predicted LOW, actual not LOW
  private falseNegatives = 0; // predicted HIGH, actual LOW
  private trueNegatives = 0;  // predicted HIGH, actual HIGH
  private streak = 0;
  private bestStreak = 0;
  private recentResults: boolean[] = []; // last 100 (true = correct)
  private weight = 0.33;
  private weightHistory: { timestamp: string; weight: number; accuracy: number }[] = [];
  private emaAccuracy = 0.5;

  recordOutcome(predictedColor: Color, actualColor: Color | null, wasCorrect: boolean): void {
    this.totalPredictions++;
    if (wasCorrect) {
      this.correctPredictions++;
      this.streak++;
      this.bestStreak = Math.max(this.bestStreak, this.streak);
    } else {
      this.streak = 0;
    }
    // Precision/recall (LOW = positive class)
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
  }

  getStats(engineId: string): import('../types').EngineStats {
    const accuracy = this.totalPredictions > 0 ? this.correctPredictions / this.totalPredictions : 0;
    const precision = (this.truePositives + this.falsePositives) > 0
      ? this.truePositives / (this.truePositives + this.falsePositives) : 0;
    const recall = (this.truePositives + this.falseNegatives) > 0
      ? this.truePositives / (this.truePositives + this.falseNegatives) : 0;

    // Recent windows — TREND-FIRST: these are the primary accuracy metrics
    const last10 = this.recentResults.slice(-10);
    const last20 = this.recentResults.slice(-20);
    const last50 = this.recentResults.slice(-50);
    const last100 = this.recentResults.slice(-100);

    return {
      engineId,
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

  /**
   * TREND-AWARE CONFIDENCE BOOST
   *
   * If the engine's prediction aligns with the current trend, boost confidence.
   * If it doesn't align, reduce confidence.
   *
   * This makes every engine trend-aware without changing its core algorithm.
   */
  applyTrendBoost(
    prediction: Color,
    confidence: number,
    spins: number[],
  ): { confidence: number; trendAligned: boolean; trendBoost: number } {
    const trend = trendAnalyzer.analyze(spins);
    if (!trend) {
      return { confidence, trendAligned: false, trendBoost: 0 };
    }

    const trendAligned = prediction === trend.trendPrediction;
    let trendBoost = 0;

    if (trendAligned) {
      // Engine aligns with trend → boost confidence
      trendBoost = trend.strength * 0.15; // up to +15%
      // Strong trend + alignment = bigger boost
      if (trend.strengthLabel === 'VERY_STRONG') trendBoost = 0.20;
      else if (trend.strengthLabel === 'STRONG') trendBoost = 0.15;
      else if (trend.strengthLabel === 'MODERATE') trendBoost = 0.10;
      else if (trend.strengthLabel === 'WEAK') trendBoost = 0.05;
    } else {
      // Engine doesn't align with trend → reduce confidence
      trendBoost = -trend.strength * 0.10; // up to -10%
      if (trend.strengthLabel === 'VERY_STRONG') trendBoost = -0.15;
      else if (trend.strengthLabel === 'STRONG') trendBoost = -0.12;
    }

    // If trend is changing, reduce confidence regardless (uncertainty)
    if (trend.isChanging) {
      trendBoost -= 0.05;
    }

    const adjustedConfidence = Math.max(0.3, Math.min(0.95, confidence + trendBoost));
    return { confidence: adjustedConfidence, trendAligned, trendBoost };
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
