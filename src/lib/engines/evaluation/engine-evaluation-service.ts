// =============================================================================
// Engine Evaluation Service — Phase 2
// =============================================================================
// Every 100 predictions, calculates comprehensive metrics for each engine:
//   Accuracy, Precision, Recall, F1 Score, Calibration Error,
//   Average Confidence, Hit Rate, Long-term Stability
// =============================================================================

import { predictionAudit } from '../audit/prediction-audit-service';

export interface EngineEvaluation {
  engineId: string;
  totalPredictions: number;
  correctPredictions: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  calibrationError: number;  // |avg_confidence - accuracy|
  averageConfidence: number;
  hitRate: number;           // same as accuracy but explicit
  longTermStability: number; // 1 - std(recent_accuracies)
  // Recent windows
  last20Accuracy: number;
  last50Accuracy: number;
  last100Accuracy: number;
  // Streak info
  currentStreak: number;
  bestStreak: number;
  // Health
  healthScore: number;       // 0-1 composite
  healthState: 'Excellent' | 'Good' | 'Stable' | 'Weak' | 'Critical';
}

export interface EvaluationReport {
  timestamp: string;
  predictionCount: number;
  engines: EngineEvaluation[];
  bestEngine: string;
  worstEngine: string;
  overallAccuracy: number;
  overallCalibration: number;
  comparison: Record<string, {
    accuracy: number;
    f1: number;
    calibration: number;
    health: string;
  }>;
}

class EngineEvaluationService {
  private lastEvaluationCount = 0;
  private lastReport: EvaluationReport | null = null;

  /**
   * Check if evaluation should run (every 100 predictions).
   */
  shouldEvaluate(currentCount: number): boolean {
    return currentCount - this.lastEvaluationCount >= 100;
  }

  /**
   * Run full evaluation across all engines.
   */
  async evaluate(): Promise<EvaluationReport> {
    const records = await predictionAudit.getEvaluated(1000);
    const engineIds = ['roulette', 'xgboost', 'pattern'];
    const engineEvals: EngineEvaluation[] = [];

    for (const engineId of engineIds) {
      const eval_ = this.evaluateEngine(engineId, records);
      engineEvals.push(eval_);
    }

    // Determine best/worst
    const sorted = [...engineEvals].sort((a, b) => b.accuracy - a.accuracy);
    const bestEngine = sorted[0]?.engineId ?? 'none';
    const worstEngine = sorted[sorted.length - 1]?.engineId ?? 'none';

    const overallAccuracy = engineEvals.length > 0
      ? engineEvals.reduce((s, e) => s + e.accuracy, 0) / engineEvals.length : 0;
    const overallCalibration = engineEvals.length > 0
      ? engineEvals.reduce((s, e) => s + e.calibrationError, 0) / engineEvals.length : 0;

    const comparison: Record<string, any> = {};
    for (const e of engineEvals) {
      comparison[e.engineId] = {
        accuracy: e.accuracy,
        f1: e.f1Score,
        calibration: e.calibrationError,
        health: e.healthState,
      };
    }

    this.lastReport = {
      timestamp: new Date().toISOString(),
      predictionCount: records.length,
      engines: engineEvals,
      bestEngine,
      worstEngine,
      overallAccuracy,
      overallCalibration,
      comparison,
    };

    this.lastEvaluationCount = records.length;
    return this.lastReport;
  }

  /**
   * Evaluate a single engine from audit records.
   */
  private evaluateEngine(engineId: string, records: any[]): EngineEvaluation {
    const predKey = `${engineId}Prediction` as keyof typeof records[0];
    const confKey = `${engineId}Confidence` as keyof typeof records[0];

    // Filter records where this engine made a prediction AND has a result
    const evaluated = records.filter(r => r[predKey] != null && r.actualColor != null);

    let total = evaluated.length;
    let correct = 0;
    let tp = 0, fp = 0, fn = 0, tn = 0;
    let confSum = 0;
    const recentResults: boolean[] = [];
    let currentStreak = 0;
    let bestStreak = 0;

    for (const r of evaluated) {
      const predicted = r[predKey] as string;
      const actual = r.actualColor as string;
      const conf = (r[confKey] as number) ?? 0.5;
      const isWin = predicted === actual;

      if (isWin) {
        correct++;
        currentStreak++;
        bestStreak = Math.max(bestStreak, currentStreak);
      } else {
        currentStreak = 0;
      }

      if (predicted === 'LOW') {
        if (actual === 'LOW') tp++;
        else fp++;
      } else {
        if (actual === 'LOW') fn++;
        else tn++;
      }

      confSum += conf;
      recentResults.push(isWin);
    }

    const accuracy = total > 0 ? correct / total : 0;
    const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0;
    const recall = (tp + fn) > 0 ? tp / (tp + fn) : 0;
    const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const avgConf = total > 0 ? confSum / total : 0;
    const calibrationError = Math.abs(avgConf - accuracy);

    // Recent windows
    const last20 = recentResults.slice(-20);
    const last50 = recentResults.slice(-50);
    const last100 = recentResults.slice(-100);
    const last20Acc = last20.length > 0 ? last20.filter(Boolean).length / last20.length : 0;
    const last50Acc = last50.length > 0 ? last50.filter(Boolean).length / last50.length : 0;
    const last100Acc = last100.length > 0 ? last100.filter(Boolean).length / last100.length : 0;

    // Long-term stability: 1 - std of rolling accuracy
    const stability = this.calculateStability(recentResults);

    // Health score + state
    const healthScore = this.calculateHealthScore(accuracy, calibrationError, currentStreak, avgConf, stability);
    const healthState = this.getHealthState(healthScore);

    return {
      engineId,
      totalPredictions: total,
      correctPredictions: correct,
      accuracy,
      precision,
      recall,
      f1Score: f1,
      calibrationError,
      averageConfidence: avgConf,
      hitRate: accuracy,
      longTermStability: stability,
      last20Accuracy: last20Acc,
      last50Accuracy: last50Acc,
      last100Accuracy: last100Acc,
      currentStreak,
      bestStreak,
      healthScore,
      healthState,
    };
  }

  private calculateStability(results: boolean[]): number {
    if (results.length < 10) return 0.5;
    const windowSize = 10;
    const accuracies: number[] = [];
    for (let i = 0; i <= results.length - windowSize; i += windowSize) {
      const window = results.slice(i, i + windowSize);
      accuracies.push(window.filter(Boolean).length / window.length);
    }
    if (accuracies.length < 2) return 0.5;
    const mean = accuracies.reduce((a, b) => a + b, 0) / accuracies.length;
    const variance = accuracies.reduce((s, a) => s + (a - mean) ** 2, 0) / accuracies.length;
    const std = Math.sqrt(variance);
    return Math.max(0, 1 - std * 2); // lower std = higher stability
  }

  // Phase 5: Health calculation
  private calculateHealthScore(
    accuracy: number,
    calibrationError: number,
    streak: number,
    avgConf: number,
    stability: number,
  ): number {
    // Composite: 40% accuracy + 20% calibration + 15% stability + 15% streak + 10% confidence quality
    const calScore = 1 - Math.min(1, calibrationError * 2);
    const streakScore = Math.min(1, streak / 5);
    const confQuality = 1 - Math.abs(avgConf - accuracy);
    return 0.40 * accuracy + 0.20 * calScore + 0.15 * stability + 0.15 * streakScore + 0.10 * confQuality;
  }

  private getHealthState(score: number): 'Excellent' | 'Good' | 'Stable' | 'Weak' | 'Critical' {
    if (score >= 0.75) return 'Excellent';
    if (score >= 0.60) return 'Good';
    if (score >= 0.45) return 'Stable';
    if (score >= 0.30) return 'Weak';
    return 'Critical';
  }

  getLastReport(): EvaluationReport | null {
    return this.lastReport;
  }
}

export const engineEvaluation = new EngineEvaluationService();
