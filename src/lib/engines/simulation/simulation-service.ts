// =============================================================================
// Simulation & Backtesting Service — Phase 12
// =============================================================================
// Allows replay of historical spins and comparison of architectures.
// Metrics: Accuracy, Hit Rate, Confidence, Calibration, WAIT Rate, BET Rate, Stability
// =============================================================================

import { predictionAudit } from '../audit/prediction-audit-service';

export interface BacktestMetrics {
  totalSpins: number;
  evaluatedSpins: number;
  wins: number;
  misses: number;
  accuracy: number;
  hitRate: number;
  avgConfidence: number;
  calibrationError: number;
  waitRate: number;
  betRate: number;
  skipRate: number;
  stability: number;
  bestStreak: number;
  worstStreak: number;
}

export interface BacktestReport {
  timestamp: string;
  spinRange: { start: number; end: number };
  metrics: BacktestMetrics;
  engineMetrics: Record<string, BacktestMetrics>;
  comparison: {
    current: BacktestMetrics;
    note: string;
  } | null;
}

class SimulationService {
  /**
   * Run a backtest on historical audit records.
   * @param limit - Max number of records to analyze
   */
  async backtest(limit: number = 1000): Promise<BacktestReport> {
    const records = await predictionAudit.getEvaluated(limit);

    const overallMetrics = this.calculateMetrics(records, 'finalPrediction');
    const engineMetrics: Record<string, BacktestMetrics> = {};

    for (const engineId of ['roulette', 'xgboost', 'pattern']) {
      const predKey = `${engineId}Prediction`;
      engineMetrics[engineId] = this.calculateMetrics(records, predKey);
    }

    const spinIds = records.map(r => r.spinId).filter(s => s != null);
    const start = spinIds.length > 0 ? Math.min(...spinIds) : 0;
    const end = spinIds.length > 0 ? Math.max(...spinIds) : 0;

    return {
      timestamp: new Date().toISOString(),
      spinRange: { start, end },
      metrics: overallMetrics,
      engineMetrics,
      comparison: {
        current: overallMetrics,
        note: 'Comparison with old architecture would require storing old predictions separately',
      },
    };
  }

  private calculateMetrics(records: any[], predKey: string): BacktestMetrics {
    const evaluated = records.filter(r => r[predKey] != null && r.actualColor != null);
    const total = evaluated.length;
    let wins = 0;
    let misses = 0;
    let confSum = 0;
    let bestStreak = 0;
    let worstStreak = 0;
    let currentStreak = 0;
    let currentMissStreak = 0;
    let betCount = 0;
    let waitCount = 0;
    let skipCount = 0;
    const rollingAccuracies: number[] = [];

    for (const r of evaluated) {
      const predicted = r[predKey];
      const actual = r.actualColor;
      const isWin = predicted === actual;

      if (isWin) {
        wins++;
        currentStreak++;
        currentMissStreak = 0;
        bestStreak = Math.max(bestStreak, currentStreak);
      } else {
        misses++;
        currentMissStreak++;
        currentStreak = 0;
        worstStreak = Math.max(worstStreak, currentMissStreak);
      }

      // Confidence
      const confKey = predKey.replace('Prediction', 'Confidence');
      const conf = r[confKey] ?? r.combinedConfidence ?? 0.5;
      confSum += conf;

      // Gate decision
      const gate = r.gateDecision ?? 'UNKNOWN';
      if (gate === 'BET' || gate === 'BET_MEDIUM') betCount++;
      else if (gate === 'WAIT') waitCount++;
      else if (gate === 'SKIP') skipCount++;

      // Rolling accuracy (every 10 spins)
      if (rollingAccuracies.length === 0 || (evaluated.indexOf(r) + 1) % 10 === 0) {
        const recent = evaluated.slice(Math.max(0, evaluated.indexOf(r) - 9), evaluated.indexOf(r) + 1);
        rollingAccuracies.push(recent.filter(x => x[predKey] === x.actualColor).length / recent.length);
      }
    }

    const accuracy = total > 0 ? wins / total : 0;
    const avgConf = total > 0 ? confSum / total : 0;
    const calibrationError = Math.abs(avgConf - accuracy);
    const stability = this.calculateStability(rollingAccuracies);

    return {
      totalSpins: records.length,
      evaluatedSpins: total,
      wins,
      misses,
      accuracy,
      hitRate: accuracy,
      avgConfidence: avgConf,
      calibrationError,
      waitRate: total > 0 ? waitCount / total : 0,
      betRate: total > 0 ? betCount / total : 0,
      skipRate: total > 0 ? skipCount / total : 0,
      stability,
      bestStreak,
      worstStreak,
    };
  }

  private calculateStability(accuracies: number[]): number {
    if (accuracies.length < 2) return 0.5;
    const mean = accuracies.reduce((a, b) => a + b, 0) / accuracies.length;
    const variance = accuracies.reduce((s, a) => s + (a - mean) ** 2, 0) / accuracies.length;
    return Math.max(0, 1 - Math.sqrt(variance) * 2);
  }
}

export const simulationService = new SimulationService();
