// =============================================================================
// Explainable AI — TREND-FIRST Explanations
// =============================================================================
// Every final prediction must explain:
//   - Why this color? (trend-driven reasoning)
//   - Why this engine? (trend alignment)
//   - Why these weights? (trend-first dynamic weighting)
//   - Why confidence is this value? (trend strength + calibration)
//   - What is the current trend? (real-time trend analysis)
// =============================================================================

import type { CombinedPrediction, MetaLearnerAnalysis, Color } from '../types';
import { metaLearner } from '../meta-learner';
import type { TrendAnalysis } from '../trend-analyzer';

export interface PredictionExplanation {
  finalColor: Color;
  confidence: number;
  colorReason: string;
  engineReason: string;
  weightReason: string;
  confidenceReason: string;
  contextReason: string;
  trendReason: string;
  fullExplanation: string;
  trend: TrendAnalysis | null;
}

class ExplainableAI {
  /**
   * Generate a full TREND-FIRST explanation for a prediction.
   */
  explain(params: {
    finalColor: Color;
    confidence: number;
    combined: CombinedPrediction;
    inverted: boolean;
    sxDecision: string;
    calibratedConfidence: number;
    calibrationReason: string;
  }): PredictionExplanation {
    const { finalColor, combined, inverted, sxDecision, calibratedConfidence, calibrationReason } = params;

    // Get trend analysis
    const trend = metaLearner.getLastTrendAnalysis();

    // --- TREND REASON (primary) ---
    let trendReason = 'No trend data available';
    if (trend) {
      const parts: string[] = [];
      parts.push(`Trend: ${trend.type.replace('_', ' ')}`);
      parts.push(`Strength: ${trend.strengthLabel} (${(trend.strength * 100).toFixed(0)}%)`);
      parts.push(`Direction: ${trend.direction}`);
      parts.push(`Momentum: ${trend.momentum} (${trend.momentumValue.toFixed(2)})`);
      if (trend.streak.length >= 2) parts.push(`Streak: ${trend.streak.length}× ${trend.streak.color?.toUpperCase()}`);
      if (trend.isChanging) parts.push('⚠ TREND CHANGING');
      parts.push(`Trend Prediction: ${trend.trendPrediction.toUpperCase()}`);
      trendReason = parts.join(' | ');
    }

    // --- Why this color? ---
    const winnerScore = finalColor === 'low' ? combined.lowScore : combined.highScore;
    const loserScore = finalColor === 'low' ? combined.highScore : combined.lowScore;
    const margin = winnerScore - loserScore;
    let colorReason = `LOW_SCORE=${combined.lowScore.toFixed(3)} vs HIGH_SCORE=${combined.highScore.toFixed(3)} → ${finalColor.toUpperCase()} wins by ${margin.toFixed(3)}`;
    if (trend) {
      const aligns = finalColor === trend.trendPrediction;
      colorReason += aligns
        ? ` (ALIGNS with ${trend.type.replace('_', ' ')} trend)`
        : ` (DIVERGES from trend prediction ${trend.trendPrediction.toUpperCase()})`;
    }
    if (inverted) {
      colorReason += ` (INVERTED by Survivor X: ${sxDecision})`;
    }

    // --- Why this engine? ---
    const bestEngine = combined.metaLearnerAnalysis.bestEngine;
    const bestPerf = combined.metaLearnerAnalysis.recentPerformance[bestEngine] ?? 0;
    let engineReason = `Meta Learner trusted ${bestEngine} (${(bestPerf * 100).toFixed(0)}% recent accuracy)`;
    if (trend && bestEngine) {
      const bestOutput = combined.engineOutputs.find(eo => eo.engineId === bestEngine);
      if (bestOutput) {
        const aligns = bestOutput.color === trend.trendPrediction;
        engineReason += aligns
          ? ` — aligns with trend (${trend.type.replace('_', ' ')})`
          : ` — diverges from trend (contrarian)`;
      }
    }

    // --- Why these weights? ---
    const weights = combined.engineWeights;
    const weightEntries = Object.entries(weights)
      .filter(([, w]) => w != null)
      .sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0))
      .map(([id, w]) => `${id}=${((w ?? 0) * 100).toFixed(0)}%`)
      .join(', ');
    let weightReason = `Weights: ${weightEntries}`;
    if (trend) {
      weightReason += ` (TREND-FIRST: 40% trend alignment + 25% recent + 15% momentum + 10% context + 5% F1 + 5% streak)`;
    }

    // --- Why this confidence? ---
    let confidenceReason = `Original ${(combined.confidence * 100).toFixed(0)}% → Calibrated ${(calibratedConfidence * 100).toFixed(0)}%. ${calibrationReason}`;
    if (trend) {
      confidenceReason += ` | Trend strength: ${(trend.strength * 100).toFixed(0)}% (${trend.strengthLabel})`;
      if (trend.isChanging) confidenceReason += ' | ⚠ Trend changing → confidence reduced';
    }

    // --- Context ---
    const ctx = combined.metaLearnerAnalysis.context;
    const contextParts: string[] = [];
    if (ctx.entropy > 0.95) contextParts.push('Entropy High (random)');
    else if (ctx.entropy < 0.7) contextParts.push('Entropy Low (patterned)');
    if (ctx.streakLength >= 4) contextParts.push(`Streak ${ctx.streakColor}×${ctx.streakLength}`);
    if (Math.max(ctx.gapLow, ctx.gapHigh) >= 4) contextParts.push('Gap Recovery');
    if (ctx.recentWinRate > 0.6) contextParts.push('LOW Trend');
    else if (ctx.recentWinRate < 0.4) contextParts.push('HIGH Trend');
    // Recent windows
    if (trend) {
      contextParts.push(`L10: L${trend.windows.last10.lowCount}/H${trend.windows.last10.highCount}`);
      contextParts.push(`L20: L${trend.windows.last20.lowCount}/H${trend.windows.last20.highCount}`);
    }
    const contextReason = contextParts.length > 0 ? contextParts.join(', ') : 'Normal context';

    // --- Full explanation (trend-first) ---
    const engineOutputs = combined.engineOutputs.map(eo =>
      `${eo.engineId}=${eo.color.toUpperCase()}(${(eo.confidence * 100).toFixed(0)}%)`
    ).join(' | ');

    const fullExplanation = [
      `Final: ${finalColor.toUpperCase()} (${(calibratedConfidence * 100).toFixed(0)}%)`,
      trend ? `TREND: ${trend.type.replace('_', ' ')} (${trend.strengthLabel})` : 'No trend',
      `Engines: ${engineOutputs}`,
      `Weights: ${weightEntries}`,
      engineReason,
      `Context: ${contextReason}`,
      confidenceReason,
    ].join(' · ');

    return {
      finalColor,
      confidence: calibratedConfidence,
      colorReason,
      engineReason,
      weightReason,
      confidenceReason,
      contextReason,
      trendReason,
      fullExplanation,
      trend,
    };
  }
}

export const explainableAI = new ExplainableAI();
