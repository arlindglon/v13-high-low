// =============================================================================
// Error Analyzer — Phase 3
// =============================================================================
// When a prediction fails, generates an explanation of WHY it failed + recommendations.
// =============================================================================

import type { EngineEvaluation } from '../evaluation/engine-evaluation-service';

export interface ErrorAnalysis {
  spinId: number;
  finalPrediction: string;
  actualColor: string;
  isWin: boolean;
  reasons: string[];
  recommendations: string[];
  engineBreakdown: {
    engineId: string;
    predicted: string;
    correct: boolean;
    confidence: number;
    weight: number;
    contribution: string; // "helped" | "hurt" | "neutral"
  }[];
  contextFactors: string[];
  summary: string;
}

class ErrorAnalyzer {
  /**
   * Analyze a failed prediction and generate an explanation.
   */
  analyzeFailure(params: {
    spinId: number;
    finalPrediction: string;
    actualColor: string;
    engineOutputs: { engineId: string; color: string; confidence: number; weight: number }[];
    engineWeights: Record<string, number>;
    combinedConfidence: number;
    contextEntropy: number;
    contextStreak: number;
    contextGap: number;
    engineStats?: EngineEvaluation[];
  }): ErrorAnalysis {
    const reasons: string[] = [];
    const recommendations: string[] = [];
    const contextFactors: string[] = [];

    const { engineOutputs, combinedConfidence, contextEntropy, contextStreak, contextGap, engineStats } = params;

    // Analyze each engine's contribution
    const breakdown = engineOutputs.map(eo => {
      const correct = eo.color === params.actualColor;
      let contribution: string;
      if (correct && eo.weight > 0.3) contribution = 'helped';
      else if (!correct && eo.weight > 0.3) contribution = 'hurt';
      else contribution = 'neutral';
      return {
        engineId: eo.engineId,
        predicted: eo.color,
        correct,
        confidence: eo.confidence,
        weight: eo.weight,
        contribution,
      };
    });

    // --- Reasons ---
    // 1. Which engine hurt the most?
    const hurting = breakdown.filter(b => b.contribution === 'hurt');
    const helping = breakdown.filter(b => b.contribution === 'helped');
    if (hurting.length > 0) {
      const worst = hurting.sort((a, b) => b.weight - a.weight)[0];
      reasons.push(`${worst.engineId} weight was too high (${(worst.weight * 100).toFixed(0)}%) — predicted ${worst.predicted} but actual was ${params.actualColor}`);
    }
    if (helping.length > 0) {
      const best = helping[0];
      reasons.push(`${best.engineId} predicted correctly (${best.predicted}) but was outweighed`);
    }

    // 2. Overconfidence
    if (combinedConfidence > 0.75 && !params.isWin) {
      reasons.push(`Overconfidence detected — combined confidence was ${(combinedConfidence * 100).toFixed(0)}% but prediction failed`);
    }

    // 3. High entropy (random wheel)
    if (contextEntropy > 0.95) {
      reasons.push('High entropy detected — wheel appears random, predictions less reliable');
      contextFactors.push('High Entropy');
    }

    // 4. Long streak
    if (contextStreak >= 5) {
      reasons.push(`Long streak detected (${contextStreak}× same color) — streak break was not anticipated`);
      contextFactors.push(`Long Streak (${contextStreak})`);
    }

    // 5. Large gap
    if (contextGap >= 5) {
      reasons.push(`Large gap detected (gap=${contextGap}) — due-dozen logic may have been wrong`);
      contextFactors.push(`Gap Recovery (gap=${contextGap})`);
    }

    // 6. All engines agreed but wrong (herd failure)
    if (engineOutputs.length > 1 && engineOutputs.every(eo => eo.color === params.finalPrediction)) {
      reasons.push('All engines agreed but were all wrong — systemic blind spot');
    }

    // --- Recommendations ---
    if (hurting.length > 0 && helping.length > 0) {
      const worst = hurting.sort((a, b) => b.weight - a.weight)[0];
      const best = helping[0];
      const adjustment = Math.min(0.08, worst.weight * 0.15);
      recommendations.push(`Reduce ${worst.engineId} weight by ${(adjustment * 100).toFixed(0)}%`);
      recommendations.push(`Increase ${best.engineId} weight by ${(adjustment * 100).toFixed(0)}%`);
    }
    if (combinedConfidence > 0.75) {
      recommendations.push('Apply confidence calibration — reduce effective confidence when recent accuracy is low');
    }
    if (contextEntropy > 0.95) {
      recommendations.push('In high-entropy contexts, increase WAIT/SKIP threshold to avoid betting on noise');
    }

    // 7. Engine health-based recommendations
    if (engineStats) {
      for (const stat of engineStats) {
        if (stat.healthState === 'Critical' || stat.healthState === 'Weak') {
          recommendations.push(`${stat.engineId} is ${stat.healthState} (accuracy ${(stat.accuracy * 100).toFixed(0)}%) — consider retraining`);
        }
      }
    }

    const summary = reasons.length > 0
      ? `Prediction failed: ${reasons[0]}`
      : 'Prediction failed — no specific cause identified';

    return {
      spinId: params.spinId,
      finalPrediction: params.finalPrediction,
      actualColor: params.actualColor,
      isWin: false,
      reasons,
      recommendations,
      engineBreakdown: breakdown,
      contextFactors,
      summary,
    };
  }

  /**
   * Analyze a WIN to understand what went right (for positive feedback).
   */
  analyzeWin(params: {
    spinId: number;
    finalPrediction: string;
    actualColor: string;
    engineOutputs: { engineId: string; color: string; confidence: number; weight: number }[];
    combinedConfidence: number;
    contextEntropy: number;
  }): ErrorAnalysis {
    const reasons: string[] = [];
    const breakdown = params.engineOutputs.map(eo => {
      const correct = eo.color === params.actualColor;
      return {
        engineId: eo.engineId,
        predicted: eo.color,
        correct,
        confidence: eo.confidence,
        weight: eo.weight,
        contribution: correct ? 'helped' : 'neutral',
      };
    });

    const helping = breakdown.filter(b => b.contribution === 'helped');
    if (helping.length > 0) {
      const best = helping.sort((a, b) => b.weight - a.weight)[0];
      reasons.push(`${best.engineId} led the correct prediction (weight ${(best.weight * 100).toFixed(0)}%, conf ${(best.confidence * 100).toFixed(0)}%)`);
    }
    if (params.combinedConfidence > 0.75) {
      reasons.push(`High confidence (${(params.combinedConfidence * 100).toFixed(0)}%) was justified — prediction was correct`);
    }

    return {
      spinId: params.spinId,
      finalPrediction: params.finalPrediction,
      actualColor: params.actualColor,
      isWin: true,
      reasons,
      recommendations: [],
      engineBreakdown: breakdown,
      contextFactors: [],
      summary: reasons.length > 0 ? `Win: ${reasons[0]}` : 'Prediction correct',
    };
  }
}

export const errorAnalyzer = new ErrorAnalyzer();
