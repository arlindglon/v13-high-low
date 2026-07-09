// =============================================================================
// Confidence Gate — TREND-FIRST BET / BET_MEDIUM / WAIT / SKIP
// =============================================================================
// TREND-FIRST POLICY:
//   Confidence is NOT just a number — it must reflect the CURRENT TREND.
//
//   If trend is VERY_STRONG and prediction aligns → lower BET threshold (80%)
//   If trend is WEAK or CHANGING → raise BET threshold (90%)
//   If trend is MIXED → strict thresholds (85%)
//
// This makes the gate ADAPTIVE — it bets more aggressively when the trend
// is strong and aligned, and more conservatively when uncertain.
// =============================================================================

import type { BetAction, CombinedPrediction } from './types';
import { CONFIDENCE_THRESHOLDS, AGREEMENT_CONFIG } from './types';
import { metaLearner } from './meta-learner';

export class ConfidenceGate {
  /**
   * Apply the confidence gate to a combined prediction.
   *
   * TWO-LAYER GATE (fixes the 0%-accuracy BET_MEDIUM problem):
   *   Layer 1: ENGINE AGREEMENT — count engines predicting the winning color.
   *            If engines SPLIT (no majority), force SKIP. Never bet on noise.
   *   Layer 2: TREND-AWARE THRESHOLDS — adaptive confidence thresholds.
   *
   * DB audit proved: betting when engines disagree = systematic losses.
   * BET_MEDIUM @0.70 was 0% accurate (0/6). Now BET requires ≥2/3 agreement.
   */
  evaluate(combined: CombinedPrediction): {
    action: BetAction;
    label: string;
    color: string;
    trendAdjusted: boolean;
    originalThreshold: number;
    adjustedThreshold: number;
    agreement: number;
    agreementBlocked: boolean;
  } {
    // ===== Layer 1: ENGINE AGREEMENT =====
    // Count how many engines predict the winning (combined) color.
    const agreeing = combined.engineOutputs.filter(eo => eo.color === combined.prediction).length;
    const totalEngines = combined.engineOutputs.length || 1;
    const hasMajority = agreeing >= Math.max(2, Math.ceil(totalEngines / 2));
    const fullAgreement = agreeing === totalEngines && totalEngines >= 2;

    // If engines SPLIT (no majority on winning color) → never bet.
    // This is the single biggest fix: the old system bet on split engines → 0% accuracy.
    const agreementBlocked = !hasMajority;

    // ===== Layer 2: TREND-AWARE THRESHOLDS =====
    const trend = metaLearner.getLastTrendAnalysis();

    let betThreshold = CONFIDENCE_THRESHOLDS.BET;         // 0.78
    let betMedThreshold = CONFIDENCE_THRESHOLDS.BET_MEDIUM; // 0.68
    let waitThreshold = CONFIDENCE_THRESHOLDS.WAIT;       // 0.60

    let trendAdjusted = false;

    if (trend) {
      const aligns = combined.prediction === trend.trendPrediction;

      if (aligns && trend.strength >= 0.55 && !trend.isChanging && !agreementBlocked) {
        // Strong trend + alignment + engine agreement → lower thresholds (bet aggressively)
        betThreshold = 0.72;
        betMedThreshold = 0.64;
        waitThreshold = 0.56;
        trendAdjusted = true;
      } else if (!aligns || trend.isChanging || trend.strength < 0.25) {
        // Weak/changing trend or misalignment → raise thresholds (be conservative)
        betThreshold = 0.82;
        betMedThreshold = 0.72;
        waitThreshold = 0.62;
        trendAdjusted = true;
      }
    }

    // ===== Apply BOTH layers =====
    let action: BetAction;
    if (agreementBlocked) {
      // Engines split → never bet. Only WAIT or SKIP.
      action = combined.confidence >= waitThreshold ? 'WAIT' : 'SKIP';
    } else if (combined.confidence >= betThreshold) {
      action = 'BET';
    } else if (combined.confidence >= betMedThreshold) {
      // Need at least majority agreement for BET_MEDIUM (already checked above)
      action = 'BET_MEDIUM';
    } else if (combined.confidence >= waitThreshold) {
      action = 'WAIT';
    } else {
      action = 'SKIP';
    }

    // Full agreement can upgrade BET_MEDIUM → BET when confidence is close
    if (fullAgreement && action === 'BET_MEDIUM' && combined.confidence >= betThreshold - 0.04) {
      action = 'BET';
    }

    const agreeLabel = fullAgreement ? '3/3' : hasMajority ? `${agreeing}/${totalEngines}` : 'SPLIT';
    const labels: Record<BetAction, string> = {
      BET: `BET ${combined.prediction.toUpperCase()} (strong · ${agreeLabel})`,
      BET_MEDIUM: `BET ${combined.prediction.toUpperCase()} (medium · ${agreeLabel})`,
      WAIT: `WAIT — weak signal${agreementBlocked ? ' (engines split)' : ''}`,
      SKIP: `SKIP — no signal${agreementBlocked ? ' (engines split)' : ''}`,
    };
    const colors: Record<BetAction, string> = {
      BET: 'bg-emerald-100 text-emerald-700 border-emerald-300',
      BET_MEDIUM: 'bg-teal-100 text-teal-700 border-teal-300',
      WAIT: 'bg-amber-100 text-amber-700 border-amber-300',
      SKIP: 'bg-gray-100 text-gray-600 border-gray-300',
    };

    return {
      action,
      label: labels[action],
      color: colors[action],
      trendAdjusted,
      originalThreshold: CONFIDENCE_THRESHOLDS.BET,
      adjustedThreshold: betThreshold,
      agreement: agreeing,
      agreementBlocked,
    };
  }

  /** Get threshold config for UI display. */
  getThresholds() {
    return CONFIDENCE_THRESHOLDS;
  }
}

/** Singleton instance. */
export const confidenceGate = new ConfidenceGate();
