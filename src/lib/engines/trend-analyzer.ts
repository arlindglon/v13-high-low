// =============================================================================
// Trend Analyzer — Real-Time Trend Detection Engine
// =============================================================================
// Core principle: TREND > HISTORY
//
// This module analyzes the CURRENT trend (not historical patterns) to determine:
//   1. What trend is active right now? (LOW-dominant, HIGH-dominant, alternating, mixed)
//   2. How strong is the current trend?
//   3. Is the trend changing?
//   4. What's the momentum?
//   5. What direction is the trend moving?
//
// Primary question: "What is happening RIGHT NOW?"
// NOT: "What happened a long time ago?"
// =============================================================================

import type { Color } from '../roulette/types';
import { getColor } from '../roulette/types';

const LOW_NUMBERS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18];

export type TrendType =
  | 'LOW_DOMINANT'      // LOW is winning more
  | 'HIGH_DOMINANT'    // HIGH is winning more
  | 'ALTERNATING'       // L-H-L-H pattern
  | 'STREAK_LOW'        // Consecutive LOWs
  | 'STREAK_HIGH'      // Consecutive HIGHs
  | 'TRANSITIONING'     // Trend is changing
  | 'MIXED'             // No clear trend
  ;

export type TrendStrength = 'VERY_STRONG' | 'STRONG' | 'MODERATE' | 'WEAK' | 'NONE';
export type TrendDirection = 'RISING' | 'FALLING' | 'STABLE' | 'REVERSING';
export type MomentumState = 'ACCELERATING' | 'DECELERATING' | 'STABLE' | 'REVERSING';

export interface TrendAnalysis {
  /** Current trend type */
  type: TrendType;
  /** How strong is the trend (0-1) */
  strength: number;
  /** Strength category */
  strengthLabel: TrendStrength;
  /** Direction of the trend */
  direction: TrendDirection;
  /** Momentum state */
  momentum: MomentumState;
  /** Momentum value (-1 to 1, positive = LOW momentum, negative = HIGH momentum) */
  momentumValue: number;
  /** Is the trend changing? */
  isChanging: boolean;
  /** Confidence boost from trend (0-1) */
  trendConfidence: number;
  /** Predicted next color based on trend alone */
  trendPrediction: Color;
  /** Recent window analysis */
  windows: {
    last10: { lowCount: number; highCount: number; dominant: Color | null; rate: number };
    last20: { lowCount: number; highCount: number; dominant: Color | null; rate: number };
    last30: { lowCount: number; highCount: number; dominant: Color | null; rate: number };
    last50: { lowCount: number; highCount: number; dominant: Color | null; rate: number };
  };
  /** Recent changes (last 5 vs previous 5) */
  recentChange: {
    previousRate: number;   // LOW rate in spins 6-10 ago
    currentRate: number;    // LOW rate in last 5
    delta: number;          // currentRate - previousRate
  };
  /** Streak info */
  streak: { color: Color | null; length: number };
  /** Human-readable summary */
  summary: string;
  /** Weight multiplier for trend-based prediction (0.5-1.5) */
  weightMultiplier: number;
}

class TrendAnalyzer {
  /**
   * Analyze the current trend from spin history.
   * Focused on RECENT data (last 50 spins max), not full history.
   */
  analyze(spins: number[]): TrendAnalysis | null {
    if (spins.length < 5) return null;

    // Convert to colors (exclude green for trend analysis)
    const colors: Color[] = spins
      .map(s => getColor(s))
      .filter(c => c !== 'green') as Color[];

    if (colors.length < 5) return null;

    // ===== Window Analysis =====
    const last10 = colors.slice(-10);
    const last20 = colors.slice(-20);
    const last30 = colors.slice(-30);
    const last50 = colors.slice(-50);

    const analyzeWindow = (window: Color[]) => {
      const lowCount = window.filter(c => c === 'low').length;
      const highCount = window.length - lowCount;
      const dominant: Color | null = lowCount > highCount ? 'low' : highCount > lowCount ? 'high' : null;
      const rate = window.length > 0 ? lowCount / window.length : 0.5;
      return { lowCount, highCount, dominant, rate };
    };

    const w10 = analyzeWindow(last10);
    const w20 = analyzeWindow(last20);
    const w30 = analyzeWindow(last30);
    const w50 = analyzeWindow(last50);

    // ===== Recent Change (last 5 vs previous 5) =====
    const last5 = colors.slice(-5);
    const prev5 = colors.slice(-10, -5);
    const currentRate = last5.length > 0 ? last5.filter(c => c === 'low').length / last5.length : 0.5;
    const previousRate = prev5.length > 0 ? prev5.filter(c => c === 'low').length / prev5.length : 0.5;
    const delta = currentRate - previousRate;

    // ===== Streak Detection =====
    let streakColor: Color | null = null;
    let streakLength = 0;
    if (colors.length > 0) {
      streakColor = colors[colors.length - 1];
      streakLength = 1;
      for (let i = colors.length - 2; i >= 0; i--) {
        if (colors[i] === streakColor) streakLength++;
        else break;
      }
    }

    // ===== Trend Type Detection =====
    let type: TrendType = 'MIXED';

    // Check streak first (strongest signal)
    if (streakLength >= 3) {
      type = streakColor === 'low' ? 'STREAK_LOW' : 'STREAK_HIGH';
    }
    // Check alternating
    else if (this.isAlternating(colors.slice(-6))) {
      type = 'ALTERNATING';
    }
    // Check dominance (need at least 60% in last 20)
    else if (w20.rate >= 0.60) {
      type = 'LOW_DOMINANT';
    } else if (w20.rate <= 0.40) {
      type = 'HIGH_DOMINANT';
    }
    // Check transitioning (rate changing fast)
    else if (Math.abs(delta) >= 0.25) {
      type = 'TRANSITIONING';
    }

    // ===== Trend Strength =====
    let strength = 0;
    // Base: deviation from 50/50 in last 20
    const deviation = Math.abs(w20.rate - 0.5);
    strength = deviation * 2; // 0-1

    // Boost for streak
    if (type === 'STREAK_LOW' || type === 'STREAK_HIGH') {
      strength = Math.min(1, strength + streakLength * 0.08);
    }
    // Boost for alternating
    if (type === 'ALTERNATING') {
      strength = Math.min(1, 0.65 + deviation * 0.3);
    }
    // Boost for strong dominance
    if (type === 'LOW_DOMINANT' || type === 'HIGH_DOMINANT') {
      if (w10.rate >= 0.70 || w10.rate <= 0.30) {
        strength = Math.min(1, strength + 0.15);
      }
    }
    // Penalize for transitioning (uncertainty)
    if (type === 'TRANSITIONING') {
      strength *= 0.6;
    }

    const strengthLabel: TrendStrength =
      strength >= 0.75 ? 'VERY_STRONG' :
      strength >= 0.55 ? 'STRONG' :
      strength >= 0.35 ? 'MODERATE' :
      strength >= 0.15 ? 'WEAK' : 'NONE';

    // ===== Trend Direction =====
    let direction: TrendDirection = 'STABLE';
    if (delta > 0.15) direction = 'RISING';      // LOW increasing
    else if (delta < -0.15) direction = 'FALLING'; // LOW decreasing (HIGH rising)
    else if (Math.abs(delta) >= 0.25) direction = 'REVERSING';

    // ===== Momentum =====
    // Momentum = weighted recent rate vs older rate
    const recentWeight = w10.rate * 0.5 + w20.rate * 0.3 + w30.rate * 0.2;
    const olderWeight = w50.rate;
    const momentumValue = recentWeight - olderWeight; // positive = LOW momentum, negative = HIGH momentum

    let momentum: MomentumState = 'STABLE';
    if (Math.abs(momentumValue) > 0.15 && Math.abs(delta) > 0.15) {
      momentum = Math.sign(momentumValue) === Math.sign(delta) ? 'ACCELERATING' : 'REVERSING';
    } else if (Math.abs(momentumValue) > 0.08) {
      momentum = Math.abs(delta) < 0.08 ? 'DECELERATING' : 'ACCELERATING';
    }

    // ===== Is Trend Changing? =====
    const isChanging =
      type === 'TRANSITIONING' ||
      momentum === 'REVERSING' ||
      (Math.abs(delta) >= 0.25) ||
      (streakLength === 1 && type !== 'MIXED' && strength < 0.3);

    // ===== Trend-Based Prediction =====
    let trendPrediction: Color = 'low';
    switch (type) {
      case 'STREAK_LOW':
        // TREND-FOLLOW: real roulette is memoryless, so always follow the streak.
        // Previous logic reversed at streak>=5 (mean-reversion) which missed ~50%.
        trendPrediction = 'low';
        break;
      case 'STREAK_HIGH':
        trendPrediction = 'high';
        break;
      case 'LOW_DOMINANT':
        trendPrediction = direction === 'FALLING' ? 'high' : 'low'; // follow unless falling
        break;
      case 'HIGH_DOMINANT':
        trendPrediction = direction === 'RISING' ? 'low' : 'high';
        break;
      case 'ALTERNATING':
        trendPrediction = colors[colors.length - 1] === 'low' ? 'high' : 'low';
        break;
      case 'TRANSITIONING':
        // Bet on the new direction
        trendPrediction = delta > 0 ? 'low' : 'high';
        break;
      case 'MIXED':
      default:
        // Weak signal — follow recent momentum
        trendPrediction = momentumValue > 0 ? 'low' : 'high';
        break;
    }

    // ===== Trend Confidence =====
    let trendConfidence = 0.5;
    trendConfidence = 0.5 + strength * 0.35; // 0.5 - 0.85
    if (isChanging) trendConfidence *= 0.7; // reduce confidence when changing
    if (type === 'MIXED') trendConfidence = 0.5; // neutral for mixed
    trendConfidence = Math.max(0.4, Math.min(0.88, trendConfidence));

    // ===== Weight Multiplier (0.5 - 1.5) =====
    // Strong trends get higher multiplier, weak/changing trends get lower
    let weightMultiplier = 1.0;
    if (strength >= 0.75) weightMultiplier = 1.5;
    else if (strength >= 0.55) weightMultiplier = 1.3;
    else if (strength >= 0.35) weightMultiplier = 1.1;
    else if (strength >= 0.15) weightMultiplier = 0.9;
    else weightMultiplier = 0.7;
    if (isChanging) weightMultiplier *= 0.8; // reduce when changing

    // ===== Summary =====
    const summary = this.generateSummary(type, strengthLabel, direction, momentum, streakColor, streakLength, isChanging);

    return {
      type,
      strength,
      strengthLabel,
      direction,
      momentum,
      momentumValue,
      isChanging,
      trendConfidence,
      trendPrediction,
      windows: { last10: w10, last20: w20, last30: w30, last50: w50 },
      recentChange: { previousRate, currentRate, delta },
      streak: { color: streakColor, length: streakLength },
      summary,
      weightMultiplier,
    };
  }

  private isAlternating(colors: Color[]): boolean {
    if (colors.length < 4) return false;
    for (let i = 1; i < colors.length; i++) {
      if (colors[i] === colors[i - 1]) return false;
    }
    return true;
  }

  private generateSummary(
    type: TrendType,
    strength: TrendStrength,
    direction: TrendDirection,
    momentum: MomentumState,
    streakColor: Color | null,
    streakLength: number,
    isChanging: boolean,
  ): string {
    const parts: string[] = [];
    parts.push(`Trend: ${type.replace('_', ' ')}`);
    parts.push(`Strength: ${strength}`);
    if (streakLength >= 2) parts.push(`Streak: ${streakLength}× ${streakColor?.toUpperCase()}`);
    parts.push(`Direction: ${direction}`);
    parts.push(`Momentum: ${momentum}`);
    if (isChanging) parts.push('⚠ Trend CHANGING');
    return parts.join(' | ');
  }
}

/** Singleton instance. */
export const trendAnalyzer = new TrendAnalyzer();
