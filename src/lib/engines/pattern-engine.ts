// =============================================================================
// Pattern Engine — Pattern Detection & Prediction
// =============================================================================
// Detects and predicts based on structural patterns in the color sequence:
//   - Cycles (2, 3, 4, 5-spin)
//   - Mirror patterns
//   - Repeating blocks
//   - Alternating (R-B-R-B)
//   - Harmonic patterns
//   - Streak patterns
// =============================================================================

import type { IEngine, EngineOutput, EngineStats, Color } from './types';
import { getColor } from '../roulette/types';

const LOW_NUMBERS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18];

interface PatternMatch {
  name: string;
  color: Color;
  confidence: number;
  explanation: string;
}

export class PatternEngine implements IEngine {
  readonly id = 'pattern';
  readonly name = 'Pattern AI';
  readonly description = 'Structural pattern detection: cycles, mirrors, repeating blocks, alternating, harmonics';

  // Stats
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
  // Pattern hit/miss tracking (for learning which patterns are most reliable)
  private patternStats: Map<string, { hits: number; misses: number }> = new Map();

  predict(spins: number[]): EngineOutput | null {
    if (spins.length < 5) return null;

    const colors: Color[] = spins
      .map(s => getColor(s))
      .filter(c => c !== 'green') as Color[];

    if (colors.length < 4) return null;

    const matches: PatternMatch[] = [];

    // 1. Cycle detection (2, 3, 4, 5-spin)
    for (const cycleLen of [2, 3, 4, 5]) {
      const cycle = this.detectCycle(colors, cycleLen);
      if (cycle) matches.push(cycle);
    }

    // 2. Alternating pattern (R-B-R-B)
    const alt = this.detectAlternating(colors);
    if (alt) matches.push(alt);

    // 3. Mirror pattern (first half mirrors second half)
    const mirror = this.detectMirror(colors);
    if (mirror) matches.push(mirror);

    // 4. Repeating block
    const block = this.detectRepeatingBlock(colors);
    if (block) matches.push(block);

    // 5. Streak follow/break
    const streakPat = this.detectStreakPattern(colors);
    if (streakPat) matches.push(streakPat);

    // 6. Harmonic (every Nth spin same color)
    const harmonic = this.detectHarmonic(colors);
    if (harmonic) matches.push(harmonic);

    if (matches.length === 0) {
      // No pattern detected — use simple frequency fallback
      const last5 = colors.slice(-5);
      const lowCount = last5.filter(c => c === 'low').length;
      const color: Color = lowCount >= 3 ? 'low' : 'high';
      return {
        engineId: this.id,
        engineName: this.name,
        color,
        confidence: 0.5,
        explanation: 'Pattern Engine: No strong pattern detected — frequency fallback',
        matchedPattern: 'none (frequency fallback)',
        timestamp: new Date().toISOString(),
      };
    }

    // Pick the best pattern (highest confidence × pattern reliability)
    const best = matches.reduce((best, m) => {
      const stats = this.patternStats.get(m.name);
      const reliability = stats && (stats.hits + stats.misses) >= 3
        ? stats.hits / (stats.hits + stats.misses)
        : 0.5;
      const score = m.confidence * reliability;
      const bestStats = this.patternStats.get(best.name);
      const bestReliability = bestStats && (bestStats.hits + bestStats.misses) >= 3
        ? bestStats.hits / (bestStats.hits + bestStats.misses)
        : 0.5;
      const bestScore = best.confidence * bestReliability;
      return score > bestScore ? m : best;
    });

    return {
      engineId: this.id,
      engineName: this.name,
      color: best.color,
      confidence: best.confidence,
      explanation: best.explanation,
      matchedPattern: best.name,
      timestamp: new Date().toISOString(),
    };
  }

  // ===== Pattern Detection Methods =====

  private detectCycle(colors: Color[], len: number): PatternMatch | null {
    if (colors.length < len * 2) return null;
    const recent = colors.slice(-len);
    const prev = colors.slice(-len * 2, -len);
    // Check if recent === prev (repeating cycle)
    const isRepeating = recent.every((c, i) => c === prev[i]);
    if (isRepeating) {
      // Predict the first color of the cycle repeats
      const next: Color = recent[0];
      return {
        name: `cycle-${len}`,
        color: next,
        confidence: 0.65 + len * 0.02,
        explanation: `Pattern: ${len}-spin cycle repeating (${recent.join('-')} → ${next.toUpperCase()})`,
      };
    }
    return null;
  }

  private detectAlternating(colors: Color[]): PatternMatch | null {
    if (colors.length < 6) return null;
    const last6 = colors.slice(-6);
    let alternating = true;
    for (let i = 1; i < last6.length; i++) {
      if (last6[i] === last6[i - 1]) { alternating = false; break; }
    }
    if (!alternating) return null;
    const next: Color = last6[last6.length - 1] === 'low' ? 'high' : 'low';
    return {
      name: 'alternating',
      color: next,
      confidence: 0.72,
      explanation: `Pattern: Alternating (L-H-L-H) → ${next.toUpperCase()}`,
    };
  }

  private detectMirror(colors: Color[]): PatternMatch | null {
    if (colors.length < 8) return null;
    const half = Math.floor(colors.length / 2);
    const firstHalf = colors.slice(-half * 2, -half);
    const secondHalf = colors.slice(-half);
    // Mirror = second half is reverse of first half
    const isMirror = secondHalf.every((c, i) => c === firstHalf[firstHalf.length - 1 - i]);
    if (!isMirror) return null;
    // Predict the next color follows the mirror pattern
    const next: Color = firstHalf[firstHalf.length - 1] === 'low' ? 'high' : 'low';
    return {
      name: 'mirror',
      color: next,
      confidence: 0.68,
      explanation: `Pattern: Mirror detected → ${next.toUpperCase()}`,
    };
  }

  private detectRepeatingBlock(colors: Color[]): PatternMatch | null {
    if (colors.length < 6) return null;
    // Try block sizes 2-4
    for (const blockSize of [2, 3, 4]) {
      if (colors.length < blockSize * 3) continue;
      const block1 = colors.slice(-blockSize * 2, -blockSize);
      const block2 = colors.slice(-blockSize);
      const isRepeating = block1.every((c, i) => c === block2[i]);
      if (isRepeating) {
        const next: Color = block2[0];
        return {
          name: `repeating-block-${blockSize}`,
          color: next,
          confidence: 0.66,
          explanation: `Pattern: Repeating ${blockSize}-block (${block2.join('-')} → ${next.toUpperCase()})`,
        };
      }
    }
    return null;
  }

  private detectStreakPattern(colors: Color[]): PatternMatch | null {
    if (colors.length < 4) return null;
    const last = colors[colors.length - 1];
    let run = 1;
    for (let i = colors.length - 2; i >= 0; i--) {
      if (colors[i] === last) run++;
      else break;
    }
    if (run < 3) return null;
    // TREND-FOLLOW: always follow the streak. Real roulette is memoryless, so the
    // old mean-reversion reversal at run>=5 caused ~50% misses. Longer run = higher confidence.
    return {
      name: 'streak-follow',
      color: last,
      confidence: Math.min(0.82, 0.58 + run * 0.04),
      explanation: `Pattern: Streak follow (${run}× ${last.toUpperCase()})`,
    };
  }

  private detectHarmonic(colors: Color[]): PatternMatch | null {
    if (colors.length < 10) return null;
    // Check if every Nth spin (N=2,3,4) is the same color
    for (const n of [2, 3, 4]) {
      if (colors.length < n * 3) continue;
      const sampled: Color[] = [];
      for (let i = colors.length - 1; i >= 0 && sampled.length < 3; i -= n) {
        sampled.unshift(colors[i]);
      }
      if (sampled.length === 3 && sampled.every(c => c === sampled[0])) {
        // Predict the next Nth spin is the same color
        const next: Color = sampled[0];
        return {
          name: `harmonic-${n}`,
          color: next,
          confidence: 0.62,
          explanation: `Pattern: Harmonic every ${n} spins → ${next.toUpperCase()}`,
        };
      }
    }
    return null;
  }

  // ===== Learning =====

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
    this.recentResults.push(wasCorrect);
    if (this.recentResults.length > 100) this.recentResults.shift();
    this.emaAccuracy = this.emaAccuracy * (1 - 0.1) + (wasCorrect ? 1 : 0) * 0.1;
  }

  /** Record which pattern was used (for reliability tracking). */
  recordPatternOutcome(patternName: string, wasCorrect: boolean): void {
    let stats = this.patternStats.get(patternName);
    if (!stats) {
      stats = { hits: 0, misses: 0 };
      this.patternStats.set(patternName, stats);
    }
    if (wasCorrect) stats.hits++;
    else stats.misses++;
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

  /** Get pattern reliability stats (for debugging/UI). */
  getPatternReliability(): Record<string, { hits: number; misses: number; rate: number }> {
    const result: Record<string, { hits: number; misses: number; rate: number }> = {};
    for (const [name, stats] of this.patternStats) {
      const total = stats.hits + stats.misses;
      result[name] = {
        hits: stats.hits,
        misses: stats.misses,
        rate: total > 0 ? stats.hits / total : 0,
      };
    }
    return result;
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
    this.patternStats.clear();
  }
}
