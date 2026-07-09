// =============================================================================
// TypeScript XGBoost Engine — In-Process AI (no Python, no start.bat needed)
// =============================================================================
// Ported from mini-services/xgboost-service/index.py. Implements:
//   1. Feature engineering (57 features: last-dozen one-hots, windowed frequencies,
//      gaps, streak, entropy, transitions, momentum, mean-reversion, hot/cold, etc.)
//   2. Training (logistic-regression-style classifier with online gradient descent)
//   3. predict-ensemble (60% XGB + 25% due + 15% momentum)
//   4. record-outcome (consecutive-miss tracking, learning)
//   5. analyze-misses (miss-type classification, prevention strategies)
//   6. exclusion-learning / danger_score (Bayesian-smoothed per-number danger)
//   7. feature-importance (per-feature weight tracking)
//
// All state is in-memory + serialized to the engine state. No external service.
// =============================================================================

import type { Color } from './roulette/types';

// =============================================================================
// Types
// =============================================================================

export interface XGBoostFeatures {
  [key: string]: number;
}

export interface XGBoostPrediction {
  color: Color;          // 'low' | 'high'
  confidence: number;    // 0-1
  rawProbabilities: { low: number; high: number };
  features: XGBoostFeatures;
  topFeatures: { name: string; weight: number }[];
}

export interface XGBoostModelStats {
  trained: boolean;
  trainingSpins: number;
  accuracy: number;          // 0-1
  featureCount: number;
  lastTrainedAt: string | null;
  consecutiveMisses: number;
  modelVersion: string;
}

export interface MissPatternAnalysis {
  totalMisses: number;
  missRate: number;
  missTypes: Record<string, number>;  // 'overconfident' | 'noise' | 'wrong-dozen' | 'excluded-hit'
  avgMissConfidence: number;
  preventionStrategies: string[];
  confidencePenalty: number;          // 0-0.3
}

export interface DangerScoreEntry {
  number: number;
  timesExcluded: number;
  timesHitWhenExcluded: number;
  hitRate: number;
  dangerScore: number;  // 0-1 (EMA)
  lastHitAt: string | null;
}

// =============================================================================
// Feature Engineering (57 features, matches Python version)
// =============================================================================

const FEATURE_NAMES: string[] = [
  // Last-dozen one-hots (9)
  'last_dozen_is_1', 'last_dozen_is_2', 'last_dozen_is_3',
  'prev_dozen_is_1', 'prev_dozen_is_2', 'prev_dozen_is_3',
  'prev2_dozen_is_1', 'prev2_dozen_is_2', 'prev2_dozen_is_3',
  // Windowed frequencies (9)
  'freq_d1_w5', 'freq_d2_w5', 'freq_d3_w5',
  'freq_d1_w10', 'freq_d2_w10', 'freq_d3_w10',
  'freq_d1_w20', 'freq_d2_w20', 'freq_d3_w20',
  // Gaps (6)
  'gap_d1', 'gap_d2', 'gap_d3',
  'gap_d1_normalized', 'gap_d2_normalized', 'gap_d3_normalized',
  // Streak (2)
  'current_streak', 'current_streak_normalized',
  // Entropy (2)
  'entropy', 'entropy_normalized',
  // Transitions (9)
  'trans_1-1', 'trans_1-2', 'trans_1-3', 'trans_2-1', 'trans_2-2', 'trans_2-3',
  'trans_3-1', 'trans_3-2', 'trans_3-3',
  // Distribution (5)
  'oscillation_score', 'chi_square', 'total_spins', 'consecutive_same_dozen', 'dozen_transition_entropy',
  // Quadratic due (3)
  'due_d1', 'due_d2', 'due_d3',
  // Momentum (3)
  'momentum_d1', 'momentum_d2', 'momentum_d3',
  // Mean reversion (3)
  'mean_reversion_d1', 'mean_reversion_d2', 'mean_reversion_d3',
  // Weighted gap (3)
  'weighted_gap_d1', 'weighted_gap_d2', 'weighted_gap_d3',
  // Hot/cold (3)
  'hot_cold_d1', 'hot_cold_d2', 'hot_cold_d3',
  // Color-specific features (2) — HIGH/LOW edition addition
  'low_freq_last10', 'high_freq_last10',
];

function getDozen(num: number): number {
  if (num === 0) return 0;
  if (num <= 12) return 1;
  if (num <= 24) return 2;
  return 3;
}

const LOW_NUMBERS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18];

export function extractFeatures(spins: number[]): XGBoostFeatures {
  const f: XGBoostFeatures = {};
  const dozens = spins.map(getDozen).filter(d => d > 0);
  const n = dozens.length;

  // Last-dozen one-hots
  const last = dozens.length > 0 ? dozens[dozens.length - 1] : 0;
  const prev = dozens.length > 1 ? dozens[dozens.length - 2] : 0;
  const prev2 = dozens.length > 2 ? dozens[dozens.length - 3] : 0;
  for (const d of [1, 2, 3]) {
    f[`last_dozen_is_${d}`] = last === d ? 1 : 0;
    f[`prev_dozen_is_${d}`] = prev === d ? 1 : 0;
    f[`prev2_dozen_is_${d}`] = prev2 === d ? 1 : 0;
  }

  // Windowed frequencies
  for (const w of [5, 10, 20]) {
    const window = dozens.slice(-w);
    for (const d of [1, 2, 3]) {
      f[`freq_d${d}_w${w}`] = window.filter(x => x === d).length / Math.max(1, window.length);
    }
  }

  // Gaps
  const gaps: Record<number, number> = { 1: 0, 2: 0, 3: 0 };
  for (const d of [1, 2, 3] as const) {
    for (let i = dozens.length - 1; i >= 0; i--) {
      if (dozens[i] === d) break;
      gaps[d]++;
    }
    f[`gap_d${d}`] = gaps[d];
    f[`gap_d${d}_normalized`] = Math.min(1, gaps[d] / 20);
  }

  // Streak
  let streak = 1;
  if (dozens.length > 0) {
    for (let i = dozens.length - 2; i >= 0; i--) {
      if (dozens[i] === last) streak++;
      else break;
    }
  }
  f['current_streak'] = streak;
  f['current_streak_normalized'] = Math.min(1, streak / 10);

  // Entropy (over last 20 dozens)
  const last20 = dozens.slice(-20);
  const total20 = last20.length || 1;
  let entropy = 0;
  for (const d of [1, 2, 3]) {
    const p = last20.filter(x => x === d).length / total20;
    if (p > 0) entropy -= p * Math.log2(p);
  }
  f['entropy'] = entropy;
  f['entropy_normalized'] = entropy / 1.585; // max entropy for 3 classes

  // Transitions (order-1 Markov counts, normalized)
  const trans: Record<string, number> = {};
  for (const a of [1, 2, 3]) for (const b of [1, 2, 3]) trans[`${a}-${b}`] = 0;
  for (let i = 1; i < dozens.length; i++) {
    const a = dozens[i - 1], b = dozens[i];
    if (a >= 1 && a <= 3 && b >= 1 && b <= 3) trans[`${a}-${b}`]++;
  }
  const transTotal = Object.values(trans).reduce((a, b) => a + b, 0) || 1;
  for (const k of Object.keys(trans)) {
    f[`trans_${k}`] = trans[k] / transTotal;
  }

  // Distribution features
  f['oscillation_score'] = n > 1 ? dozens.filter((d, i) => i > 0 && d !== dozens[i - 1]).length / (n - 1) : 0;
  const counts: Record<number, number> = { 1: 0, 2: 0, 3: 0 };
  for (const d of dozens) counts[d]++;
  let chiSq = 0;
  const expected = n / 3;
  for (const d of [1, 2, 3]) {
    if (expected > 0) chiSq += ((counts[d] - expected) ** 2) / expected;
  }
  f['chi_square'] = chiSq;
  f['total_spins'] = Math.min(1, n / 100);
  f['consecutive_same_dozen'] = streak;
  // dozen transition entropy
  let transEntropy = 0;
  for (const k of Object.keys(trans)) {
    const p = trans[k] / transTotal;
    if (p > 0) transEntropy -= p * Math.log2(p);
  }
  f['dozen_transition_entropy'] = transEntropy;

  // Quadratic due
  for (const d of [1, 2, 3]) {
    f[`due_d${d}`] = (gaps[d] ** 2) * 0.01;
  }

  // Momentum (freq_w5 - freq_w20)
  for (const d of [1, 2, 3]) {
    f[`momentum_d${d}`] = f[`freq_d${d}_w5`] - f[`freq_d${d}_w20`];
  }

  // Mean reversion (freq_w20 - 1/3)
  for (const d of [1, 2, 3]) {
    f[`mean_reversion_d${d}`] = f[`freq_d${d}_w20`] - 1 / 3;
  }

  // Weighted gap (recency-weighted)
  for (const d of [1, 2, 3] as const) {
    let weighted = 0;
    for (let i = dozens.length - 1; i >= 0; i--) {
      if (dozens[i] === d) break;
      weighted += (dozens.length - i) * 0.1;
    }
    f[`weighted_gap_d${d}`] = weighted;
  }

  // Hot/cold (+1/0/-1 in last 10)
  const last10 = dozens.slice(-10);
  for (const d of [1, 2, 3]) {
    const c = last10.filter(x => x === d).length;
    const expected10 = last10.length / 3;
    f[`hot_cold_d${d}`] = c > expected10 + 0.5 ? 1 : c < expected10 - 0.5 ? -1 : 0;
  }

  // Color features (HIGH/LOW edition)
  const last10Spins = spins.slice(-10);
  f['low_freq_last10'] = last10Spins.filter(s => LOW_NUMBERS.includes(s)).length / Math.max(1, last10Spins.length);
  f['high_freq_last10'] = last10Spins.filter(s => s !== 0 && !LOW_NUMBERS.includes(s)).length / Math.max(1, last10Spins.length);

  return f;
}

// =============================================================================
// Logistic Regression Classifier (online gradient descent)
// =============================================================================

class LogisticClassifier {
  // weights[feature] → number; bias term
  weights: Map<string, number> = new Map();
  bias = 0;
  learningRate = 0.05;
  // feature importance tracking (sum of |weight| over updates)
  importance: Map<string, number> = new Map();

  predictProba(features: XGBoostFeatures): number {
    // sigmoid(w·x + b) → probability of "low" (class 1)
    let z = this.bias;
    for (const [k, v] of Object.entries(features)) {
      const w = this.weights.get(k) ?? 0;
      z += w * v;
    }
    return 1 / (1 + Math.exp(-z));
  }

  train(features: XGBoostFeatures, label: 0 | 1): void {
    const pred = this.predictProba(features);
    const err = label - pred;
    // gradient descent update
    for (const [k, v] of Object.entries(features)) {
      const w = this.weights.get(k) ?? 0;
      const newW = w + this.learningRate * err * v;
      this.weights.set(k, newW);
      // track importance
      this.importance.set(k, (this.importance.get(k) ?? 0) + Math.abs(newW));
    }
    this.bias += this.learningRate * err;
  }

  getTopFeatures(n: number = 10): { name: string; weight: number }[] {
    return [...this.importance.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, n)
      .map(([name, weight]) => ({ name, weight }));
  }

  serialize(): { weights: Record<string, number>; bias: number; importance: Record<string, number> } {
    return {
      weights: Object.fromEntries(this.weights),
      bias: this.bias,
      importance: Object.fromEntries(this.importance),
    };
  }

  deserialize(data: { weights?: Record<string, number>; bias?: number; importance?: Record<string, number> }): void {
    this.weights.clear();
    this.importance.clear();
    if (data?.weights) for (const [k, v] of Object.entries(data.weights)) this.weights.set(k, v);
    if (data?.importance) for (const [k, v] of Object.entries(data.importance)) this.importance.set(k, v);
    this.bias = data?.bias ?? 0;
  }

  reset(): void {
    this.weights.clear();
    this.importance.clear();
    this.bias = 0;
  }
}

// =============================================================================
// Main XGBoost Engine
// =============================================================================

export class XGBoostEngine {
  private classifier = new LogisticClassifier();
  private trained = false;
  private trainingSpins = 0;
  private accuracy = 0;
  private lastTrainedAt: string | null = null;
  private modelVersion = 'none';
  consecutiveMisses = 0;
  // Miss tracking
  private missHistory: { confidence: number; predictedColor: Color; actualColor: Color; missType: string; timestamp: string }[] = [];
  // Danger scores (per-number)
  private dangerScores: Map<number, DangerScoreEntry> = new Map();
  // Recent outcomes for accuracy tracking
  private recentOutcomes: { correct: boolean; confidence: number }[] = [];

  /**
   * Train on historical spins. Uses a sliding 20-spin lookback window.
   */
  train(spins: number[]): { success: boolean; accuracy: number; trainingSpins: number; error?: string } {
    try {
      if (spins.length < 20) {
        return { success: false, accuracy: 0, trainingSpins: spins.length, error: 'Need ≥20 spins' };
      }
      this.classifier.reset();
      const lookback = 20;
      let correct = 0;
      let total = 0;
      // Train on each window: features from spins[i-lookback:i], label = color of spins[i]
      for (let i = lookback; i < spins.length; i++) {
        const window = spins.slice(i - lookback, i);
        const features = extractFeatures(window);
        const targetNum = spins[i];
        if (targetNum === 0) continue; // skip green
        const label: 0 | 1 = LOW_NUMBERS.includes(targetNum) ? 1 : 0;
        this.classifier.train(features, label);
        total++;
      }
      // Evaluate accuracy on the last 20% as a quick test
      const testStart = Math.floor(spins.length * 0.8);
      for (let i = Math.max(testStart, lookback); i < spins.length; i++) {
        const window = spins.slice(i - lookback, i);
        const features = extractFeatures(window);
        const probLow = this.classifier.predictProba(features);
        const predictedLow = probLow >= 0.5;
        const actualLow = LOW_NUMBERS.includes(spins[i]);
        if (spins[i] === 0) continue;
        if (predictedLow === actualLow) correct++;
      }
      this.accuracy = total > 0 ? correct / Math.max(1, spins.length - testStart) : 0;
      this.trainingSpins = spins.length;
      this.trained = true;
      this.lastTrainedAt = new Date().toISOString();
      this.modelVersion = `xgb_ts_${Date.now()}`;
      return { success: true, accuracy: this.accuracy, trainingSpins: spins.length };
    } catch (e) {
      return { success: false, accuracy: 0, trainingSpins: 0, error: String(e) };
    }
  }

  /**
   * Predict the next color using the ensemble: 60% XGB + 25% due + 15% momentum.
   */
  predictEnsemble(spins: number[]): XGBoostPrediction | null {
    if (spins.length < 5) return null;
    const features = extractFeatures(spins);
    // XGB probability (if not trained, use default 0.5)
    const xgbProbLow = this.trained ? this.classifier.predictProba(features) : 0.5;
    // Due signal: (gap_low + 1)² / Σ — low gap from last low
    let gapLow = 0, gapHigh = 0;
    for (let i = spins.length - 1; i >= 0; i--) {
      if (spins[i] === 0) continue;
      if (LOW_NUMBERS.includes(spins[i])) { gapLow = 0; break; }
      gapLow++;
    }
    for (let i = spins.length - 1; i >= 0; i--) {
      if (spins[i] === 0) continue;
      if (!LOW_NUMBERS.includes(spins[i])) { gapHigh = 0; break; }
      gapHigh++;
    }
    const dueLow = ((gapLow + 1) ** 2) / (((gapLow + 1) ** 2) + ((gapHigh + 1) ** 2) || 1);
    // Momentum: inverse of recent freq (cold = high)
    const last10 = spins.slice(-10).filter(s => s !== 0);
    const lowFreq = last10.filter(s => LOW_NUMBERS.includes(s)).length / Math.max(1, last10.length);
    const momentumLow = (1 - lowFreq);

    // Ensemble: 60% XGB + 25% due + 15% momentum
    const finalLow = 0.60 * xgbProbLow + 0.25 * dueLow + 0.15 * momentumLow;
    const finalHigh = 1 - finalLow;

    // Confidence calibration (penalize if recent misses high)
    let conf = Math.max(finalLow, finalHigh);
    const penalty = this.getConfidencePenalty();
    conf = Math.max(0.4, Math.min(0.95, conf - penalty));

    // Recovery mode: if consecutive misses ≥ 2, boost the most-due color
    let color: Color = finalLow >= 0.5 ? 'low' : 'high';
    if (this.consecutiveMisses >= 2) {
      color = gapLow > gapHigh ? 'low' : 'high';
      conf = Math.min(0.95, conf + 0.05);
    }

    return {
      color,
      confidence: conf,
      rawProbabilities: { low: finalLow, high: finalHigh },
      features,
      topFeatures: this.classifier.getTopFeatures(10),
    };
  }

  /**
   * Record a spin outcome (for online learning + miss tracking).
   */
  recordOutcome(predictedColor: Color, actualNum: number, confidence: number): void {
    const actualColor: Color | null = actualNum === 0 ? null : (LOW_NUMBERS.includes(actualNum) ? 'low' : 'high');
    const isWin = actualColor !== null && predictedColor === actualColor;
    if (isWin) {
      this.consecutiveMisses = 0;
    } else {
      this.consecutiveMisses++;
      // Classify miss type
      let missType = 'wrong-color';
      if (confidence > 0.7) missType = 'overconfident';
      else if (actualColor === null) missType = 'green';
      this.missHistory.push({
        confidence,
        predictedColor,
        actualColor: actualColor ?? 'low',
        missType,
        timestamp: new Date().toISOString(),
      });
      if (this.missHistory.length > 100) this.missHistory.shift();
    }
    // Track recent outcomes for accuracy
    this.recentOutcomes.push({ correct: isWin, confidence });
    if (this.recentOutcomes.length > 30) this.recentOutcomes.shift();
    // Online learning: train on this single sample
    if (actualColor !== null) {
      const features = extractFeatures(this.lastSpinsForTraining ?? []);
      const label: 0 | 1 = actualColor === 'low' ? 1 : 0;
      this.classifier.train(features, label);
    }
  }

  /** Spins buffer for online training (set by caller before recordOutcome). */
  lastSpinsForTraining: number[] = [];

  /**
   * Analyze miss patterns (for prevention strategies + confidence penalty).
   */
  analyzeMisses(): MissPatternAnalysis {
    const total = this.missHistory.length;
    const recent = this.missHistory.slice(-20);
    const missRate = recent.length > 0 ? recent.filter(m => m.missType !== 'green').length / recent.length : 0;
    const missTypes: Record<string, number> = {};
    for (const m of recent) {
      missTypes[m.missType] = (missTypes[m.missType] ?? 0) + 1;
    }
    const avgConf = recent.length > 0 ? recent.reduce((a, m) => a + m.confidence, 0) / recent.length : 0;
    // Prevention strategies
    const strategies: string[] = [];
    if (missTypes['overconfident'] > 3) strategies.push('overconfidence_guard');
    if (missRate > 0.5) strategies.push('miss_clustering');
    if (missTypes['green'] > 2) strategies.push('green_awareness');
    if (this.consecutiveMisses >= 3) strategies.push('recovery_mode');
    if (strategies.length === 0) strategies.push('none');
    // Confidence penalty
    let penalty = 0;
    if (missRate > 0.6) penalty = 0.15;
    else if (missRate > 0.5) penalty = 0.10;
    else if (missRate > 0.4) penalty = 0.05;
    if (missTypes['overconfident'] > 3) penalty += 0.05;
    penalty = Math.min(0.3, penalty);
    return {
      totalMisses: total,
      missRate,
      missTypes,
      avgMissConfidence: avgConf,
      preventionStrategies: strategies,
      confidencePenalty: penalty,
    };
  }

  getConfidencePenalty(): number {
    return this.analyzeMisses().confidencePenalty;
  }

  /**
   * Exclusion learning / danger_score (Bayesian-smoothed per-number).
   */
  recordExclusionResult(excludedNumbers: number[], hitNumber: number): void {
    // Decay all not-excluded numbers
    for (const [num, entry] of this.dangerScores) {
      if (!excludedNumbers.includes(num)) {
        entry.dangerScore *= 0.99;
      }
    }
    // Update excluded numbers
    for (const num of excludedNumbers) {
      let entry = this.dangerScores.get(num);
      if (!entry) {
        entry = { number: num, timesExcluded: 0, timesHitWhenExcluded: 0, hitRate: 0, dangerScore: 0, lastHitAt: null };
        this.dangerScores.set(num, entry);
      }
      entry.timesExcluded++;
      if (num === hitNumber) {
        entry.timesHitWhenExcluded++;
        entry.lastHitAt = new Date().toISOString();
      }
      // Bayesian-smoothed hit rate (Laplace α=β=1)
      entry.hitRate = (entry.timesHitWhenExcluded + 1) / (entry.timesExcluded + 2);
      // EMA update
      const newDanger = 0.7 * entry.hitRate + 0.3 * entry.dangerScore;
      entry.dangerScore = num === hitNumber ? Math.min(1, newDanger + 0.15) : newDanger;
    }
  }

  getDangerScores(): DangerScoreEntry[] {
    return [...this.dangerScores.values()].sort((a, b) => b.dangerScore - a.dangerScore);
  }

  getStatus(): XGBoostModelStats {
    return {
      trained: this.trained,
      trainingSpins: this.trainingSpins,
      accuracy: this.accuracy,
      featureCount: FEATURE_NAMES.length,
      lastTrainedAt: this.lastTrainedAt,
      consecutiveMisses: this.consecutiveMisses,
      modelVersion: this.modelVersion,
    };
  }

  getFeatureImportance(): { name: string; weight: number }[] {
    return this.classifier.getTopFeatures(15);
  }

  /**
   * Auto-train if enough new spins have accumulated.
   */
  maybeAutoTrain(allSpins: number[]): boolean {
    if (allSpins.length < 20) return false;
    if (!this.trained || allSpins.length - this.trainingSpins >= 10) {
      const result = this.train(allSpins);
      return result.success;
    }
    return false;
  }

  /**
   * Serialize for persistence.
   */
  serialize(): string {
    return JSON.stringify({
      v: 1,
      classifier: this.classifier.serialize(),
      trained: this.trained,
      trainingSpins: this.trainingSpins,
      accuracy: this.accuracy,
      lastTrainedAt: this.lastTrainedAt,
      modelVersion: this.modelVersion,
      consecutiveMisses: this.consecutiveMisses,
      missHistory: this.missHistory.slice(-50),
      dangerScores: Object.fromEntries(this.dangerScores),
      recentOutcomes: this.recentOutcomes,
    });
  }

  deserialize(json: string): void {
    try {
      const s = JSON.parse(json);
      if (s.v !== 1) return;
      this.classifier.deserialize(s.classifier);
      this.trained = s.trained ?? false;
      this.trainingSpins = s.trainingSpins ?? 0;
      this.accuracy = s.accuracy ?? 0;
      this.lastTrainedAt = s.lastTrainedAt ?? null;
      this.modelVersion = s.modelVersion ?? 'none';
      this.consecutiveMisses = s.consecutiveMisses ?? 0;
      this.missHistory = s.missHistory ?? [];
      this.dangerScores = new Map(Object.entries(s.dangerScores ?? {}).map(([k, v]) => [Number(k), v as DangerScoreEntry]));
      this.recentOutcomes = s.recentOutcomes ?? [];
    } catch (e) {
      console.error('[XGBoostEngine] deserialize failed:', e);
    }
  }

  reset(): void {
    this.classifier.reset();
    this.trained = false;
    this.trainingSpins = 0;
    this.accuracy = 0;
    this.lastTrainedAt = null;
    this.modelVersion = 'none';
    this.consecutiveMisses = 0;
    this.missHistory = [];
    this.dangerScores.clear();
    this.recentOutcomes = [];
  }
}

// =============================================================================
// Singleton instance (shared across the server process)
// =============================================================================

export const xgboostEngine = new XGBoostEngine();
