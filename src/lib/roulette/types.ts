// =============================================================================
// Roulette AI Prediction Engine — HIGH / LOW Edition
// =============================================================================
// The system predicts the HALF of the next spin (low = 1-18, high = 19-36).
// Green (0) is the house edge — a loss for both halves.
// =============================================================================

/** A bettable half. 0 (green) is NOT bettable — it's always a loss. */
export type Color = 'low' | 'high';

/** Result of a spin including green (house edge). */
export type SpinColor = Color | 'green';

export type PatternType =
  | 'color-pattern' | 'markov' | 'bayesian' | 'gap' | 'due'
  | 'streak' | 'oscillation' | 'chi-square' | 'recovery'
  | 'hot' | 'meta-selected' | 'ensemble-fusion' | 'adaptive'
  | 'survivor-x' | 'wait' | 'frequency';

/** A single-half prediction (LOW or HIGH) with confidence + metadata. */
export interface Prediction {
  color: Color;
  label: string;
  patternType: PatternType;
  confidence: number;
  source?: string;
}

export interface SystemPrediction {
  system1: Prediction;
  system2: Prediction;
  system3: Prediction;
  combined: Prediction;
  patternKey: string;
  patternType: PatternType;
  metaInfo?: MetaPredictionInfo;
}

export interface SpinRecord {
  number: number;
  color: SpinColor;
  timestamp: number;
}

export interface SessionStats {
  totalSpins: number;
  system1Stats: SystemStatDetail;
  system2Stats: SystemStatDetail;
  system3Stats: SystemStatDetail;
  combinedStats: SystemStatDetail;
  colorDistribution: Record<string, number>;
  recentAccuracy: number;
  entropyScore: number;
  signalQuality: number;
}

export interface SystemStatDetail {
  totalPredictions: number;
  correctPredictions: number;
  winRate: number;
  totalScore: number;
  currentStreak: number;
  bestStreak: number;
}

export interface MetaPredictionInfo {
  dominantSource: string;
  agreementLevel: number;
  entropyScore: number;
  signalQuality: number;
  bayesianConfidence: number;
  anomalyDetected: boolean;
  metaSelectedSystem: string;
  fusionWeights: Record<string, number>;
}

export interface EntropyState {
  recentEntropy: number;
  averageEntropy: number;
  entropyTrend: 'increasing' | 'decreasing' | 'stable';
  noiseLevel: 'low' | 'medium' | 'high';
}

export interface WindowedPerformance {
  window5: number;
  window10: number;
  window20: number;
  trend: 'improving' | 'declining' | 'stable';
}

// =============================================================================
// Half constants & helpers (LOW = 1-18, HIGH = 19-36, 0 = green / house edge)
// =============================================================================

export const LOW_NUMBERS = [
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
];

export const HIGH_NUMBERS = [
  19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
];

/**
 * Returns the half of a roulette number (0 = green / house edge).
 * LOW = 1-18, HIGH = 19-36.
 */
export function getColor(num: number): SpinColor {
  if (num === 0) return 'green';
  return LOW_NUMBERS.includes(num) ? 'low' : 'high';
}

/** Bettable half only (green treated as null — not bettable). */
export function getBettableColor(num: number): Color | null {
  if (num === 0) return null;
  return LOW_NUMBERS.includes(num) ? 'low' : 'high';
}

export function isLow(num: number): boolean {
  return num >= 1 && num <= 18;
}

export function isHigh(num: number): boolean {
  return num >= 19 && num <= 36;
}

export function colorLabel(c: SpinColor): string {
  if (c === 'low') return 'LOW';
  if (c === 'high') return 'HIGH';
  return 'GREEN (0)';
}

/** Opposite half (used for streak-break / mean-reversion signals). */
export function opposite(c: Color): Color {
  return c === 'low' ? 'high' : 'low';
}

// =============================================================================
// Kept for number-pad display only (the pad still groups numbers by dozen range)
// — NOT used by the prediction engine anymore.
// =============================================================================

export type Dozen = 0 | 1 | 2 | 3;

export const DOZEN_RANGES = {
  0: [0, 0], 1: [1, 12], 2: [13, 24], 3: [25, 36],
} as const;

export const DOZEN_LABELS: Record<number, string> = {
  0: 'Zero', 1: '1st Dozen (1-12)', 2: '2nd Dozen (13-24)', 3: '3rd Dozen (25-36)',
};

export function getDozen(num: number): Dozen {
  if (num === 0) return 0;
  if (num >= 1 && num <= 12) return 1;
  if (num >= 13 && num <= 24) return 2;
  if (num >= 25 && num <= 36) return 3;
  return 0;
}
