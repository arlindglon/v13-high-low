// =============================================================================
// Hierarchical Ensemble Architecture — Type Definitions
// =============================================================================
// This file defines ALL interfaces for the modular AI prediction system.
// Adding a new engine only requires implementing IEngine and registering it.
// =============================================================================

import type { Color } from '../roulette/types';

// =============================================================================
// Core Types
// =============================================================================

/** A bettable color. */
export type { Color };

/** Result of a spin including green (house edge). */
export type SpinColor = Color | 'green';

/** Confidence gate action levels. */
export type BetAction = 'BET' | 'BET_MEDIUM' | 'WAIT' | 'SKIP';

/** Survivor X decision. */
export type SXDecision = 'BET WIN' | 'BET MISS' | 'WAIT' | 'SKIP';

// =============================================================================
// Engine Output (what every engine returns)
// =============================================================================

/**
 * The prediction returned by a single engine.
 * Every engine MUST return at least: color, confidence, explanation.
 */
export interface EnginePrediction {
  /** Predicted color: 'low' or 'high' */
  color: Color;
  /** Confidence 0-1 */
  confidence: number;
  /** Human-readable explanation of why this prediction was made */
  explanation: string;
}

/**
 * Full output from an engine, including metadata.
 */
export interface EngineOutput extends EnginePrediction {
  /** Unique engine ID (e.g. 'roulette', 'xgboost', 'pattern') */
  engineId: string;
  /** Human-readable engine name */
  engineName: string;
  /** ISO timestamp */
  timestamp: string;
  /** XGBoost-specific: raw probability of LOW (0-1) */
  probability?: number;
  /** Pattern Engine-specific: the matched pattern name */
  matchedPattern?: string;
  /** XGBoost-specific: top features that influenced the prediction */
  featureImportance?: { name: string; weight: number }[];
}

// =============================================================================
// Engine Statistics (tracked per engine)
// =============================================================================

/**
 * Performance statistics for a single engine.
 * Used by the Meta Learner to calculate dynamic weights.
 */
export interface EngineStats {
  engineId: string;
  /** Total predictions evaluated */
  totalPredictions: number;
  /** Correct predictions */
  correctPredictions: number;
  /** Overall accuracy (0-1) */
  accuracy: number;
  /** Precision: TP / (TP + FP) — of all LOW predictions, how many were correct */
  precision: number;
  /** Recall: TP / (TP + FN) — of all actual LOWs, how many were caught */
  recall: number;
  /** Current win streak (consecutive correct predictions) */
  streak: number;
  /** Best win streak ever */
  bestStreak: number;
  /** Accuracy over the last 100 predictions (0-1) */
  last100Accuracy: number;
  /** Accuracy over the last 50 predictions (0-1) — TREND-FIRST: recent data */
  last50Accuracy: number;
  /** Accuracy over the last 20 predictions (0-1) — TREND-FIRST: very recent */
  last20Accuracy: number;
  /** Accuracy over the last 10 predictions (0-1) — TREND-FIRST: most recent */
  last10Accuracy: number;
  /** Current dynamic weight (0-1, normalized across all engines) */
  weight: number;
  /** History of weight changes (for visualization) */
  weightHistory: { timestamp: string; weight: number; accuracy: number }[];
}

// =============================================================================
// Engine Interface (modular — implement this to add a new engine)
// =============================================================================

/**
 * Every engine in the ensemble MUST implement this interface.
 * To add a new engine:
 *   1. Create a class implementing IEngine
 *   2. Call engineRegistry.register(new MyEngine())
 *   3. Done — the AI Combined Engine will automatically include it
 */
export interface IEngine {
  /** Unique engine ID */
  readonly id: string;
  /** Human-readable name */
  readonly name: string;
  /** Short description */
  readonly description: string;

  /**
   * Generate a prediction based on spin history.
   * @param spins - Array of spin numbers (chronological, oldest first)
   * @returns EngineOutput or null if not enough data
   */
  predict(spins: number[]): EngineOutput | null;

  /**
   * Learn from an outcome.
   * @param actualColor - The actual color that came (null = green/0)
   * @param predictedColor - What this engine predicted
   * @param wasCorrect - Whether the prediction was correct
   */
  learn(actualColor: Color | null, predictedColor: Color, wasCorrect: boolean): void;

  /** Get current performance statistics */
  getStats(): EngineStats;

  /** Reset all learning state */
  reset(): void;
}

// =============================================================================
// Meta Learner
// =============================================================================

/**
 * Context vector describing the current situation.
 * The Meta Learner uses this to decide which engine to weight higher.
 */
export interface ContextVector {
  /** Recent win rate (last 20 spins) */
  recentWinRate: number;
  /** Shannon entropy of recent colors (0-1, high = random) */
  entropy: number;
  /** Current streak length */
  streakLength: number;
  /** Streak type: 'low' | 'high' | 'none' */
  streakColor: 'low' | 'high' | 'none';
  /** Gap since last LOW */
  gapLow: number;
  /** Gap since last HIGH */
  gapHigh: number;
  /** Total spins */
  totalSpins: number;
  /** Consecutive misses */
  consecutiveMisses: number;
}

/**
 * Analysis output from the Meta Learner.
 */
export interface MetaLearnerAnalysis {
  /** Which engine is currently performing best overall */
  bestEngine: string;
  /** Context key (stringified context for lookup) */
  contextKey: string;
  /** Recent performance per engine (engineId → accuracy) */
  recentPerformance: Record<string, number>;
  /** Recommended weights per engine (engineId → weight, normalized to sum=1) */
  recommendedWeights: Record<string, number>;
  /** Human-readable analysis */
  analysis: string;
  /** Context vector used for this decision */
  context: ContextVector;
}

// =============================================================================
// AI Combined Engine Output
// =============================================================================

/**
 * Output from the AI Combined Engine (weighted ensemble voting).
 */
export interface CombinedPrediction {
  /** Winning color (higher score) */
  prediction: Color;
  /** Confidence 0-1 (winner's score share) */
  confidence: number;
  /** LOW score = Σ(engine_low_confidence × engine_weight) */
  lowScore: number;
  /** HIGH score = Σ(engine_high_confidence × engine_weight) */
  highScore: number;
  /** All engine outputs */
  engineOutputs: EngineOutput[];
  /** Weights used for this prediction (engineId → weight) */
  engineWeights: Record<string, number>;
  /** Meta Learner analysis */
  metaLearnerAnalysis: MetaLearnerAnalysis;
  /** ISO timestamp */
  timestamp: string;
}

// =============================================================================
// Final Prediction (after Survivor X)
// =============================================================================

/**
 * The final prediction after the full pipeline:
 *   Engines → Meta Learner → AI Combined → Confidence Gate → Survivor X → Final
 */
export interface FinalPredictionResult {
  /** Final color to bet on (after Survivor X inversion if applicable) */
  finalColor: Color;
  /** Final confidence (0-1) */
  confidence: number;
  /** Final action from the confidence gate */
  betAction: BetAction;
  /** AI Combined prediction (before Survivor X) */
  aiCombined: CombinedPrediction;
  /** Survivor X decision */
  survivorXDecision: SXDecision;
  /** Whether the prediction was inverted by Survivor X */
  inverted: boolean;
  /** The original AI Combined color (before inversion) */
  originalColor: Color;
  /** Human-readable source string */
  source: string;
  /** ISO timestamp */
  timestamp: string;
}

// =============================================================================
// Confidence Gate Thresholds
// =============================================================================

// TREND-FIRST + AGREEMENT-GATED THRESHOLDS
// Raised from (0.85/0.70/0.55) because DB audit showed:
//   - BET_MEDIUM @0.70 had 0% win rate (0/6) — every medium bet LOST
//   - BET @0.85 was NEVER reached in 70 predictions (0 entries)
//   - All predictions sat in 0.50-0.60 band with 34.6% win rate (worse than coin flip)
// New policy: only BET when engines AGREE + confidence is genuinely high.
// Anything below WAIT is SKIP — never bet on noise.
export const CONFIDENCE_THRESHOLDS = {
  BET: 0.78,          // ≥78% AND ≥2/3 engines agree → BET (strong)
  BET_MEDIUM: 0.68,   // 68-77% AND ≥2/3 engines agree → BET (medium)
  WAIT: 0.60,         // 60-67% → WAIT (watch, don't bet)
  // <60% → SKIP (no edge, don't bet)
} as const;

// Engine agreement requirements — the KEY fix.
// DB audit proved betting when engines disagree = systematic losses.
export const AGREEMENT_CONFIG = {
  // Minimum engines predicting the winning color to allow any bet
  minAgreeForBet: 2,        // need at least 2/3 engines agreeing
  // When ALL engines agree, confidence gets this multiplier
  fullAgreementBoost: 1.18,
  // When only 2/3 agree, confidence gets this multiplier
  majorityAgreementMult: 1.0,
  // When engines SPLIT (no majority on winning color), force SKIP via this penalty
  splitPenalty: 0.65,
} as const;

/**
 * Determine the bet action from a confidence value.
 */
export function getBetAction(confidence: number): BetAction {
  if (confidence >= CONFIDENCE_THRESHOLDS.BET) return 'BET';
  if (confidence >= CONFIDENCE_THRESHOLDS.BET_MEDIUM) return 'BET_MEDIUM';
  if (confidence >= CONFIDENCE_THRESHOLDS.WAIT) return 'WAIT';
  return 'SKIP';
}

// =============================================================================
// Weight Update Config
// =============================================================================

export const WEIGHT_CONFIG = {
  /** Update weights every N predictions */
  updateInterval: 100,
  /** Window for recent accuracy calculation */
  recentWindow: 100,
  /** Meta Learner context window */
  metaLearnerWindow: 50,
  /** Minimum weight floor (engines never go below this) */
  minWeight: 0.1,
  /** Maximum weight cap */
  maxWeight: 0.7,
  /** Weight learning rate (how fast weights adapt) */
  learningRate: 0.1,
  /** Accuracy smoothing (EMA alpha) */
  accuracyAlpha: 0.1,
} as const;
