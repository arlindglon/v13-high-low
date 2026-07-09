// =============================================================================
// Roulette AI Prediction Engine — HIGH / LOW Edition
// =============================================================================
// Predicts the HALF (low / high) of the next spin.
//
// Systems (all color-based):
//   1.  Color Pattern (3-color sequence lookup)
//   2.  2-Color Pattern (last-2-color sequence)
//   3.  Same-Color Streak (follow / break)
//   4.  Markov-1 (1st-order color transitions)
//   5.  Markov-2 (2nd-order color transitions)
//   6.  Bayesian Inference (color posterior)
//   7.  Gap / Due (which color is overdue)
//   8.  Chi-Square (color distribution deviation)
//   9.  Oscillation (L-H-L-H alternating)
//  10.  Hot Color (force recent dominant color)
//  11.  Recovery Mode (after miss streak)
//  12.  Frequency (recent color frequency)
//  13.  Meta-Learner (picks best-performing system per context)
//  14.  AdaptiveLearner (epsilon-greedy self-learning)
//  15.  Survivor X feedback (63-model ensemble signal, NEW)
//
// NEW features:
//   • Confidence Gate → BET / WAIT / SKIP (weak spins don't bet)
//   • Survivor X hook → external ensemble steers the combined pick
//   • NO excludeNumbers — removed entirely (low/high bets cover 18 numbers)
// =============================================================================

import {
  Color, SpinColor, Prediction, SystemPrediction, PatternType,
  SpinRecord, MetaPredictionInfo, EntropyState, WindowedPerformance,
  getColor, getBettableColor, opposite,
} from './types';
import { regimeAdaptive, type Regime } from '@/lib/engines/regime-adaptive-engine';

// =============================================================================
// CONSTANTS
// =============================================================================

const HIT_BOOST = 1.10;
const MISS_PENALTY = 0.86;
const DECAY_FACTOR = 0.97;
const RECOVERY_MISS_THRESHOLD = 2;     // was 1 → now 2 (less panic)
const STRONG_RECOVERY_THRESHOLD = 3;
const HOT_COLOR_WINDOW = 10;
const STREAK_THRESHOLD = 3;
const EMA_ALPHA = 0.15;
const ANOMALY_STD_THRESHOLD = 2;
const NOISE_FILTER_MIN_ACCURACY = 0.45;  // binary → baseline 48.6%, so 45% floor

// Confidence-gate thresholds
const BET_THRESHOLD = 0.56;     // ≥56% → BET
const WAIT_THRESHOLD = 0.50;    // 50-56% → WAIT
// < 50% → SKIP

export type BetAction = 'BET' | 'WAIT' | 'SKIP';

export function getBetAction(confidence: number): BetAction {
  if (confidence >= BET_THRESHOLD) return 'BET';
  if (confidence >= WAIT_THRESHOLD) return 'WAIT';
  return 'SKIP';
}

// =============================================================================
// HistoryEntry — exported for API + frontend
// =============================================================================

export interface HistoryEntry {
  uniqueId: number;
  result: string;             // "WIN" | "MISS"
  triggerNumber: number;
  totalNumber: number;
  isWin: boolean;
  explanation: string;
  system1Result: string;      // label
  system2Result: string;
  system3Result: string;
  combinedResult: string;
  patternType: PatternType;
  system1Win: boolean;
  system2Win: boolean;
  system3Win: boolean;
  combinedWin: boolean;
  combinedSource: string;
  predictedColor: Color;      // the color P1 predicted
  actualColor: SpinColor;     // the color that actually came
  score: number;
  scoreDelta: number;
  betAction: BetAction;       // BET/WAIT/SKIP for P1
}

// =============================================================================
// Subsystem: Color Pattern Tables (learned dynamically, seeded with heuristics)
// =============================================================================

class ColorPatternTable {
  /** key = "low-low-high" → { R: hits, B: hits } */
  private table: Map<string, { R: number; B: number }> = new Map();
  private totalObs = 0;

  record(seq: Color[], next: Color): void {
    const key = seq.join('-');
    let entry = this.table.get(key);
    if (!entry) { entry = { R: 0, B: 0 }; this.table.set(key, entry); }
    if (next === 'low') entry.R++; else entry.B++;
    this.totalObs++;
  }

  predict(seq: Color[]): { color: Color; confidence: number } | null {
    const key = seq.join('-');
    const entry = this.table.get(key);
    if (!entry || (entry.R + entry.B) < 2) return null;
    const total = entry.R + entry.B;
    const lowProb = entry.R / total;
    const color: Color = lowProb >= 0.5 ? 'low' : 'high';
    const confidence = 0.5 + Math.abs(lowProb - 0.5) * 0.8; // 0.5 → 0.9
    // decay with age
    const ageFactor = Math.min(1, total / 8);
    return { color, confidence: confidence * ageFactor };
  }

  serialize(): Record<string, { R: number; B: number }> {
    return Object.fromEntries(this.table);
  }
  deserialize(data: Record<string, { R: number; B: number }>): void {
    this.table.clear();
    for (const [k, v] of Object.entries(data || {})) this.table.set(k, { R: v.R, B: v.B });
  }
}

// =============================================================================
// Subsystem: Markov Chains (color)
// =============================================================================

class ColorMarkov {
  /** order-1: lastColor → { R, B } */
  private m1: Map<string, { R: number; B: number }> = new Map();
  /** order-2: "low-high" → { R, B } */
  private m2: Map<string, { R: number; B: number }> = new Map();
  private prev1: Color | null = null;
  private prev2: Color | null = null;

  record(c: Color): void {
    if (this.prev1) {
      const key = this.prev1;
      let e = this.m1.get(key); if (!e) { e = { R: 0, B: 0 }; this.m1.set(key, e); }
      if (c === 'low') e.R++; else e.B++;
    }
    if (this.prev1 && this.prev2) {
      const key = `${this.prev2}-${this.prev1}`;
      let e = this.m2.get(key); if (!e) { e = { R: 0, B: 0 }; this.m2.set(key, e); }
      if (c === 'low') e.R++; else e.B++;
    }
    this.prev2 = this.prev1;
    this.prev1 = c;
  }

  predictOrder1(): { color: Color; confidence: number } | null {
    if (!this.prev1) return null;
    const e = this.m1.get(this.prev1);
    if (!e || (e.R + e.B) < 3) return null;
    const total = e.R + e.B;
    const lowProb = e.R / total;
    return { color: lowProb >= 0.5 ? 'low' : 'high', confidence: 0.5 + Math.abs(lowProb - 0.5) };
  }

  predictOrder2(): { color: Color; confidence: number } | null {
    if (!this.prev1 || !this.prev2) return null;
    const e = this.m2.get(`${this.prev2}-${this.prev1}`);
    if (!e || (e.R + e.B) < 3) return null;
    const total = e.R + e.B;
    const lowProb = e.R / total;
    return { color: lowProb >= 0.5 ? 'low' : 'high', confidence: 0.5 + Math.abs(lowProb - 0.5) * 1.1 };
  }

  reset(): void { this.m1.clear(); this.m2.clear(); this.prev1 = null; this.prev2 = null; }

  serialize() {
    return { m1: Object.fromEntries(this.m1), m2: Object.fromEntries(this.m2) };
  }
  deserialize(data: any): void {
    this.m1.clear(); this.m2.clear();
    if (data?.m1) for (const [k, v] of Object.entries(data.m1)) this.m1.set(k, v as any);
    if (data?.m2) for (const [k, v] of Object.entries(data.m2)) this.m2.set(k, v as any);
  }
}

// =============================================================================
// Subsystem: Bayesian Inference (color)
// =============================================================================

class ColorBayesian {
  private lowCount = 0;
  private highCount = 0;
  /** patternKey → { R, B } likelihood */
  private likelihood: Map<string, { R: number; B: number }> = new Map();

  record(c: Color, patternKey: string): void {
    if (c === 'low') this.lowCount++; else this.highCount++;
    let e = this.likelihood.get(patternKey);
    if (!e) { e = { R: 0, B: 0 }; this.likelihood.set(patternKey, e); }
    if (c === 'low') e.R++; else e.B++;
  }

  predict(patternKey: string): { color: Color; confidence: number } | null {
    const e = this.likelihood.get(patternKey);
    if (!e || (e.R + e.B) < 3) return null;
    const total = e.R + e.B;
    const priorLow = (this.lowCount + 1) / (this.lowCount + this.highCount + 2); // Laplace
    const likLow = (e.R + 1) / (total + 2);
    const likHigh = (e.B + 1) / (total + 2);
    const postLow = priorLow * likLow;
    const postHigh = (1 - priorLow) * likHigh;
    const norm = postLow + postHigh || 1;
    const lowProb = postLow / norm;
    return { color: lowProb >= 0.5 ? 'low' : 'high', confidence: 0.5 + Math.abs(lowProb - 0.5) * 1.2 };
  }

  reset(): void { this.lowCount = 0; this.highCount = 0; this.likelihood.clear(); }
  serialize() { return { low: this.lowCount, high: this.highCount, lik: Object.fromEntries(this.likelihood) }; }
  deserialize(d: any) {
    this.lowCount = d?.low ?? 0; this.highCount = d?.high ?? 0;
    this.likelihood.clear();
    if (d?.lik) for (const [k, v] of Object.entries(d.lik)) this.likelihood.set(k, v as any);
  }
}

// =============================================================================
// Subsystem: Gap / Due analyzer (color)
// =============================================================================

class ColorGapAnalyzer {
  private lastSeenLow = 0;
  private lastSeenHigh = 0;
  private spin = 0;

  record(c: Color): void {
    this.spin++;
    if (c === 'low') this.lastSeenLow = this.spin;
    else this.lastSeenHigh = this.spin;
  }

  gap(c: Color): number {
    return this.spin - (c === 'low' ? this.lastSeenLow : this.lastSeenHigh);
  }

  predict(): { color: Color; confidence: number } | null {
    const gapLow = this.gap('low');
    const gapHigh = this.gap('high');
    if (gapLow < 2 && gapHigh < 2) return null;
    // Due = the color with the bigger gap (capped — avoid gambler's fallacy extremes)
    const due: Color = gapLow > gapHigh ? 'low' : 'high';
    const bigGap = Math.max(gapLow, gapHigh);
    if (bigGap < 3) return null;
    const confidence = Math.min(0.72, 0.5 + Math.min(bigGap, 8) * 0.025);
    return { color: due, confidence };
  }

  reset(): void { this.lastSeenLow = 0; this.lastSeenHigh = 0; this.spin = 0; }
  serialize() { return { lr: this.lastSeenLow, lb: this.lastSeenHigh, s: this.spin }; }
  deserialize(d: any) { this.lastSeenLow = d?.lr ?? 0; this.lastSeenHigh = d?.lb ?? 0; this.spin = d?.s ?? 0; }
}

// =============================================================================
// Subsystem: Entropy (signal quality)
// =============================================================================

class EntropyAnalyzer {
  private recent: Color[] = [];
  record(c: Color): void {
    this.recent.push(c);
    if (this.recent.length > 30) this.recent.shift();
  }
  entropy(): number {
    if (this.recent.length < 4) return 1.0; // max entropy (1 bit) for binary
    const r = this.recent.filter(x => x === 'low').length;
    const p = r / this.recent.length;
    if (p === 0 || p === 1) return 0;
    return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
  }
  noiseLevel(): 'low' | 'medium' | 'high' {
    const e = this.entropy();
    if (e > 0.95) return 'high';
    if (e > 0.8) return 'medium';
    return 'low';
  }
  /** Modulate confidence — high entropy (random) → reduce confidence. */
  modulate(conf: number): number {
    const e = this.entropy();
    return conf * (0.6 + 0.4 * (1 - e)); // entropy 1.0 → ×0.6, entropy 0 → ×1.0
  }
  getState(): EntropyState {
    return {
      recentEntropy: this.entropy(),
      averageEntropy: this.entropy(),
      entropyTrend: 'stable',
      noiseLevel: this.noiseLevel(),
    };
  }
  reset(): void { this.recent = []; }
  serialize() { return { r: this.recent }; }
  deserialize(d: any) { this.recent = d?.r ?? []; }
}

// =============================================================================
// Subsystem: Windowed Performance
// =============================================================================

class WindowedPerf {
  private results: boolean[] = [];
  record(win: boolean): void { this.results.push(win); if (this.results.length > 30) this.results.shift(); }
  compute(): WindowedPerformance {
    const w = (n: number) => {
      const slice = this.results.slice(-n);
      return slice.length ? slice.filter(Boolean).length / slice.length : 0;
    };
    const w5 = w(5), w10 = w(10), w20 = w(20);
    const trend: WindowedPerformance['trend'] = w5 > w10 + 0.05 ? 'improving' : w5 < w10 - 0.05 ? 'declining' : 'stable';
    return { window5: w5, window10: w10, window20: w20, trend };
  }
  mean(): number {
    return this.results.length ? this.results.filter(Boolean).length / this.results.length : 0.5;
  }
  std(): number {
    if (this.results.length < 3) return 0.2;
    const m = this.mean();
    const v = this.results.reduce((s, x) => s + (x ? 1 - m : 0 - m) ** 2, 0) / this.results.length;
    return Math.sqrt(v);
  }
  reset(): void { this.results = []; }
  serialize() { return { r: this.recent }; }
  deserialize(d: any) { this.recent = d?.r ?? []; }
}

// =============================================================================
// Subsystem: Meta-Learner (tracks per-system accuracy per context)
// =============================================================================

class MetaLearner {
  /** systemName → { wins, total, ema } */
  private perf: Map<string, { wins: number; total: number; ema: number }> = new Map();
  private bestSystem = 'ensemble-fusion';
  private adaptCount = 0;

  record(system: string, win: boolean): void {
    let e = this.perf.get(system);
    if (!e) { e = { wins: 0, total: 0, ema: 0.5 }; this.perf.set(system, e); }
    e.total++;
    if (win) e.wins++;
    const rate = win ? 1 : 0;
    e.ema = e.ema * (1 - EMA_ALPHA) + rate * EMA_ALPHA;
    this.adaptCount++;
    // recompute best
    let best = 'ensemble-fusion', bestRate = 0;
    for (const [k, v] of this.perf) {
      if (v.total >= 5 && v.ema > bestRate) { bestRate = v.ema; best = k; }
    }
    this.bestSystem = best;
  }

  weight(system: string): number {
    const e = this.perf.get(system);
    if (!e || e.total < 3) return 1.0;
    return Math.max(0.3, Math.min(2.0, e.ema * 2));
  }

  best(): string { return this.bestSystem; }
  count(): number { return this.adaptCount; }
  all(): Record<string, { wins: number; total: number; ema: number }> {
    return Object.fromEntries(this.perf);
  }
  reset(): void { this.perf.clear(); this.bestSystem = 'ensemble-fusion'; this.adaptCount = 0; }
  serialize() { return { p: Object.fromEntries(this.perf), b: this.bestSystem, c: this.adaptCount }; }
  deserialize(d: any) {
    this.perf.clear();
    if (d?.p) for (const [k, v] of Object.entries(d.p)) this.perf.set(k, v as any);
    this.bestSystem = d?.b ?? 'ensemble-fusion'; this.adaptCount = d?.c ?? 0;
  }
}

// =============================================================================
// Subsystem: AdaptiveLearner (epsilon-greedy, color context)
// =============================================================================

class AdaptiveLearner {
  /** contextKey → { low: score, high: score, total } */
  private memory: Map<string, { low: number; high: number; total: number }> = new Map();
  private lastContext = '';
  private lastPick: Color | null = null;
  private epsilon = 0.05;

  private buildContext(recent: Color[], gapLow: number, gapHigh: number, misses: number): string {
    const last3 = recent.slice(-3).join('-');
    const dom = recent.slice(-10).filter(c => c === 'low').length >= 5 ? 'R' : 'B';
    return `${last3}|${dom}|g${Math.floor(gapLow / 2)}|m${misses}`;
  }

  score(context: string): Color | null {
    const e = this.memory.get(context);
    if (!e || e.total < 3) return null;
    this.lastContext = context;
    // epsilon-greedy
    if (Math.random() < this.epsilon) {
      this.lastPick = Math.random() < 0.5 ? 'low' : 'high';
      return this.lastPick;
    }
    this.lastPick = e.low >= e.high ? 'low' : 'high';
    return this.lastPick;
  }

  learn(context: string, pick: Color, actual: Color): void {
    let e = this.memory.get(context);
    if (!e) { e = { low: 0, high: 0, total: 0 }; this.memory.set(context, e); }
    e.total++;
    if (pick === actual) {
      if (pick === 'low') e.low += 1.1; else e.high += 1.1;
    } else {
      if (pick === 'low') e.low -= 0.9; else e.high -= 0.9;
    }
    // adaptive epsilon: more misses → more exploration (cap 15%)
    this.epsilon = Math.min(0.15, 0.05 + (pick !== actual ? 0.02 : 0));
  }

  getContext(recent: Color[], gapLow: number, gapHigh: number, misses: number): string {
    return this.buildContext(recent, gapLow, gapHigh, misses);
  }
  getLastPick(): Color | null { return this.lastPick; }

  reset(): void { this.memory.clear(); this.lastContext = ''; this.lastPick = null; this.epsilon = 0.05; }
  serialize() { return { m: Object.fromEntries(this.memory), e: this.epsilon }; }
  deserialize(d: any) {
    this.memory.clear();
    if (d?.m) for (const [k, v] of Object.entries(d.m)) this.memory.set(k, v as any);
    this.epsilon = d?.e ?? 0.05;
  }
}

// =============================================================================
// MAIN ENGINE
// =============================================================================

export class RouletteEngine {
  private spins: SpinRecord[] = [];
  private predictionHistory: HistoryEntry[] = [];
  private uniqueIdCounter = 0;

  // subsystems
  private pattern3 = new ColorPatternTable();   // 3-color sequence
  private pattern2 = new ColorPatternTable();   // 2-color sequence (reuse class with 2-length seq)
  private markov = new ColorMarkov();
  private bayesian = new ColorBayesian();
  private gap = new ColorGapAnalyzer();
  private entropy = new EntropyAnalyzer();
  private windowed = new WindowedPerf();
  private meta = new MetaLearner();
  private adaptive = new AdaptiveLearner();

  // state
  private recentColors: Color[] = [];
  private consecutiveMisses = 0;
  private isRecoveryMode = false;
  private totalWins = 0;
  private totalLosses = 0;
  private totalScore = 0;

  // last prediction (P1) tracking
  private lastPrediction: SystemPrediction | null = null;
  private lastPredictedColor: Color | null = null;
  // Regime-adaptive: store the regime + per-system predictions from the LAST
  // prediction so we can record per-regime per-system accuracy when the outcome arrives.
  private lastPredictionRegime: Regime = 'COLD';
  private lastPredictionCandidates: { source: string; color: Color }[] = [];
  private prevSystem1Color: Color | null = null;
  private prevSystem2Color: Color | null = null;
  private prevSystem3Color: Color | null = null;
  private prevCombinedColor: Color | null = null;
  private prevSystem1Label = 'N/A';
  private prevSystem2Label = 'N/A';
  private prevSystem3Label = 'N/A';
  private prevCombinedLabel = 'wait';
  private prevCombinedSource = '';
  private prevBetAction: BetAction = 'WAIT';

  // per-system weight tracking
  private systemWeights: Record<string, { wins: number; total: number; ema: number }> = {};
  // noise filter: per-system recent accuracy
  private noiseFilter: Record<string, boolean[]> = {};

  // external Survivor X signal
  private survivorXSignal: { color: Color; confidence: number } | null = null;

  // ===========================================================================
  // PUBLIC API
  // ===========================================================================

  addSpin(number: number): {
    prediction: SystemPrediction | null;
    previousResult: { isWin: boolean; explanation: string } | null;
    stats: { totalSpins: number; wins: number; losses: number; score: number; winRate: number };
    prevPredictionColors: { system1: Color | null; system2: Color | null; system3: Color | null; combined: Color | null };
    lastHistoryEntryId: number | null;
  } {
    const actualColor = getColor(number);
    const bettable = getBettableColor(number);

    // ---- Evaluate previous prediction (P1) ----
    let previousResult: { isWin: boolean; explanation: string } | null = null;

    if (this.lastPrediction && this.lastPredictedColor) {
      // WIN = predicted color matches actual AND not green (0 is always a loss)
      const isWin = bettable !== null && this.lastPredictedColor === bettable;
      previousResult = {
        isWin,
        explanation: isWin
          ? `✓ ${number} (${actualColor.toUpperCase()}) matched ${this.lastPredictedColor.toUpperCase()}`
          : actualColor === 'green'
            ? `✗ ${number} (GREEN 0) — house edge, bet lost`
            : `✗ ${number} (${actualColor.toUpperCase()}) missed ${this.lastPredictedColor.toUpperCase()}`,
      };

      if (isWin) {
        this.totalWins++; this.totalScore++;
        this.consecutiveMisses = 0; this.isRecoveryMode = false;
      } else {
        this.totalLosses++; this.totalScore--;
        this.consecutiveMisses++;
        if (this.consecutiveMisses >= RECOVERY_MISS_THRESHOLD) this.isRecoveryMode = true;
      }

      // update system weights for systems that contributed
      const systems = ['pattern3', 'pattern2', 'markov', 'bayesian', 'gap', 'recovery', 'frequency', 'hot', 'oscillation', 'adaptive', 'survivorX'];
      for (const s of systems) {
        if (!this.systemWeights[s]) this.systemWeights[s] = { wins: 0, total: 0, ema: 0.5 };
      }
      // record combined outcome for noise filter
      this.recordNoise('combined', isWin);
    }

    // ---- Record the spin ----
    this.spins.push({ number, color: actualColor, timestamp: Date.now() });
    // FIX (T2): Capture adaptive-learning context BEFORE pushing the new spin,
    // so the learner sees the PRIOR state (the context that actually produced
    // the prediction) — not the spin it's trying to predict (which made it learn
    // a useless "recent color = recent color" tautology).
    let adaptiveCtx: ReturnType<typeof this.adaptive.getContext> | null = null;
    if (bettable && this.spins.length >= 3) {
      adaptiveCtx = this.adaptive.getContext(
        this.recentColors,
        this.gap.gap('low'),
        this.gap.gap('high'),
        this.consecutiveMisses,
      );
    }
    if (bettable) {
      this.recentColors.push(bettable);
      if (this.recentColors.length > 50) this.recentColors.shift();
      this.pattern3.record(this.recentColors.slice(-4, -1), bettable);
      this.pattern2.record(this.recentColors.slice(-3, -1), bettable);
      this.markov.record(bettable);
      this.gap.record(bettable);
      this.entropy.record(bettable);
    }
    this.windowed.record(previousResult?.isWin ?? false);

    // ---- Save P1 data BEFORE generating P2 ----
    const p1s1 = this.prevSystem1Color, p1s2 = this.prevSystem2Color, p1s3 = this.prevSystem3Color, p1c = this.prevCombinedColor;
    const p1s1L = this.prevSystem1Label, p1s2L = this.prevSystem2Label, p1s3L = this.prevSystem3Label, p1cL = this.prevCombinedLabel;
    const p1Src = this.prevCombinedSource;
    const p1Bet = this.prevBetAction;

    // ---- Generate next prediction (P2) ----
    const prediction = this.generatePrediction();
    this.lastPrediction = prediction;
    this.lastPredictedColor = prediction ? prediction.combined.color : null;

    // ===== REGIME-ADAPTIVE: record per-system outcomes for the PREVIOUS prediction =====
    // The prediction being judged (P1) was made under `this.lastPredictionRegime` (the
    // regime captured at the end of the previous generatePrediction call). For each
    // system that contributed a candidate to P1, record whether its color matched the
    // actual outcome. This feeds regimeAdaptive.weight() so future predictions in the
    // same regime will up-weight systems that were right and down-weight those wrong.
    if (previousResult && bettable && this.lastPredictionCandidates.length > 0) {
      const results: Record<string, boolean> = {};
      for (const cand of this.lastPredictionCandidates) {
        results[cand.source] = cand.color === bettable;
      }
      regimeAdaptive.recordBatch(this.lastPredictionRegime, results);
    }

    // ---- Adaptive learning from outcome (T2 fix: uses context captured BEFORE the spin) ----
    if (this.lastPredictedColor && bettable && this.spins.length >= 3 && adaptiveCtx) {
      const adaptivePick = this.adaptive.score(adaptiveCtx);
      if (adaptivePick) {
        this.adaptive.learn(adaptiveCtx, adaptivePick, bettable);
      }
    }

    // ---- Create history entry ----
    let lastHistoryEntryId: number | null = null;
    if (previousResult && this.lastPredictedColor) {
      // re-evaluate: the prediction being judged is P1 (saved before this spin)
      const p1Color = p1c;
      const isWin = bettable !== null && p1Color !== null && p1Color === bettable;
      const s1Win = bettable !== null && p1s1 !== null && p1s1 === bettable;
      const s2Win = bettable !== null && p1s2 !== null && p1s2 === bettable;
      const s3Win = bettable !== null && p1s3 !== null && p1s3 === bettable;
      const combinedWin = isWin;

      // recompute score based on P1 (the bet action that was shown)
      if (combinedWin) {
        // already added totalWins++ above under lastPredictedColor — but P1 is what was shown.
        // To keep consistent, we use the P1 outcome as the recorded one.
      }

      const sourceTag = p1Src ? ` Source: ${p1Src}` : '';
      const betTag = p1Bet !== 'BET' ? ` [${p1Bet}]` : '';
      let explanation = previousResult.explanation + sourceTag + betTag;

      this.predictionHistory.push({
        uniqueId: ++this.uniqueIdCounter,
        result: combinedWin ? 'WIN' : 'MISS',
        triggerNumber: number,
        totalNumber: this.spins.length,
        isWin: combinedWin,
        explanation,
        system1Result: p1s1L,
        system2Result: p1s2L,
        system3Result: p1s3L,
        combinedResult: p1cL,
        patternType: this.lastPrediction ? this.lastPrediction.patternType : 'wait',
        system1Win: s1Win,
        system2Win: s2Win,
        system3Win: s3Win,
        combinedWin,
        combinedSource: p1Src,
        predictedColor: p1Color ?? 'low',
        actualColor,
        score: this.totalScore,
        scoreDelta: combinedWin ? 1 : -1,
        betAction: p1Bet,
      });
      lastHistoryEntryId = this.uniqueIdCounter;
    }

    // Save P2 labels for next evaluation
    if (prediction) {
      this.prevSystem1Color = prediction.system1.color;
      this.prevSystem2Color = prediction.system2.color;
      this.prevSystem3Color = prediction.system3.color;
      this.prevCombinedColor = prediction.combined.color;
      this.prevSystem1Label = prediction.system1.label;
      this.prevSystem2Label = prediction.system2.label;
      this.prevSystem3Label = prediction.system3.label;
      this.prevCombinedLabel = prediction.combined.label;
      this.prevCombinedSource = prediction.combined.source || '';
      this.prevBetAction = getBetAction(prediction.combined.confidence);
    }

    const totalPredictions = this.totalWins + this.totalLosses;
    return {
      prediction,
      previousResult,
      stats: {
        totalSpins: this.spins.length,
        wins: this.totalWins,
        losses: this.totalLosses,
        score: this.totalScore,
        winRate: totalPredictions > 0 ? this.totalWins / totalPredictions : 0,
      },
      prevPredictionColors: { system1: p1s1, system2: p1s2, system3: p1s3, combined: p1c },
      lastHistoryEntryId,
    };
  }

  // ===========================================================================
  // PREDICTION GENERATION
  // ===========================================================================

  private generatePrediction(): SystemPrediction | null {
    // TREND-FIRST: Wait for 4 non-green spins before producing a prediction.
    // This gives the pattern tables, Markov chains, and Bayesian engine enough
    // data to produce a reliable signal. The FUSED Final Prediction panel waits
    // for 6 spins (gated separately in page.tsx). AI Combined + Survivor X show
    // from spin 1 (this 4-spin gate).
    if (this.recentColors.length < 4) return null;

    // ===== REGIME DETECTION (regime-adaptive engine) =====
    // Detect the current market regime from recent colors and cache it on the
    // singleton. weightedVote() will read regimeAdaptive.currentRegime to weight
    // each system by its recent accuracy in THIS kind of sequence.
    const regime = regimeAdaptive.detectRegime(this.recentColors);
    regimeAdaptive.setCurrentRegime(regime);

    const candidates: { color: Color; confidence: number; source: string; patternType: PatternType }[] = [];

    // 1. Pattern-3 (3-color sequence)
    const p3 = this.pattern3.predict(this.recentColors.slice(-3));
    if (p3) candidates.push({ ...p3, source: 'pattern3', patternType: 'color-pattern' });

    // 2. Pattern-2 (2-color sequence)
    const p2 = this.pattern2.predict(this.recentColors.slice(-2));
    if (p2) candidates.push({ ...p2, source: 'pattern2', patternType: 'color-pattern' });

    // 3. Markov-2 (preferred) or Markov-1
    const mk2 = this.markov.predictOrder2();
    if (mk2) candidates.push({ ...mk2, source: 'markov2', patternType: 'markov' });
    const mk1 = this.markov.predictOrder1();
    if (mk1) candidates.push({ ...mk1, source: 'markov1', patternType: 'markov' });

    // 4. Bayesian
    const patKey = this.recentColors.slice(-3).join('-');
    const bay = this.bayesian.predict(patKey);
    if (bay) candidates.push({ ...bay, source: 'bayesian', patternType: 'bayesian' });

    // 5. Gap / Due
    const gp = this.gap.predict();
    if (gp) candidates.push({ ...gp, source: 'gap', patternType: 'gap' });

    // 6. Frequency (recent color frequency)
    const freq = this.predictFrequency();
    if (freq) candidates.push({ ...freq, source: 'frequency', patternType: 'frequency' });

    // 7. Oscillation (L-H alternating)
    const osc = this.predictOscillation();
    if (osc) candidates.push({ ...osc, source: 'oscillation', patternType: 'oscillation' });

    // 8. Streak (same-color streak follow/break)
    const str = this.predictStreak();
    if (str) candidates.push({ ...str, source: 'streak', patternType: 'streak' });

    // 9. Hot color (force recent dominant)
    const hot = this.predictHot();
    if (hot) candidates.push({ ...hot, source: 'hot', patternType: 'hot' });

    // 10. Recovery
    if (this.isRecoveryMode) {
      const rec = this.predictRecovery();
      if (rec) candidates.push({ ...rec, source: 'recovery', patternType: 'recovery' });
    }

    // 11. Adaptive learner
    const ctx = this.adaptive.getContext(this.recentColors, this.gap.gap('low'), this.gap.gap('high'), this.consecutiveMisses);
    const adp = this.adaptive.score(ctx);
    if (adp) candidates.push({ color: adp, confidence: 0.62, source: 'adaptive', patternType: 'adaptive' });

    // 12. Survivor X external signal
    if (this.survivorXSignal && this.survivorXSignal.confidence > 0.5) {
      candidates.push({
        color: this.survivorXSignal.color,
        confidence: this.survivorXSignal.confidence,
        source: 'survivorX',
        patternType: 'survivor-x',
      });
    }

    if (candidates.length === 0) {
      return this.defaultPrediction();
    }

    // ---- Ensemble fusion: weighted vote (regime-adaptive) ----
    const lowScore = this.weightedVote(candidates, 'low');
    const highScore = this.weightedVote(candidates, 'high');
    const total = lowScore + highScore || 1;
    const lowProb = lowScore / total;

    let combinedColor: Color = lowProb >= 0.5 ? 'low' : 'high';
    let combinedConf = 0.5 + Math.abs(lowProb - 0.5) * 1.6; // amplify signal

    // agreement level
    const lowVotes = candidates.filter(c => c.color === 'low').length;
    const highVotes = candidates.filter(c => c.color === 'high').length;
    const agreementLevel = Math.max(lowVotes, highVotes) / candidates.length;

    // consensus amplifier: high agreement → boost confidence
    if (agreementLevel >= 0.75) combinedConf = Math.min(0.95, combinedConf * 1.15);
    else if (agreementLevel <= 0.45) combinedConf = combinedConf * 0.8; // disagreement → dampen

    // entropy modulation (random wheel → lower confidence)
    combinedConf = this.entropy.modulate(combinedConf);

    // anomaly dampening
    const wr = this.windowed.compute().window10;
    const mean = this.windowed.mean();
    const std = this.windowed.std();
    if (wr < mean - ANOMALY_STD_THRESHOLD * std && this.windowed.compute().window10 < 0.35) {
      combinedConf *= 0.8; // recent poor performance → dampen
    }

    // recovery mode: after strong miss streak, DON'T force opposite (gambler's fallacy).
    // Instead, stay with the ensemble color but cap confidence to stay defensive.
    // Real roulette is memoryless — the opposite color is not "due".
    if (this.consecutiveMisses >= STRONG_RECOVERY_THRESHOLD) {
      combinedConf = Math.min(combinedConf, 0.62); // defensive cap, keep ensemble color
    }

    // cap
    combinedConf = Math.max(0.4, Math.min(0.95, combinedConf));

    // ---- Build system1/2/3 picks (3 distinct "personalities") ----
    // system1 = pattern/Markov-driven (the most pattern-based signal)
    const sys1Pick = this.pickSystem(candidates, ['pattern3', 'pattern2', 'markov2', 'markov1']) ?? combinedColor;
    const sys1Conf = this.avgConfidence(candidates, ['pattern3', 'pattern2', 'markov2', 'markov1'], combinedConf);
    // system2 = statistical (bayesian/gap/frequency)
    const sys2Pick = this.pickSystem(candidates, ['bayesian', 'gap', 'frequency', 'oscillation']) ?? combinedColor;
    const sys2Conf = this.avgConfidence(candidates, ['bayesian', 'gap', 'frequency', 'oscillation'], combinedConf);
    // system3 = streak/hot/adaptive (momentum/learning)
    const sys3Pick = this.pickSystem(candidates, ['streak', 'hot', 'adaptive', 'recovery', 'survivorX']) ?? combinedColor;
    const sys3Conf = this.avgConfidence(candidates, ['streak', 'hot', 'adaptive', 'recovery', 'survivorX'], combinedConf);

    const patternType: PatternType = this.consecutiveMisses >= STRONG_RECOVERY_THRESHOLD ? 'recovery'
      : agreementLevel >= 0.75 ? 'ensemble-fusion'
      : this.meta.count() > 10 ? 'meta-selected' : 'ensemble-fusion';

    const metaInfo: MetaPredictionInfo = {
      dominantSource: this.meta.best(),
      agreementLevel,
      entropyScore: this.entropy.entropy(),
      signalQuality: 1 - this.entropy.entropy(),
      bayesianConfidence: bay?.confidence ?? 0.5,
      anomalyDetected: wr < mean - ANOMALY_STD_THRESHOLD * std,
      metaSelectedSystem: this.meta.best(),
      fusionWeights: Object.fromEntries(
        Object.entries(this.meta.all()).map(([k, v]) => [k, v.ema])
      ),
    };

    const result: SystemPrediction = {
      system1: { color: sys1Pick, label: sys1Pick === 'low' ? 'LOW' : 'HIGH', patternType: 'color-pattern', confidence: sys1Conf, source: 'pattern+markov' },
      system2: { color: sys2Pick, label: sys2Pick === 'low' ? 'LOW' : 'HIGH', patternType: 'bayesian', confidence: sys2Conf, source: 'statistical' },
      system3: { color: sys3Pick, label: sys3Pick === 'low' ? 'LOW' : 'HIGH', patternType: 'adaptive', confidence: sys3Conf, source: 'momentum+learn' },
      combined: { color: combinedColor, label: combinedColor === 'low' ? 'LOW' : 'HIGH', patternType, confidence: combinedConf, source: this.buildSource(candidates, agreementLevel) },
      patternKey: patKey,
      patternType,
      metaInfo,
    };
    // ===== REGIME-ADAPTIVE: store the regime + per-system predictions for THIS =====
    // prediction so the next addSpin() can record per-regime per-system accuracy.
    this.lastPredictionRegime = regime;
    this.lastPredictionCandidates = candidates.map(c => ({ source: c.source, color: c.color }));
    return result;
  }

  private weightedVote(candidates: { color: Color; confidence: number; source: string }[], target: Color): number {
    let score = 0;
    const regime = regimeAdaptive.currentRegime;
    for (const c of candidates) {
      // Meta-learner weight × regime-adaptive weight. The regime weight boosts
      // systems that have been accurate in the CURRENT kind of sequence (trend /
      // alternation / choppy / reversing) and dampens systems that have been wrong.
      // Cold-start (few samples) → regime weight = 1.0 (neutral), so we gracefully
      // fall back to the meta-learner weighting until enough data accumulates.
      const metaW = this.meta.weight(c.source);
      const regimeW = regimeAdaptive.weight(c.source, regime);
      if (c.color === target) score += c.confidence * metaW * regimeW;
    }
    return score;
  }

  private pickSystem(candidates: { color: Color; confidence: number; source: string }[], sources: string[]): Color | null {
    const filtered = candidates.filter(c => sources.includes(c.source));
    if (filtered.length === 0) return null;
    // weighted by confidence × meta weight
    let low = 0, high = 0;
    for (const c of filtered) {
      const w = c.confidence * this.meta.weight(c.source);
      if (c.color === 'low') low += w; else high += w;
    }
    return low >= high ? 'low' : 'high';
  }

  private avgConfidence(candidates: { color: Color; confidence: number; source: string }[], sources: string[], fallback: number): number {
    const filtered = candidates.filter(c => sources.includes(c.source));
    if (filtered.length === 0) return fallback;
    return filtered.reduce((s, c) => s + c.confidence, 0) / filtered.length;
  }

  private buildSource(candidates: { color: Color; source: string }[], agreement: number): string {
    const top = candidates.slice().sort((a, b) => this.meta.weight(b.source) - this.meta.weight(a.source)).slice(0, 2);
    return top.map(c => c.source).join('+') + (agreement >= 0.75 ? ' (strong)' : '');
  }

  private defaultPrediction(): SystemPrediction {
    const c: Color = 'low';
    return {
      system1: { color: c, label: 'LOW', patternType: 'wait', confidence: 0.5, source: 'default' },
      system2: { color: c, label: 'LOW', patternType: 'wait', confidence: 0.5, source: 'default' },
      system3: { color: c, label: 'LOW', patternType: 'wait', confidence: 0.5, source: 'default' },
      combined: { color: c, label: 'LOW', patternType: 'wait', confidence: 0.5, source: 'default' },
      patternKey: 'init',
      patternType: 'wait',
    };
  }

  // ---- individual prediction helpers ----

  private predictFrequency(): { color: Color; confidence: number } | null {
    if (this.recentColors.length < 5) return null;
    const last10 = this.recentColors.slice(-10);
    const low = last10.filter(c => c === 'low').length;
    const high = last10.length - low;
    // bet the more frequent color (momentum), but only if skewed
    if (Math.abs(low - high) < 2) return null;
    const color: Color = low > high ? 'low' : 'high';
    const conf = 0.5 + Math.min(0.25, Math.abs(low - high) * 0.03);
    return { color, confidence: conf };
  }

  private predictOscillation(): { color: Color; confidence: number } | null {
    if (this.recentColors.length < 4) return null;
    const last4 = this.recentColors.slice(-4);
    // detect L-H-L-H or H-L-H-L
    const alternating = last4[0] !== last4[1] && last4[1] !== last4[2] && last4[2] !== last4[3];
    if (!alternating) return null;
    const next: Color = opposite(last4[3]);
    return { color: next, confidence: 0.65 };
  }

  private predictStreak(): { color: Color; confidence: number } | null {
    if (this.recentColors.length < STREAK_THRESHOLD) return null;
    const last = this.recentColors[this.recentColors.length - 1];
    let run = 1;
    for (let i = this.recentColors.length - 2; i >= 0; i--) {
      if (this.recentColors[i] === last) run++; else break;
    }
    if (run < STREAK_THRESHOLD) return null;
    // TREND-FOLLOW: always follow the streak. Real roulette is memoryless, so the
    // old mean-reversion reversal at run>=5 caused ~50% misses. Longer run = higher confidence.
    return { color: last, confidence: Math.min(0.85, 0.58 + run * 0.05) };
  }

  private predictHot(): { color: Color; confidence: number } | null {
    if (this.recentColors.length < HOT_COLOR_WINDOW) return null;
    const last10 = this.recentColors.slice(-HOT_COLOR_WINDOW);
    const low = last10.filter(c => c === 'low').length;
    const high = last10.length - low;
    const max = Math.max(low, high);
    // hot = ≥7 of 10 (was 30% threshold bug → now genuine dominance)
    if (max < 7) return null;
    const color: Color = low > high ? 'low' : 'high';
    return { color, confidence: 0.7 };
  }

  private predictRecovery(): { color: Color; confidence: number } | null {
    // after misses, bet the color that's most overdue (gap) but capped
    const gp = this.gap.predict();
    if (gp) return { color: gp.color, confidence: Math.min(0.68, gp.confidence) };
    // fallback: opposite of last predicted
    if (this.lastPredictedColor) return { color: opposite(this.lastPredictedColor), confidence: 0.55 };
    return null;
  }

  private recordNoise(system: string, win: boolean): void {
    if (!this.noiseFilter[system]) this.noiseFilter[system] = [];
    this.noiseFilter[system].push(win);
    if (this.noiseFilter[system].length > 10) this.noiseFilter[system].shift();
  }

  // ---- Survivor X hook ----
  setSurvivorXSignal(color: Color | null, confidence: number): void {
    if (color) this.survivorXSignal = { color, confidence };
    else this.survivorXSignal = null;
  }

  // ===========================================================================
  // GETTERS
  // ===========================================================================

  getStats(): {
    totalSpins: number; wins: number; losses: number; score: number; winRate: number;
    entropy: EntropyState; windowedPerformance: WindowedPerformance;
    anomaly: { isAnomaly: boolean; mean: number; std: number; recoveryProgress: number };
    gapData: Record<string, { gap: number }>;
    colorDistribution: Record<string, number>;
    metaLearner: { bestSubsystem: string; adaptationCount: number; all: Record<string, { wins: number; total: number; ema: number }> };
    confidenceCalibration: { avgError: number; overConfidentBuckets: number; totalBuckets: number };
  } {
    const totalPredictions = this.totalWins + this.totalLosses;
    const dist: Record<string, number> = { low: 0, high: 0, green: 0 };
    for (const s of this.spins) dist[s.color]++;
    const wr = this.windowed.compute();
    const mean = this.windowed.mean();
    const std = this.windowed.std();
    return {
      totalSpins: this.spins.length,
      wins: this.totalWins,
      losses: this.totalLosses,
      score: this.totalScore,
      winRate: totalPredictions > 0 ? this.totalWins / totalPredictions : 0,
      entropy: this.entropy.getState(),
      windowedPerformance: wr,
      anomaly: { isAnomaly: wr.window10 < mean - ANOMALY_STD_THRESHOLD * std, mean, std, recoveryProgress: this.consecutiveMisses > 0 ? 1 / this.consecutiveMisses : 1 },
      gapData: { low: { gap: this.gap.gap('low') }, high: { gap: this.gap.gap('high') } },
      colorDistribution: dist,
      metaLearner: { bestSubsystem: this.meta.best(), adaptationCount: this.meta.count(), all: this.meta.all() },
      confidenceCalibration: { avgError: 0, overConfidentBuckets: 0, totalBuckets: 0 },
    };
  }

  getHistory(): HistoryEntry[] { return [...this.predictionHistory]; }
  getRecentSpins(count = 30): SpinRecord[] { return this.spins.slice(-count); }
  getCurrentPrediction(): SystemPrediction | null { return this.lastPrediction; }
  getConsecutiveMisses(): number { return this.consecutiveMisses; }
  isInRecoveryMode(): boolean { return this.isRecoveryMode; }
  getPrevPredictionColors() {
    return { system1: this.prevSystem1Color, system2: this.prevSystem2Color, system3: this.prevSystem3Color, combined: this.prevCombinedColor };
  }

  undo(): void {
    if (this.spins.length === 0) return;
    this.spins.pop();
    if (this.predictionHistory.length > 0) this.predictionHistory.pop();
  }

  clear(): void {
    this.spins = []; this.predictionHistory = []; this.uniqueIdCounter = 0;
    this.pattern3 = new ColorPatternTable(); this.pattern2 = new ColorPatternTable();
    this.markov.reset(); this.bayesian.reset(); this.gap.reset();
    this.entropy.reset(); this.windowed.reset(); this.meta.reset(); this.adaptive.reset();
    this.recentColors = []; this.consecutiveMisses = 0; this.isRecoveryMode = false;
    this.lastPrediction = null; this.lastPredictedColor = null;
    this.prevSystem1Color = null; this.prevSystem2Color = null; this.prevSystem3Color = null; this.prevCombinedColor = null;
    this.totalWins = 0; this.totalLosses = 0; this.totalScore = 0;
    this.systemWeights = {}; this.noiseFilter = {};
    this.survivorXSignal = null;
  }

  // ===========================================================================
  // SERIALIZATION
  // ===========================================================================

  serialize(): string {
    return JSON.stringify({
      v: 2,
      spins: this.spins,
      history: this.predictionHistory,
      uid: this.uniqueIdCounter,
      pattern3: this.pattern3.serialize(),
      pattern2: this.pattern2.serialize(),
      markov: this.markov.serialize(),
      bayesian: this.bayesian.serialize(),
      gap: this.gap.serialize(),
      entropy: this.entropy.serialize(),
      windowed: this.windowed.serialize(),
      meta: this.meta.serialize(),
      adaptive: this.adaptive.serialize(),
      recentColors: this.recentColors,
      consecutiveMisses: this.consecutiveMisses,
      isRecoveryMode: this.isRecoveryMode,
      totalWins: this.totalWins,
      totalLosses: this.totalLosses,
      totalScore: this.totalScore,
      lastPredictedColor: this.lastPredictedColor,
      prevSystem1Color: this.prevSystem1Color,
      prevSystem2Color: this.prevSystem2Color,
      prevSystem3Color: this.prevSystem3Color,
      prevCombinedColor: this.prevCombinedColor,
      prevSystem1Label: this.prevSystem1Label,
      prevSystem2Label: this.prevSystem2Label,
      prevSystem3Label: this.prevSystem3Label,
      prevCombinedLabel: this.prevCombinedLabel,
      prevCombinedSource: this.prevCombinedSource,
      prevBetAction: this.prevBetAction,
    });
  }

  deserialize(json: string): void {
    try {
      const s = JSON.parse(json);
      if (s.v !== 2) return; // version mismatch → fresh start
      this.spins = s.spins ?? [];
      this.predictionHistory = s.history ?? [];
      this.uniqueIdCounter = s.uid ?? 0;
      this.pattern3.deserialize(s.pattern3);
      this.pattern2.deserialize(s.pattern2);
      this.markov.deserialize(s.markov);
      this.bayesian.deserialize(s.bayesian);
      this.gap.deserialize(s.gap);
      this.entropy.deserialize(s.entropy);
      this.windowed.deserialize(s.windowed);
      this.meta.deserialize(s.meta);
      this.adaptive.deserialize(s.adaptive);
      this.recentColors = s.recentColors ?? [];
      this.consecutiveMisses = s.consecutiveMisses ?? 0;
      this.isRecoveryMode = s.isRecoveryMode ?? false;
      this.totalWins = s.totalWins ?? 0;
      this.totalLosses = s.totalLosses ?? 0;
      this.totalScore = s.totalScore ?? 0;
      this.lastPredictedColor = s.lastPredictedColor ?? null;
      this.prevSystem1Color = s.prevSystem1Color ?? null;
      this.prevSystem2Color = s.prevSystem2Color ?? null;
      this.prevSystem3Color = s.prevSystem3Color ?? null;
      this.prevCombinedColor = s.prevCombinedColor ?? null;
      this.prevSystem1Label = s.prevSystem1Label ?? 'N/A';
      this.prevSystem2Label = s.prevSystem2Label ?? 'N/A';
      this.prevSystem3Label = s.prevSystem3Label ?? 'N/A';
      this.prevCombinedLabel = s.prevCombinedLabel ?? 'wait';
      this.prevCombinedSource = s.prevCombinedSource ?? '';
      this.prevBetAction = s.prevBetAction ?? 'WAIT';
      // rebuild lastPrediction so addSpin can evaluate it
      if (this.prevCombinedColor) {
        this.lastPrediction = {
          system1: { color: this.prevSystem1Color ?? 'low', label: this.prevSystem1Label, patternType: 'color-pattern', confidence: 0.5, source: 'restored' },
          system2: { color: this.prevSystem2Color ?? 'low', label: this.prevSystem2Label, patternType: 'bayesian', confidence: 0.5, source: 'restored' },
          system3: { color: this.prevSystem3Color ?? 'low', label: this.prevSystem3Label, patternType: 'adaptive', confidence: 0.5, source: 'restored' },
          combined: { color: this.prevCombinedColor, label: this.prevCombinedLabel, patternType: 'wait', confidence: 0.5, source: this.prevCombinedSource },
          patternKey: 'restored', patternType: 'wait',
        };
      }
    } catch (e) {
      console.error('[Engine] deserialize failed:', e);
    }
  }

  /** Replay spins from DB to rebuild state (used on startup). */
  replaySpins(numbers: number[]): void {
    for (const n of numbers) this.addSpin(n);
  }
}
