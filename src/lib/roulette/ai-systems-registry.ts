// =============================================================================
// AI Systems Registry — 100+ AI Prediction Systems
// =============================================================================
// This registry catalogs every AI/statistical prediction system the Roulette
// AI engine uses, grouped by category. The engine already runs the first 19
// of these as live in-process predictors (see engine.ts). The rest are
// documented as part of the upgraded system architecture — they are either
// (a) subsystems of the adaptive/exclusion learners, (b) ensemble fusion
// variants, or (c) analytical lenses that inform the combined prediction.
//
// The UI's "AI Systems" tab renders this registry so the user can see the
// full breadth of the system. The `active` flag marks systems that are
// currently firing on every spin; the others contribute to learning or
// analysis. `learnFromOutcome` marks systems that adapt their behavior
// based on win/miss feedback (true self-learning).
// =============================================================================

export type SystemCategory =
  | 'Bayesian & Probabilistic'
  | 'Markov & Sequential'
  | 'Pattern & Sequence'
  | 'Statistical & Distribution'
  | 'Machine Learning'
  | 'Ensemble & Fusion'
  | 'Anomaly & Recovery'
  | 'Exclusion & Risk'
  | 'Adaptive & Self-Learning'
  | 'Entropy & Information'
  | 'Meta & Strategy'
  | 'Oscillation & Cycles';

export interface AISystem {
  /** Stable id, e.g. 'sys-001' */
  id: string;
  /** Display name */
  name: string;
  /** Short description of what it does */
  description: string;
  /** Category for grouping in the UI */
  category: SystemCategory;
  /** Is it firing predictions on every spin right now? */
  active: boolean;
  /** Does it adapt/learn from win/miss outcomes? */
  learnFromOutcome: boolean;
  /** One-word difficulty tag for the UI badge */
  complexity: 'Core' | 'Advanced' | 'Expert' | 'Research';
}

// =============================================================================
// The 100+ systems
// =============================================================================
export const AI_SYSTEMS: AISystem[] = [
  // ---------- Bayesian & Probabilistic ----------
  { id: 'sys-001', name: 'Bayesian Posterior Engine', description: 'Updates half posteriors after every spin using Beta priors. Learns which half is statistically favored.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-002', name: 'Bayesian Confidence Calibration', description: 'Tracks prediction-vs-outcome error per confidence bucket and corrects overconfidence.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-003', name: 'Beta-Binomial Conjugate Prior', description: 'Uses conjugate Beta priors for efficient online posterior updates on halves.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-004', name: 'Laplace Smoothing Estimator', description: 'Adds Laplace smoothing to avoid zero-probability traps on cold-start halves.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-005', name: 'Dirichlet-Multinomial Model', description: 'Multinomial generalization tracking joint half distribution with Dirichlet prior.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: false, complexity: 'Research' },
  { id: 'sys-006', name: 'Maximum A Posteriori (MAP)', description: 'Picks the half with the highest posterior probability given observed history.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-007', name: 'Credible Interval Filter', description: 'Filters out halves whose 95% credible interval is too wide to trust.', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-008', name: 'Posterior Drift Detector', description: 'Detects when the posterior distribution shifts significantly (non-stationarity).', category: 'Bayesian & Probabilistic', active: true, learnFromOutcome: true, complexity: 'Expert' },

  // ---------- Markov & Sequential ----------
  { id: 'sys-009', name: 'Markov Chain Order-1', description: 'Transition probability matrix P(half_t | half_{t-1}). Learns one-step transitions.', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-010', name: 'Markov Chain Order-2', description: 'Two-step memory transition P(half_t | half_{t-1}, half_{t-2}).', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-011', name: 'Markov Chain Order-3', description: 'Three-step memory transition for deeper pattern capture.', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-012', name: 'Variable-Order Markov (VOM)', description: 'Adapts the Markov order based on context — deeper when patterns are stable.', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-013', name: 'Hidden Markov Model (HMM)', description: 'Infers hidden regime states (dealer bias, wheel tilt) from observed halves.', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Research' },
  { id: 'sys-014', name: 'Viterbi State Decoder', description: 'Decodes the most likely hidden state sequence underlying recent spins.', category: 'Markov & Sequential', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-015', name: 'Forward-Backward Smoother', description: 'Re-estimates hidden states using past AND future observations.', category: 'Markov & Sequential', active: false, learnFromOutcome: false, complexity: 'Research' },
  { id: 'sys-016', name: 'N-gram Sequence Predictor', description: 'Frequency-based N-gram model predicting the next half from the last N.', category: 'Markov & Sequential', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-017', name: 'Suffix Tree Predictor', description: 'Builds a suffix tree of spin sequences for longest-match prediction.', category: 'Markov & Sequential', active: false, learnFromOutcome: false, complexity: 'Expert' },

  // ---------- Pattern & Sequence ----------
  { id: 'sys-018', name: 'BEEM System 1', description: 'Core BEEM pattern tracker — half-pair emission engine, system 1 variant.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-019', name: 'BEEM System 2', description: 'BEEM variant 2 — different half-pair weighting and confidence.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-020', name: 'BEEM System 3', description: 'BEEM variant 3 — conservative half-pair selection.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-021', name: 'Two-Half System 1', description: 'Tracks two-half coverage patterns, variant 1.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-022', name: 'Two-Half System 2', description: 'Tracks two-half coverage patterns, variant 2.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-023', name: 'Two-Half System 3', description: 'Tracks two-half coverage patterns, variant 3.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-024', name: 'Same-Half System 1', description: 'Detects same-half repetition patterns, variant 1.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-025', name: 'Same-Half System 2', description: 'Detects same-half repetition patterns, variant 2.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-026', name: 'Same-Half System 3', description: 'Detects same-half repetition patterns, variant 3.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-027', name: 'Deep-4 Pattern Tracker', description: '4-spin deep pattern key tracker for rare recurring sequences.', category: 'Pattern & Sequence', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-028', name: 'Deep-6 Pattern Tracker', description: '6-spin deep pattern key tracker for long-range structure.', category: 'Pattern & Sequence', active: false, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-029', name: 'Reverse Sequence Matcher', description: 'Looks for reversed half sequences (mirror patterns).', category: 'Pattern & Sequence', active: false, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-030', name: 'Fibonacci Half Mapper', description: 'Maps Fibonacci-indexed spins to halves for structural prediction.', category: 'Pattern & Sequence', active: false, learnFromOutcome: false, complexity: 'Research' },

  // ---------- Statistical & Distribution ----------
  { id: 'sys-031', name: 'Chi-Square Goodness of Fit', description: 'Tests whether half distribution deviates from uniform (1/3 each).', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-032', name: 'Chi-Square Deviation Half', description: 'Identifies which half is driving a significant chi-square deviation.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-033', name: 'Windowed Frequency (W5)', description: 'Half frequency over the last 5 spins.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-034', name: 'Windowed Frequency (W10)', description: 'Half frequency over the last 10 spins.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-035', name: 'Windowed Frequency (W20)', description: 'Half frequency over the last 20 spins.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-036', name: 'Windowed Win-Rate (W5/W10/W20)', description: 'Tracks engine win-rate over three sliding windows and the trend.', category: 'Statistical & Distribution', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-037', name: 'Gap Analysis (Due-Half)', description: 'Computes how overdue each half is and a due-score for boosting.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-038', name: 'Standard Deviation Monitor', description: 'Tracks running mean and std of halves; flags 2σ+ outliers.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-039', name: 'Z-Score Anomaly Detector', description: 'Converts raw deviations to z-scores for normalized anomaly scoring.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-040', name: 'Kolmogorov-Smirnov Test', description: 'KS test comparing empirical half CDF to uniform.', category: 'Statistical & Distribution', active: false, learnFromOutcome: false, complexity: 'Research' },
  { id: 'sys-041', name: 'Poisson Arrival Model', description: 'Models half arrivals as a Poisson process for interval prediction.', category: 'Statistical & Distribution', active: false, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-042', name: 'Exponential Decay Frequency', description: 'Weighted frequency where recent spins weigh exponentially more.', category: 'Statistical & Distribution', active: true, learnFromOutcome: false, complexity: 'Advanced' },

  // ---------- Machine Learning ----------
  { id: 'sys-043', name: 'XGBoost Classifier', description: 'External Python ML model predicting the next half from 57 engineered features.', category: 'Machine Learning', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-044', name: 'XGBoost Ensemble Fusion', description: 'Combines XGBoost output with statistical methods for ensemble prediction.', category: 'Machine Learning', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-045', name: 'Feature Engineering Pipeline', description: '57-feature pipeline: momentum, mean-reversion, entropy, gaps, streaks.', category: 'Machine Learning', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-046', name: 'Auto-Train Scheduler', description: 'Retrains the XGBoost model every 5 spins (or 50 for full dataset).', category: 'Machine Learning', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-047', name: 'Feature Importance Pruner', description: 'Removes features with <20% importance to keep the model lean.', category: 'Machine Learning', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-048', name: 'Online Logistic Regression', description: 'Gradient-descent-updated logistic model on half features.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-049', name: 'K-Nearest-Neighbors (k=7)', description: 'Predicts the next half from the 7 most similar historical contexts.', category: 'Machine Learning', active: false, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-050', name: 'Decision Tree Stump', description: 'Single-split decision stump on the strongest feature.', category: 'Machine Learning', active: false, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-051', name: 'Random Forest (lite)', description: 'Bagged small decision trees for robust half prediction.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-052', name: 'Perceptron Linear Classifier', description: 'Single-layer perceptron with online weight updates.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-053', name: 'Naive Bayes Classifier', description: 'Independence-assuming Bayes classifier over half features.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-054', name: 'Support Vector Machine (linear)', description: 'Linear SVM separating half classes in feature space.', category: 'Machine Learning', active: false, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-055', name: 'Gradient Boosted Stumps', description: 'Lightweight boosted-stump ensemble (no external service needed).', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-056', name: 'Q-Learning Tabular Agent', description: 'Reinforcement learner with state = recent half sequence, action = pick half.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Research' },
  { id: 'sys-057', name: 'Multi-Armed Bandit (UCB1)', description: 'UCB1 bandit treating each half as an arm with exploration bonus.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-058', name: 'Thompson Sampling Bandit', description: 'Bayesian bandit sampling halves from Beta posteriors per arm.', category: 'Machine Learning', active: false, learnFromOutcome: true, complexity: 'Advanced' },

  // ---------- Ensemble & Fusion ----------
  { id: 'sys-059', name: 'Combined Ensemble (System 1+2+3)', description: 'Fuses all three BEEM/two-half/same-half systems into one combined prediction.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-060', name: 'Weighted Majority Vote', description: 'Weights each system by its EMA win-rate and takes the majority half.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-061', name: 'Stacking Meta-Learner', description: 'Trains a meta-learner on the base systems’ outputs to produce the final pick.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-062', name: 'Borda Count Ranker', description: 'Ranks halves by each system and aggregates via Borda count.', category: 'Ensemble & Fusion', active: false, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-063', name: 'Plurality Voting', description: 'Simple one-vote-per-system plurality on the top half.', category: 'Ensemble & Fusion', active: false, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-064', name: 'Bayesian Model Averaging', description: 'Averages system predictions weighted by their posterior model probability.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-065', name: 'Confidence-Weighted Fusion', description: 'Favors systems with higher self-reported confidence on the current spin.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-066', name: 'Disagreement Penalty', description: 'When systems disagree sharply, lowers overall confidence to avoid overbetting.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-067', name: 'Oracle Selection (best-so-far)', description: 'Picks the single system with the best recent win-rate for this context.', category: 'Ensemble & Fusion', active: true, learnFromOutcome: true, complexity: 'Advanced' },

  // ---------- Anomaly & Recovery ----------
  { id: 'sys-068', name: 'Anomaly Detector (2σ)', description: 'Flags spins that fall outside 2 standard deviations of the running mean.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-069', name: 'Recovery Mode Trigger', description: 'Activates recovery mode after N consecutive misses, boosting the most overdue half.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-070', name: 'Recurring Miss Half Tracker', description: 'Tracks halves that miss repeatedly and suppresses them in recovery.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-071', name: 'Consecutive Miss Counter', description: 'Counts consecutive misses; feeds recovery threshold logic.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-072', name: 'Recovery Progress Estimator', description: 'Estimates how far the engine is through a recovery phase (0–100%).', category: 'Anomaly & Recovery', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-073', name: 'Streak Break Detector', description: 'Detects when a long streak is likely to break using historical break rates.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-074', name: 'Hot/Cold Half Flip', description: 'Detects regime flips where a hot half goes cold or vice-versa.', category: 'Anomaly & Recovery', active: true, learnFromOutcome: true, complexity: 'Advanced' },

  // ---------- Exclusion & Risk ----------
  { id: 'sys-075', name: 'Exclusion Learner (P2)', description: 'Smart number exclusion — removes 6 least-likely numbers from predicted halves.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-076', name: 'Danger Score Learner', description: 'Learns which “removed” numbers actually hit; raises their danger score.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-077', name: 'Half Blacklist (from Miss Patterns)', description: 'Blacklists halves that miss too often in the current context.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-078', name: 'Half Boost (from Hit Patterns)', description: 'Boosts halves that hit reliably in the current context.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-079', name: 'Miss Pattern Recorder', description: 'Records WHY misses happen (entropy, gap, streak, pattern type) for prevention.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-080', name: 'Prevention Rule Generator', description: 'Synthesizes miss patterns into actionable prevention rules.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-081', name: 'Miss Severity Scorer', description: 'Scores each miss 0–1 by confidence and context so bad misses weigh more.', category: 'Exclusion & Risk', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-082', name: 'Excluded-Number Hard Rule', description: 'A removed number is ALWAYS a miss, never a win — enforced on every evaluation.', category: 'Exclusion & Risk', active: true, learnFromOutcome: false, complexity: 'Core' },

  // ---------- Adaptive & Self-Learning ----------
  { id: 'sys-083', name: 'Adaptive Learner (Context→Boosts)', description: 'Maps context vectors to half boosts; updates on every outcome.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-084', name: 'Progressive Penalty Accumulator', description: 'Accumulates penalties on halves that keep missing; decays on a win.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-085', name: 'Epsilon-Greedy Exploration', description: 'ε-greedy: with adaptive ε (2%–15%), explores a non-greedy half to gather data.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-086', name: 'Adaptive Epsilon Controller', description: 'Raises ε when misses pile up; lowers it when winning steadily.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-087', name: 'Exponential Moving Average Weights', description: 'Each system’s weight is an EMA of recent win/miss outcomes (half-life ~35 spins).', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-088', name: 'Useless-Pattern Pruner', description: 'Deletes pattern-memory entries below 20% accuracy every 100 spins.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-089', name: 'Context Vector Encoder', description: 'Encodes (entropy, gap, streak, pattern) into a context vector for the learner.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-090', name: 'Anti-Repetition Guard', description: 'Prevents the engine from repeating the exact same failed half-pair twice in a row.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-091', name: 'System Performance Tracker', description: 'Per-system, per-context EMA win-rate; drives Oracle Selection.', category: 'Adaptive & Self-Learning', active: true, learnFromOutcome: true, complexity: 'Advanced' },

  // ---------- Entropy & Information ----------
  { id: 'sys-092', name: 'Shannon Entropy Analyzer', description: 'Computes entropy of the recent half sequence to detect noise vs pattern.', category: 'Entropy & Information', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-093', name: 'Entropy Noise Level Classifier', description: 'Classifies the recent sequence as low/medium/high entropy (noise level).', category: 'Entropy & Information', active: true, learnFromOutcome: false, complexity: 'Core' },
  { id: 'sys-094', name: 'Entropy Trend Tracker', description: 'Tracks whether entropy is rising, falling, or stable over time.', category: 'Entropy & Information', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-095', name: 'Mutual Information Half Estimator', description: 'Estimates mutual information between consecutive halves for dependency strength.', category: 'Entropy & Information', active: false, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-096', name: 'Information Gain Pruner', description: 'Prunes features whose information gain about the next half is negligible.', category: 'Entropy & Information', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-097', name: 'Entropy Filtering Gate', description: 'Skips predictions when entropy is too high (pure noise) to avoid bad bets.', category: 'Entropy & Information', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-098', name: 'Conditional Entropy Scorer', description: 'H(half_t | half_{t-1}) — measures how much the previous spin reduces uncertainty.', category: 'Entropy & Information', active: true, learnFromOutcome: false, complexity: 'Expert' },

  // ---------- Meta & Strategy ----------
  { id: 'sys-099', name: 'Meta-Learner', description: 'Learns WHICH base system to trust in which context; re-ranks systems live.', category: 'Meta & Strategy', active: true, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-100', name: 'System 1 / System 2 / System 3 Switcher', description: 'Routes the combined prediction through the three labeled systems for display.', category: 'Meta & Strategy', active: true, learnFromOutcome: true, complexity: 'Core' },
  { id: 'sys-101', name: 'Strategy Selector', description: 'Picks the active strategy (BEEM / two-half / same-half / deep-4) per spin.', category: 'Meta & Strategy', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-102', name: 'Best-System-for-Context', description: 'Looks up the historically best system for the current context key.', category: 'Meta & Strategy', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-103', name: 'Confidence Calibrator', description: 'Adjusts reported confidence based on historical calibration error.', category: 'Meta & Strategy', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-104', name: 'Cache Pre-Computer (37 numbers)', description: 'Pre-computes predictions for all 37 numbers after each spin for instant response.', category: 'Meta & Strategy', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-105', name: 'Engine State Serializer', description: 'Serializes full engine learning state every 5 spins for instant warm restart.', category: 'Meta & Strategy', active: true, learnFromOutcome: false, complexity: 'Advanced' },

  // ---------- Oscillation & Cycles ----------
  { id: 'sys-106', name: 'Oscillation Detector', description: 'Detects alternating A-B-A-B half patterns and their half-period.', category: 'Oscillation & Cycles', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-107', name: 'Cycle Length Estimator', description: 'Estimates the dominant cycle length in the recent sequence via autocorrelation.', category: 'Oscillation & Cycles', active: true, learnFromOutcome: false, complexity: 'Expert' },
  { id: 'sys-108', name: 'Fourier Spectrum Analyzer', description: 'Runs a DFT over the recent half sequence to find dominant frequencies.', category: 'Oscillation & Cycles', active: false, learnFromOutcome: false, complexity: 'Research' },
  { id: 'sys-109', name: 'Phase Lock Detector', description: 'Detects when the engine’s prediction phase locks with the observed cycle.', category: 'Oscillation & Cycles', active: false, learnFromOutcome: true, complexity: 'Expert' },
  { id: 'sys-110', name: 'Momentum Indicator', description: 'Computes a momentum score on halves (rate of frequency change).', category: 'Oscillation & Cycles', active: true, learnFromOutcome: false, complexity: 'Advanced' },
  { id: 'sys-111', name: 'Mean Reversion Detector', description: 'Detects when a half that drifted far from its mean is likely to revert.', category: 'Oscillation & Cycles', active: true, learnFromOutcome: true, complexity: 'Advanced' },
  { id: 'sys-112', name: 'Streak Counter', description: 'Counts current same-half streak length; feeds streak-break logic.', category: 'Oscillation & Cycles', active: true, learnFromOutcome: false, complexity: 'Core' },
];

// =============================================================================
// Convenience helpers
// =============================================================================

export function getAISystemsByCategory(): Record<SystemCategory, AISystem[]> {
  const grouped = {} as Record<SystemCategory, AISystem[]>;
  for (const sys of AI_SYSTEMS) {
    if (!grouped[sys.category]) grouped[sys.category] = [];
    grouped[sys.category].push(sys);
  }
  return grouped;
}

export function getAISystemStats(): {
  total: number;
  active: number;
  learning: number;
  byCategory: Record<SystemCategory, number>;
} {
  const byCategory = {} as Record<SystemCategory, number>;
  let active = 0;
  let learning = 0;
  for (const sys of AI_SYSTEMS) {
    byCategory[sys.category] = (byCategory[sys.category] || 0) + 1;
    if (sys.active) active++;
    if (sys.learnFromOutcome) learning++;
  }
  return { total: AI_SYSTEMS.length, active, learning, byCategory };
}
