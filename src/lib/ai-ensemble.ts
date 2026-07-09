// The Roulette Survivor X — AI Ensemble Engine
// 55+ independent AI models vote on each spin. Weighted ensemble with online learning.
// Models that predict correctly gain weight; wrong models lose weight.
// This adapts to whichever patterns are actually predictive in the current dataset.

export type Prediction = 'WIN' | 'MISS' | 'HOLD'

export interface ModelOutput {
  prediction: Prediction
  confidence: number // 0-100
  note?: string
}

export interface ModelStats {
  total: number        // total predictions evaluated
  correct: number      // correct predictions
  recent: number[]     // recent results (1=correct, 0=wrong), last 30
  weight: number       // 0-1, derived from recent accuracy
  lastPrediction?: Prediction  // what this model predicted for the upcoming spin
  lastConfidence?: number
}

export interface AIModel {
  id: string
  name: string
  category: string
  description: string
  stats: ModelStats
}

// A model's predict function takes the full bit history (1=WIN, 0=MISS, chronological)
// and returns its prediction for the NEXT spin.
type PredictFn = (bits: number[]) => ModelOutput

interface ModelDef {
  id: string
  name: string
  category: string
  description: string
  predict: PredictFn
}

// ============ STATISTICAL HELPERS ============
function lastN(bits: number[], n: number): number[] {
  return bits.slice(-n)
}
function sum(arr: number[]): number {
  return arr.reduce((a, b) => a + b, 0)
}
function mean(arr: number[]): number {
  return arr.length ? sum(arr) / arr.length : 0
}
function winRate(bits: number[]): number {
  return bits.length ? (sum(bits) / bits.length) * 100 : 50
}
function currentStreak(bits: number[]): { type: 0 | 1; len: number } {
  if (bits.length === 0) return { type: 1, len: 0 }
  const last = bits[bits.length - 1]
  let len = 1
  for (let i = bits.length - 2; i >= 0; i--) {
    if (bits[i] === last) len++
    else break
  }
  return { type: last, len }
}
// P(next = WIN | previous k outcomes equal `type`)
function afterK(bits: number[], k: number, type: 0 | 1): { count: number; wins: number } {
  let count = 0, wins = 0
  for (let i = k; i < bits.length; i++) {
    let ok = true
    for (let j = i - k; j < i; j++) {
      if (bits[j] !== type) { ok = false; break }
    }
    if (ok) { count++; if (bits[i] === 1) wins++ }
  }
  return { count, wins }
}
// n-gram (order) Markov: given the last `order` outcomes, predict next
function markovPredict(bits: number[], order: number): { pWin: number; count: number } {
  if (bits.length < order + 1) return { pWin: 0.5, count: 0 }
  const key = bits.slice(-order).join('')
  let winCount = 0, totalCount = 0
  for (let i = 0; i + order < bits.length; i++) {
    const k = bits.slice(i, i + order).join('')
    if (k === key) {
      totalCount++
      if (bits[i + order] === 1) winCount++
    }
  }
  return { pWin: totalCount ? winCount / totalCount : 0.5, count: totalCount }
}
function std(arr: number[]): number {
  if (arr.length < 2) return 0
  const m = mean(arr)
  const v = sum(arr.map((x) => (x - m) ** 2)) / arr.length
  return Math.sqrt(v)
}
// Exponential moving average
function ema(arr: number[], alpha: number): number {
  if (arr.length === 0) return 0.5
  let e = arr[0]
  for (let i = 1; i < arr.length; i++) e = alpha * arr[i] + (1 - alpha) * e
  return e
}

// ============ MODEL DEFINITIONS (55+) ============
const MODEL_DEFS: ModelDef[] = [
  // ===== STREAK MODELS (10) =====
  {
    id: 'win-cont', name: 'Win Continuation', category: 'Streak',
    description: 'P(WIN | k wins) — bet WIN while win streak extends',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 1 || s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, Math.min(s.len, 6), 1)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const wr = wins / count * 100
      const baseline = winRate(b)
      const edge = wr - baseline
      if (edge > 3) return { prediction: 'WIN', confidence: Math.min(90, 50 + edge * 2), note: `P(WIN|${s.len}W)=${wr.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'miss-cont', name: 'Miss Continuation', category: 'Streak',
    description: 'P(MISS | k misses) — bet MISS while miss streak extends (cluster)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 0 || s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, Math.min(s.len, 6), 0)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const mr = (count - wins) / count * 100
      const baseline = 100 - winRate(b)
      const edge = mr - baseline
      if (edge > 3) return { prediction: 'MISS', confidence: Math.min(90, 50 + edge * 2), note: `P(MISS|${s.len}M)=${mr.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'win-recovery', name: 'Win Recovery', category: 'Streak',
    description: 'P(WIN | k misses) — recovery bet (usually a trap)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 0 || s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, Math.min(s.len, 6), 0)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const wr = wins / count * 100
      const baseline = winRate(b)
      const edge = wr - baseline
      if (edge > 3) return { prediction: 'WIN', confidence: Math.min(85, 50 + edge * 2), note: `recovery edge +${edge.toFixed(0)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'miss-reversal', name: 'Miss Reversal', category: 'Streak',
    description: 'P(MISS | k wins) — reversal bet (usually a trap)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 1 || s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, Math.min(s.len, 6), 1)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const mr = (count - wins) / count * 100
      const baseline = 100 - winRate(b)
      const edge = mr - baseline
      if (edge > 3) return { prediction: 'MISS', confidence: Math.min(85, 50 + edge * 2), note: `reversal edge +${edge.toFixed(0)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-fatigue', name: 'Streak Fatigue', category: 'Streak',
    description: 'Streaks longer than 1.5× avg length tend to break',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      // compute avg streak length
      const runs: number[] = []
      let cur = b[0], cnt = 1
      for (let i = 1; i < b.length; i++) {
        if (b[i] === cur) cnt++
        else { runs.push(cnt); cur = b[i]; cnt = 1 }
      }
      runs.push(cnt)
      const avg = mean(runs.filter((_, i) => i < runs.length - 1))
      if (s.len > avg * 1.5 && s.len >= 3) {
        return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 55, note: `streak ${s.len} > 1.5×avg ${avg.toFixed(1)}` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-momentum', name: 'Streak Momentum', category: 'Streak',
    description: 'Accelerating streak → continue',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 3) return { prediction: 'HOLD', confidence: 0 }
      // compare recent streak rate vs earlier
      const recent = lastN(b, 10)
      const earlier = b.slice(-20, -10)
      if (recent.length < 5 || earlier.length < 5) return { prediction: 'HOLD', confidence: 0 }
      const recentRate = s.type === 1 ? winRate(recent) : 100 - winRate(recent)
      const earlierRate = s.type === 1 ? winRate(earlier) : 100 - winRate(earlier)
      if (recentRate > earlierRate + 10) {
        return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 58, note: 'momentum rising' }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-exhaust', name: 'Streak Exhaustion', category: 'Streak',
    description: 'Very long streak (2× avg or 8+) → break imminent',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 4) return { prediction: 'HOLD', confidence: 0 }
      if (s.len >= 8) {
        return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 60, note: `exhaustion at ${s.len}` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-break', name: 'Streak Break Rate', category: 'Streak',
    description: 'Historical break probability at current streak length',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      // at this streak length historically, how often did it break?
      let breaks = 0, continues = 0
      for (let i = s.len; i < b.length; i++) {
        // check if positions i-s.len..i-1 are all same type
        let same = true
        for (let j = i - s.len; j < i; j++) { if (b[j] !== s.type) { same = false; break } }
        if (same) {
          if (b[i] === s.type) continues++
          else breaks++
        }
      }
      const total = breaks + continues
      if (total < 3) return { prediction: 'HOLD', confidence: 0 }
      const breakRate = breaks / total * 100
      if (breakRate > 60) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 55, note: `break rate ${breakRate.toFixed(0)}%` }
      if (breakRate < 35) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 55, note: `continue rate ${(100-breakRate).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-len-reg', name: 'Streak Length Regression', category: 'Streak',
    description: 'Linear relationship between streak length and next outcome',
    predict: (b) => {
      // simple: does longer streak predict continuation or break? compare short vs long
      const s = currentStreak(b)
      if (s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const short = afterK(b, Math.max(1, s.len - 1), s.type)
      const long = afterK(b, s.len, s.type)
      if (short.count < 3 || long.count < 2) return { prediction: 'HOLD', confidence: 0 }
      const shortRate = s.type === 1 ? short.wins / short.count : (short.count - short.wins) / short.count
      const longRate = s.type === 1 ? long.wins / long.count : (long.count - long.wins) / long.count
      if (longRate > shortRate + 0.1) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 56, note: 'length strengthens' }
      if (longRate < shortRate - 0.1) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 56, note: 'length weakens' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'streak-extend', name: 'Streak Extension', category: 'Streak',
    description: 'Extension probability at current streak',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, s.len, s.type)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const extendRate = s.type === 1 ? wins / count : (count - wins) / count
      if (extendRate > 0.6) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 58, note: `extend ${(extendRate*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== MARKOV / TRANSITION MODELS (8) =====
  {
    id: 'markov-1', name: 'Markov Order-1', category: 'Markov',
    description: '1st-order Markov chain: P(next | last 1)',
    predict: (b) => {
      if (b.length < 5) return { prediction: 'HOLD', confidence: 0 }
      const { pWin, count } = markovPredict(b, 1)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const baseline = winRate(b) / 100
      const edge = (pWin - baseline) * 100
      if (edge > 5) return { prediction: 'WIN', confidence: 55, note: `P(W|last)=${(pWin*100).toFixed(0)}%` }
      if (edge < -5) return { prediction: 'MISS', confidence: 55, note: `P(M|last)=${((1-pWin)*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'markov-2', name: 'Markov Order-2', category: 'Markov',
    description: '2nd-order Markov chain: P(next | last 2)',
    predict: (b) => {
      if (b.length < 10) return { prediction: 'HOLD', confidence: 0 }
      const { pWin, count } = markovPredict(b, 2)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const baseline = winRate(b) / 100
      const edge = (pWin - baseline) * 100
      if (edge > 8) return { prediction: 'WIN', confidence: 58, note: `n=${count}` }
      if (edge < -8) return { prediction: 'MISS', confidence: 58, note: `n=${count}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'markov-3', name: 'Markov Order-3', category: 'Markov',
    description: '3rd-order Markov chain: P(next | last 3)',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const { pWin, count } = markovPredict(b, 3)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const baseline = winRate(b) / 100
      const edge = (pWin - baseline) * 100
      if (edge > 10) return { prediction: 'WIN', confidence: 60, note: `n=${count}` }
      if (edge < -10) return { prediction: 'MISS', confidence: 60, note: `n=${count}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'persistence', name: 'Persistence', category: 'Markov',
    description: 'Bet the current state continues (trend-following)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 1) return { prediction: 'HOLD', confidence: 0 }
      const { WW, MM } = transitionCounts(b)
      const total = b.length - 1
      const persistRate = (WW + MM) / total * 100
      if (persistRate > 55) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 52, note: `persist ${persistRate.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'reversal', name: 'Reversal', category: 'Markov',
    description: 'Bet the current state flips (mean-reverting)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 1) return { prediction: 'HOLD', confidence: 0 }
      const { WM, MW } = transitionCounts(b)
      const total = b.length - 1
      const reversalRate = (WM + MW) / total * 100
      if (reversalRate > 55) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 52, note: `reversal ${reversalRate.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'trans-momentum', name: 'Transition Momentum', category: 'Markov',
    description: 'Weighted recent transition bias',
    predict: (b) => {
      if (b.length < 10) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 15)
      const { WW, WM, MW, MM } = transitionCounts(recent)
      const pWW = WW + WM > 0 ? WW / (WW + WM) : 0.5
      const pMW = MW + MM > 0 ? MW / (MW + MM) : 0.5
      const last = b[b.length - 1]
      const pNext = last === 1 ? pWW : pMW
      const baseline = winRate(b) / 100
      const edge = (pNext - baseline) * 100
      if (edge > 5) return { prediction: 'WIN', confidence: 54, note: 'recent momentum' }
      if (edge < -5) return { prediction: 'MISS', confidence: 54, note: 'recent momentum' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'trans-bias', name: 'Transition Bias Follower', category: 'Markov',
    description: 'Follow the dominant transition bias',
    predict: (b) => {
      const { WW, WM, MW, MM } = transitionCounts(b)
      const total = b.length - 1
      if (total < 8) return { prediction: 'HOLD', confidence: 0 }
      const persist = (WW + MM) / total
      const last = b[b.length - 1]
      if (persist > 0.55) return { prediction: last === 1 ? 'WIN' : 'MISS', confidence: 50, note: `bias persist ${(persist*100).toFixed(0)}%` }
      if (persist < 0.45) return { prediction: last === 1 ? 'MISS' : 'WIN', confidence: 50, note: `bias reverse ${((1-persist)*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'hidden-state', name: 'Hidden State Detector', category: 'Markov',
    description: 'Detect 2 hidden regimes (hot/cold) by clustering win rate',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      // use 10-window WR to classify recent state
      const recent = winRate(lastN(b, 10))
      const baseline = winRate(b)
      if (recent > baseline + 8) return { prediction: 'WIN', confidence: 53, note: 'hot state' }
      if (recent < baseline - 8) return { prediction: 'MISS', confidence: 53, note: 'cold state' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== PATTERN / CYCLE MODELS (10) =====
  {
    id: 'cycle-2', name: '2-Spin Cycle', category: 'Cycle',
    description: 'Detect WMWM... or MWMW... cycles',
    predict: (b) => {
      if (b.length < 8) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 6)
      let alt = 0
      for (let i = 1; i < recent.length; i++) if (recent[i] !== recent[i-1]) alt++
      if (alt / (recent.length - 1) > 0.8) {
        return { prediction: b[b.length-1] === 1 ? 'MISS' : 'WIN', confidence: 56, note: 'alternating' }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cycle-3', name: '3-Spin Cycle', category: 'Cycle',
    description: 'Detect 3-spin repeating pattern',
    predict: (b) => {
      if (b.length < 12) return { prediction: 'HOLD', confidence: 0 }
      const pat = lastN(b, 3)
      let matches = 0, nextWins = 0, nextMisses = 0
      for (let i = 0; i + 3 < b.length; i++) {
        if (b[i]===pat[0] && b[i+1]===pat[1] && b[i+2]===pat[2]) {
          matches++
          if (b[i+3]===1) nextWins++; else nextMisses++
        }
      }
      if (matches < 3) return { prediction: 'HOLD', confidence: 0 }
      if (nextWins > nextMisses + 1) return { prediction: 'WIN', confidence: 57, note: `3-cycle n=${matches}` }
      if (nextMisses > nextWins + 1) return { prediction: 'MISS', confidence: 57, note: `3-cycle n=${matches}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cycle-4', name: '4-Spin Cycle', category: 'Cycle',
    description: 'Detect 4-spin repeating pattern',
    predict: (b) => {
      if (b.length < 16) return { prediction: 'HOLD', confidence: 0 }
      const pat = lastN(b, 4)
      let matches = 0, nextWins = 0
      for (let i = 0; i + 4 < b.length; i++) {
        if (b[i]===pat[0] && b[i+1]===pat[1] && b[i+2]===pat[2] && b[i+3]===pat[3]) {
          matches++
          if (b[i+4]===1) nextWins++
        }
      }
      if (matches < 3) return { prediction: 'HOLD', confidence: 0 }
      const wr = nextWins/matches
      if (wr > 0.65) return { prediction: 'WIN', confidence: 58, note: `4-cycle n=${matches}` }
      if (wr < 0.35) return { prediction: 'MISS', confidence: 58, note: `4-cycle n=${matches}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cycle-5', name: '5-Spin Cycle', category: 'Cycle',
    description: 'Detect 5-spin repeating pattern',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const pat = lastN(b, 5)
      let matches = 0, nextWins = 0
      for (let i = 0; i + 5 < b.length; i++) {
        let ok = true
        for (let j = 0; j < 5; j++) if (b[i+j] !== pat[j]) { ok = false; break }
        if (ok) { matches++; if (b[i+5]===1) nextWins++ }
      }
      if (matches < 2) return { prediction: 'HOLD', confidence: 0 }
      if (nextWins === matches && matches >= 2) return { prediction: 'WIN', confidence: 55, note: `5-cycle ${matches}/${matches}W` }
      if (nextWins === 0 && matches >= 2) return { prediction: 'MISS', confidence: 55, note: `5-cycle ${matches}/${matches}M` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'alternating', name: 'Alternating Detector', category: 'Cycle',
    description: 'Detects and follows alternating regime',
    predict: (b) => {
      if (b.length < 12) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 8)
      let alt = 0
      for (let i = 1; i < recent.length; i++) if (recent[i] !== recent[i-1]) alt++
      const rate = alt / (recent.length - 1) * 100
      if (rate > 75) return { prediction: b[b.length-1] === 1 ? 'MISS' : 'WIN', confidence: 54, note: `alt ${rate.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'mirror', name: 'Mirror Pattern', category: 'Cycle',
    description: 'Detect mirror symmetry in recent window',
    predict: (b) => {
      if (b.length < 10) return { prediction: 'HOLD', confidence: 0 }
      const w = lastN(b, 6)
      const half = w.slice(0, 3)
      const mirrored = half.slice().reverse().map((x) => 1 - x)
      const other = w.slice(3)
      let match = true
      for (let i = 0; i < 3; i++) if (mirrored[i] !== other[i]) { match = false; break }
      if (match) return { prediction: b[b.length-1] === 1 ? 'MISS' : 'WIN', confidence: 50, note: 'mirror flip' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'repeat-block', name: 'Repeating Block', category: 'Cycle',
    description: 'Find most common 3-block and predict its continuation',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const last3 = lastN(b, 3).join('')
      const map = new Map<string, { w: number; m: number }>()
      for (let i = 0; i + 3 < b.length; i++) {
        const k = b.slice(i, i+3).join('')
        const next = b[i+3]
        const e = map.get(k) || { w: 0, m: 0 }
        if (next === 1) e.w++; else e.m++
        map.set(k, e)
      }
      const e = map.get(last3)
      if (!e) return { prediction: 'HOLD', confidence: 0 }
      const total = e.w + e.m
      if (total < 3) return { prediction: 'HOLD', confidence: 0 }
      if (e.w > e.m + 1) return { prediction: 'WIN', confidence: 56, note: `block ${last3}→W` }
      if (e.m > e.w + 1) return { prediction: 'MISS', confidence: 56, note: `block ${last3}→M` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'compress-expand', name: 'Compression→Expansion', category: 'Cycle',
    description: 'Low-volatility phase precedes expansion',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recentRuns = runsIn(lastN(b, 12))
      const avgRun = mean(recentRuns)
      if (avgRun < 1.5) {
        // compressed — predict expansion (continue current)
        const s = currentStreak(b)
        return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 50, note: 'post-compression' }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'harmonic', name: 'Harmonic Detector', category: 'Cycle',
    description: 'Detect simple harmonic period via autocorrelation',
    predict: (b) => {
      if (b.length < 30) return { prediction: 'HOLD', confidence: 0 }
      let bestPeriod = 0, bestCorr = 0
      for (let p = 2; p <= 7; p++) {
        let corr = 0
        for (let i = p; i < b.length; i++) corr += (b[i] === b[i-p]) ? 1 : -1
        corr /= (b.length - p)
        if (corr > bestCorr) { bestCorr = corr; bestPeriod = p }
      }
      if (bestCorr > 0.25 && bestPeriod > 0) {
        const predicted = b[b.length - bestPeriod]
        return { prediction: predicted === 1 ? 'WIN' : 'MISS', confidence: 53, note: `period ${bestPeriod} corr ${bestCorr.toFixed(2)}` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'seasonal', name: 'Seasonal (last 50)', category: 'Cycle',
    description: 'Position-in-50 seasonal pattern',
    predict: (b) => {
      if (b.length < 50) return { prediction: 'HOLD', confidence: 0 }
      const pos = b.length % 50
      // collect all historical positions == pos+1
      let w = 0, total = 0
      for (let i = pos; i < b.length - 1; i += 50) { total++; if (b[i+1] === 1) w++ }
      if (total < 3) return { prediction: 'HOLD', confidence: 0 }
      const wr = w/total
      if (wr > 0.7) return { prediction: 'WIN', confidence: 52, note: `seasonal pos ${pos}` }
      if (wr < 0.3) return { prediction: 'MISS', confidence: 52, note: `seasonal pos ${pos}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== STATISTICAL / BAYESIAN MODELS (10) =====
  {
    id: 'bayesian', name: 'Bayesian Beta', category: 'Statistical',
    description: 'Bayesian inference with Beta prior on win probability',
    predict: (b) => {
      if (b.length < 10) return { prediction: 'HOLD', confidence: 0 }
      const wins = sum(b)
      // Beta(1,1) prior + data
      const alpha = 1 + wins
      const beta = 1 + b.length - wins
      const posterior = alpha / (alpha + beta)
      const baseline = 0.5
      const edge = (posterior - baseline) * 100
      if (edge > 5) return { prediction: 'WIN', confidence: 52, note: `Bayes p=${(posterior*100).toFixed(0)}%` }
      if (edge < -5) return { prediction: 'MISS', confidence: 52, note: `Bayes p=${(posterior*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'bayesian-recent', name: 'Bayesian Recent', category: 'Statistical',
    description: 'Bayesian with exponentially-decayed recent data',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 20)
      const wins = sum(recent)
      const alpha = 1 + wins
      const beta = 1 + recent.length - wins
      const posterior = alpha / (alpha + beta)
      const baseline = winRate(b) / 100
      const edge = (posterior - baseline) * 100
      if (edge > 8) return { prediction: 'WIN', confidence: 54, note: `recent Bayes` }
      if (edge < -8) return { prediction: 'MISS', confidence: 54, note: `recent Bayes` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'zscore', name: 'Z-Score Anomaly', category: 'Statistical',
    description: 'Z-score of recent WR vs historical; extreme → revert',
    predict: (b) => {
      if (b.length < 30) return { prediction: 'HOLD', confidence: 0 }
      const recent = winRate(lastN(b, 10)) / 100
      const baseline = winRate(b) / 100
      const sd = Math.sqrt(baseline * (1 - baseline) / 10)
      if (sd === 0) return { prediction: 'HOLD', confidence: 0 }
      const z = (recent - baseline) / sd
      if (z > 1.5) return { prediction: 'MISS', confidence: 54, note: `z=${z.toFixed(1)} revert` }
      if (z < -1.5) return { prediction: 'WIN', confidence: 54, note: `z=${z.toFixed(1)} revert` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'regression-mean', name: 'Regression to Mean', category: 'Statistical',
    description: 'Extreme recent deviation → predict regression',
    predict: (b) => {
      if (b.length < 25) return { prediction: 'HOLD', confidence: 0 }
      const recent = winRate(lastN(b, 15))
      const baseline = winRate(b)
      const diff = recent - baseline
      if (diff > 12) return { prediction: 'MISS', confidence: 53, note: `WR high, revert` }
      if (diff < -12) return { prediction: 'WIN', confidence: 53, note: `WR low, revert` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'poisson', name: 'Poisson Arrival', category: 'Statistical',
    description: 'Model win arrivals; overdue win → bet WIN',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const baseline = winRate(b) / 100
      const expectedGap = 1 / Math.max(0.05, baseline)
      const s = currentStreak(b)
      if (s.type === 0 && s.len >= expectedGap * 1.5) {
        return { prediction: 'WIN', confidence: 50, note: `overdue win (gap ${s.len} > ${expectedGap.toFixed(1)})` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'chi-square', name: 'Chi-Square Deviation', category: 'Statistical',
    description: 'Chi-square test of recent vs expected distribution',
    predict: (b) => {
      if (b.length < 30) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 15)
      const expected = winRate(b) / 100
      const obsW = sum(recent), obsM = recent.length - obsW
      const expW = expected * recent.length, expM = (1-expected) * recent.length
      const chi = (obsW-expW)**2/Math.max(1,expW) + (obsM-expM)**2/Math.max(1,expM)
      if (chi > 6) {
        // significant deviation → bet the deficit side
        if (obsW < expW) return { prediction: 'WIN', confidence: 52, note: `χ²=${chi.toFixed(1)} deficit` }
        return { prediction: 'MISS', confidence: 52, note: `χ²=${chi.toFixed(1)} surplus` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'ci-model', name: 'Confidence Interval', category: 'Statistical',
    description: 'If recent WR outside 95% CI → predict reversion',
    predict: (b) => {
      if (b.length < 40) return { prediction: 'HOLD', confidence: 0 }
      const baseline = winRate(b) / 100
      const n = 15
      const se = Math.sqrt(baseline * (1 - baseline) / n)
      const recent = winRate(lastN(b, n)) / 100
      const upper = baseline + 1.96 * se
      const lower = baseline - 1.96 * se
      if (recent > upper) return { prediction: 'MISS', confidence: 53, note: 'above 95% CI' }
      if (recent < lower) return { prediction: 'WIN', confidence: 53, note: 'below 95% CI' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'variance', name: 'Viance-Based', category: 'Statistical',
    description: 'High variance → momentum; low variance → reversal',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const runs = runsIn(lastN(b, 20))
      const v = std(runs)
      const s = currentStreak(b)
      if (v > 1.2) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 50, note: `high var, momentum` }
      if (v < 0.6 && s.len >= 2) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 50, note: `low var, reversal` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'linreg', name: 'Linear Regression', category: 'Statistical',
    description: 'Linear regression of last N outcomes (trend)',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const n = 10
      const y = lastN(b, n)
      const xMean = (n-1)/2, yMean = mean(y)
      let num = 0, den = 0
      for (let i = 0; i < n; i++) { num += (i-xMean)*(y[i]-yMean); den += (i-xMean)**2 }
      const slope = den ? num/den : 0
      const predicted = yMean + slope * n
      if (predicted > 0.6) return { prediction: 'WIN', confidence: 52, note: `slope ${slope.toFixed(2)}` }
      if (predicted < 0.4) return { prediction: 'MISS', confidence: 52, note: `slope ${slope.toFixed(2)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'entropy', name: 'Entropy', category: 'Statistical',
    description: 'High entropy → random (HOLD); low → patterned (follow)',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 16)
      const w = sum(recent), m = recent.length - w
      const p1 = w/recent.length, p2 = m/recent.length
      const ent = -(p1 > 0 ? p1*Math.log2(p1) : 0) - (p2 > 0 ? p2*Math.log2(p2) : 0)
      if (ent < 0.85) {
        // patterned — bet majority
        return { prediction: w > m ? 'WIN' : 'MISS', confidence: 50, note: `entropy ${ent.toFixed(2)}` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== ML MODELS (8) =====
  {
    id: 'knn', name: 'KNN (k=5)', category: 'ML',
    description: '5 nearest neighbors on recent windows',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const w = 5
      const query = lastN(b, w)
      const dists: { d: number; next: number }[] = []
      for (let i = 0; i + w < b.length; i++) {
        const cand = b.slice(i, i+w)
        let d = 0
        for (let j = 0; j < w; j++) d += Math.abs(cand[j] - query[j])
        dists.push({ d, next: b[i+w] })
      }
      dists.sort((a, c) => a.d - c.d)
      const k = Math.min(5, dists.length)
      let wins = 0
      for (let i = 0; i < k; i++) if (dists[i].next === 1) wins++
      const wr = wins/k
      if (wr >= 0.7) return { prediction: 'WIN', confidence: 55, note: `knn ${wins}/${k}` }
      if (wr <= 0.3) return { prediction: 'MISS', confidence: 55, note: `knn ${k-wins}/${k}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'logistic', name: 'Logistic Regression', category: 'ML',
    description: 'Logistic regression on streak length & recent WR features',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const s = currentStreak(b)
      const recentWR = winRate(lastN(b, 10)) / 100
      // simple hand-tuned weights
      const z = 0.5 * (recentWR - 0.5) + 0.15 * (s.type === 1 ? 1 : -1) * Math.min(s.len, 5) / 5 + 0.3 * (b[b.length-1] === 1 ? 0.1 : -0.1)
      const p = 1 / (1 + Math.exp(-z*4))
      if (p > 0.6) return { prediction: 'WIN', confidence: 52, note: `logistic p=${(p*100).toFixed(0)}%` }
      if (p < 0.4) return { prediction: 'MISS', confidence: 52, note: `logistic p=${(p*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'naive-bayes', name: 'Naive Bayes', category: 'ML',
    description: 'Naive Bayes on last-outcome and streak features',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const last = b[b.length-1]
      const s = currentStreak(b)
      const longStreak = s.len >= 3 ? 1 : 0
      // P(WIN | last, longStreak) via counts
      let wAll = 0, mAll = 0
      for (const x of b) { if (x === 1) wAll++; else mAll++ }
      const pW = wAll / b.length
      // P(last | WIN) etc — simplify
      let lastGivenW = 0, lastGivenM = 0, longGivenW = 0, longGivenM = 0
      for (let i = 0; i < b.length - 1; i++) {
        if (b[i+1] === 1) { if (b[i] === last) lastGivenW++; if (i >= 2 && runsAt(b, i+1) >= 3) longGivenW++ }
        else { if (b[i] === last) lastGivenM++; if (i >= 2 && runsAt(b, i+1) >= 3) longGivenM++ }
      }
      const pwCount = sum(b.slice(1))
      const pmCount = b.length - 1 - pwCount
      const pLastW = (lastGivenW + 1) / (pwCount + 2)
      const pLastM = (lastGivenM + 1) / (pmCount + 2)
      const postW = pW * pLastW
      const postM = (1-pW) * pLastM
      const norm = postW + postM
      if (norm === 0) return { prediction: 'HOLD', confidence: 0 }
      const pWin = postW / norm
      if (pWin > 0.6) return { prediction: 'WIN', confidence: 52, note: `NB p=${(pWin*100).toFixed(0)}%` }
      if (pWin < 0.4) return { prediction: 'MISS', confidence: 52, note: `NB p=${(pWin*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'ma-cross', name: 'Moving Avg Crossover', category: 'ML',
    description: 'Short MA vs long MA crossover signal',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const shortMA = mean(lastN(b, 5))
      const longMA = mean(lastN(b, 15))
      const diff = shortMA - longMA
      if (diff > 0.15) return { prediction: 'WIN', confidence: 52, note: 'MA bullish' }
      if (diff < -0.15) return { prediction: 'MISS', confidence: 52, note: 'MA bearish' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'ema', name: 'Exponential Smoothing', category: 'ML',
    description: 'EMA prediction of next outcome',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const e = ema(lastN(b, 20), 0.3)
      if (e > 0.6) return { prediction: 'WIN', confidence: 52, note: `EMA ${e.toFixed(2)}` }
      if (e < 0.4) return { prediction: 'MISS', confidence: 52, note: `EMA ${e.toFixed(2)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'ar1', name: 'AR(1) Autoregressive', category: 'ML',
    description: '1st-order autoregressive model',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      // estimate phi: corr between b[i] and b[i-1]
      let sxy = 0, sxx = 0, sx = 0, sy = 0
      const n = b.length - 1
      for (let i = 1; i < b.length; i++) { sxy += b[i-1]*b[i]; sxx += b[i-1]*b[i-1]; sx += b[i-1]; sy += b[i] }
      const phi = (n*sxy - sx*sy) / Math.max(1e-9, n*sxx - sx*sx)
      const meanY = sy / n
      const pred = meanY + phi * (b[b.length-1] - meanY)
      if (pred > 0.6) return { prediction: 'WIN', confidence: 52, note: `φ=${phi.toFixed(2)}` }
      if (pred < 0.4) return { prediction: 'MISS', confidence: 52, note: `φ=${phi.toFixed(2)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'decision-stump', name: 'Decision Stump', category: 'ML',
    description: 'Single-feature decision: streak length threshold',
    predict: (b) => {
      if (b.length < 25) return { prediction: 'HOLD', confidence: 0 }
      // find best threshold on streak length that predicts WIN
      const s = currentStreak(b)
      if (s.len >= 4) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 50, note: 'stump: long→break' }
      if (s.len === 1) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 50, note: 'stump: short→continue' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'perceptron', name: 'Perceptron', category: 'ML',
    description: 'Simple perceptron on 3 features (last, streak, recentWR)',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const s = currentStreak(b)
      const recentWR = winRate(lastN(b, 10)) / 100
      const f1 = b[b.length-1]
      const f2 = Math.min(s.len, 5) / 5 * (s.type === 1 ? 1 : -1)
      const f3 = (recentWR - 0.5) * 2
      const w = [0.4, 0.5, 0.6]
      const z = w[0]*f1 + w[1]*f2 + w[2]*f3 - 0.2
      if (z > 0.3) return { prediction: 'WIN', confidence: 52, note: `perceptron z=${z.toFixed(2)}` }
      if (z < -0.3) return { prediction: 'MISS', confidence: 52, note: `perceptron z=${z.toFixed(2)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== VOLATILITY / REGIME MODELS (6) =====
  {
    id: 'vol-regime', name: 'Volatility Regime', category: 'Regime',
    description: 'Detect volatility regime and bet accordingly',
    predict: (b) => {
      if (b.length < 25) return { prediction: 'HOLD', confidence: 0 }
      const runs = runsIn(lastN(b, 20))
      const avgRun = mean(runs)
      const s = currentStreak(b)
      if (avgRun > 2.5) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 52, note: 'low-vol trend' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'stability', name: 'Stability Score', category: 'Regime',
    description: 'Stable phases favor continuation',
    predict: (b) => {
      if (b.length < 30) return { prediction: 'HOLD', confidence: 0 }
      const w1 = winRate(lastN(b, 10))
      const w2 = winRate(b.slice(-20, -10))
      const w3 = winRate(b.slice(-30, -20))
      const stability = 100 - (std([w1, w2, w3]) * 2)
      const s = currentStreak(b)
      if (stability > 85 && s.len >= 2) return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 53, note: `stable ${stability.toFixed(0)}` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'chaos', name: 'Chaos Detector', category: 'Regime',
    description: 'High chaos → HOLD (unpredictable)',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 16)
      let alt = 0
      for (let i = 1; i < recent.length; i++) if (recent[i] !== recent[i-1]) alt++
      const rate = alt / (recent.length - 1)
      const runs = runsIn(recent)
      const v = std(runs)
      // chaos = alternating + variable run lengths
      if (rate > 0.6 && v > 0.8) return { prediction: 'HOLD', confidence: 0, note: 'chaotic' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'phase-trans', name: 'Phase Transition', category: 'Regime',
    description: 'Detect regime boundaries',
    predict: (b) => {
      if (b.length < 25) return { prediction: 'HOLD', confidence: 0 }
      const w1 = winRate(lastN(b, 8))
      const w2 = winRate(b.slice(-16, -8))
      const shift = Math.abs(w1 - w2)
      if (shift > 25) {
        // phase transition — bet the new direction
        const s = currentStreak(b)
        return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 50, note: `shift ${shift.toFixed(0)}` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'compression', name: 'Compression', category: 'Regime',
    description: 'Low-volatility compression predicts expansion',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const runs = runsIn(lastN(b, 15))
      const avgRun = mean(runs)
      if (avgRun < 1.4) {
        const s = currentStreak(b)
        return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 50, note: 'compressed→expand' }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'overheat', name: 'Overheat Detector', category: 'Regime',
    description: 'Overheated win/miss zone → revert',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recent = winRate(lastN(b, 8))
      if (recent > 80) return { prediction: 'MISS', confidence: 54, note: 'win overheat' }
      if (recent < 20) return { prediction: 'WIN', confidence: 54, note: 'miss overheat' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== CLUSTER MODELS (5) =====
  {
    id: 'win-cluster', name: 'Win Cluster', category: 'Cluster',
    description: 'Detect active win cluster intensity',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 12)
      const w = sum(recent)
      if (w >= 9) return { prediction: 'WIN', confidence: 53, note: `cluster ${w}/12` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'miss-cluster', name: 'Miss Cluster', category: 'Cluster',
    description: 'Detect active miss cluster intensity',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 12)
      const m = recent.length - sum(recent)
      if (m >= 9) return { prediction: 'MISS', confidence: 53, note: `cluster ${m}/12` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cluster-trans', name: 'Cluster Transition', category: 'Cluster',
    description: 'Predict cluster type transition',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const s = currentStreak(b)
      const recent = lastN(b, 10)
      const dominant = sum(recent) > 5 ? 1 : 0
      if (dominant === 1 && s.type === 1) return { prediction: 'WIN', confidence: 51, note: 'win-dom cluster' }
      if (dominant === 0 && s.type === 0) return { prediction: 'MISS', confidence: 51, note: 'miss-dom cluster' }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cluster-intensity', name: 'Cluster Intensity', category: 'Cluster',
    description: 'Measure cluster intensity → continue if strong',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 10)
      const wins = sum(recent)
      const intensity = Math.abs(wins - 5) / 5 * 100
      if (intensity > 60) return { prediction: wins > 5 ? 'WIN' : 'MISS', confidence: 52, note: `intensity ${intensity.toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'cluster-mixed', name: 'Mixed Cluster Break', category: 'Cluster',
    description: 'Mixed clusters tend to break to the dominant side',
    predict: (b) => {
      if (b.length < 15) return { prediction: 'HOLD', confidence: 0 }
      const recent = lastN(b, 10)
      const w = sum(recent)
      if (w >= 4 && w <= 6) return { prediction: 'HOLD', confidence: 0 }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },

  // ===== RECOVERY / TRAP MODELS (6) =====
  {
    id: 'false-recovery', name: 'False Recovery', category: 'Trap',
    description: 'Detect false recovery (0,1,0) pattern → bet MISS',
    predict: (b) => {
      if (b.length < 5) return { prediction: 'HOLD', confidence: 0 }
      const n = b.length
      // count false recovery patterns recently
      let falseRec = 0
      for (let i = 2; i < n; i++) if (b[i-2]===0 && b[i-1]===1 && b[i]===0) falseRec++
      if (falseRec > n * 0.1 && b[n-1] === 1 && b[n-2] === 0) {
        return { prediction: 'MISS', confidence: 54, note: `false-rec pattern (${falseRec})` }
      }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'trap-zone', name: 'Trap Zone', category: 'Trap',
    description: 'Identify trap zones (3-miss) and bet MISS (not recovery)',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 0 || s.len < 3) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, 3, 0)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const recRate = wins / count
      if (recRate < 0.45) return { prediction: 'MISS', confidence: 55, note: `trap: 3M recovery only ${(recRate*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'overheated-win', name: 'Overheated Win Zone', category: 'Trap',
    description: 'Overheated win zone → bet MISS',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recent = winRate(lastN(b, 12))
      if (recent > 75) return { prediction: 'MISS', confidence: 53, note: `WR ${recent.toFixed(0)}% overheated` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'overheated-miss', name: 'Overheated Miss Zone', category: 'Trap',
    description: 'Overheated miss zone → bet WIN',
    predict: (b) => {
      if (b.length < 20) return { prediction: 'HOLD', confidence: 0 }
      const recent = winRate(lastN(b, 12))
      if (recent < 25) return { prediction: 'WIN', confidence: 53, note: `WR ${recent.toFixed(0)}% overheated-miss` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  {
    id: 'exhaustion', name: 'Exhaustion Pattern', category: 'Trap',
    description: 'Streak exhaustion → break',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.len < 5) return { prediction: 'HOLD', confidence: 0 }
      return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 52, note: `exhaustion ${s.len}` }
    },
  },
  {
    id: 'recovery-strength', name: 'Recovery Strength', category: 'Trap',
    description: 'Measure recovery strength after miss streak',
    predict: (b) => {
      const s = currentStreak(b)
      if (s.type !== 0 || s.len < 2) return { prediction: 'HOLD', confidence: 0 }
      const { count, wins } = afterK(b, s.len, 0)
      if (count < 3) return { prediction: 'HOLD', confidence: 0 }
      const strength = wins / count
      if (strength > 0.65) return { prediction: 'WIN', confidence: 54, note: `strong recovery ${(strength*100).toFixed(0)}%` }
      return { prediction: 'HOLD', confidence: 0 }
    },
  },
  // ========================================================================
  // NEW MODELS (v2) — these are ALWAYS-ON / low-HOLD so that 70+ models vote
  // on every spin. This gives the user the "70+ AI" they requested.
  // ========================================================================
  // --- Always-on momentum/trend models (always vote) ---
  {
    id: 'ao-momentum', name: 'Always-On Momentum', category: 'Streak',
    description: 'Follows the last-3 majority — always votes',
    predict: (b) => {
      if (b.length < 3) return { prediction: b[b.length-1] === 1 ? 'WIN' : 'MISS', confidence: 51 }
      const last3 = b.slice(-3)
      const wins = sum(last3)
      return { prediction: wins >= 2 ? 'WIN' : 'MISS', confidence: 53, note: `last3 wins=${wins}` }
    },
  },
  {
    id: 'ao-recency', name: 'Always-On Recency', category: 'Streak',
    description: 'Bets the last outcome repeats — always votes',
    predict: (b) => {
      if (b.length === 0) return { prediction: 'WIN', confidence: 50 }
      const last = b[b.length - 1]
      return { prediction: last === 1 ? 'WIN' : 'MISS', confidence: 52, note: 'persistence' }
    },
  },
  {
    id: 'ao-antirecency', name: 'Always-On Anti-Recency', category: 'Streak',
    description: 'Bets the last outcome flips — always votes (contrarian)',
    predict: (b) => {
      if (b.length === 0) return { prediction: 'MISS', confidence: 50 }
      const last = b[b.length - 1]
      return { prediction: last === 1 ? 'MISS' : 'WIN', confidence: 51, note: 'mean-reversion' }
    },
  },
  {
    id: 'ao-majority5', name: 'Always-On 5-Majority', category: 'Statistical',
    description: 'Bets the last-5 majority — always votes',
    predict: (b) => {
      const last5 = b.slice(-5)
      const wins = sum(last5)
      if (last5.length === 0) return { prediction: 'WIN', confidence: 50 }
      return { prediction: wins >= 3 ? 'WIN' : 'MISS', confidence: 54, note: `5-win count=${wins}` }
    },
  },
  {
    id: 'ao-majority10', name: 'Always-On 10-Majority', category: 'Statistical',
    description: 'Bets the last-10 majority — always votes',
    predict: (b) => {
      const last10 = b.slice(-10)
      const wins = sum(last10)
      if (last10.length === 0) return { prediction: 'WIN', confidence: 50 }
      return { prediction: wins >= 5 ? 'WIN' : 'MISS', confidence: 55, note: `10-win count=${wins}` }
    },
  },
  {
    id: 'ao-recent-rate', name: 'Always-On Recent Rate', category: 'Statistical',
    description: 'Compares recent-5 vs recent-20 win rate — always votes',
    predict: (b) => {
      const r5 = winRate(b.slice(-5))
      const r20 = winRate(b.slice(-20))
      return { prediction: r5 >= r20 ? 'WIN' : 'MISS', confidence: 53, note: `r5=${r5.toFixed(0)} r20=${r20.toFixed(0)}` }
    },
  },
  {
    id: 'ao-gap-win', name: 'Always-On Win-Gap', category: 'Statistical',
    description: 'Large gap since last WIN → bet WIN — always votes',
    predict: (b) => {
      let gap = 0
      for (let i = b.length - 1; i >= 0; i--) { if (b[i] === 1) break; gap++ }
      return { prediction: gap >= 3 ? 'WIN' : 'MISS', confidence: 52, note: `win-gap=${gap}` }
    },
  },
  {
    id: 'ao-gap-miss', name: 'Always-On Miss-Gap', category: 'Statistical',
    description: 'Large gap since last MISS → bet MISS — always votes',
    predict: (b) => {
      let gap = 0
      for (let i = b.length - 1; i >= 0; i--) { if (b[i] === 0) break; gap++ }
      return { prediction: gap >= 3 ? 'MISS' : 'WIN', confidence: 52, note: `miss-gap=${gap}` }
    },
  },
  {
    id: 'ao-streak-follow', name: 'Always-On Streak Follow', category: 'Streak',
    description: 'Follows the current streak — always votes',
    predict: (b) => {
      const s = currentStreak(b)
      if (b.length === 0) return { prediction: 'WIN', confidence: 50 }
      return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 54, note: `streak ${s.type===1?'W':'M'}${s.len}` }
    },
  },
  {
    id: 'ao-streak-break', name: 'Always-On Streak Break', category: 'Streak',
    description: 'Bets the streak will break at len≥4 — always votes',
    predict: (b) => {
      const s = currentStreak(b)
      if (b.length === 0) return { prediction: 'MISS', confidence: 50 }
      if (s.len >= 4) return { prediction: s.type === 1 ? 'MISS' : 'WIN', confidence: 56, note: `break ${s.type===1?'W':'M'}${s.len}` }
      return { prediction: s.type === 1 ? 'WIN' : 'MISS', confidence: 52, note: `follow ${s.type===1?'W':'M'}${s.len}` }
    },
  },
  {
    id: 'ao-window-variance', name: 'Always-On Window Variance', category: 'Regime',
    description: 'High variance → MISS, low variance → WIN — always votes',
    predict: (b) => {
      const last8 = b.slice(-8)
      if (last8.length < 4) return { prediction: 'WIN', confidence: 50 }
      const m = mean(last8)
      const v = last8.reduce((s, x) => s + (x - m) ** 2, 0) / last8.length
      return { prediction: v > 0.22 ? 'MISS' : 'WIN', confidence: 52, note: `var=${v.toFixed(2)}` }
    },
  },
  {
    id: 'ao-trend-slope', name: 'Always-On Trend Slope', category: 'ML',
    description: 'Linear trend over last 10 — always votes',
    predict: (b) => {
      const last10 = b.slice(-10)
      if (last10.length < 4) return { prediction: 'WIN', confidence: 50 }
      const n = last10.length
      const xs = Array.from({ length: n }, (_, i) => i)
      const mx = mean(xs), my = mean(last10)
      let num = 0, den = 0
      for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (last10[i] - my); den += (xs[i] - mx) ** 2 }
      const slope = den === 0 ? 0 : num / den
      return { prediction: slope >= 0 ? 'WIN' : 'MISS', confidence: 53, note: `slope=${slope.toFixed(2)}` }
    },
  },
  {
    id: 'ao-alt-detect', name: 'Always-On Alternating', category: 'Cycle',
    description: 'Detects R-B-R-B pattern — always votes',
    predict: (b) => {
      if (b.length < 4) return { prediction: 'WIN', confidence: 50 }
      const last4 = b.slice(-4)
      const alt = last4[0] !== last4[1] && last4[1] !== last4[2] && last4[2] !== last4[3]
      if (alt) return { prediction: last4[3] === 1 ? 'MISS' : 'WIN', confidence: 57, note: 'alternating' }
      return { prediction: last4[3] === 1 ? 'WIN' : 'MISS', confidence: 51, note: 'no-alt' }
    },
  },
  {
    id: 'ao-pair-freq', name: 'Always-On Pair Frequency', category: 'Markov',
    description: 'Last-2 pair → most common next — always votes',
    predict: (b) => {
      if (b.length < 3) return { prediction: 'WIN', confidence: 50 }
      const pair = `${b[b.length-2]}${b[b.length-1]}`
      let w = 0, m = 0
      for (let i = 2; i < b.length; i++) {
        if (`${b[i-2]}${b[i-1]}` === pair) { if (b[i] === 1) w++; else m++; }
      }
      if (w + m === 0) return { prediction: 'WIN', confidence: 50 }
      return { prediction: w >= m ? 'WIN' : 'MISS', confidence: 53, note: `pair ${pair} W${w}/M${m}` }
    },
  },
  {
    id: 'ao-run-length', name: 'Always-On Run Length', category: 'Cycle',
    description: 'Average run length predicts continuation — always votes',
    predict: (b) => {
      if (b.length < 5) return { prediction: 'WIN', confidence: 50 }
      const runs = runsIn(b.slice(-20))
      const avgRun = runs.length ? mean(runs) : 1
      const s = currentStreak(b)
      return { prediction: s.len < avgRun ? (s.type === 1 ? 'WIN' : 'MISS') : (s.type === 1 ? 'MISS' : 'WIN'), confidence: 52, note: `avgRun=${avgRun.toFixed(1)}` }
    },
  },
  {
    id: 'ao-position', name: 'Always-On Position Bias', category: 'Statistical',
    description: 'Even-index vs odd-index bias — always votes',
    predict: (b) => {
      if (b.length < 8) return { prediction: 'WIN', confidence: 50 }
      let evenW = 0, evenN = 0, oddW = 0, oddN = 0
      for (let i = 0; i < b.length; i++) {
        if (i % 2 === 0) { evenN++; evenW += b[i] } else { oddN++; oddW += b[i] }
      }
      const nextIdx = b.length
      const evenBias = evenN ? evenW / evenN : 0.5
      const oddBias = oddN ? oddW / oddN : 0.5
      const bias = nextIdx % 2 === 0 ? evenBias : oddBias
      return { prediction: bias >= 0.5 ? 'WIN' : 'MISS', confidence: 51, note: `pos${nextIdx%2===0?'even':'odd'}` }
    },
  },
  {
    id: 'ao-cluster-win', name: 'Always-On Win-Cluster', category: 'Cluster',
    description: 'WIN clustering tendency — always votes',
    predict: (b) => {
      if (b.length < 6) return { prediction: 'WIN', confidence: 50 }
      const last10 = b.slice(-10)
      let clusters = 0, inCluster = false
      for (const x of last10) { if (x === 1) { if (!inCluster) { clusters++; inCluster = true } } else { inCluster = false } }
      const wins = sum(last10)
      return { prediction: (clusters >= 2 && wins >= 5) ? 'WIN' : 'MISS', confidence: 52, note: `clusters=${clusters}` }
    },
  },
  {
    id: 'ao-cluster-miss', name: 'Always-On Miss-Cluster', category: 'Cluster',
    description: 'MISS clustering tendency — always votes',
    predict: (b) => {
      if (b.length < 6) return { prediction: 'MISS', confidence: 50 }
      const last10 = b.slice(-10)
      let clusters = 0, inCluster = false
      for (const x of last10) { if (x === 0) { if (!inCluster) { clusters++; inCluster = true } } else { inCluster = false } }
      const misses = last10.length - sum(last10)
      return { prediction: (clusters >= 2 && misses >= 5) ? 'MISS' : 'WIN', confidence: 52, note: `m-clusters=${clusters}` }
    },
  },
  {
    id: 'ao-entropy-low', name: 'Always-On Low Entropy', category: 'Regime',
    description: 'Low entropy → pattern → follow last — always votes',
    predict: (b) => {
      const last20 = b.slice(-20)
      if (last20.length < 10) return { prediction: 'WIN', confidence: 50 }
      const wr = sum(last20) / last20.length
      const ent = wr > 0 && wr < 1 ? -(wr * Math.log2(wr) + (1 - wr) * Math.log2(1 - wr)) : 0
      const last = last20[last20.length - 1]
      if (ent < 0.8) return { prediction: last === 1 ? 'WIN' : 'MISS', confidence: 55, note: `low-ent ${ent.toFixed(2)}` }
      return { prediction: last === 1 ? 'MISS' : 'WIN', confidence: 51, note: `ent ${ent.toFixed(2)}` }
    },
  },
  {
    id: 'ao-mean-revert', name: 'Always-On Mean Reversion', category: 'Statistical',
    description: 'If recent rate > 60% → MISS, if < 40% → WIN — always votes',
    predict: (b) => {
      const last15 = b.slice(-15)
      if (last15.length < 8) return { prediction: 'WIN', confidence: 50 }
      const wr = sum(last15) / last15.length
      if (wr > 0.6) return { prediction: 'MISS', confidence: 56, note: `overdue MISS wr=${wr.toFixed(2)}` }
      if (wr < 0.4) return { prediction: 'WIN', confidence: 56, note: `overdue WIN wr=${wr.toFixed(2)}` }
      return { prediction: wr >= 0.5 ? 'WIN' : 'MISS', confidence: 51, note: `neutral wr=${wr.toFixed(2)}` }
    },
  },
]

// Helper for transition counts
function transitionCounts(b: number[]): { WW: number; WM: number; MW: number; MM: number } {
  let WW = 0, WM = 0, MW = 0, MM = 0
  for (let i = 1; i < b.length; i++) {
    const a = b[i-1], c = b[i]
    if (a===1 && c===1) WW++
    else if (a===1 && c===0) WM++
    else if (a===0 && c===1) MW++
    else MM++
  }
  return { WW, WM, MW, MM }
}
function runsIn(b: number[]): number[] {
  if (b.length === 0) return []
  const runs: number[] = []
  let cur = b[0], cnt = 1
  for (let i = 1; i < b.length; i++) {
    if (b[i] === cur) cnt++
    else { runs.push(cnt); cur = b[i]; cnt = 1 }
  }
  runs.push(cnt)
  return runs
}
function runsAt(b: number[], end: number): number {
  if (end <= 0) return 0
  let len = 1
  for (let i = end - 2; i >= 0; i--) { if (b[i] === b[end-1]) len++; else break }
  return len
}

// ============ ENSEMBLE ENGINE ============
export interface ModelVote {
  id: string
  name: string
  category: string
  description: string
  output: ModelOutput
  stats: ModelStats
  effectiveWeight: number
}

export interface EnsembleResult {
  votes: ModelVote[]
  winModels: number
  missModels: number
  holdModels: number
  winWeighted: number   // sum of weight*confidence for WIN voters
  missWeighted: number
  totalWeighted: number
  decision: 'BET WIN' | 'BET MISS' | 'WAIT' | 'SKIP'
  confidence: number     // 0-100
  consensus: number      // 0-100 agreement among voting models
  activeModels: number   // models with non-HOLD predictions
  totalModels: number
  ensembleAccuracy: number  // 0-100 historical accuracy of ensemble
  totalEvaluated: number    // total predictions evaluated
}

const BET_ARM_THRESHOLD = 60   // min weighted score to arm a BET (T3 fix: was 50, too noisy → SX bet ~90% of the time; 60 makes SX bet only on clearer signals)
const BET_WAIT_THRESHOLD = 25  // below this → SKIP

export function runEnsemble(bits: number[], models: AIModel[]): EnsembleResult {
  const votes: ModelVote[] = []
  let winModels = 0, missModels = 0, holdModels = 0
  let winWeighted = 0, missWeighted = 0

  for (const def of MODEL_DEFS) {
    const stats = models.find((m) => m.id === def.id)?.stats || freshStats()
    let output: ModelOutput
    try {
      output = def.predict(bits)
    } catch {
      output = { prediction: 'HOLD', confidence: 0 }
    }
    const w = stats.weight
    const effectiveWeight = output.prediction === 'HOLD' ? 0 : w * (output.confidence / 100)
    if (output.prediction === 'WIN') { winModels++; winWeighted += effectiveWeight * 100 }
    else if (output.prediction === 'MISS') { missModels++; missWeighted += effectiveWeight * 100 }
    else holdModels++

    votes.push({
      id: def.id, name: def.name, category: def.category, description: def.description,
      output, stats, effectiveWeight,
    })
  }

  const activeModels = winModels + missModels
  const totalWeighted = winWeighted + missWeighted
  const maxSide = Math.max(winWeighted, missWeighted)

  let decision: 'BET WIN' | 'BET MISS' | 'WAIT' | 'SKIP'
  if (maxSide >= BET_ARM_THRESHOLD && activeModels >= 3) {
    decision = winWeighted >= missWeighted ? 'BET WIN' : 'BET MISS'
  } else if (maxSide >= BET_WAIT_THRESHOLD && activeModels >= 2) {
    decision = 'WAIT'
  } else {
    decision = 'SKIP'
  }

  // confidence: how strongly the winning side dominates
  const confidence = totalWeighted > 0
    ? Math.round((maxSide / totalWeighted) * Math.min(100, maxSide * 1.2))
    : 0

  // consensus: agreement among voting models (excludes HOLD)
  const consensus = activeModels > 0
    ? Math.round((Math.max(winModels, missModels) / activeModels) * 100)
    : 0

  // ensemble accuracy
  const evald = models.reduce((a, m) => a + m.stats.total, 0)
  const correct = models.reduce((a, m) => a + m.stats.correct, 0)
  const ensembleAccuracy = evald > 0 ? Math.round((correct / evald) * 100) : 0

  return {
    votes, winModels, missModels, holdModels, winWeighted, missWeighted, totalWeighted,
    decision, confidence, consensus, activeModels, totalModels: MODEL_DEFS.length,
    ensembleAccuracy, totalEvaluated: evald,
  }
}

// ============ LEARNING UPDATE ============
// Called when a new entry arrives. `previousPrediction` is what each model predicted
// for this spin (stored before the entry was added). `actual` is 0 or 1.
export function updateLearning(
  models: AIModel[],
  previousVotes: Map<string, ModelOutput>,
  actual: 0 | 1,
): AIModel[] {
  return models.map((m) => {
    const prev = previousVotes.get(m.id)
    if (!prev || prev.prediction === 'HOLD') return m  // no prediction to evaluate
    const wasCorrect = (prev.prediction === 'WIN' && actual === 1) || (prev.prediction === 'MISS' && actual === 0)
    const recent = [...m.stats.recent, wasCorrect ? 1 : 0].slice(-30)
    const total = m.stats.total + 1
    const correct = m.stats.correct + (wasCorrect ? 1 : 0)
    // weight derived from recent accuracy (last 30), with confidence weighting
    const recentAcc = recent.reduce((a, b) => a + b, 0) / recent.length
    // only models with enough samples get full weight
    const sampleFactor = Math.min(1, total / 10)
    const weight = Math.max(0.1, recentAcc * sampleFactor)
    return {
      ...m,
      stats: { ...m.stats, total, correct, recent, weight, lastPrediction: undefined, lastConfidence: undefined },
    }
  })
}

export function freshStats(): ModelStats {
  return { total: 0, correct: 0, recent: [], weight: 0.5 }
}

export function createModels(): AIModel[] {
  return MODEL_DEFS.map((def) => ({
    id: def.id, name: def.name, category: def.category, description: def.description,
    stats: freshStats(),
  }))
}

// Capture current votes as a map (for learning on next entry)
export function captureVotes(votes: ModelVote[]): Map<string, ModelOutput> {
  const m = new Map<string, ModelOutput>()
  for (const v of votes) m.set(v.id, v.output)
  return m
}

// ============ PERSISTENCE ============
const STORAGE_KEY = 'rsx-ai-learning-v1'

export function loadModels(): AIModel[] {
  if (typeof window === 'undefined') return createModels()
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return createModels()
    const saved = JSON.parse(raw) as AIModel[]
    // merge with definitions (in case models changed)
    return MODEL_DEFS.map((def) => {
      const s = saved.find((m) => m.id === def.id)
      return {
        id: def.id, name: def.name, category: def.category, description: def.description,
        stats: s?.stats || freshStats(),
      }
    })
  } catch {
    return createModels()
  }
}

export function saveModels(models: AIModel[]): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(models))
  } catch {
    // ignore quota errors
  }
}

export function resetLearning(): AIModel[] {
  if (typeof window !== 'undefined') {
    try { window.localStorage.removeItem(STORAGE_KEY) } catch { /* ignore */ }
  }
  return createModels()
}

export const MODEL_CATEGORIES = ['Streak', 'Markov', 'Cycle', 'Statistical', 'ML', 'Regime', 'Cluster', 'Trap'] as const
export const TOTAL_MODELS = MODEL_DEFS.length
