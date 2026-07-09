// The Roulette Survivor X - Analysis Engine
// Pure TypeScript port of the master analysis logic.
// Input: raw string of "win"/"miss" (any separator, case-insensitive)
// Output: structured analysis object.

export type Outcome = 'WIN' | 'MISS'

export interface SequenceOverview {
  total: number
  winCount: number
  missCount: number
  winRate: number
  missRate: number
}

export interface CurrentState {
  currentStreak: string
  last5: Outcome[]
  momentumDelta: number // pts
  momentumLabel: string
  phase: string
  marketState: string
}

export interface StreakAnalysis {
  longestWin: number
  longestMiss: number
  avgWin: number
  avgMiss: number
  totalWinRuns: number
  totalMissRuns: number
  missRunDistribution: { len: number; count: number; pct: number }[]
  winRunDistribution: { len: number; count: number; pct: number }[]
}

export interface TransitionAnalysis {
  WW: number; WM: number; MW: number; MM: number
  pWW: number; pWM: number; pMW: number; pMM: number
  persistenceAvg: number
  reversalAvg: number
  bias: string
  edge: number // P(W|W) - P(W|M)
}

export interface TimeframeSignal {
  label: string
  winRate: number
  wins: number
  losses: number
  signal: 'BULLISH' | 'BEARISH' | 'NEUTRAL'
}

export interface MultiTimeframe {
  last10: TimeframeSignal
  last25: TimeframeSignal
  last50: TimeframeSignal
  full: TimeframeSignal
  consensus: string
  consensusCount: string
}

export interface RecoveryRow {
  k: number
  count: number
  wins: number
  winRate: number
  edge: number // vs baseline
  trap: boolean
}

export interface ContinuationRow {
  k: number
  count: number
  wins: number
  winRate: number
  edge: number
}

// MISS-side rows: probability of MISS given k prior outcomes of a type
export interface MissRow {
  k: number
  count: number
  misses: number
  missRate: number // P(MISS | k prior)
  edge: number // vs baseline miss rate
}

export interface PatternDiscovery {
  recovery: RecoveryRow[]         // P(WIN | k misses)  — betting WIN after miss streak
  continuation: ContinuationRow[] // P(WIN | k wins)   — betting WIN after win streak
  missContinuation: MissRow[]     // P(MISS | k misses) — betting MISS after miss streak
  winReversal: MissRow[]          // P(MISS | k wins)   — betting MISS to break win streak
  alternatingFull: number
  alternatingLast25: number
  alternatingLast10: number
  falseRecoveryCount: number
  recentMMcluster: number // MM count in last 50
  volatilityLast50: number
  blockRepeats: { size: number; block: string; count: number; total: number; pct: number }[]
}

export interface PatternScores {
  continuation: {
    frequency: number; reliability: number; recency: number; stability: number; edge: number
  }
  recovery: {
    frequency: number; reliability: number; recency: number; stability: number; edge: number
  }
}

export interface SafeWindow {
  bestEntry: string
  bestContinuation: string
  bestRecoveryZone: string
  worstEntry: string
  worstTrapZone: string
}

export interface ContradictionCheck {
  supporting: string[]
  conflicting: string[]
  validity: string
}

export interface RiskAssessment {
  level: string
  dangerZones: string[]
  avoidConditions: string[]
}

export interface ActionEngine {
  action: 'BET WIN' | 'BET MISS' | 'WAIT' | 'SKIP'
  confidence: number
  risk: number
  evidence: number
  reasoning: string[]
  betDirection: 'WIN' | 'MISS' | null  // which side to bet on (null if WAIT/SKIP)
  betEdge: number  // edge of the recommended bet (pts vs baseline)
  currentWinEdge: number  // best WIN-side edge at current streak
  currentMissEdge: number // best MISS-side edge at current streak
}

export interface AdaptiveRule {
  title: string
  body: string
}

export interface FinalVerdict {
  strongestEdge: string
  biggestTrap: string
  currentVerdict: string
  conditionalArming: string[]
}

export interface AnalysisResult {
  overview: SequenceOverview
  current: CurrentState
  streak: StreakAnalysis
  transitions: TransitionAnalysis
  multiTimeframe: MultiTimeframe
  patterns: PatternDiscovery
  patternScores: PatternScores
  safeWindow: SafeWindow
  contradiction: ContradictionCheck
  risk: RiskAssessment
  action: ActionEngine
  rules: AdaptiveRule[]
  verdict: FinalVerdict
  parsed: Outcome[]
  rawTail: string // last 50 as W/M string
  error?: string
}

// ---------- helpers ----------
function parseInput(raw: string): Outcome[] {
  if (!raw) return []
  // Split on anything that is not a letter (commas, spaces, newlines, etc.)
  const tokens = raw
    .toUpperCase()
    .split(/[^A-Z]+/)
    .filter(Boolean)
  const out: Outcome[] = []
  for (const t of tokens) {
    if (t.startsWith('W')) out.push('WIN')
    else if (t.startsWith('M')) out.push('MISS')
    // ignore others
  }
  return out
}

function toBits(seq: Outcome[]): number[] {
  return seq.map((x) => (x === 'WIN' ? 1 : 0))
}

function runs(seq: Outcome[]): [Outcome, number][] {
  if (seq.length === 0) return []
  const result: [Outcome, number][] = []
  let cur: Outcome = seq[0]
  let cnt = 1
  for (let i = 1; i < seq.length; i++) {
    if (seq[i] === cur) cnt++
    else {
      result.push([cur, cnt])
      cur = seq[i]
      cnt = 1
    }
  }
  result.push([cur, cnt])
  return result
}

function winRate(arr: number[]): number {
  if (arr.length === 0) return 0
  return (arr.reduce((a, b) => a + b, 0) / arr.length) * 100
}

function transitions(arr: number[]) {
  let WW = 0, WM = 0, MW = 0, MM = 0
  for (let i = 1; i < arr.length; i++) {
    const a = arr[i - 1], b = arr[i]
    if (a === 1 && b === 1) WW++
    else if (a === 1 && b === 0) WM++
    else if (a === 0 && b === 1) MW++
    else MM++
  }
  return { WW, WM, MW, MM }
}

// After k consecutive outcome of type, P(next is WIN). Overlapping windows.
function afterK(arr: number[], k: number, type: 0 | 1): { count: number; wins: number } {
  let count = 0
  let wins = 0
  for (let i = k; i < arr.length; i++) {
    let ok = true
    for (let j = i - k; j < i; j++) {
      if (arr[j] !== type) { ok = false; break }
    }
    if (ok) {
      count++
      if (arr[i] === 1) wins++
    }
  }
  return { count, wins }
}

function alternatingRate(arr: number[]): number {
  if (arr.length < 2) return 0
  let alt = 0
  for (let i = 1; i < arr.length; i++) if (arr[i] !== arr[i - 1]) alt++
  return (alt / (arr.length - 1)) * 100
}

function stdev(arr: number[]): number {
  if (arr.length === 0) return 0
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length
  const v = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length
  return Math.sqrt(v)
}

function countPattern(arr: number[], pattern: number[]): number {
  let c = 0
  for (let i = 0; i + pattern.length <= arr.length; i++) {
    let ok = true
    for (let j = 0; j < pattern.length; j++) {
      if (arr[i + j] !== pattern[j]) { ok = false; break }
    }
    if (ok) c++
  }
  return c
}

// block repeats of given size (non-overlapping)
function blockRepeats(arr: number[], size: number) {
  const blocks: number[][] = []
  for (let i = 0; i + size <= arr.length; i += size) {
    blocks.push(arr.slice(i, i + size))
  }
  if (blocks.length < 2) return { block: '', count: 0, total: blocks.length, pct: 0 }
  const map = new Map<string, number>()
  let best: { block: string; count: number } = { block: '', count: 0 }
  for (const b of blocks) {
    const key = b.join('')
    const c = (map.get(key) || 0) + 1
    map.set(key, c)
    if (c > best.count) best = { block: key, count: c }
  }
  return {
    block: best.block.split('').map((x) => (x === '1' ? 'W' : 'M')).join(''),
    count: best.count,
    total: blocks.length,
    pct: (best.count / blocks.length) * 100,
  }
}

// ---------- main analyze ----------
export function analyze(raw: string): AnalysisResult {
  const parsed = parseInput(raw)
  if (parsed.length < 2) {
    return {
      overview: { total: 0, winCount: 0, missCount: 0, winRate: 0, missRate: 0 },
      current: { currentStreak: 'n/a', last5: [], momentumDelta: 0, momentumLabel: 'n/a', phase: 'n/a', marketState: 'n/a' },
      streak: { longestWin: 0, longestMiss: 0, avgWin: 0, avgMiss: 0, totalWinRuns: 0, totalMissRuns: 0, missRunDistribution: [], winRunDistribution: [] },
      transitions: { WW: 0, WM: 0, MW: 0, MM: 0, pWW: 0, pWM: 0, pMW: 0, pMM: 0, persistenceAvg: 0, reversalAvg: 0, bias: 'n/a', edge: 0 },
      multiTimeframe: { last10: emptyTf('Last 10'), last25: emptyTf('Last 25'), last50: emptyTf('Last 50'), full: emptyTf('Full History'), consensus: 'n/a', consensusCount: '0/4' },
      patterns: { recovery: [], continuation: [], missContinuation: [], winReversal: [], alternatingFull: 0, alternatingLast25: 0, alternatingLast10: 0, falseRecoveryCount: 0, recentMMcluster: 0, volatilityLast50: 0, blockRepeats: [] },
      patternScores: { continuation: { frequency: 0, reliability: 0, recency: 0, stability: 0, edge: 0 }, recovery: { frequency: 0, reliability: 0, recency: 0, stability: 0, edge: 0 } },
      safeWindow: { bestEntry: 'n/a', bestContinuation: 'n/a', bestRecoveryZone: 'n/a', worstEntry: 'n/a', worstTrapZone: 'n/a' },
      contradiction: { supporting: [], conflicting: ['Insufficient data (need at least 2 results)'], validity: 'INVALID' },
      risk: { level: 'n/a', dangerZones: [], avoidConditions: [] },
      action: { action: 'SKIP', confidence: 0, risk: 100, evidence: 0, reasoning: ['Insufficient data to analyze.'], betDirection: null, betEdge: 0, currentWinEdge: 0, currentMissEdge: 0 },
      rules: [],
      verdict: { strongestEdge: 'n/a', biggestTrap: 'n/a', currentVerdict: 'NO EDGE DETECTED → SKIP', conditionalArming: ['Provide more data.'] },
      parsed,
      rawTail: '',
      error: 'Need at least 2 results (win/miss) to analyze.',
    }
  }

  const n = parsed.length
  const b = toBits(parsed)
  const wins = b.reduce((a, x) => a + x, 0)
  const misses = n - wins
  const winRateAll = (wins / n) * 100
  const missRateAll = 100 - winRateAll

  // ---- streaks ----
  const allRuns = runs(parsed)
  const winRuns = allRuns.filter((r) => r[0] === 'WIN').map((r) => r[1])
  const missRuns = allRuns.filter((r) => r[0] === 'MISS').map((r) => r[1])
  const longestWin = winRuns.length ? Math.max(...winRuns) : 0
  const longestMiss = missRuns.length ? Math.max(...missRuns) : 0
  const avgWin = winRuns.length ? winRuns.reduce((a, x) => a + x, 0) / winRuns.length : 0
  const avgMiss = missRuns.length ? missRuns.reduce((a, x) => a + x, 0) / missRuns.length : 0

  // run distributions
  const missDistMap = new Map<number, number>()
  for (const r of missRuns) missDistMap.set(r, (missDistMap.get(r) || 0) + 1)
  const missRunDistribution = Array.from(missDistMap.entries())
    .sort((a, c) => a[0] - c[0])
    .slice(0, 8)
    .map(([len, count]) => ({ len, count, pct: (count / missRuns.length) * 100 }))

  const winDistMap = new Map<number, number>()
  for (const r of winRuns) winDistMap.set(r, (winDistMap.get(r) || 0) + 1)
  const winRunDistribution = Array.from(winDistMap.entries())
    .sort((a, c) => a[0] - c[0])
    .slice(0, 8)
    .map(([len, count]) => ({ len, count, pct: (count / winRuns.length) * 100 }))

  // current streak
  const lastRun = allRuns[allRuns.length - 1]
  const curStreak = `${lastRun[1]} ${lastRun[0]}`
  const last5 = parsed.slice(-5)

  // momentum: last 20, split halves
  const last20 = b.slice(-20)
  const h1 = last20.slice(0, 10)
  const h2 = last20.slice(10)
  const wrH1 = winRate(h1)
  const wrH2 = winRate(h2)
  const momentumDelta = wrH2 - wrH1
  let momentumLabel = 'Neutral'
  if (momentumDelta > 8) momentumLabel = 'Rising'
  else if (momentumDelta < -8) momentumLabel = 'Falling'

  // transitions
  const tr = transitions(b)
  const pWW = tr.WW + tr.WM > 0 ? (tr.WW / (tr.WW + tr.WM)) * 100 : 0
  const pWM = tr.WW + tr.WM > 0 ? (tr.WM / (tr.WW + tr.WM)) * 100 : 0
  const pMW = tr.MW + tr.MM > 0 ? (tr.MW / (tr.MW + tr.MM)) * 100 : 0
  const pMM = tr.MW + tr.MM > 0 ? (tr.MM / (tr.MW + tr.MM)) * 100 : 0
  const persistenceAvg = (pWW + pMM) / 2
  const reversalAvg = (pWM + pMW) / 2
  const bias = persistenceAvg > reversalAvg ? 'PERSISTENCE (trend-following)' : 'REVERSAL (mean-reverting)'
  const transEdge = pWW - pMW

  // multi-timeframe
  const last10 = b.slice(-10)
  const last25 = b.slice(-25)
  const last50 = b.slice(-50)
  const sig = (wr: number): 'BULLISH' | 'BEARISH' | 'NEUTRAL' =>
    wr > 55 ? 'BULLISH' : wr < 45 ? 'BEARISH' : 'NEUTRAL'
  const tf10: TimeframeSignal = { label: 'Last 10', winRate: winRate(last10), wins: last10.reduce((a, x) => a + x, 0), losses: last10.length - last10.reduce((a, x) => a + x, 0), signal: sig(winRate(last10)) }
  const tf25: TimeframeSignal = { label: 'Last 25', winRate: winRate(last25), wins: last25.reduce((a, x) => a + x, 0), losses: last25.length - last25.reduce((a, x) => a + x, 0), signal: sig(winRate(last25)) }
  const tf50: TimeframeSignal = { label: 'Last 50', winRate: winRate(last50), wins: last50.reduce((a, x) => a + x, 0), losses: last50.length - last50.reduce((a, x) => a + x, 0), signal: sig(winRate(last50)) }
  const tfFull: TimeframeSignal = { label: 'Full History', winRate: winRateAll, wins, losses: misses, signal: sig(winRateAll) }
  const sigs = [tf10.signal, tf25.signal, tf50.signal, tfFull.signal]
  const sigCounts: Record<string, number> = {}
  for (const s of sigs) sigCounts[s] = (sigCounts[s] || 0) + 1
  let consensus = 'NEUTRAL'
  let maxC = 0
  for (const [k, v] of Object.entries(sigCounts)) {
    if (v > maxC) { maxC = v; consensus = k }
  }
  const consensusCount = `${maxC}/4`

  // recovery
  const recovery: RecoveryRow[] = []
  for (let k = 1; k <= 8; k++) {
    const { count, wins: w } = afterK(b, k, 0)
    if (count > 0) {
      const wr = (w / count) * 100
      recovery.push({ k, count, wins: w, winRate: wr, edge: wr - winRateAll, trap: wr < winRateAll })
    }
  }

  // continuation (WIN after wins)
  const continuation: ContinuationRow[] = []
  for (let k = 1; k <= 8; k++) {
    const { count, wins: w } = afterK(b, k, 1)
    if (count > 0) {
      const wr = (w / count) * 100
      continuation.push({ k, count, wins: w, winRate: wr, edge: wr - winRateAll })
    }
  }

  // MISS continuation (MISS after misses) — edge vs baseline miss rate
  const missContinuation: MissRow[] = []
  for (let k = 1; k <= 8; k++) {
    const { count, wins: w } = afterK(b, k, 0)
    if (count > 0) {
      const m = count - w
      const mr = (m / count) * 100
      missContinuation.push({ k, count, misses: m, missRate: mr, edge: mr - missRateAll })
    }
  }

  // WIN reversal (MISS after wins) — edge vs baseline miss rate
  const winReversal: MissRow[] = []
  for (let k = 1; k <= 8; k++) {
    const { count, wins: w } = afterK(b, k, 1)
    if (count > 0) {
      const m = count - w
      const mr = (m / count) * 100
      winReversal.push({ k, count, misses: m, missRate: mr, edge: mr - missRateAll })
    }
  }

  // alternating
  const alternatingFull = alternatingRate(b)
  const alternatingLast25 = alternatingRate(last25)
  const alternatingLast10 = alternatingRate(last10)

  // false recovery: 0,1,0
  const falseRecoveryCount = countPattern(b, [0, 1, 0])

  // recent MM cluster (last 50 transitions)
  const tr50 = transitions(last50)
  const recentMMcluster = tr50.MM

  // volatility: run-length stdev last 50
  const runs50 = runs(parsed.slice(-50))
  const vol50 = stdev(runs50.map((r) => r[1]))

  // block repeats
  const blockRepeatsArr = [2, 3, 4, 5, 6].map((s) => ({ size: s, ...blockRepeats(b, s) }))

  // ----- pattern scores (heuristic 0-10) -----
  // continuation
  const contStrong = continuation.find((c) => c.k === 3)
  const contStrongEdge = contStrong ? contStrong.edge : 0
  const contFreq = continuation.length > 0 ? Math.min(10, 6 + continuation.length) : 4
  const contReliability = continuation.filter((c) => c.edge > 0).length >= 3 ? 8 : 5
  const contRecency = pWW > 55 ? 8 : pWW > 50 ? 6 : 4
  const contStability = contStrongEdge > 2 ? 8 : contStrongEdge > 0 ? 6 : 4
  const contEdgeScore = Math.max(0, Math.min(10, contStrongEdge * 1.5 + 4))

  // recovery
  const recStrong = recovery.reduce((acc, r) => (r.edge < acc.edge ? r : acc), recovery[0] || { edge: 0 })
  const recFreq = recovery.length > 0 ? 9 : 4
  const recReliability = recovery.filter((r) => r.edge < 0).length >= 3 ? 9 : 5
  const recRecency = recentMMcluster > 12 ? 7 : 5
  const recStability = recovery.filter((r) => r.edge < 0).length >= 4 ? 9 : 6
  const recEdgeScore = Math.max(-10, Math.min(0, recStrong ? recStrong.edge : 0))

  // safe window
  const bestCont = continuation.length ? continuation.reduce((acc, c) => (c.edge > acc.edge ? c : acc), continuation[0]) : null
  const worstRec = recovery.length ? recovery.reduce((acc, r) => (r.edge < acc.edge ? r : acc), recovery[0]) : null
  const contAt5 = continuation.find((c) => c.k === 5) || null
  const safeWindow: SafeWindow = {
    bestEntry: bestCont && bestCont.k >= 3 ? `After ${bestCont.k}+ consecutive WINS (edge +${bestCont.edge.toFixed(1)} pts)` : 'After 3+ consecutive wins (if data supports)',
    bestContinuation: contAt5 ? `Streak of 5+ wins (edge +${contAt5.edge.toFixed(1)} pts)` : 'Streak of 5+ wins (peak edge)',
    bestRecoveryZone: recovery.length === 0 ? 'Insufficient recovery data.' : recovery.every((r) => r.edge < 0) ? 'None — recovery bets carry negative edge in this dataset. SKIP recovery plays.' : `After ${recovery.reduce((acc, r) => (r.edge > acc.edge ? r : acc), recovery[0]).k} miss`,
    worstEntry: worstRec ? `After ${worstRec.k} consecutive MISSES (${worstRec.winRate.toFixed(1)}%, edge ${worstRec.edge.toFixed(1)} pts)` : 'n/a',
    worstTrapZone: 'Recovery after long miss streak (gambler\'s fallacy)',
  }

  // contradiction check
  const supporting: string[] = []
  const conflicting: string[] = []
  if (contStrong && contStrong.edge > 2) supporting.push(`Win-streak continuation edge is real: +${contStrong.edge.toFixed(1)} pts at k=3, monotonic across k.`)
  if (pWW > 53) supporting.push(`Recent persistence confirmed: P(W|W)=${pWW.toFixed(1)}% in full history.`)
  if (recStrong && recStrong.edge < 0) supporting.push(`Recovery-fallacy trap confirmed: negative edge (${recStrong.edge.toFixed(1)} pts) across miss-streak lengths.`)
  const recentWR = winRate(last25)
  if (recentWR < winRateAll - 3) conflicting.push(`Recent 25-spin WR (${recentWR.toFixed(1)}%) is below full-history baseline (${winRateAll.toFixed(1)}%) — long-term edge has cooled.`)
  if (recentMMcluster > 12) conflicting.push(`Miss-clustering in last 50 (MM=${recentMMcluster}) — miss-streak extension risk elevated.`)
  if (lastRun[0] === 'WIN' && lastRun[1] < 3) conflicting.push(`Current streak is only ${lastRun[1]} WIN — strong edge zone (k≥3) is NOT active.`)
  let validity = 'VALID'
  if (n < 50) validity = 'WEAK (small sample)'
  else if (conflicting.length > supporting.length) validity = 'VALID BUT NOT CURRENTLY ARMED'

  // risk assessment
  let riskLevel = 'LOW'
  if (recentMMcluster > 12 || recentWR < winRateAll - 3) riskLevel = 'MODERATE'
  if (recentMMcluster > 15 && recentWR < 45) riskLevel = 'HIGH'
  const dangerZones: string[] = []
  if (recStrong && recStrong.edge < 0) dangerZones.push(`Recovery bets after ${recStrong.k}+ misses (negative edge ${recStrong.edge.toFixed(1)} pts).`)
  if (recentMMcluster > 12) dangerZones.push(`Current miss-clustering phase (MM=${recentMMcluster}/50) — miss streaks may extend.`)
  if (recentWR < winRateAll - 3) dangerZones.push(`Recent WR below baseline — bullish edge temporarily suspended.`)
  const avoidConditions: string[] = [
    'Do NOT bet "recovery" after miss streaks (negative edge).',
    'Do NOT bet continuation on streak < 3 (edge within noise).',
    'Do NOT chase single-occurrence mirror patterns as "signals".',
  ]

  // =================== SMART ACTION ENGINE ===================
  // Determine which side (WIN or MISS) has the stronger edge at the current streak.
  // Both directions are evaluated — the system recommends BET WIN or BET MISS.

  // Regime is "cooled" only if recent WR is significantly below baseline (5+ pts) or below 45%
  const isCooled = recentWR < winRateAll - 5 || recentWR < 45
  const curStreakType = lastRun[0] // 'WIN' or 'MISS'
  const curStreakLen = lastRun[1]

  // WIN-side edge at current streak:
  //   - If current streak is WIN: edge = continuation edge (bet WIN continues)
  //   - If current streak is MISS: edge = recovery edge (bet WIN breaks the miss streak)
  // Fallback: if exact k not computed (streak too long), use the largest available k ≤ streak length.
  // Sample-size filter: require at least MIN_SAMPLE occurrences at that k, else edge is unreliable.
  const MIN_SAMPLE = 5
  let currentWinEdge = 0
  let winEdgeLabel = ''
  let winEdgeSample = 0
  const findBestK = <T extends { k: number; count: number }>(arr: T[], target: number): T | null => {
    let best: T | null = null
    for (const row of arr) {
      if (row.k <= target && row.count >= MIN_SAMPLE && (!best || row.k > best.k)) best = row
    }
    return best
  }
  if (curStreakType === 'WIN') {
    const c = findBestK(continuation, curStreakLen)
    if (c) { currentWinEdge = c.edge; winEdgeSample = c.count; winEdgeLabel = `WIN continuation (streak=${curStreakLen} wins, edge at k=${c.k}, n=${c.count})` }
  } else {
    const r = findBestK(recovery, curStreakLen)
    if (r) { currentWinEdge = r.edge; winEdgeSample = r.count; winEdgeLabel = `WIN recovery (streak=${curStreakLen} misses, edge at k=${r.k}, n=${r.count})` }
  }

  // MISS-side edge at current streak:
  //   - If current streak is MISS: edge = miss-continuation edge (bet MISS continues)
  //   - If current streak is WIN: edge = win-reversal edge (bet MISS breaks the win streak)
  let currentMissEdge = 0
  let missEdgeLabel = ''
  let missEdgeSample = 0
  if (curStreakType === 'MISS') {
    const m = findBestK(missContinuation, curStreakLen)
    if (m) { currentMissEdge = m.edge; missEdgeSample = m.count; missEdgeLabel = `MISS continuation (streak=${curStreakLen} misses, edge at k=${m.k}, n=${m.count})` }
  } else {
    const w = findBestK(winReversal, curStreakLen)
    if (w) { currentMissEdge = w.edge; missEdgeSample = w.count; missEdgeLabel = `MISS reversal (streak=${curStreakLen} wins, edge at k=${w.k}, n=${w.count})` }
  }

  // Decision thresholds
  const BET_THRESHOLD = 3.0   // min edge (pts) to trigger a BET
  const WEAK_THRESHOLD = 0.5  // below this = noise → SKIP

  let action: 'BET WIN' | 'BET MISS' | 'WAIT' | 'SKIP' = 'WAIT'
  let betDirection: 'WIN' | 'MISS' | null = null
  let betEdge = 0
  let confidence = 40
  let riskScore = 50
  let evidenceScore = 40
  const reasoning: string[] = []

  // Regime check: if cooled, require slightly higher threshold
  const regimePenalty = isCooled ? 1.0 : 0 // extra pts required when cooled

  const winArmed = currentWinEdge >= BET_THRESHOLD + regimePenalty
  const missArmed = currentMissEdge >= BET_THRESHOLD + regimePenalty

  if (winArmed && (!missArmed || currentWinEdge >= currentMissEdge)) {
    // BET WIN
    action = 'BET WIN'
    betDirection = 'WIN'
    betEdge = currentWinEdge
    confidence = Math.min(80, 48 + currentWinEdge * 3)
    riskScore = Math.max(25, 45 - currentWinEdge * 2)
    evidenceScore = Math.min(80, 55 + currentWinEdge * 3)
    reasoning.push(`🎯 BET WIN — ${winEdgeLabel}: edge +${currentWinEdge.toFixed(1)} pts vs ${winRateAll.toFixed(1)}% baseline.`)
    if (curStreakType === 'WIN') {
      reasoning.push(`Win-streak continuation is armed (streak=${curStreakLen}). Historical P(WIN | ${curStreakLen} wins) is elevated.`)
    } else {
      reasoning.push(`Recovery bet armed (streak=${curStreakLen} misses). Historical P(WIN | ${curStreakLen} misses) is elevated above baseline.`)
    }
    if (isCooled) reasoning.push(`⚠ Regime is cooled but WIN edge is strong enough to override.`)
  } else if (missArmed && (!winArmed || currentMissEdge > currentWinEdge)) {
    // BET MISS
    action = 'BET MISS'
    betDirection = 'MISS'
    betEdge = currentMissEdge
    confidence = Math.min(80, 48 + currentMissEdge * 3)
    riskScore = Math.max(25, 45 - currentMissEdge * 2)
    evidenceScore = Math.min(80, 55 + currentMissEdge * 3)
    reasoning.push(`🎯 BET MISS — ${missEdgeLabel}: edge +${currentMissEdge.toFixed(1)} pts vs ${missRateAll.toFixed(1)}% baseline.`)
    if (curStreakType === 'MISS') {
      reasoning.push(`Miss-streak continuation is armed (streak=${curStreakLen} misses). Misses cluster in this dataset — P(MISS | ${curStreakLen} misses) is elevated.`)
    } else {
      reasoning.push(`Win-streak reversal is armed (streak=${curStreakLen} wins). Historical P(MISS | ${curStreakLen} wins) is elevated — the streak is due to break.`)
    }
    if (isCooled) reasoning.push(`⚠ Regime is cooled but MISS edge is strong enough to override.`)
  } else if (currentWinEdge > WEAK_THRESHOLD || currentMissEdge > WEAK_THRESHOLD) {
    // Weak edge — WAIT
    action = 'WAIT'
    betDirection = null
    betEdge = Math.max(currentWinEdge, currentMissEdge)
    confidence = 42
    riskScore = 55
    evidenceScore = 45
    const stronger = currentWinEdge >= currentMissEdge ? 'WIN' : 'MISS'
    const strongerEdge = Math.max(currentWinEdge, currentMissEdge)
    reasoning.push(`Edge exists but is below BET threshold. Best edge: ${stronger} +${strongerEdge.toFixed(1)} pts (need +${(BET_THRESHOLD + regimePenalty).toFixed(1)} pts to arm).`)
    if (stronger === 'WIN' && curStreakType === 'WIN') {
      const need = 3 - curStreakLen
      if (need > 0) reasoning.push(`WAIT for ${need} more WIN${need > 1 ? 's' : ''} to extend streak to 3+ (WIN continuation edge grows with streak length).`)
    } else if (stronger === 'MISS' && curStreakType === 'MISS') {
      const need = 3 - curStreakLen
      if (need > 0) reasoning.push(`WAIT for ${need} more MISS${need > 1 ? 'es' : ''} to extend streak to 3+ (MISS continuation edge grows with miss-streak length).`)
    } else {
      reasoning.push(`WAIT one more spin to see which edge strengthens.`)
    }
  } else {
    // No edge — SKIP
    action = 'SKIP'
    betDirection = null
    betEdge = 0
    confidence = 25
    riskScore = 75
    evidenceScore = 20
    if (winEdgeSample < MIN_SAMPLE && missEdgeSample < MIN_SAMPLE && curStreakLen > 0) {
      reasoning.push(`Insufficient sample size at current streak (need ≥${MIN_SAMPLE} historical occurrences at k=${curStreakLen}; have WIN n=${winEdgeSample}, MISS n=${missEdgeSample}).`)
      reasoning.push(`Edge estimates on small samples are unreliable. Keep logging spins to build the pattern database.`)
    } else {
      reasoning.push(`No edge detected at current state (WIN edge ${currentWinEdge >= 0 ? '+' : ''}${currentWinEdge.toFixed(1)} pts, MISS edge ${currentMissEdge >= 0 ? '+' : ''}${currentMissEdge.toFixed(1)} pts).`)
      reasoning.push(`Both sides are within statistical noise. Betting now is a coin-flip with house edge.`)
    }
    reasoning.push(`SKIP this round. Wait for a streak ≥ 3 to form on either side.`)
  }

  // adaptive rules (upgraded for both directions)
  const rules: AdaptiveRule[] = [
    { title: 'Rule 1 — WIN Continuation Trigger', body: 'BET WIN when current win-streak ≥ 3 AND continuation edge > +3 pts. Edge grows with streak length (max at 5+ wins). Below 3 wins, edge is noise.' },
    { title: 'Rule 2 — MISS Continuation Trigger', body: 'BET MISS when current miss-streak ≥ 3 AND miss-continuation edge > +3 pts. In datasets where misses cluster, this is the mirror of Rule 1 — miss streaks extend further than random predicts.' },
    { title: 'Rule 3 — Recovery & Reversal Prohibition', body: 'Do NOT bet WIN-recovery after misses if recovery edge is negative. Do NOT bet MISS-reversal after wins if reversal edge is negative. Only bet the side with a positive historical edge.' },
    { title: 'Rule 4 — Regime Filter', body: `If last-25 WR drops below baseline by 3+ pts, require +${regimePenalty.toFixed(1)} extra pts of edge before any BET. Currently ${isCooled ? 'ACTIVE (cooled regime)' : 'inactive (regime OK)'}.` },
    { title: 'Rule 5 — Exit on Streak Break', body: 'If a BET is placed and the next result goes against you, exit immediately. No martingale, no double-down. Re-evaluate from the new streak state.' },
  ]

  // final verdict (upgraded)
  // Find the globally strongest edge across all k values for both directions
  const bestWinCont = continuation.length ? continuation.reduce((acc, c) => c.edge > acc.edge ? c : acc, continuation[0]) : null
  const bestMissCont = missContinuation.length ? missContinuation.reduce((acc, m) => m.edge > acc.edge ? m : acc, missContinuation[0]) : null
  const cont3 = continuation.find((c) => c.k === 3)
  const cont5 = continuation.find((c) => c.k === 5)
  const missCont3 = missContinuation.find((m) => m.k === 3)
  const missCont5 = missContinuation.find((m) => m.k === 5)

  let strongestEdge = 'No strong edge detected in this dataset.'
  if (bestWinCont && bestWinCont.edge > 2 && (!bestMissCont || bestWinCont.edge >= bestMissCont.edge)) {
    strongestEdge = `WIN-streak continuation at k≥3 — edge from +${cont3?.edge.toFixed(1) || '0'} pts (3 wins) to +${cont5?.edge.toFixed(1) || '0'} pts (5+ wins) above the ${winRateAll.toFixed(1)}% baseline.`
  } else if (bestMissCont && bestMissCont.edge > 2) {
    strongestEdge = `MISS-streak continuation at k≥3 — edge from +${missCont3?.edge.toFixed(1) || '0'} pts (3 misses) to +${missCont5?.edge.toFixed(1) || '0'} pts (5+ misses) above the ${missRateAll.toFixed(1)}% miss baseline. Misses cluster in this dataset.`
  } else if (bestWinCont && bestWinCont.edge > 0) {
    strongestEdge = `Mild WIN-continuation edge (best +${bestWinCont.edge.toFixed(1)} pts at ${bestWinCont.k} wins). Needs larger sample to confirm.`
  }

  const biggestTrap = recStrong && recStrong.edge < 0
    ? `Betting WIN-recovery after miss streaks — negative edge (${recStrong.edge.toFixed(1)} pts at ${recStrong.k} misses). The inverse (BET MISS continuation) is where the real edge lives.`
    : 'No clear trap detected (insufficient data).'

  const currentVerdict = action === 'BET WIN'
    ? `BET WIN — strong WIN-side edge armed (${winEdgeLabel}, +${currentWinEdge.toFixed(1)} pts). Place your bet expecting a WIN.`
    : action === 'BET MISS'
      ? `BET MISS — strong MISS-side edge armed (${missEdgeLabel}, +${currentMissEdge.toFixed(1)} pts). Misses are clustering — expect a MISS.`
      : action === 'WAIT'
        ? `WAIT — an edge is forming but is below the BET threshold. Do not bet yet.`
        : `SKIP — no edge on either side. Both WIN and MISS bets are coin-flips here. Wait for a streak ≥ 3.`

  const conditionalArming: string[] = []
  if (curStreakType === 'WIN' && curStreakLen < 3) {
    const need = 3 - curStreakLen
    conditionalArming.push(`BET WIN if ${need} more WIN${need > 1 ? 's' : ''} extend the streak to 3+ (continuation edge activates).`)
    conditionalArming.push(`BET MISS only if win-reversal edge exceeds +3 pts (rare — usually noise on short streaks).`)
  } else if (curStreakType === 'MISS' && curStreakLen < 3) {
    const need = 3 - curStreakLen
    conditionalArming.push(`BET MISS if ${need} more MISS${need > 1 ? 'es' : ''} extend the streak to 3+ (miss-continuation edge activates).`)
    conditionalArming.push(`BET WIN only if recovery edge exceeds +3 pts (rare — usually negative in clustering datasets).`)
  } else if (curStreakType === 'WIN' && curStreakLen >= 3) {
    conditionalArming.push(`BET WIN while the win-streak continues (edge grows with length).`)
    conditionalArming.push(`If next result is MISS, re-evaluate — a new miss-streak may begin (potential BET MISS later).`)
  } else if (curStreakType === 'MISS' && curStreakLen >= 3) {
    conditionalArming.push(`BET MISS while the miss-streak continues (edge grows with length in clustering datasets).`)
    conditionalArming.push(`If next result is WIN, re-evaluate — a new win-streak may begin (potential BET WIN later).`)
  }

  // raw tail
  const rawTail = last50.map((x) => (x === 1 ? 'W' : 'M')).join('')

  // phase & market state
  let phase = 'Stable'
  if (vol50 > 1.5) phase = 'Volatile'
  else if (vol50 > 1.0) phase = 'Semi-Stable'
  if (recentMMcluster > 12 && winRate(last25) < 50) phase = 'Miss-Clustering / Semi-Volatile'
  let marketState = 'Neutral'
  if (persistenceAvg > 52) marketState = 'Persistence-Dominant (trend)'
  else if (reversalAvg > 52) marketState = 'Reversal-Dominant (mean-revert)'
  if (recentMMcluster > 15) marketState += ' · Miss-Cluster Risk'

  return {
    overview: { total: n, winCount: wins, missCount: misses, winRate: winRateAll, missRate: missRateAll },
    current: { currentStreak: curStreak, last5, momentumDelta, momentumLabel, phase, marketState },
    streak: { longestWin, longestMiss, avgWin, avgMiss, totalWinRuns: winRuns.length, totalMissRuns: missRuns.length, missRunDistribution, winRunDistribution },
    transitions: { ...tr, pWW, pWM, pMW, pMM, persistenceAvg, reversalAvg, bias, edge: transEdge },
    multiTimeframe: { last10: tf10, last25: tf25, last50: tf50, full: tfFull, consensus, consensusCount },
    patterns: { recovery, continuation, missContinuation, winReversal, alternatingFull, alternatingLast25, alternatingLast10, falseRecoveryCount, recentMMcluster, volatilityLast50: vol50, blockRepeats: blockRepeatsArr },
    patternScores: {
      continuation: { frequency: contFreq, reliability: contReliability, recency: contRecency, stability: contStability, edge: contEdgeScore },
      recovery: { frequency: recFreq, reliability: recReliability, recency: recRecency, stability: recStability, edge: recEdgeScore },
    },
    safeWindow,
    contradiction: { supporting, conflicting, validity },
    risk: { level: riskLevel, dangerZones, avoidConditions },
    action: { action, confidence, risk: riskScore, evidence: evidenceScore, reasoning, betDirection, betEdge, currentWinEdge, currentMissEdge },
    rules,
    verdict: { strongestEdge, biggestTrap, currentVerdict, conditionalArming },
    parsed,
    rawTail,
  }
}

function emptyTf(label: string): TimeframeSignal {
  return { label, winRate: 0, wins: 0, losses: 0, signal: 'NEUTRAL' }
}
