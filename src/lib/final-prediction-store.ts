// =============================================================================
// Session-Scoped Final Prediction Store
// =============================================================================
// Holds the LATEST Final Prediction PER SESSION (computed by the /api/roulette
// route on each addSpin) so that GET /api/final-prediction returns the right
// record for the requesting session instantly.
//
// IMPORTANT (isolation): records are keyed by sessionId inside a Map, so two
// different sessions (or two different running copies of the app, each with
// its own in-memory process) NEVER see or overwrite each other's final
// prediction. This complements the per-instance SQLite DB isolation.
// =============================================================================

export interface FinalPredictionRecord {
  /** Serial number — how many spins have been entered (total spin count) */
  serialNumber: number;
  /** Spin number — the number that was ENTERED to produce this prediction (0-36) */
  spinNumber: number;
  /** The Final Prediction half: "LOW" or "HIGH" (null if < 6 spins) */
  finalPrediction: 'LOW' | 'HIGH' | null;
  /** The AI Combined Prediction half */
  aiCombined: 'LOW' | 'HIGH' | null;
  /** Survivor X displayed decision: "BET WIN" | "BET MISS" | "WAIT" | "SKIP" | "—" */
  sxDecision: string;
  /** Fusion source string */
  source: string;
  /** ISO timestamp of when this prediction was computed */
  timestamp: string;
  /** Running tally */
  wins: number;
  losses: number;
  streak: number;
  bestStreak: number;
  /** Previous result (the spin that was just evaluated) */
  lastResult: 'WIN' | 'MISS' | null;
  /** Session ID */
  sessionId: string;
}

function emptyRecord(sessionId: string): FinalPredictionRecord {
  return {
    serialNumber: 0,
    spinNumber: 0,
    finalPrediction: null,
    aiCombined: null,
    sxDecision: '—',
    source: '',
    timestamp: new Date().toISOString(),
    wins: 0,
    losses: 0,
    streak: 0,
    bestStreak: 0,
    lastResult: null,
    sessionId,
  };
}

/** Per-session latest record. */
const recordsBySession = new Map<string, FinalPredictionRecord>();

/** Per-session SSE listeners. */
const listenersBySession = new Map<string, Array<() => void>>();

export function setFinalPrediction(record: FinalPredictionRecord): void {
  recordsBySession.set(record.sessionId, record);
  // Notify any SSE listeners for THIS session only.
  const listeners = listenersBySession.get(record.sessionId);
  if (listeners) {
    for (const cb of listeners) {
      try { cb(); } catch { /* ignore */ }
    }
  }
}

export function getFinalPrediction(sessionId: string): FinalPredictionRecord {
  return recordsBySession.get(sessionId) ?? emptyRecord(sessionId);
}

export function addFinalPredictionListener(
  sessionId: string,
  cb: () => void,
): () => void {
  let listeners = listenersBySession.get(sessionId);
  if (!listeners) {
    listeners = [];
    listenersBySession.set(sessionId, listeners);
  }
  listeners.push(cb);
  return () => {
    const arr = listenersBySession.get(sessionId);
    if (!arr) return;
    listenersBySession.set(
      sessionId,
      arr.filter((l) => l !== cb),
    );
  };
}

/** Clear the stored record for a session (used on session reset/delete). */
export function clearFinalPrediction(sessionId: string): void {
  recordsBySession.delete(sessionId);
  listenersBySession.delete(sessionId);
}
