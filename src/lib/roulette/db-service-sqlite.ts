// =============================================================================
// Database Service for Roulette AI - Persistent Storage & Learning
// =============================================================================
// This service provides:
// 1. Persistent spin/prediction storage (survives restarts)
// 2. Pattern memory persistence (learned weights survive)
// 3. Miss pattern analysis (WHY misses happen, HOW to prevent them)
// 4. System performance tracking (which system works best when)
// 5. Cross-session learning (new sessions benefit from past data)
// =============================================================================

import { db } from '@/lib/db';

// =============================================================================
// Types
// =============================================================================

export interface MissPatternInfo {
  patternKey: string;
  actualDozen: number;
  predictedDozens: number[];
  contextSnapshot: {
    entropy: number;
    gapStatus: string;
    streakStatus: string;
    patternType: string;
  };
  spinSequence: number[];
  missType: string;
  severity: number;
  occurrenceCount: number;
}

export interface LearningInsight {
  totalPatterns: number;
  totalMissPatterns: number;
  topMissPatterns: MissPatternInfo[];
  preventionRules: PreventionRule[];
  confidenceAdjustment: number;
  dozenBlacklist: number[]; // dozens to AVOID in current context
  dozenBoost: number[]; // dozens to BOOST in current context
}

export interface PreventionRule {
  condition: string;
  action: string;
  confidence: number;
  source: string;
}

// =============================================================================
// Spin Storage
// =============================================================================

export async function saveSpin(number: number, dozen: number, sessionId: string): Promise<string> {
  const spin = await db.spin.create({
    data: { number, dozen, sessionId },
  });
  return spin.id;
}

export async function getRecentSpins(limit: number = 100): Promise<{ number: number; dozen: number; createdAt: Date }[]> {
  const spins = await db.spin.findMany({
    orderBy: { createdAt: 'desc' },
    take: limit || undefined, // 0 or undefined = no limit (all spins)
  });
  return spins.map(s => ({ number: s.number, dozen: s.dozen, createdAt: s.createdAt }));
}

/** Get all spins belonging to a SPECIFIC session (filtered by sessionId). */
export async function getSpinsBySession(sessionId: string): Promise<{ number: number; dozen: number; createdAt: Date; sessionId: string }[]> {
  const spins = await db.spin.findMany({
    where: { sessionId },
    orderBy: { createdAt: 'asc' },
  });
  return spins.map(s => ({ number: s.number, dozen: s.dozen, createdAt: s.createdAt, sessionId: s.sessionId }));
}

/** Delete the serialized engine state so the engine starts fresh on next load. */
export async function clearEngineState(): Promise<void> {
  try {
    await db.engineState.deleteMany({});
  } catch { /* ignore */ }
}

/** Get ALL spins from the database (no limit) - used for full training */
export async function getAllSpins(): Promise<{ number: number; dozen: number; createdAt: Date }[]> {
  const spins = await db.spin.findMany({
    orderBy: { createdAt: 'desc' },
  });
  return spins.map(s => ({ number: s.number, dozen: s.dozen, createdAt: s.createdAt }));
}

export async function getTotalSpinCount(): Promise<number> {
  return db.spin.count();
}

// =============================================================================
// Prediction Storage & Verification
// =============================================================================

export async function savePrediction(
  triggerSpinId: string,
  predictedDozens: number[],
  patternType: string,
  confidence: number,
  source: string,
  systemLabel: string,
): Promise<string> {
  const prediction = await db.prediction.create({
    data: {
      spinId: triggerSpinId,
      predictedDozens: JSON.stringify(predictedDozens),
      patternType,
      confidence,
      source,
      systemLabel,
    },
  });
  return prediction.id;
}

/** Verify the last unverified prediction for a system with a new spin */
export async function verifyPendingPredictions(
  verifyingSpinId: string,
  actualDozen: number
): Promise<{ predictionId: string; wasWin: boolean; patternType: string; predictedDozens: number[]; source: string; systemLabel: string; confidence: number }[]> {
  // Find all pending (unverified) predictions
  const pending = await db.prediction.findMany({
    where: { wasWin: null },
    orderBy: { createdAt: 'asc' },
  });

  const results: { predictionId: string; wasWin: boolean; patternType: string; predictedDozens: number[]; source: string; systemLabel: string; confidence: number }[] = [];

  for (const pred of pending) {
    const predictedDozens: number[] = JSON.parse(pred.predictedDozens);
    const wasWin = predictedDozens.includes(actualDozen);

    await db.prediction.update({
      where: { id: pred.id },
      data: {
        wasWin,
        verifiedAt: new Date(),
        verifiedBySpinId: verifyingSpinId,
      },
    });

    results.push({
      predictionId: pred.id,
      wasWin,
      patternType: pred.patternType,
      predictedDozens,
      source: pred.source,
      systemLabel: pred.systemLabel,
      confidence: pred.confidence,
    });
  }

  return results;
}

// =============================================================================
// Pattern Memory Persistence
// =============================================================================

export interface PatternMemoryData {
  patternKey: string;
  predictedDozens: number[];
  hitCount: number;
  missCount: number;
  weight: number;
  emaWeight: number;
  bayesianPrior: number;
  bayesianPosterior: number;
}

export async function savePatternMemory(data: PatternMemoryData): Promise<void> {
  await db.patternMemory.upsert({
    where: { patternKey: data.patternKey },
    update: {
      predictedDozens: JSON.stringify(data.predictedDozens),
      hitCount: data.hitCount,
      missCount: data.missCount,
      weight: data.weight,
      emaWeight: data.emaWeight,
      bayesianPrior: data.bayesianPrior,
      bayesianPosterior: data.bayesianPosterior,
      lastSeenAt: new Date(),
    },
    create: {
      patternKey: data.patternKey,
      predictedDozens: JSON.stringify(data.predictedDozens),
      hitCount: data.hitCount,
      missCount: data.missCount,
      weight: data.weight,
      emaWeight: data.emaWeight,
      bayesianPrior: data.bayesianPrior,
      bayesianPosterior: data.bayesianPosterior,
    },
  });
}

export async function loadAllPatternMemory(): Promise<PatternMemoryData[]> {
  const records = await db.patternMemory.findMany();
  return records.map(r => ({
    patternKey: r.patternKey,
    predictedDozens: JSON.parse(r.predictedDozens),
    hitCount: r.hitCount,
    missCount: r.missCount,
    weight: r.weight,
    emaWeight: r.emaWeight,
    bayesianPrior: r.bayesianPrior,
    bayesianPosterior: r.bayesianPosterior,
  }));
}

export async function getPatternWeight(patternKey: string): Promise<number | null> {
  const record = await db.patternMemory.findUnique({ where: { patternKey } });
  return record ? record.emaWeight : null;
}

// =============================================================================
// Miss Pattern Tracking & Prevention — THE KEY SYSTEM
// =============================================================================

/**
 * Record a miss pattern — WHAT went wrong, WHEN, and in what CONTEXT
 * This is the foundation for preventing future misses
 */
export async function recordMissPattern(
  patternKey: string,
  actualDozen: number,
  predictedDozens: number[],
  contextSnapshot: {
    entropy: number;
    gapStatus: string;
    streakStatus: string;
    patternType: string;
  },
  spinSequence: number[],
  missType: string,
  severity: number
): Promise<void> {
  // FIXED: Auto-create pattern_memory entry if missing (was silently returning)
  let patternMemory = await db.patternMemory.findUnique({ where: { patternKey } });
  if (!patternMemory) {
    patternMemory = await db.patternMemory.create({
      data: {
        patternKey,
        predictedDozens: JSON.stringify(predictedDozens),
        hitCount: 0,
        missCount: 1,
        weight: 0.5,
        emaWeight: 0.5,
        bayesianPrior: 0.5,
        bayesianPosterior: 0.5,
      },
    });
  }

  // Check if this exact miss pattern already exists
  const existingMiss = await db.missPattern.findFirst({
    where: {
      patternMemoryId: patternMemory.id,
      actualDozen,
      predictedDozens: JSON.stringify(predictedDozens),
      missType,
    },
  });

  if (existingMiss) {
    // Update occurrence count and severity
    await db.missPattern.update({
      where: { id: existingMiss.id },
      data: {
        occurrenceCount: { increment: 1 },
        severity: Math.max(existingMiss.severity, severity),
        lastOccurredAt: new Date(),
        contextSnapshot: JSON.stringify(contextSnapshot),
        spinSequence: JSON.stringify(spinSequence),
      },
    });
  } else {
    // Create new miss pattern
    await db.missPattern.create({
      data: {
        patternMemoryId: patternMemory.id,
        actualDozen,
        predictedDozens: JSON.stringify(predictedDozens),
        contextSnapshot: JSON.stringify(contextSnapshot),
        spinSequence: JSON.stringify(spinSequence),
        missType,
        severity,
      },
    });
  }
}

/**
 * Get all miss patterns for a specific pattern key
 */
export async function getMissPatternsForPattern(patternKey: string): Promise<MissPatternInfo[]> {
  const patternMemory = await db.patternMemory.findUnique({
    where: { patternKey },
    include: { missPatterns: true },
  });

  if (!patternMemory) return [];

  return patternMemory.missPatterns.map(mp => ({
    patternKey,
    actualDozen: mp.actualDozen,
    predictedDozens: JSON.parse(mp.predictedDozens),
    contextSnapshot: JSON.parse(mp.contextSnapshot),
    spinSequence: JSON.parse(mp.spinSequence),
    missType: mp.missType,
    severity: mp.severity,
    occurrenceCount: mp.occurrenceCount,
  }));
}

/**
 * Get the top miss patterns across ALL patterns — most frequent mistakes
 */
export async function getTopMissPatterns(limit: number = 20): Promise<MissPatternInfo[]> {
  const missPatterns = await db.missPattern.findMany({
    orderBy: [{ occurrenceCount: 'desc' }, { severity: 'desc' }],
    take: limit,
    include: { patternMemory: true },
  });

  return missPatterns.map(mp => ({
    patternKey: mp.patternMemory.patternKey,
    actualDozen: mp.actualDozen,
    predictedDozens: JSON.parse(mp.predictedDozens),
    contextSnapshot: JSON.parse(mp.contextSnapshot),
    spinSequence: JSON.parse(mp.spinSequence),
    missType: mp.missType,
    severity: mp.severity,
    occurrenceCount: mp.occurrenceCount,
  }));
}

/**
 * Generate learning insights — the brain of the prevention system
 * Analyzes past misses and generates rules to prevent future ones
 */
export async function generateLearningInsights(
  currentContext: {
    patternType: string;
    entropy: number;
    gapStatus: string;
    streakStatus: string;
    recentSequence: number[];
  }
): Promise<LearningInsight> {
  // Get all pattern memory entries
  const allPatterns = await db.patternMemory.findMany({
    include: { missPatterns: true },
  });

  const totalPatterns = allPatterns.length;
  let totalMissPatterns = 0;
  const topMissPatterns: MissPatternInfo[] = [];
  const preventionRules: PreventionRule[] = [];
  const dozenMissCounts: Record<number, number> = { 1: 0, 2: 0, 3: 0 };
  const dozenHitCounts: Record<number, number> = { 1: 0, 2: 0, 3: 0 };

  // Analyze each pattern
  for (const pm of allPatterns) {
    totalMissPatterns += pm.missPatterns.length;

    for (const mp of pm.missPatterns) {
      // Track which dozens are most frequently MISSED (actual but not predicted)
      dozenMissCounts[mp.actualDozen] = (dozenMissCounts[mp.actualDozen] || 0) + mp.occurrenceCount;

      // Track which dozens are most frequently HIT (predicted correctly)
      const predictedDozens: number[] = JSON.parse(pm.predictedDozens);
      if (predictedDozens.includes(mp.actualDozen)) {
        dozenHitCounts[mp.actualDozen] = (dozenHitCounts[mp.actualDozen] || 0) + mp.occurrenceCount;
      }

      // FIXED: Lower thresholds — include if occurrence_count >= 1 or severity >= 0.4
      if (mp.occurrenceCount >= 1 || mp.severity >= 0.4) {
        topMissPatterns.push({
          patternKey: pm.patternKey,
          actualDozen: mp.actualDozen,
          predictedDozens: JSON.parse(mp.predictedDozens),
          contextSnapshot: JSON.parse(mp.contextSnapshot),
          spinSequence: JSON.parse(mp.spinSequence),
          missType: mp.missType,
          severity: mp.severity,
          occurrenceCount: mp.occurrenceCount,
        });
      }

      // Check if current context matches this miss pattern's context
      const context = JSON.parse(mp.contextSnapshot) as { entropy: number; gapStatus: string; streakStatus: string; patternType: string };
      const contextSimilarity = computeContextSimilarity(currentContext, context);

      // FIXED: Lower thresholds — similarity > 0.25 (was 0.5), count >= 1 (was 2)
      if (contextSimilarity > 0.25 && mp.occurrenceCount >= 1) {
        // Generate a prevention rule
        const predictedDozensArr: number[] = JSON.parse(mp.predictedDozens);
        const wrongDozens = predictedDozensArr; // these were wrong
        const rightDozen = mp.actualDozen; // this was the actual

        preventionRules.push({
          condition: `Pattern ${pm.patternKey} in ${context.patternType}/${context.gapStatus} context`,
          action: `AVOID dozens ${wrongDozens.join(',')} — historically misses to D${rightDozen} (${mp.occurrenceCount}x)`,
          confidence: Math.min(0.95, contextSimilarity * (0.5 + mp.occurrenceCount * 0.1)),
          source: mp.missType,
        });
      }
    }

    // Sort and limit top miss patterns
    topMissPatterns.sort((a, b) => b.occurrenceCount - a.occurrenceCount);
  }

  // Compute dozen blacklist and boost lists
  const dozenBlacklist: number[] = [];
  const dozenBoost: number[] = [];

  for (const d of [1, 2, 3]) {
    const missRate = dozenMissCounts[d] / Math.max(1, dozenMissCounts[d] + dozenHitCounts[d]);
    // FIXED: Lower thresholds for blacklist/boost
    if (missRate > 0.45 && dozenMissCounts[d] >= 2) {
      dozenBlacklist.push(d); // this dozen is frequently where we MISS
    }
    if (missRate < 0.35 && dozenHitCounts[d] >= 2) {
      dozenBoost.push(d); // this dozen is frequently where we HIT correctly
    }
  }

  // Compute global confidence adjustment based on recent performance
  const recentPredictions = await db.prediction.findMany({
    where: { wasWin: { not: null } },
    orderBy: { createdAt: 'desc' },
    take: 20,
  });

  let confidenceAdjustment = 0;
  if (recentPredictions.length >= 5) {
    const recentWinRate = recentPredictions.filter(p => p.wasWin === true).length / recentPredictions.length;
    if (recentWinRate < 0.4) confidenceAdjustment = -0.15; // losing — be more conservative
    else if (recentWinRate > 0.7) confidenceAdjustment = 0.1; // winning — can be slightly more confident
  }

  return {
    totalPatterns,
    totalMissPatterns,
    topMissPatterns: topMissPatterns.slice(0, 10),
    preventionRules: preventionRules.slice(0, 10),
    confidenceAdjustment,
    dozenBlacklist,
    dozenBoost,
  };
}

/**
 * Compute similarity between two contexts (0 to 1)
 */
function computeContextSimilarity(
  current: { patternType: string; entropy: number; gapStatus: string; streakStatus: string; recentSequence: number[] },
  historical: { entropy: number; gapStatus: string; streakStatus: string; patternType: string }
): number {
  let score = 0;

  // Pattern type match
  if (current.patternType === historical.patternType) score += 0.3;

  // Gap status match
  if (current.gapStatus === historical.gapStatus) score += 0.25;

  // Streak status match
  if (current.streakStatus === historical.streakStatus) score += 0.2;

  // Entropy similarity (within 0.3)
  if (Math.abs(current.entropy - historical.entropy) < 0.3) score += 0.25;

  return score;
}

// =============================================================================
// System Performance Tracking
// =============================================================================

export async function recordSystemPerformance(
  systemName: string,
  contextKey: string,
  win: boolean
): Promise<void> {
  const existing = await db.systemPerformance.findUnique({
    where: { systemName_contextKey: { systemName, contextKey } },
  });

  if (existing) {
    const newTotal = existing.total + 1;
    const newWins = existing.wins + (win ? 1 : 0);
    const actualRate = newWins / newTotal;
    const emaAlpha = 0.1;
    const newEma = emaAlpha * actualRate + (1 - emaAlpha) * existing.emaWinRate;

    await db.systemPerformance.update({
      where: { id: existing.id },
      data: {
        wins: newWins,
        total: newTotal,
        emaWinRate: newEma,
      },
    });
  } else {
    await db.systemPerformance.create({
      data: {
        systemName,
        contextKey,
        wins: win ? 1 : 0,
        total: 1,
        emaWinRate: win ? 0.55 : 0.45, // slight starting bias
      },
    });
  }
}

export async function getBestSystemForContext(contextKey: string): Promise<string> {
  const records = await db.systemPerformance.findMany({
    where: { contextKey, total: { gte: 3 } },
    orderBy: { emaWinRate: 'desc' },
    take: 1,
  });

  if (records.length > 0 && records[0].emaWinRate > 0.5) {
    return records[0].systemName;
  }

  // Fall back to global best
  const globalBest = await db.systemPerformance.findMany({
    where: { total: { gte: 5 } },
    orderBy: { emaWinRate: 'desc' },
    take: 1,
  });

  return globalBest.length > 0 ? globalBest[0].systemName : 'combined';
}

// =============================================================================
// Global Stats
// =============================================================================

export async function updateGlobalStat(key: string, value: string): Promise<void> {
  await db.globalStats.upsert({
    where: { key },
    update: { value },
    create: { key, value },
  });
}

export async function getGlobalStat(key: string): Promise<string | null> {
  const stat = await db.globalStats.findUnique({ where: { key } });
  return stat?.value ?? null;
}

// =============================================================================
// Bulk Save: Save all engine pattern memory to DB (for persistence)
// =============================================================================

export interface PatternMemoryEntry {
  patternKey: string;
  predictedDozens: number[];
  hitCount: number;
  missCount: number;
  weight: number;
  emaWeight: number;
  bayesianPrior: number;
  bayesianPosterior: number;
}

export async function bulkSavePatternMemory(entries: PatternMemoryEntry[]): Promise<void> {
  // LIMIT: Only save the most important patterns to prevent DB overload.
  // Sort by total observations (hitCount + missCount) and keep top 10 entries.
  // This prevents hundreds of sequential INSERT operations from killing the server.
  const MAX_ENTRIES = 50;
  
  const sorted = [...entries].sort((a, b) => 
    (b.hitCount + b.missCount) - (a.hitCount + a.missCount)
  );
  const toSave = sorted.slice(0, MAX_ENTRIES);
  
  for (const entry of toSave) {
    try {
      await savePatternMemory(entry);
    } catch {
      // Skip failed saves to prevent cascade failures
    }
  }
}

// =============================================================================
// Get persistent stats for UI
// =============================================================================

export async function getPersistentStats(): Promise<{
  totalSpins: number;
  totalPredictions: number;
  totalWins: number;
  totalMisses: number;
  globalWinRate: number;
  totalPatternsLearned: number;
  totalMissPatterns: number;
  bestSystem: string;
  recentWinRate: number;
}> {
  const totalSpins = await db.spin.count();
  const totalPredictions = await db.prediction.count({ where: { wasWin: { not: null } } });
  const totalWins = await db.prediction.count({ where: { wasWin: true } });
  const totalMisses = await db.prediction.count({ where: { wasWin: false } });
  const globalWinRate = totalPredictions > 0 ? totalWins / totalPredictions : 0;
  const totalPatternsLearned = await db.patternMemory.count();
  const totalMissPatterns = await db.missPattern.count();

  // Recent win rate (last 20 verified predictions)
  const recentPreds = await db.prediction.findMany({
    where: { wasWin: { not: null } },
    orderBy: { createdAt: 'desc' },
    take: 20,
  });
  const recentWins = recentPreds.filter(p => p.wasWin === true).length;
  const recentWinRate = recentPreds.length > 0 ? recentWins / recentPreds.length : 0;

  // Best system
  const bestSystem = await getBestSystemForContext('global');

  return {
    totalSpins,
    totalPredictions,
    totalWins,
    totalMisses,
    globalWinRate,
    totalPatternsLearned,
    totalMissPatterns,
    bestSystem,
    recentWinRate,
  };
}

// =============================================================================
// Tables Availability — SQLite/Prisma is ALWAYS available
// =============================================================================
// (Mirrors the Supabase service API so the route layer is DB-agnostic.)

let tablesAvailableCache = true;

export async function areTablesAvailable(): Promise<boolean> {
  // With Prisma + SQLite the schema is always in sync (db:push), so tables
  // are always available. We keep a tiny cache to avoid repeated checks.
  return tablesAvailable;
}

export function resetTablesCache(): void {
  tablesAvailableCache = true;
}

const tablesAvailable = true;

// =============================================================================
// Settings — Key/Value store (mirrors Supabase signature)
// =============================================================================

export async function getSetting(key: string): Promise<{ data: string | null; error: string | null }> {
  try {
    const row = await db.settings.findUnique({ where: { key } });
    if (!row) return { data: null, error: 'Not found' };
    return { data: row.value, error: null };
  } catch (err) {
    return { data: null, error: String(err) };
  }
}

export async function setSetting(key: string, value: string): Promise<void> {
  try {
    await db.settings.upsert({
      where: { key },
      update: { value },
      create: { key, value },
    });
  } catch (error) {
    console.error('[db-service] setSetting error:', key, error);
  }
}

// =============================================================================
// Prediction History — Persistent WIN/MISS log (mirrors Supabase signature)
// =============================================================================

export interface PredictionHistoryEntry {
  uniqueId: number;
  result: string;
  triggerNumber: number;
  totalNumber: number;
  isWin: boolean;
  explanation: string;
  system1Result: string;
  system2Result: string;
  system3Result: string;
  combinedResult: string;
  patternType: string;
  system1Win?: boolean;
  system2Win?: boolean;
  system3Win?: boolean;
  combinedWin?: boolean;
  predictedDozens: number[];
  actualDozen: number;
  confidence: number;
  source: string;
  /** Running score after this spin (+1 for WIN, -1 for MISS) */
  score?: number;
  /** Score delta for this spin (+1 or -1) */
  scoreDelta?: number;
  /** HIGH/LOW edition fields */
  predictedColor?: string;
  actualColor?: string;
  betAction?: string;
}

export async function savePredictionHistoryEntry(
  entry: PredictionHistoryEntry,
  sessionId: string = 'default',
): Promise<void> {
  try {
    const safeConfidence = Number.isFinite(entry.confidence as number) ? (entry.confidence as number) : 0.5;
    const safeActualDozen = Number.isFinite(entry.actualDozen as number) ? (entry.actualDozen as number) : 0;
    const safeTriggerNumber = Number.isFinite(entry.triggerNumber as number) ? (entry.triggerNumber as number) : 0;
    const safeTotalNumber = Number.isFinite(entry.totalNumber as number) ? (entry.totalNumber as number) : 0;

    // UPSERT by (sessionId, uniqueId) — prevents duplicate entries when the
    // same spin's background processing runs more than once (race condition safety net).
    await db.predictionHistory.upsert({
      where: { sessionId_uniqueId: { sessionId, uniqueId: entry.uniqueId } },
      update: {
        result: entry.result || 'MISS',
        triggerNumber: safeTriggerNumber,
        totalNumber: safeTotalNumber,
        isWin: entry.isWin ?? false,
        explanation: entry.explanation || '',
        system1Result: entry.system1Result || 'N/A',
        system2Result: entry.system2Result || 'N/A',
        system3Result: entry.system3Result || 'N/A',
        combinedResult: entry.combinedResult || 'wait',
        patternType: entry.patternType || 'wait',
        system1Win: entry.system1Win ?? null,
        system2Win: entry.system2Win ?? null,
        system3Win: entry.system3Win ?? null,
        combinedWin: entry.combinedWin ?? null,
        predictedDozens: JSON.stringify(entry.predictedDozens || []),
        actualDozen: safeActualDozen,
        confidence: safeConfidence,
        source: entry.source || '',
        score: entry.score ?? null,
        scoreDelta: entry.scoreDelta ?? null,
        predictedColor: entry.predictedColor ?? null,
        actualColor: entry.actualColor ?? null,
        betAction: entry.betAction ?? null,
      },
      create: {
        sessionId,
        uniqueId: entry.uniqueId,
        result: entry.result || 'MISS',
        triggerNumber: safeTriggerNumber,
        totalNumber: safeTotalNumber,
        isWin: entry.isWin ?? false,
        explanation: entry.explanation || '',
        system1Result: entry.system1Result || 'N/A',
        system2Result: entry.system2Result || 'N/A',
        system3Result: entry.system3Result || 'N/A',
        combinedResult: entry.combinedResult || 'wait',
        patternType: entry.patternType || 'wait',
        system1Win: entry.system1Win ?? null,
        system2Win: entry.system2Win ?? null,
        system3Win: entry.system3Win ?? null,
        combinedWin: entry.combinedWin ?? null,
        predictedDozens: JSON.stringify(entry.predictedDozens || []),
        actualDozen: safeActualDozen,
        confidence: safeConfidence,
        source: entry.source || '',
        score: entry.score ?? null,
        scoreDelta: entry.scoreDelta ?? null,
        predictedColor: entry.predictedColor ?? null,
        actualColor: entry.actualColor ?? null,
        betAction: entry.betAction ?? null,
      },
    });
  } catch (err) {
    // Prediction history persistence is non-critical — fail silently
    console.error('[db-service] savePredictionHistoryEntry error:', err);
  }
}

export async function loadPredictionHistory(
  sessionId: string = 'default',
  limit: number = 500,
): Promise<PredictionHistoryEntry[]> {
  try {
    // CRITICAL: Filter by sessionId so each session only sees its OWN history.
    // Without this filter, history from other sessions would mix in and produce
    // different results between getState and loadHistory.
    const rows = await db.predictionHistory.findMany({
      where: { sessionId },
      orderBy: { createdAt: 'asc' },
      take: limit,
    });
    if (!rows || rows.length === 0) return [];

    return rows.map(r => ({
      uniqueId: r.uniqueId,
      result: r.result,
      triggerNumber: r.triggerNumber,
      totalNumber: r.totalNumber,
      isWin: r.isWin,
      explanation: r.explanation,
      system1Result: r.system1Result,
      system2Result: r.system2Result,
      system3Result: r.system3Result,
      combinedResult: r.combinedResult,
      patternType: r.patternType,
      system1Win: r.system1Win ?? undefined,
      system2Win: r.system2Win ?? undefined,
      system3Win: r.system3Win ?? undefined,
      combinedWin: r.combinedWin ?? undefined,
      predictedDozens: JSON.parse(r.predictedDozens || '[]'),
      actualDozen: r.actualDozen,
      confidence: r.confidence,
      source: r.source,
      score: r.score ?? undefined,
      scoreDelta: r.scoreDelta ?? undefined,
      predictedColor: (r as { predictedColor?: string }).predictedColor ?? undefined,
      actualColor: (r as { actualColor?: string }).actualColor ?? undefined,
      betAction: (r as { betAction?: string }).betAction ?? undefined,
    }));
  } catch (err) {
    console.error('[db-service] loadPredictionHistory error:', err);
    return [];
  }
}

export async function getPredictionHistoryCount(_sessionId: string = 'default'): Promise<number> {
  try {
    return await db.predictionHistory.count();
  } catch {
    return 0;
  }
}

export async function ensurePredictionHistoryTable(): Promise<boolean> {
  // With Prisma + SQLite the table is created via db:push, so it always exists.
  return true;
}

// =============================================================================
// Engine State Persistence — Serialize/Deserialize full engine state
// =============================================================================
// When the engine replays spins on startup, it starts with empty learning
// state (Markov chains, Bayesian priors, pattern memory, etc.), so predictions
// differ from what was shown live. Persisting the serialized engine state
// solves this — we restore the full learning state instead of replaying.
// =============================================================================

const MAX_CHUNK = 900000; // 900KB per chunk (keeps rows manageable)

export async function saveEngineState(engineState: string, spinCount: number, sessionId?: string): Promise<void> {
  try {
    // Store spin count
    await db.engineState.upsert({
      where: { key: 'engine_state_spin_count' },
      update: { value: String(spinCount) },
      create: { key: 'engine_state_spin_count', value: String(spinCount) },
    });

    // Store WHICH session this engine state belongs to — critical so that
    // switching sessions doesn't restore another session's learning/history.
    if (sessionId) {
      await db.engineState.upsert({
        where: { key: 'engine_state_session_id' },
        update: { value: sessionId },
        create: { key: 'engine_state_session_id', value: sessionId },
      });
    }

    if (engineState.length <= MAX_CHUNK) {
      // Single entry
      await db.engineState.upsert({
        where: { key: 'engine_state_main' },
        update: { value: engineState },
        create: { key: 'engine_state_main', value: engineState },
      });
      // Remove any old chunks
      await db.engineState.deleteMany({ where: { key: { startsWith: 'engine_state_chunk_' } } });
      await db.engineState.deleteMany({ where: { key: 'engine_state_chunks' } });
    } else {
      // Split into chunks
      const chunks = Math.ceil(engineState.length / MAX_CHUNK);
      console.log(`[EngineState] Splitting into ${chunks} chunks (${(engineState.length / 1024 / 1024).toFixed(2)}MB total)`);

      await db.engineState.upsert({
        where: { key: 'engine_state_chunks' },
        update: { value: String(chunks) },
        create: { key: 'engine_state_chunks', value: String(chunks) },
      });
      // Remove old single-entry state
      await db.engineState.deleteMany({ where: { key: 'engine_state_main' } });

      for (let i = 0; i < chunks; i++) {
        const chunk = engineState.slice(i * MAX_CHUNK, (i + 1) * MAX_CHUNK);
        await db.engineState.upsert({
          where: { key: `engine_state_chunk_${i}` },
          update: { value: chunk },
          create: { key: `engine_state_chunk_${i}`, value: chunk },
        });
      }
    }
  } catch (err) {
    // Engine state persistence is non-critical — fail silently
    console.error('[db-service] saveEngineState error:', err);
  }
}

export async function loadEngineState(): Promise<{ state: string; spinCount: number; sessionId: string | null } | null> {
  try {
    const countRow = await db.engineState.findUnique({ where: { key: 'engine_state_spin_count' } });
    if (!countRow) return null;
    const spinCount = parseInt(countRow.value, 10) || 0;

    // Read WHICH session this engine state belongs to
    const sessionRow = await db.engineState.findUnique({ where: { key: 'engine_state_session_id' } });
    const stateSessionId = sessionRow?.value || null;

    // Check if we have chunks
    const chunksRow = await db.engineState.findUnique({ where: { key: 'engine_state_chunks' } });
    let state = '';

    if (chunksRow) {
      const numChunks = parseInt(chunksRow.value, 10) || 0;
      for (let i = 0; i < numChunks; i++) {
        const chunkRow = await db.engineState.findUnique({ where: { key: `engine_state_chunk_${i}` } });
        if (!chunkRow) {
          console.error(`[db-service] Failed to load engine state chunk ${i}`);
          return null;
        }
        state += chunkRow.value;
      }
    } else {
      const stateRow = await db.engineState.findUnique({ where: { key: 'engine_state_main' } });
      if (!stateRow) return null;
      state = stateRow.value;
    }

    if (!state) return null;
    return { state, spinCount, sessionId: stateSessionId };
  } catch (err) {
    console.error('[db-service] loadEngineState error:', err);
    return null;
  }
}

// =============================================================================
// Recent verified predictions — used by XGBoost miss analysis
// =============================================================================

export async function getRecentVerifiedPredictions(limit: number = 100): Promise<{
  predictedDozens: string;
  wasWin: boolean | null;
  confidence: number;
  patternType: string;
}[]> {
  try {
    const rows = await db.prediction.findMany({
      where: { wasWin: { not: null } },
      orderBy: { createdAt: 'desc' },
      take: limit,
      select: { predictedDozens: true, wasWin: true, confidence: true, patternType: true },
    });
    return rows.map(r => ({
      predictedDozens: r.predictedDozens,
      wasWin: r.wasWin,
      confidence: r.confidence,
      patternType: r.patternType,
    }));
  } catch {
    return [];
  }
}

// =============================================================================
// Clear All Data — wipes the database for a truly fresh start
// =============================================================================
// The `clear` action in the API route resets the in-memory engine, but without
// clearing the DB, old spins/predictions/history persist. On the next addSpin,
// the engine reloads all old spins from the DB, producing a DIFFERENT state
// than what the user saw live. This function wipes ALL tables so that after
// `clear`, the engine and DB are both truly empty — guaranteeing live ===
// refresh consistency.
// =============================================================================

export async function clearAllData(): Promise<void> {
  // Delete in dependency order (children first, then parents)
  await db.predictionHistory.deleteMany({});
  await db.prediction.deleteMany({});
  await db.missPattern.deleteMany({});
  await db.patternMemory.deleteMany({});
  await db.systemPerformance.deleteMany({});
  await db.spin.deleteMany({});
  await db.engineState.deleteMany({});
  await db.globalStats.deleteMany({});
  console.log('[db-service] clearAllData: all tables wiped');
}

// =============================================================================
// Delete Data by Date Range — removes spins (and their related data) that
// were created between [startDate, endDate] inclusive. Both bounds are
// interpreted as LOCAL day boundaries (startDate = 00:00:00, endDate = 23:59:59).
// =============================================================================

export interface DateRangeDeleteResult {
  spinsDeleted: number;
  predictionsDeleted: number;
  predictionHistoryDeleted: number;
  patternMemoryDeleted: number;
  missPatternDeleted: number;
  systemPerformanceDeleted: number;
}

export async function deleteDataByDateRange(
  startDate: string,
  endDate: string,
): Promise<DateRangeDeleteResult> {
  // Build inclusive bounds: startDate 00:00:00 → endDate 23:59:59.999
  const start = new Date(`${startDate}T00:00:00.000`);
  const end = new Date(`${endDate}T23:59:59.999`);

  if (isNaN(start.getTime()) || isNaN(end.getTime())) {
    throw new Error(`Invalid date range: start="${startDate}", end="${endDate}"`);
  }
  if (start > end) {
    throw new Error(`Start date (${startDate}) must be <= end date (${endDate})`);
  }

  // 1. Find spins in range — these are the anchor; related tables reference them
  const spinsInRange = await db.spin.findMany({
    where: { createdAt: { gte: start, lte: end } },
    select: { id: true },
  });
  const spinIds = spinsInRange.map(s => s.id);

  // 2. Delete PredictionHistory rows created in range (no FK to Spin, uses createdAt)
  const predictionHistoryDeleted = await db.predictionHistory.deleteMany({
    where: { createdAt: { gte: start, lte: end } },
  }).then(r => r.count).catch(() => 0);

  // 3. Delete Predictions linked to the spins in range (by spinId OR verifiedBySpinId)
  let predictionsDeleted = 0;
  if (spinIds.length > 0) {
    predictionsDeleted = await db.prediction.deleteMany({
      where: {
        OR: [
          { spinId: { in: spinIds } },
          { verifiedBySpinId: { in: spinIds } },
        ],
      },
    }).then(r => r.count).catch(() => 0);
  } else {
    // No spins — still delete predictions by createdAt in range
    predictionsDeleted = await db.prediction.deleteMany({
      where: { createdAt: { gte: start, lte: end } },
    }).then(r => r.count).catch(() => 0);
  }

  // 4. Delete PatternMemory / MissPattern / SystemPerformance by lastSeenAt/createdAt in range
  const patternMemoryDeleted = await db.patternMemory.deleteMany({
    where: { OR: [{ lastSeenAt: { gte: start, lte: end } }, { createdAt: { gte: start, lte: end } }] },
  }).then(r => r.count).catch(() => 0);

  const missPatternDeleted = await db.missPattern.deleteMany({
    where: { OR: [{ lastOccurredAt: { gte: start, lte: end } }, { createdAt: { gte: start, lte: end } }] },
  }).then(r => r.count).catch(() => 0);

  const systemPerformanceDeleted = await db.systemPerformance.deleteMany({
    where: { lastUpdatedAt: { gte: start, lte: end } },
  }).then(r => r.count).catch(() => 0);

  // 5. Finally delete the spins themselves
  const spinsDeleted = await db.spin.deleteMany({
    where: { id: { in: spinIds } },
  }).then(r => r.count).catch(() => 0);

  // 6. Clear serialized engine state — it's now stale because spins were removed.
  // The engine will replay remaining spins fresh on next load.
  await db.engineState.deleteMany({}).catch(() => {});

  console.log(`[db-service] deleteDataByDateRange(${startDate} → ${endDate}): spins=${spinsDeleted}, predictions=${predictionsDeleted}, history=${predictionHistoryDeleted}, patterns=${patternMemoryDeleted}, misses=${missPatternDeleted}, sysPerf=${systemPerformanceDeleted}`);

  return {
    spinsDeleted,
    predictionsDeleted,
    predictionHistoryDeleted,
    patternMemoryDeleted,
    missPatternDeleted,
    systemPerformanceDeleted,
  };
}

// =============================================================================
// SESSION MANAGEMENT
// =============================================================================
// List, delete, export, import sessions. Each session is identified by its
// sessionId (stored on Spin + PredictionHistory rows).

export interface SessionInfo {
  sessionId: string;
  createdAt: Date;
  lastActive: Date;
  spinCount: number;
  winCount: number;
  lossCount: number;
  firstNumber: number | null;
  lastNumber: number | null;
}

/** List all sessions with metadata, newest first. */
export async function listSessions(): Promise<SessionInfo[]> {
  try {
    // Get all spins grouped by sessionId
    const spins = await db.spin.findMany({
      select: { sessionId: true, number: true, createdAt: true },
      orderBy: { createdAt: 'asc' },
    });
    if (spins.length === 0) return [];

    // Group by sessionId
    const map = new Map<string, { createdAt: Date; lastActive: Date; spinCount: number; firstNumber: number | null; lastNumber: number | null }>();
    for (const s of spins) {
      const existing = map.get(s.sessionId);
      if (existing) {
        existing.spinCount++;
        existing.lastActive = s.createdAt;
        existing.lastNumber = s.number;
      } else {
        map.set(s.sessionId, {
          createdAt: s.createdAt,
          lastActive: s.createdAt,
          spinCount: 1,
          firstNumber: s.number,
          lastNumber: s.number,
        });
      }
    }

    // Get win/loss counts from PredictionHistory per session
    const history = await db.predictionHistory.findMany({
      select: { sessionId: true, isWin: true },
    });
    const winMap = new Map<string, { wins: number; losses: number }>();
    for (const h of history) {
      const ex = winMap.get(h.sessionId) || { wins: 0, losses: 0 };
      if (h.isWin) ex.wins++; else ex.losses++;
      winMap.set(h.sessionId, ex);
    }

    // Build result array
    const result: SessionInfo[] = [];
    for (const [sessionId, info] of map.entries()) {
      const wl = winMap.get(sessionId) || { wins: 0, losses: 0 };
      result.push({
        sessionId,
        createdAt: info.createdAt,
        lastActive: info.lastActive,
        spinCount: info.spinCount,
        winCount: wl.wins,
        lossCount: wl.losses,
        firstNumber: info.firstNumber,
        lastNumber: info.lastNumber,
      });
    }

    // Sort newest first by lastActive
    result.sort((a, b) => b.lastActive.getTime() - a.lastActive.getTime());
    return result;
  } catch (error) {
    console.error('[db-service] listSessions error:', error);
    return [];
  }
}

/** Delete a session and all its data (spins, predictions, history). */
export async function deleteSession(sessionId: string): Promise<{ spinsDeleted: number; predictionsDeleted: number; historyDeleted: number }> {
  try {
    // Find spin IDs for this session
    const spins = await db.spin.findMany({ where: { sessionId }, select: { id: true } });
    const spinIds = spins.map(s => s.id);

    const historyDeleted = await db.predictionHistory.deleteMany({ where: { sessionId } }).then(r => r.count).catch(() => 0);
    const predictionsDeleted = await db.prediction.deleteMany({
      where: { OR: [{ spinId: { in: spinIds } }, { verifiedBySpinId: { in: spinIds } }] },
    }).then(r => r.count).catch(() => 0);
    const spinsDeleted = await db.spin.deleteMany({ where: { sessionId } }).then(r => r.count).catch(() => 0);

    // Clear stale engine state
    await db.engineState.deleteMany({}).catch(() => {});

    console.log(`[db-service] deleteSession(${sessionId}): spins=${spinsDeleted}, predictions=${predictionsDeleted}, history=${historyDeleted}`);
    return { spinsDeleted, predictionsDeleted, historyDeleted };
  } catch (error) {
    console.error('[db-service] deleteSession error:', error);
    return { spinsDeleted: 0, predictionsDeleted: 0, historyDeleted: 0 };
  }
}

/** Export a session's full data as JSON (spins + history + metadata). */
export async function exportSession(sessionId: string): Promise<{
  sessionId: string;
  exportedAt: string;
  spins: { number: number; dozen: number; createdAt: string }[];
  history: { uniqueId: number; result: string; triggerNumber: number; totalNumber: number; isWin: boolean; createdAt: string }[];
} | null> {
  try {
    const spins = await db.spin.findMany({
      where: { sessionId },
      orderBy: { createdAt: 'asc' },
      select: { number: true, dozen: true, createdAt: true },
    });
    if (spins.length === 0) return null;

    const history = await db.predictionHistory.findMany({
      where: { sessionId },
      orderBy: { createdAt: 'asc' },
      select: { uniqueId: true, result: true, triggerNumber: true, totalNumber: true, isWin: true, createdAt: true },
    });

    return {
      sessionId,
      exportedAt: new Date().toISOString(),
      spins: spins.map(s => ({ number: s.number, dozen: s.dozen, createdAt: s.createdAt.toISOString() })),
      history: history.map(h => ({ uniqueId: h.uniqueId, result: h.result, triggerNumber: h.triggerNumber, totalNumber: h.totalNumber, isWin: h.isWin, createdAt: h.createdAt.toISOString() })),
    };
  } catch (error) {
    console.error('[db-service] exportSession error:', error);
    return null;
  }
}

/** Import spins into a session (used by session import). Returns count imported. */
export async function importSessionData(sessionId: string, spins: { number: number; dozen?: number; createdAt?: string }[]): Promise<number> {
  try {
    let imported = 0;
    for (const s of spins) {
      const num = s.number;
      if (typeof num !== 'number' || num < 0 || num > 36) continue;
      const computedDozen = (s as { dozen?: number }).dozen ?? Math.floor(num / 12) + 1; // compute if missing
      const createdAt = s.createdAt ? new Date(s.createdAt) : new Date(Date.now() + imported); // preserve order
      await db.spin.create({
        data: { number: num, dozen: computedDozen, sessionId, createdAt },
      });
      imported++;
    }
    // Clear stale engine state so the imported spins get replayed
    await db.engineState.deleteMany({}).catch(() => {});
    console.log(`[db-service] importSessionData(${sessionId}): ${imported} spins imported`);
    return imported;
  } catch (error) {
    console.error('[db-service] importSessionData error:', error);
    return 0;
  }
}

// =============================================================================
// SAVED DATE RANGE + DELETE SECRETS (for API-triggered range delete)
// =============================================================================
// Stored in the Settings table (key/value). Each saved range + secret is a JSON
// object kept under keys "saved_range_<id>" and "delete_secret_<secret>".

export interface SavedRange {
  id: string;
  label: string;
  startDate: string; // yyyy-mm-dd
  endDate: string;   // yyyy-mm-dd OR 'now' (resolved to current time at delete)
  createdAt: string;
}

export interface DeleteSecret {
  secret: string;
  rangeId: string | null; // null = delete ALL data (unlimited)
  label: string;
  createdAt: string;
  expiresAt: string | null; // null = never expires
  uses: number;
  lastUsedAt: string | null;
}

/** Save a date range (persists across refreshes). */
export async function saveDateRange(label: string, startDate: string, endDate: string): Promise<SavedRange> {
  const id = `range_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  const range: SavedRange = { id, label, startDate, endDate, createdAt: new Date().toISOString() };
  await db.settings.upsert({
    where: { key: `saved_range_${id}` },
    update: { value: JSON.stringify(range) },
    create: { key: `saved_range_${id}`, value: JSON.stringify(range) },
  });
  return range;
}

/** List all saved date ranges. */
export async function listSavedRanges(): Promise<SavedRange[]> {
  const rows = await db.settings.findMany({ where: { key: { startsWith: 'saved_range_' } } });
  return rows.map(r => {
    try { return JSON.parse(r.value) as SavedRange; } catch { return null; }
  }).filter(Boolean) as SavedRange[];
}

/** Delete a saved date range. */
export async function deleteSavedRange(id: string): Promise<void> {
  await db.settings.deleteMany({ where: { key: `saved_range_${id}` } });
  // Also delete any secrets pointing to this range
  const secrets = await db.settings.findMany({ where: { key: { startsWith: 'delete_secret_' } } });
  for (const s of secrets) {
    try {
      const parsed = JSON.parse(s.value) as DeleteSecret;
      if (parsed.rangeId === id) {
        await db.settings.deleteMany({ where: { key: s.key } });
      }
    } catch { /* ignore */ }
  }
}

/** Generate a delete secret. rangeId=null means "delete ALL data" (unlimited). */
export async function generateDeleteSecret(opts: { label: string; rangeId: string | null; expiresAt: string | null }): Promise<DeleteSecret> {
  const secret = `del_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 20)}`;
  const ds: DeleteSecret = {
    secret,
    rangeId: opts.rangeId,
    label: opts.label,
    createdAt: new Date().toISOString(),
    expiresAt: opts.expiresAt,
    uses: 0,
    lastUsedAt: null,
  };
  await db.settings.upsert({
    where: { key: `delete_secret_${secret}` },
    update: { value: JSON.stringify(ds) },
    create: { key: `delete_secret_${secret}`, value: JSON.stringify(ds) },
  });
  return ds;
}

/** List all delete secrets. */
export async function listDeleteSecrets(): Promise<DeleteSecret[]> {
  const rows = await db.settings.findMany({ where: { key: { startsWith: 'delete_secret_' } } });
  return rows.map(r => {
    try { return JSON.parse(r.value) as DeleteSecret; } catch { return null; }
  }).filter(Boolean) as DeleteSecret[];
}

/** Validate a secret and return its config (or null if invalid/expired). */
export async function validateDeleteSecret(secret: string): Promise<DeleteSecret | null> {
  const row = await db.settings.findUnique({ where: { key: `delete_secret_${secret}` } });
  if (!row) return null;
  let ds: DeleteSecret;
  try { ds = JSON.parse(row.value) as DeleteSecret; } catch { return null; }
  // Check expiry
  if (ds.expiresAt && new Date(ds.expiresAt) < new Date()) return null;
  return ds;
}

/** Mark a secret as used (increment counter). */
export async function markSecretUsed(secret: string): Promise<void> {
  const row = await db.settings.findUnique({ where: { key: `delete_secret_${secret}` } });
  if (!row) return;
  try {
    const ds = JSON.parse(row.value) as DeleteSecret;
    ds.uses = (ds.uses || 0) + 1;
    ds.lastUsedAt = new Date().toISOString();
    await db.settings.update({ where: { key: row.key }, data: { value: JSON.stringify(ds) } });
  } catch { /* ignore */ }
}

/** Delete a secret. */
export async function deleteDeleteSecret(secret: string): Promise<void> {
  await db.settings.deleteMany({ where: { key: `delete_secret_${secret}` } });
}
