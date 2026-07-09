import { NextRequest, NextResponse } from 'next/server';
import { RouletteEngine, getBetAction, type HistoryEntry } from '@/lib/roulette/engine';
import { getColor, getBettableColor, type Color, type SpinColor } from '@/lib/roulette/types';
import * as dbService from '@/lib/roulette/db-service';
import { setFinalPrediction, type FinalPredictionRecord } from '@/lib/final-prediction-store';
import { xgboostEngine } from '@/lib/xgboost-engine';
import { finalPredictionEngine } from '@/lib/engines/final-prediction-engine';
import { initializeEngines } from '@/lib/engines/init';
import { engineRegistry } from '@/lib/engines/engine-registry';
import { predictionAudit } from '@/lib/engines/audit/prediction-audit-service';
import { engineEvaluation } from '@/lib/engines/evaluation/engine-evaluation-service';
import { errorAnalyzer } from '@/lib/engines/evaluation/error-analyzer';
import { confidenceCalibrator } from '@/lib/engines/evaluation/confidence-calibrator';
import { explainableAI } from '@/lib/engines/explainable/explainable-ai';
import { championChallenger } from '@/lib/engines/champion/champion-challenger';
import { DEFAULT_SESSION_ID } from '@/lib/instance';
// SINGLE source of truth for the in-process engine singleton + cached state.
// Importing this (instead of declaring our own `let sharedEngine` etc.) ensures
// /api/roulette and /api/spin share ONE RouletteEngine per process. Previously
// each route file had its OWN module-level `sharedEngine` variable, so the two
// endpoints diverged in-memory until a full DB replay.
import { engineState, resetEngineState, type EnsembleResult } from '@/lib/roulette/engine-holder';

// =============================================================================
// HIGH / LOW Prediction API
// =============================================================================
// No XGBoost. No excludeNumbers. Pure half prediction (LOW = 1-18, HIGH = 19-36).
// =============================================================================

// ===== PREVIOUS ENSEMBLE RESULT — for miss-pattern error analysis =====
// Stores the ensemble prediction computed for the PREVIOUS spin, so that when
// the NEXT spin arrives and we detect a MISS, we can analyze WHY it missed
// using the ACTUAL engine outputs that produced the failed prediction.
// (Fixes the dead-code bug where errorAnalyzer never ran because ensembleResult
// was null at the point of the miss check — it's assigned later for the NEW spin.)
// Lives in the shared engineState so /api/roulette and /api/spin see the same value.

async function getOrCreateEngine(sessionId: string): Promise<RouletteEngine> {
  if (engineState.sharedEngine && engineState.sharedEngineLoaded && engineState.sharedEngineSessionId === sessionId) {
    return engineState.sharedEngine;
  }
  if (engineState.sharedEngineSessionId !== sessionId) {
    engineState.sharedEngine = null;
    engineState.sharedEngineSessionId = null;
    engineState.sharedEngineLoaded = false;
    engineState.sharedEngineSpinCount = 0;
    engineState.engineInitPromise = null;
  }
  if (engineState.engineInitPromise) return engineState.engineInitPromise;

  console.log(`[RouletteAPI] building engine for session ${sessionId}`);
  engineState.engineInitPromise = (async () => {
    const engine = new RouletteEngine();
    try {
      const savedState = await dbService.loadEngineState();
      if (savedState && savedState.state && savedState.sessionId === sessionId) {
        engine.deserialize(savedState.state);
        engineState.sharedEngineSpinCount = savedState.spinCount || engine.getStats().totalSpins;
        console.log(`[RouletteAPI] Restored engine (${engineState.sharedEngineSpinCount} spins) for session ${sessionId}`);
        // Replay any NEW spins (across ALL sessions) since the last save
        const allSpins = await dbService.getAllSpins().catch(() => []);
        const chronological = [...allSpins].reverse();
        if (chronological.length > engineState.sharedEngineSpinCount) {
          for (let i = engineState.sharedEngineSpinCount; i < chronological.length; i++) {
            engine.addSpin(chronological[i].number);
          }
          engineState.sharedEngineSpinCount = chronological.length;
        }
        engineState.sharedEngine = engine; engineState.sharedEngineLoaded = true; engineState.sharedEngineSessionId = sessionId;
        return engine;
      }
    } catch (e) { console.error('[RouletteAPI] loadEngineState failed:', e); }

    // Replay ALL spins across ALL sessions (chronological) — this gives the
    // engine + Survivor X self-learning from every spin ever entered, so the
    // AI Combined + Survivor X systems improve over time across sessions.
    try {
      const allSpins = await dbService.getAllSpins().catch(() => []);
      if (allSpins.length > 0) {
        // getAllSpins returns desc order — reverse to chronological
        const chronological = [...allSpins].reverse();
        for (const spin of chronological) engine.addSpin(spin.number);
        engineState.sharedEngineSpinCount = chronological.length;
        console.log(`[RouletteAPI] Replayed ${chronological.length} spins (ALL sessions, cross-session learning)`);
      }
    } catch (e) { console.error('[RouletteAPI] replay failed:', e); }

    // Initialize the ensemble engines with the shared RouletteEngine
    initializeEngines(engine);

    engineState.sharedEngine = engine; engineState.sharedEngineLoaded = true; engineState.sharedEngineSessionId = sessionId;
    return engine;
  })();
  return engineState.engineInitPromise;
}

function resetEngineCache() {
  resetEngineState();
}

function computeColorDistribution(engine: RouletteEngine): Record<string, number> {
  const stats = engine.getStats();
  return stats.colorDistribution;
}

/** Map an engine HistoryEntry to the db-service shape (for persistence). */
function toDbEntry(e: HistoryEntry): dbService.PredictionHistoryEntry {
  // Color code mapping: 0 → green (house edge), 1 → low (1-18), 2 → high (19-36).
  const colorCode = (c: SpinColor): number => c === 'low' ? 1 : c === 'high' ? 2 : 0;
  return {
    uniqueId: e.uniqueId,
    result: e.result,
    triggerNumber: e.triggerNumber,
    totalNumber: e.totalNumber,
    isWin: e.isWin,
    explanation: e.explanation,
    system1Result: e.system1Result,
    system2Result: e.system2Result,
    system3Result: e.system3Result,
    combinedResult: e.combinedResult,
    patternType: e.patternType,
    system1Win: e.system1Win,
    system2Win: e.system2Win,
    system3Win: e.system3Win,
    combinedWin: e.combinedWin,
    predictedDozens: [colorCode(e.predictedColor)],
    actualDozen: colorCode(e.actualColor),
    confidence: 0.5,
    source: e.combinedSource,
    score: e.score,
    scoreDelta: e.scoreDelta,
    predictedColor: e.predictedColor,
    actualColor: e.actualColor,
    betAction: e.betAction,
  };
}

/** Map a db entry back to a HistoryEntry for display. */
function fromDbEntry(e: dbService.PredictionHistoryEntry): HistoryEntry {
  // Inverse of colorCode: 0 → green, 1 → low, 2 → high.
  const codeToColor = (n: number): SpinColor => n === 1 ? 'low' : n === 2 ? 'high' : 'green';
  const predictedColor: Color = (e.predictedColor as Color) || (codeToColor(e.actualDozen) === 'low' ? 'high' : 'low');
  const actualColor: SpinColor = (e.actualColor as SpinColor) || codeToColor(e.actualDozen);
  return {
    uniqueId: e.uniqueId,
    result: e.result,
    triggerNumber: e.triggerNumber,
    totalNumber: e.totalNumber,
    isWin: e.isWin,
    explanation: e.explanation || '',
    system1Result: e.system1Result || 'N/A',
    system2Result: e.system2Result || 'N/A',
    system3Result: e.system3Result || 'N/A',
    combinedResult: e.combinedResult || 'wait',
    patternType: (e.patternType as HistoryEntry['patternType']) || 'wait',
    system1Win: e.system1Win ?? false,
    system2Win: e.system2Win ?? false,
    system3Win: e.system3Win ?? false,
    combinedWin: e.combinedWin ?? false,
    combinedSource: e.source || '',
    predictedColor,
    actualColor,
    score: e.score ?? 0,
    scoreDelta: e.scoreDelta ?? (e.isWin ? 1 : -1),
    betAction: (e.betAction as HistoryEntry['betAction']) ?? 'WAIT',
  };
}

/** Background processing: save spin, save history entry, save engine state. */
async function performBackgroundSpinProcessing(
  engine: RouletteEngine, number: number, sid: string, lastHistoryEntryId: number | null,
) {
  try {
    await dbService.saveSpin(number, 0, sid);
  } catch { /* non-critical */ }

  // Save the latest history entry to DB
  if (lastHistoryEntryId !== null) {
    try {
      const history = engine.getHistory();
      const entry = history.find(h => h.uniqueId === lastHistoryEntryId);
      if (entry) {
        await dbService.savePredictionHistoryEntry(toDbEntry(entry), sid);
      }
    } catch (e) { console.error('[DB] savePredictionHistoryEntry failed:', e); }
  }

  // Save engine state
  try {
    const state = engine.serialize();
    await dbService.saveEngineState(state, engine.getStats().totalSpins, sid);
  } catch (e) { console.error('[DB] saveEngineState failed:', e); }
}

// =============================================================================
// Final Prediction computation + store update
// =============================================================================
// Recomputes the fused Final Prediction server-side (same logic as the client)
// and stores it in the shared store so /api/final-prediction can serve it.
function updateFinalPredictionStore(
  engine: RouletteEngine,
  enteredNumber: number,
  sid: string,
  lastResult: 'WIN' | 'MISS' | null,
  wins: number,
  losses: number,
  streak: number,
  bestStreak: number,
): void {
  const stats = engine.getStats();
  const totalSpins = stats.totalSpins;
  const prediction = engine.getCurrentPrediction();
  const aiColor = prediction?.combined.color ?? null;

  // 6-spin gate (matches client logic)
  let finalColor: 'LOW' | 'HIGH' | null = null;
  let sxDecision = '—';
  let source = '';

  if (prediction && totalSpins >= 6) {
    // We don't have the client-side SX ensemble here, so we compute a simplified
    // SX-like signal from the engine's own half history. This keeps the API
    // self-contained.
    const recentColors = engine.getRecentSpins(30).map(s => s.color).filter(c => c !== 'green') as Color[];
    // SX-like: if recent 5 has ≥3 of a half → BET WIN (momentum); else BET MISS
    const last5 = recentColors.slice(-5);
    const lowCount = last5.filter(c => c === 'low').length;
    const highCount = last5.length - lowCount;
    if (last5.length >= 3) {
      if (lowCount >= 3 || highCount >= 3) {
        sxDecision = 'BET WIN';
        finalColor = (aiColor ?? 'low') === 'low' ? 'LOW' : 'HIGH';
        source = 'AI + SX:BET WIN';
      } else {
        sxDecision = 'BET MISS';
        finalColor = (aiColor === 'low' ? 'high' : 'low') === 'low' ? 'LOW' : 'HIGH';
        source = 'AI↔ + SX:BET MISS';
      }
    } else {
      sxDecision = 'WAIT';
      finalColor = (aiColor ?? 'low') === 'low' ? 'LOW' : 'HIGH';
      source = 'AI only (SX warming up)';
    }
  }

  const record: FinalPredictionRecord = {
    serialNumber: totalSpins,
    spinNumber: enteredNumber,
    finalPrediction: finalColor,
    aiCombined: aiColor ? (aiColor === 'low' ? 'LOW' : 'HIGH') : null,
    sxDecision,
    source,
    timestamp: new Date().toISOString(),
    wins,
    losses,
    streak,
    bestStreak,
    lastResult,
    sessionId: sid,
  };
  setFinalPrediction(record);
}

// =============================================================================
// Helpers for settings (kept simple, no XGBoost)
// =============================================================================
async function getSetting(key: string): Promise<string | null> {
  try { return await dbService.getSetting(key); } catch { return engineState.memorySettings.get(key) ?? null; }
}
async function setSetting(key: string, value: string): Promise<void> {
  engineState.memorySettings.set(key, value);
  try { await dbService.setSetting(key, value); } catch { /* ignore */ }
}

// =============================================================================
// API Route Handler
// =============================================================================

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { action, number, numbers, sessionId } = body;
    const sid = sessionId || DEFAULT_SESSION_ID;
    const engine = await getOrCreateEngine(sid);

    switch (action) {
      // ===========================================================
      // addSpin — main prediction flow (color-based)
      // ===========================================================
      case 'addSpin': {
        if (typeof number !== 'number' || number < 0 || number > 36) {
          return NextResponse.json({ error: 'Invalid number. Must be 0-36.' }, { status: 400 });
        }
        const result = engine.addSpin(number);
        const stats = engine.getStats();
        const colorDist = computeColorDistribution(engine);
        const betAction = result.prediction ? getBetAction(result.prediction.combined.confidence) : 'WAIT';

        // Save to DB synchronously (so the response has the latest entry)
        await performBackgroundSpinProcessing(engine, number, sid, result.lastHistoryEntryId);

        // ===== XGBoost in-process: auto-train + record outcome =====
        try {
          const allSpinsRaw = await dbService.getAllSpins().catch(() => []);
          const allNumbers = [...allSpinsRaw].reverse().map(s => s.number); // chronological
          // Auto-train if enough new spins accumulated
          xgboostEngine.maybeAutoTrain(allNumbers);
          // Record the outcome of the PREVIOUS prediction (if there was one)
          if (result.previousResult && result.prevPredictionColors?.combined) {
            const prevPredColor = result.prevPredictionColors.combined as Color;
            const conf = result.prediction?.combined.confidence ?? 0.5;
            xgboostEngine.lastSpinsForTraining = allNumbers.slice(-20);
            xgboostEngine.recordOutcome(prevPredColor, number, conf);
          }
        } catch (e) { console.error('[XGBoost] error:', e); }

        // ===== Hierarchical Ensemble Pipeline (Phase 2 upgrade) =====
        // Engines → Meta Learner → AI Combined → Confidence Calibration → Confidence Gate
        // + Audit logging + Explainable AI + Champion-Challenger tracking
        let ensembleResult: ReturnType<typeof finalPredictionEngine.predict> = null;
        let ensembleExplanation: string | null = null;
        let calibrationResult: import('@/lib/engines/evaluation/confidence-calibrator').CalibrationResult | null = null;
        try {
          const allSpinsForEnsemble = (await dbService.getAllSpins().catch(() => []))
            .reverse()
            .map(s => (s as { number: number }).number);

          // Phase 1: Update previous prediction's result in audit log
          if (result.previousResult && result.prevPredictionColors?.combined) {
            const actualColor = getBettableColor(number);
            const actualColorStr = actualColor ? (actualColor === 'low' ? 'LOW' : 'HIGH') : 'GREEN';
            const prevPredColor = result.prevPredictionColors.combined as Color;
            const prevPredStr = prevPredColor === 'low' ? 'LOW' : 'HIGH';
            const isWin = actualColor !== null && prevPredColor === actualColor;
            const reason = isWin
              ? `Prediction matched: predicted ${prevPredStr}, actual ${actualColorStr}`
              : actualColor === null
                ? `Green (0) — house edge, bet lost`
                : `Prediction missed: predicted ${prevPredStr}, actual ${actualColorStr}`;
            // Update audit log with result
            await predictionAudit.updateResult(stats.totalSpins - 1, sid, actualColorStr, number, isWin, reason).catch(() => {});

            // Phase 3: Error analysis for failures
            // FIX: Use the shared prevEnsembleResult (the ensemble that ACTUALLY produced
            // the missed prediction) instead of ensembleResult (which is still null here —
            // it's computed later for the NEW spin). This unblocks miss-pattern learning.
            const prevEns: EnsembleResult = engineState.prevEnsembleResult;
            if (!isWin && prevEns?.combined) {
              const analysis = errorAnalyzer.analyzeFailure({
                spinId: stats.totalSpins - 1,
                finalPrediction: prevPredStr,
                actualColor: actualColorStr,
                engineOutputs: prevEns.combined.engineOutputs.map(eo => ({
                  engineId: eo.engineId,
                  color: eo.color === 'low' ? 'LOW' : 'HIGH',
                  confidence: eo.confidence,
                  weight: prevEns.combined.engineWeights[eo.engineId] ?? 0.33,
                })),
                engineWeights: prevEns.combined.engineWeights,
                combinedConfidence: prevEns.combined.confidence,
                contextEntropy: prevEns.combined.metaLearnerAnalysis.context.entropy,
                contextStreak: prevEns.combined.metaLearnerAnalysis.context.streakLength,
                contextGap: Math.max(prevEns.combined.metaLearnerAnalysis.context.gapLow, prevEns.combined.metaLearnerAnalysis.context.gapHigh),
              });
              // Store error analysis reason
              await predictionAudit.updateResult(stats.totalSpins - 1, sid, actualColorStr, number, isWin, analysis.summary).catch(() => {});
            }

            // Learn from the previous outcome
            // FIX (T2): use PER-ENGINE predictions from the previous ensemble result,
            // instead of giving every engine the SAME combined color. The old code
            // paralyzed the meta-learner (all engines accumulated identical stats,
            // so dynamic weighting collapsed to uniform).
            const enginePredictions: Record<string, Color> = {};
            if (prevEns?.combined?.engineOutputs && prevEns.combined.engineOutputs.length > 0) {
              for (const eo of prevEns.combined.engineOutputs) {
                enginePredictions[eo.engineId] = eo.color;
              }
            } else {
              // fallback: no per-engine data → use combined for all (old behavior)
              for (const eng of engineRegistry.getAll()) {
                enginePredictions[eng.id] = prevPredColor;
              }
            }
            finalPredictionEngine.learn(
              allSpinsForEnsemble.slice(0, -1),
              actualColor,
              enginePredictions,
              engine.getConsecutiveMisses(),
            );

            // Phase 4: Record outcome for calibration
            // FIX (T2): use the PREVIOUS ensemble's confidence (the one being judged),
            // not `ensembleResult` which is still null at this point (it's computed
            // later for the NEW spin). The old code always recorded 0.5 → calibrator
            // could never learn the real confidence→accuracy relationship.
            confidenceCalibrator.recordOutcome(prevEns?.combined?.confidence ?? 0.5, isWin);

            // Phase 10: Champion-Challenger tracking
            const champEngineAccuracies: Record<string, boolean> = {};
            for (const eng of engineRegistry.getAll()) {
              champEngineAccuracies[eng.id] = prevPredColor === actualColor;
            }
            championChallenger.updateOutcome(champEngineAccuracies);
          }

          // Run the ensemble prediction for the NEXT spin
          ensembleResult = finalPredictionEngine.predict(allSpinsForEnsemble, engine.getConsecutiveMisses());

          // Phase 4: Adaptive Confidence Calibration
          if (ensembleResult) {
            const recentAcc = engineRegistry.getAll().reduce((sum, eng) => {
              const s = eng.getStats();
              return sum + s.last100Accuracy;
            }, 0) / Math.max(1, engineRegistry.count);
            calibrationResult = confidenceCalibrator.calibrate(ensembleResult.combined.confidence, recentAcc);
            // Apply calibrated confidence
            ensembleResult.combined.confidence = calibrationResult.calibratedConfidence;
          }

          // Phase 8: Generate explanation
          if (ensembleResult && calibrationResult) {
            const explanation = explainableAI.explain({
              finalColor: ensembleResult.combined.prediction,
              confidence: ensembleResult.combined.confidence,
              combined: ensembleResult.combined,
              inverted: false,
              sxDecision: '—',
              calibratedConfidence: calibrationResult.calibratedConfidence,
              calibrationReason: calibrationResult.reason,
            });
            ensembleExplanation = explanation.fullExplanation;
          }

          // Phase 1: Log prediction to audit
          if (ensembleResult) {
            const engineOutputsMap: Record<string, { color: string; confidence: number; weight: number; probability?: number; matchedPattern?: string }> = {};
            for (const eo of ensembleResult.combined.engineOutputs) {
              engineOutputsMap[eo.engineId] = {
                color: eo.color.toUpperCase(),
                confidence: eo.confidence,
                weight: ensembleResult.combined.engineWeights[eo.engineId] ?? 0.33,
                probability: eo.probability,
                matchedPattern: eo.matchedPattern,
              };
            }
            await predictionAudit.log({
              spinId: stats.totalSpins,
              sessionId: sid,
              roulettePrediction: engineOutputsMap.roulette?.color,
              rouletteConfidence: engineOutputsMap.roulette?.confidence,
              rouletteWeight: engineOutputsMap.roulette?.weight,
              xgboostPrediction: engineOutputsMap.xgboost?.color,
              xgboostProbability: engineOutputsMap.xgboost?.probability,
              xgboostConfidence: engineOutputsMap.xgboost?.confidence,
              xgboostWeight: engineOutputsMap.xgboost?.weight,
              patternPrediction: engineOutputsMap.pattern?.color,
              patternConfidence: engineOutputsMap.pattern?.confidence,
              patternWeight: engineOutputsMap.pattern?.weight,
              patternMatched: engineOutputsMap.pattern?.matchedPattern,
              metaLearnerDecision: ensembleResult.combined.metaLearnerAnalysis.bestEngine,
              contextKey: ensembleResult.combined.metaLearnerAnalysis.contextKey,
              combinedLowScore: ensembleResult.combined.lowScore,
              combinedHighScore: ensembleResult.combined.highScore,
              combinedConfidence: ensembleResult.combined.confidence,
              combinedPrediction: ensembleResult.combined.prediction.toUpperCase(),
              gateDecision: ensembleResult.betAction,
              explanation: ensembleExplanation,
            }).catch(() => {});
          }

          // Phase 2: Run evaluation every 100 predictions
          const auditCount = await predictionAudit.count().catch(() => 0);
          if (engineEvaluation.shouldEvaluate(auditCount)) {
            await engineEvaluation.evaluate().catch(() => {});
          }

          // ===== Save ensemble result for NEXT spin's miss-pattern analysis =====
          // This is the FIX for the dead-code error-analysis bug: store the ensemble
          // that produced THIS prediction so the next spin can analyze it on a miss.
          if (ensembleResult) {
            engineState.prevEnsembleResult = ensembleResult;
          }
        } catch (e) { console.error('[Ensemble] error:', e); }

        // Load SESSION-SCOPED history + spins from DB (not engine.getHistory which has ALL sessions)
        const dbHistory = await dbService.loadPredictionHistory(sid, 500).catch(() => []);
        const history = dbHistory.map(fromDbEntry);
        const dbSpins = await dbService.getSpinsBySession(sid).catch(() => []);
        const recentSpins = dbSpins.slice(-20).map(s => ({
          number: (s as { number: number }).number,
          color: getColor((s as { number: number }).number),
          timestamp: Date.now(),
        }));

        const response = NextResponse.json({
          success: true,
          prediction: result.prediction,
          previousResult: result.previousResult
            ? { ...result.previousResult, previousNumber: number }
            : null,
          prevPredictionColors: result.prevPredictionColors,
          betAction,
          spins: recentSpins,
          totalSpins: stats.totalSpins,
          score: result.stats.score,
          stats,
          colorDistribution: colorDist,
          recentWinRate: stats.winRate,
          history,
          metaInfo: result.prediction?.metaInfo || null,
          historicalSpinsLoaded: engineState.sharedEngineSpinCount || 0,
          // ===== NEW: Hierarchical Ensemble data =====
          ensemble: ensembleResult ? {
            aiCombined: ensembleResult.combined,
            betAction: ensembleResult.betAction,
            betLabel: ensembleResult.betLabel,
            engineCount: engineRegistry.count,
            engineIds: engineRegistry.getIds(),
            engineStats: engineRegistry.getAllStats(),
          } : null,
          autoTrainStatus: {
            lastPredictionVerified: true,
            totalSpinsInEngine: stats.totalSpins,
            consecutiveMisses: engine.getConsecutiveMisses(),
            recoveryMode: engine.isInRecoveryMode(),
            xgboostAutoTrained: xgboostEngine.getStatus().trained,
            xgboostStatus: xgboostEngine.getStatus(),
          },
        });

        // Update the shared Final Prediction store (for /api/final-prediction GET)
        const lastHistEntry = history.length > 0 ? history[history.length - 1] : null;
        const lastResultStr: 'WIN' | 'MISS' | null = lastHistEntry
          ? (lastHistEntry.isWin ? 'WIN' : 'MISS')
          : null;
        let currentStreak = 0;
        let bestStreak = 0;
        if (history.length > 0) {
          for (let i = history.length - 1; i >= 0; i--) {
            if (history[i].isWin) currentStreak++;
            else break;
          }
          let s = 0;
          for (const h of history) {
            if (h.isWin) { s++; bestStreak = Math.max(bestStreak, s); }
            else { s = 0; }
          }
        }
        updateFinalPredictionStore(
          engine,
          number,
          sid,
          lastResultStr,
          stats.wins,
          stats.losses,
          currentStreak,
          bestStreak,
        );

        return response;
      }

      // ===========================================================
      // addBulkSpins — fast bulk entry
      // ===========================================================
      case 'addBulkSpins': {
        if (!Array.isArray(numbers) || numbers.length === 0) {
          return NextResponse.json({ error: 'Invalid numbers array.' }, { status: 400 });
        }
        let lastResult: ReturnType<typeof engine.addSpin> | null = null;
        const validNumbers: number[] = [];
        for (const num of numbers) {
          if (typeof num === 'number' && num >= 0 && num <= 36) {
            const r = engine.addSpin(num);
            lastResult = r;
            validNumbers.push(num);
          }
        }
        if (!lastResult) {
          return NextResponse.json({ error: 'No valid numbers.' }, { status: 400 });
        }
        const stats = engine.getStats();
        const response = NextResponse.json({
          success: true,
          prediction: lastResult.prediction,
          previousResult: lastResult.previousResult
            ? { ...lastResult.previousResult, previousNumber: validNumbers[validNumbers.length - 1] }
            : null,
          prevPredictionColors: lastResult.prevPredictionColors,
          betAction: lastResult.prediction ? getBetAction(lastResult.prediction.combined.confidence) : 'WAIT',
          spins: engine.getRecentSpins(20),
          totalSpins: stats.totalSpins,
          score: lastResult.stats.score,
          stats,
          colorDistribution: computeColorDistribution(engine),
          recentWinRate: stats.winRate,
          history: engine.getHistory(),
          metaInfo: lastResult.prediction?.metaInfo || null,
          historicalSpinsLoaded: engineState.sharedEngineSpinCount || 0,
          autoTrainStatus: {
            totalSpinsInEngine: stats.totalSpins,
            consecutiveMisses: engine.getConsecutiveMisses(),
            recoveryMode: engine.isInRecoveryMode(),
          },
        });
        setImmediate(async () => {
          for (const num of validNumbers) {
            try { await performBackgroundSpinProcessing(engine, num, sid, null); } catch {}
          }
        });
        return response;
      }

      // ===========================================================
      case 'undo': {
        engine.undo();
        const stats = engine.getStats();
        return NextResponse.json({
          success: true,
          spins: engine.getRecentSpins(20),
          totalSpins: stats.totalSpins,
          stats,
          colorDistribution: computeColorDistribution(engine),
          history: engine.getHistory(),
          prediction: engine.getCurrentPrediction(),
          historicalSpinsLoaded: engineState.sharedEngineSpinCount || 0,
        });
      }

      case 'clear': {
        resetEngineCache();
        await dbService.clearAllData().catch(() => {});
        const freshEngine = await getOrCreateEngine(sid);
        const freshStats = freshEngine.getStats();
        return NextResponse.json({
          success: true,
          spins: [],
          totalSpins: 0,
          stats: freshStats,
          colorDistribution: { low: 0, high: 0, green: 0 },
          history: [],
          historicalSpinsLoaded: 0,
        });
      }

      case 'deleteDataByDateRange': {
        const startDate = String(body.startDate || '');
        const endDate = String(body.endDate || '');
        if (!startDate || !endDate) {
          return NextResponse.json({ success: false, error: 'startDate and endDate required' }, { status: 400 });
        }
        try {
          const result = await dbService.deleteDataByDateRange(startDate, endDate);
          resetEngineCache();
          const freshEngine = await getOrCreateEngine(sid);
          const freshStats = freshEngine.getStats();
          return NextResponse.json({
            success: true,
            message: `Deleted ${result.spinsDeleted} spin(s)`,
            deleted: result,
            stats: freshStats,
            totalSpins: freshStats.totalSpins,
            history: freshEngine.getHistory(),
          });
        } catch (e) {
          return NextResponse.json({ success: false, error: e instanceof Error ? e.message : String(e) }, { status: 400 });
        }
      }

      case 'getAISystems': {
        const { AI_SYSTEMS, getAISystemsByCategory, getAISystemStats } = await import('@/lib/roulette/ai-systems-registry');
        return NextResponse.json({
          success: true,
          systems: AI_SYSTEMS,
          byCategory: getAISystemsByCategory(),
          stats: getAISystemStats(),
        });
      }

      case 'getState': {
        const stats = engine.getStats();
        const lastPred = engine.getCurrentPrediction();

        // SESSION-SCOPED: use DB history for THIS session only. If no DB history,
        // display is EMPTY (new session = fresh start). The engine still learns
        // from all sessions, but the display is session-scoped.
        let displayHistory: HistoryEntry[] = [];
        let recentSpins: { number: number; color: SpinColor; timestamp: number }[] = [];
        try {
          const storedHistory = await dbService.loadPredictionHistory(sid, 500);
          displayHistory = storedHistory.map(fromDbEntry);
          const dbSpins = await dbService.getSpinsBySession(sid);
          recentSpins = dbSpins.slice(-20).map(s => ({
            number: (s as { number: number }).number,
            color: getColor((s as { number: number }).number),
            timestamp: Date.now(),
          }));
        } catch { /* empty display */ }

        return NextResponse.json({
          success: true,
          spins: recentSpins,
          totalSpins: stats.totalSpins,
          stats,
          prediction: lastPred,
          colorDistribution: computeColorDistribution(engine),
          recentWinRate: stats.winRate,
          history: displayHistory,
          metaInfo: lastPred?.metaInfo || null,
          historicalSpinsLoaded: engineState.sharedEngineSpinCount || 0,
          autoTrainStatus: {
            totalSpinsInEngine: stats.totalSpins,
            consecutiveMisses: engine.getConsecutiveMisses(),
            recoveryMode: engine.isInRecoveryMode(),
          },
        });
      }

      case 'loadHistory': {
        try {
          const stats = engine.getStats();
          const lastPred = engine.getCurrentPrediction();
          // SESSION-SCOPED: DB history for THIS session only. Empty if new session.
          let displayHistory: HistoryEntry[] = [];
          let storedRaw: dbService.PredictionHistoryEntry[] = [];
          let recentSpins: { number: number; color: SpinColor; timestamp: number }[] = [];
          try {
            storedRaw = await dbService.loadPredictionHistory(sid, 500);
            displayHistory = storedRaw.map(fromDbEntry);
            const dbSpins = await dbService.getSpinsBySession(sid);
            recentSpins = dbSpins.slice(-20).map(s => ({
              number: (s as { number: number }).number,
              color: getColor((s as { number: number }).number),
              timestamp: Date.now(),
            }));
          } catch {}
          // Consistent stats from session history
          const wins = displayHistory.filter(h => h.isWin).length;
          const losses = displayHistory.length - wins;
          const score = displayHistory.reduce((s, h) => s + (h.scoreDelta ?? (h.isWin ? 1 : -1)), 0);
          const consistentStats = {
            ...stats,
            wins, losses, score,
            winRate: displayHistory.length > 0 ? wins / displayHistory.length : 0,
          };
          return NextResponse.json({
            success: true,
            replayedCount: engineState.sharedEngineSpinCount,
            spinsLoaded: engineState.sharedEngineSpinCount,
            spins: recentSpins,
            totalSpins: consistentStats.totalSpins,
            stats: consistentStats,
            prediction: lastPred,
            colorDistribution: computeColorDistribution(engine),
            recentWinRate: consistentStats.winRate,
            history: displayHistory,
            historicalSpinsLoaded: engineState.sharedEngineSpinCount,
            autoTrainStatus: {
              totalSpinsInEngine: consistentStats.totalSpins,
              consecutiveMisses: engine.getConsecutiveMisses(),
              recoveryMode: engine.isInRecoveryMode(),
            },
          });
        } catch (e) {
          return NextResponse.json({ success: false, error: 'Failed to reload history.' }, { status: 500 });
        }
      }

      case 'verifyDatabase': {
        try {
          const totalSpinsInDB = await dbService.getTotalSpinCount();
          return NextResponse.json({
            success: true,
            health: {
              dbAccessible: true,
              dbInfo: 'sqlite',
              totalSpinsInDB,
              status: 'healthy',
            },
          });
        } catch {
          return NextResponse.json({ success: false, health: { dbAccessible: false, status: 'unhealthy' } });
        }
      }

      case 'getDBSpinCount': {
        try {
          const count = await dbService.getTotalSpinCount();
          return NextResponse.json({ success: true, totalSpinsInDB: count });
        } catch {
          return NextResponse.json({ success: false, totalSpinsInDB: 0 });
        }
      }

      case 'setupDatabase': {
        return NextResponse.json({ success: true, message: 'Database is ready (SQLite).' });
      }

      // ===========================================================
      // ===========================================================
      // XGBoost (in-process TypeScript — no Python needed)
      // ===========================================================
      case 'getSettings': {
        const status = xgboostEngine.getStatus();
        return NextResponse.json({
          success: true,
          settings: {
            xgboostServerUrl: '(in-process, no URL needed)',
            xgboostEnabled: true,
            modelVersion: status.modelVersion,
          },
          xgboostStatus: status,
        });
      }

      case 'saveSettings': {
        // No settings to save (in-process); return current status
        const status = xgboostEngine.getStatus();
        return NextResponse.json({
          success: true,
          settings: { xgboostServerUrl: '(in-process)', xgboostEnabled: true },
          connectionStatus: status,
        });
      }

      case 'testXGBoostConnection': {
        // Always "connected" — it's in-process
        const status = xgboostEngine.getStatus();
        return NextResponse.json({
          success: true,
          status: { connected: true, ...status },
          serverUrl: '(in-process)',
        });
      }

      case 'trainXGBoost': {
        const requestedSpins = body.trainingSpins;
        let allSpins: { number: number }[];
        if (requestedSpins === 0 || requestedSpins === undefined || requestedSpins === null) {
          allSpins = await dbService.getAllSpins();
        } else {
          allSpins = await dbService.getRecentSpins(requestedSpins);
        }
        const numbers = allSpins.map(s => s.number);
        const result = xgboostEngine.train(numbers);
        await setSetting('modelVersion', result.success ? `xgb_ts_trained_${Date.now()}` : 'none').catch(() => {});
        return NextResponse.json({
          success: result.success,
          accuracy: result.accuracy,
          error: result.error,
          trainingSpins: result.trainingSpins,
          status: xgboostEngine.getStatus(),
        });
      }

      case 'getXGBoostPrediction': {
        const recentSpinsList = engine.getRecentSpins(30).map(s => s.number);
        const pred = xgboostEngine.predictEnsemble(recentSpinsList);
        if (!pred) {
          return NextResponse.json({ success: false, error: 'Need ≥5 spins' });
        }
        return NextResponse.json({
          success: true,
          prediction: pred,
          status: xgboostEngine.getStatus(),
        });
      }

      case 'analyzeMissesXGBoost': {
        const analysis = xgboostEngine.analyzeMisses();
        const featureImportance = xgboostEngine.getFeatureImportance();
        const dangerScores = xgboostEngine.getDangerScores();
        return NextResponse.json({
          success: true,
          analysis,
          featureImportance,
          dangerScores,
          status: xgboostEngine.getStatus(),
        });
      }

      case 'getXGBoostStatus': {
        return NextResponse.json({
          success: true,
          status: xgboostEngine.getStatus(),
          featureImportance: xgboostEngine.getFeatureImportance(),
          missAnalysis: xgboostEngine.analyzeMisses(),
        });
      }

      // ===========================================================
      // NEW: Hierarchical Ensemble Stats
      // ===========================================================
      case 'getEnsembleStats': {
        const allSpinsRaw = await dbService.getAllSpins().catch(() => []);
        const allNumbers = [...allSpinsRaw].reverse().map(s => s.number);
        const ensemblePred = finalPredictionEngine.predict(allNumbers, engine.getConsecutiveMisses());
        return NextResponse.json({
          success: true,
          engineCount: engineRegistry.count,
          engineIds: engineRegistry.getIds(),
          engineStats: engineRegistry.getAllStats(),
          ensemblePrediction: ensemblePred,
          fullStats: finalPredictionEngine.getStats(),
        });
      }

      case 'runSimulation': {
        return NextResponse.json({ success: false, error: 'Simulation not available in color edition.' });
      }

      case 'getAdaptiveMetrics': {
        const stats = engine.getStats();
        return NextResponse.json({
          success: true,
          metrics: {
            metaLearner: stats.metaLearner,
            windowedPerformance: stats.windowedPerformance,
            entropy: stats.entropy,
          },
          lastAdjustment: null,
        });
      }

      // ===========================================================
      // SESSION MANAGEMENT
      // ===========================================================
      case 'listSessions': {
        const sessions = await dbService.listSessions();
        return NextResponse.json({ success: true, sessions });
      }

      case 'newSession': {
        const newSid = `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        resetEngineCache();
        await dbService.clearEngineState().catch(() => {});
        return NextResponse.json({ success: true, sessionId: newSid });
      }

      case 'deleteSession': {
        const targetSid = String(body.sessionId || body.targetSessionId || '');
        if (!targetSid) return NextResponse.json({ error: 'sessionId required' }, { status: 400 });
        const result = await dbService.deleteSession(targetSid);
        resetEngineCache();
        return NextResponse.json({ success: true, ...result });
      }

      case 'exportSession': {
        const targetSid = String(body.sessionId || body.targetSessionId || sessionId);
        if (!targetSid) return NextResponse.json({ error: 'sessionId required' }, { status: 400 });
        const data = await dbService.exportSession(targetSid);
        if (!data) return NextResponse.json({ error: 'Session not found or empty' }, { status: 404 });
        return NextResponse.json({ success: true, ...data });
      }

      case 'importSession': {
        const targetSid = String(body.sessionId || `session-imported-${Date.now()}`);
        const spinsArr = Array.isArray(body.spins) ? body.spins : [];
        if (spinsArr.length === 0) return NextResponse.json({ error: 'No spins to import' }, { status: 400 });
        const imported = await dbService.importSessionData(targetSid, spinsArr);
        resetEngineCache();
        return NextResponse.json({ success: true, sessionId: targetSid, spinsImported: imported });
      }

      // ===========================================================
      // SAVED DATE RANGES + DELETE SECRETS
      // ===========================================================
      case 'saveDateRange': {
        const label = String(body.label || `Range ${new Date().toLocaleDateString()}`);
        const startDate = String(body.startDate || '');
        const endDate = String(body.endDate || 'now');
        if (!startDate) return NextResponse.json({ error: 'startDate required' }, { status: 400 });
        const range = await dbService.saveDateRange(label, startDate, endDate);
        return NextResponse.json({ success: true, range });
      }

      case 'listSavedRanges': {
        const ranges = await dbService.listSavedRanges();
        return NextResponse.json({ success: true, ranges });
      }

      case 'deleteSavedRange': {
        const rangeId = String(body.rangeId || '');
        if (!rangeId) return NextResponse.json({ error: 'rangeId required' }, { status: 400 });
        await dbService.deleteSavedRange(rangeId);
        return NextResponse.json({ success: true });
      }

      case 'generateDeleteSecret': {
        const label = String(body.label || 'Delete Secret');
        const rangeId = body.rangeId ? String(body.rangeId) : null;
        const expiresAt = body.expiresAt ? String(body.expiresAt) : null;
        const secret = await dbService.generateDeleteSecret({ label, rangeId, expiresAt });
        const host = request.headers.get('host') || 'localhost:3000';
        const proto = request.headers.get('x-forwarded-proto') || 'http';
        const apiUrl = `${proto}://${host}/api/range-delete?secret=${(secret as { secret: string }).secret}`;
        return NextResponse.json({ success: true, secret, apiUrl });
      }

      case 'listDeleteSecrets': {
        const secrets = await dbService.listDeleteSecrets();
        const host = request.headers.get('host') || 'localhost:3000';
        const proto = request.headers.get('x-forwarded-proto') || 'http';
        const withUrls = (secrets as { secret: string }[]).map(s => ({
          ...s,
          apiUrl: `${proto}://${host}/api/range-delete?secret=${s.secret}`,
        }));
        return NextResponse.json({ success: true, secrets: withUrls });
      }

      case 'deleteDeleteSecret': {
        const secretKey = String(body.secret || '');
        if (!secretKey) return NextResponse.json({ error: 'secret required' }, { status: 400 });
        await dbService.deleteDeleteSecret(secretKey);
        return NextResponse.json({ success: true });
      }

      case 'deleteBySavedRange': {
        const rangeId = String(body.rangeId || '');
        if (!rangeId) return NextResponse.json({ error: 'rangeId required' }, { status: 400 });
        const ranges = await dbService.listSavedRanges() as { id: string; startDate: string; endDate: string }[];
        const range = ranges.find(r => r.id === rangeId);
        if (!range) return NextResponse.json({ error: 'Saved range not found' }, { status: 404 });
        const endDate = range.endDate === 'now' ? new Date().toISOString().slice(0, 10) : range.endDate;
        const result = await dbService.deleteDataByDateRange(range.startDate, endDate);
        resetEngineCache();
        await dbService.clearEngineState().catch(() => {});
        return NextResponse.json({ success: true, ...result });
      }

      // ===========================================================
      // Survivor X feedback — frontend sends the ensemble's color pick
      // ===========================================================
      case 'setSurvivorXSignal': {
        const color = body.color as Color | null;
        const confidence = typeof body.confidence === 'number' ? body.confidence : 0.5;
        engine.setSurvivorXSignal(color, confidence);
        return NextResponse.json({ success: true });
      }

      default:
        return NextResponse.json({ error: 'Invalid action.' }, { status: 400 });
    }
  } catch (error) {
    console.error('Roulette API error:', error);
    const errorMessage = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ error: 'Internal server error.', details: errorMessage }, { status: 500 });
  }
}

export async function GET() {
  let dbHealth = { dbAccessible: false, totalSpins: 0 };
  try {
    const totalSpins = await dbService.getTotalSpinCount();
    dbHealth = { dbAccessible: true, totalSpins };
  } catch {}
  return NextResponse.json({ status: 'ok', dbHealth, edition: 'HIGH/LOW' });
}
