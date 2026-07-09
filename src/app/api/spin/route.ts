import { NextRequest, NextResponse } from 'next/server';
import { getBetAction } from '@/lib/roulette/engine';
import { getColor, getBettableColor, type Color } from '@/lib/roulette/types';
import * as dbService from '@/lib/roulette/db-service';
import { xgboostEngine } from '@/lib/xgboost-engine';
import { finalPredictionEngine } from '@/lib/engines/final-prediction-engine';
import { engineRegistry } from '@/lib/engines/engine-registry';
import { getOrCreateEngine, performBackgroundSpinProcessing, computeColorDistribution, fromDbEntry, updateFinalPredictionStore, resetEngineCache } from '../roulette/route-helpers';
import { DEFAULT_SESSION_ID } from '@/lib/instance';

// =============================================================================
// POST /api/spin
// =============================================================================
// External API to add a spin (or multiple spins) and get the prediction back.
//
// Single spin:
//   POST /api/spin
//   { "number": 17 }
//   { "number": 17, "sessionId": "my-session" }
//
// Bulk spins:
//   POST /api/spin
//   { "numbers": [17, 3, 25, 0, 12] }
//   { "numbers": [17, 3, 25], "sessionId": "my-session" }
//
// Response includes:
//   - prediction (AI Combined)
//   - finalPrediction (after Survivor X fusion — if SX data available)
//   - ensemble data (3 engines, weights, scores)
//   - betAction (BET / BET_MEDIUM / WAIT / SKIP)
//   - stats (totalSpins, wins, losses, score, winRate)
//   - history (recent)
//
// This is a SIMPLIFIED entry point — it does the same work as /api/roulette
// addSpin but with a cleaner interface for external tools.
// =============================================================================

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { number, numbers, sessionId } = body;
    const sid = sessionId || DEFAULT_SESSION_ID;

    // Validate
    const spinNumbers: number[] = [];
    if (typeof number === 'number') {
      spinNumbers.push(number);
    } else if (Array.isArray(numbers)) {
      spinNumbers.push(...numbers.filter((n: unknown) => typeof n === 'number' && n >= 0 && n <= 36));
    } else {
      return NextResponse.json(
        { success: false, error: 'Provide "number" (single) or "numbers" (array of 0-36)' },
        { status: 400 },
      );
    }

    if (spinNumbers.length === 0) {
      return NextResponse.json({ success: false, error: 'No valid numbers provided (must be 0-36)' }, { status: 400 });
    }

    const engine = await getOrCreateEngine(sid);

    // Process each spin
    let lastResult: ReturnType<typeof engine.addSpin> | null = null;
    let lastNumber = 0;

    for (const num of spinNumbers) {
      lastNumber = num;
      lastResult = engine.addSpin(num);

      // Save to DB synchronously
      await performBackgroundSpinProcessing(engine, num, sid, lastResult.lastHistoryEntryId);

      // XGBoost auto-train + record outcome
      try {
        const allSpinsRaw = await dbService.getAllSpins().catch(() => []);
        const allNumbers = [...allSpinsRaw].reverse().map(s => s.number);
        xgboostEngine.maybeAutoTrain(allNumbers);
        if (lastResult.previousResult && lastResult.prevPredictionColors?.combined) {
          const prevPredColor = lastResult.prevPredictionColors.combined as Color;
          const conf = lastResult.prediction?.combined.confidence ?? 0.5;
          xgboostEngine.lastSpinsForTraining = allNumbers.slice(-20);
          xgboostEngine.recordOutcome(prevPredColor, num, conf);
        }
      } catch { /* non-critical */ }
    }

    if (!lastResult) {
      return NextResponse.json({ success: false, error: 'Failed to process spin' }, { status: 500 });
    }

    const stats = engine.getStats();
    const colorDist = computeColorDistribution(engine);
    const betAction = lastResult.prediction ? getBetAction(lastResult.prediction.combined.confidence) : 'WAIT';

    // Run ensemble
    let ensembleResult: ReturnType<typeof finalPredictionEngine.predict> | null = null;
    try {
      const allSpinsForEnsemble = (await dbService.getAllSpins().catch(() => []))
        .reverse()
        .map(s => s.number);
      ensembleResult = finalPredictionEngine.predict(allSpinsForEnsemble, engine.getConsecutiveMisses());
    } catch (e) { console.error('[SpinAPI] ensemble error:', e); }

    // Load session-scoped history
    const dbHistory = await dbService.loadPredictionHistory(sid, 50).catch(() => []);
    const history = dbHistory.map(fromDbEntry);

    // Build response
    const prediction = lastResult.prediction;
    const aiColor = prediction?.combined.color ?? 'low';
    const aiConfidence = prediction?.combined.confidence ?? 0.5;

    // If ensemble available, use its prediction (more accurate)
    const finalColor: Color = ensembleResult?.combined.prediction ?? aiColor;
    const finalConfidence = ensembleResult?.combined.confidence ?? aiConfidence;
    const finalBetAction = ensembleResult ? getBetAction(finalConfidence) : betAction;

    // Update Final Prediction store (for /api/final-prediction)
    const lastHistEntry = history.length > 0 ? history[history.length - 1] : null;
    const lastResultStr: 'WIN' | 'MISS' | null = lastHistEntry
      ? (lastHistEntry.isWin ? 'WIN' : 'MISS')
      : null;

    // ===== Compute Final Prediction (AI Combined + Survivor X fusion) =====
    // SX decision: simplified server-side (same logic as updateFinalPredictionStore)
    // - Last 5 colors: if one color ≥3 → BET WIN (momentum), else BET MISS
    // - BET WIN  → Final = AI Combined color (same)
    // - BET MISS → Final = OPPOSITE of AI Combined color
    // - 6-spin gate: no Final Prediction until 6 spins
    let finalPredictionColor: string | null = null;
    let finalPredictionConfidence: number | null = null;
    let sxDecision: string = '—';
    let sxInverted: boolean = false;
    let finalSource: string = '';
    let finalBetActionStr: string = finalBetAction;

    if (stats.totalSpins >= 6) {
      const recentColors = engine.getRecentSpins(30).map(s => s.color).filter(c => c !== 'green') as Color[];
      const last5 = recentColors.slice(-5);
      const lowCount = last5.filter(c => c === 'low').length;
      const highCount = last5.length - lowCount;
      const aiColorUpper = finalColor.toUpperCase();

      if (last5.length >= 3 && (lowCount >= 3 || highCount >= 3)) {
        // SX says BET WIN → keep AI color
        sxDecision = 'BET WIN';
        finalPredictionColor = aiColorUpper;
        sxInverted = false;
        finalSource = `AI + SX:BET WIN`;
      } else if (last5.length >= 3) {
        // SX says BET MISS → invert AI color
        sxDecision = 'BET MISS';
        finalPredictionColor = aiColorUpper === 'LOW' ? 'HIGH' : 'LOW';
        sxInverted = true;
        finalSource = `AI↔ + SX:BET MISS`;
      } else {
        sxDecision = 'WAIT';
        finalPredictionColor = aiColorUpper;
        finalSource = `AI only (SX warming up)`;
      }
      finalPredictionConfidence = Math.round(finalConfidence * 100) / 100;
    }

    updateFinalPredictionStore(engine, lastNumber, sid, lastResultStr, stats.wins, stats.losses, 0, 0);

    return NextResponse.json({
      success: true,
      // What was entered
      enteredNumber: lastNumber,
      enteredCount: spinNumbers.length,
      sessionId: sid,

      // ===== Final Prediction (AI Combined + Survivor X fusion) =====
      finalPrediction: finalPredictionColor ? {
        color: finalPredictionColor,
        confidence: finalPredictionConfidence,
        betAction: finalBetActionStr,
        survivorX: sxDecision,
        inverted: sxInverted,
        source: finalSource,
        aiCombinedColor: finalColor.toUpperCase(),
      } : null,

      // AI Combined Prediction (before Survivor X)
      prediction: {
        color: finalColor.toUpperCase(),
        confidence: Math.round(finalConfidence * 100) / 100,
        betAction: finalBetAction,
      },

      // Per-engine breakdown (if ensemble ran)
      engines: ensembleResult ? {
        count: engineRegistry.count,
        aiCombined: {
          prediction: ensembleResult.combined.prediction.toUpperCase(),
          confidence: Math.round(ensembleResult.combined.confidence * 100) / 100,
          lowScore: Math.round(ensembleResult.combined.lowScore * 1000) / 1000,
          highScore: Math.round(ensembleResult.combined.highScore * 1000) / 1000,
          weights: Object.fromEntries(
            Object.entries(ensembleResult.combined.engineWeights).map(([k, v]) => [k, Math.round(v * 100) / 100])
          ),
          perEngine: ensembleResult.combined.engineOutputs.map(eo => ({
            engine: eo.engineId,
            prediction: eo.color.toUpperCase(),
            confidence: Math.round(eo.confidence * 100) / 100,
            ...(eo.matchedPattern ? { pattern: eo.matchedPattern } : {}),
            ...(eo.probability != null ? { lowProbability: Math.round(eo.probability * 100) / 100 } : {}),
          })),
          metaLearner: {
            bestEngine: ensembleResult.combined.metaLearnerAnalysis.bestEngine,
            context: ensembleResult.combined.metaLearnerAnalysis.contextKey,
          },
        },
      } : null,

      // Previous result (the spin that was just evaluated)
      previousResult: lastResult.previousResult
        ? {
            isWin: lastResult.previousResult.isWin,
            previousNumber: lastNumber,
            actualColor: getColor(lastNumber).toUpperCase(),
          }
        : null,

      // Stats
      stats: {
        totalSpins: stats.totalSpins,
        wins: stats.wins,
        losses: stats.losses,
        score: stats.score,
        winRate: Math.round(stats.winRate * 100) / 100,
        consecutiveMisses: engine.getConsecutiveMisses(),
        recoveryMode: engine.isInRecoveryMode(),
      },

      // Recent history (last 10)
      recentHistory: history.slice(-10).map(h => ({
        spinNumber: h.triggerNumber,
        result: h.result,
        predictedColor: h.predictedColor?.toUpperCase(),
        actualColor: h.actualColor.toUpperCase(),
        isWin: h.isWin,
        score: h.score,
        scoreDelta: h.scoreDelta,
      })),

      // API URLs for external access
      api: {
        addSpin: '/api/spin?number=17',
        addSpinBulk: '/api/spin?numbers=17,3,25',
        addSpinPost: 'POST /api/spin {"number":17}',
        finalPrediction: '/api/final-prediction',
        finalPredictionStream: '/api/final-prediction?stream=1',
        ensembleDashboard: '/api/ensemble-dashboard',
        backtest: '/api/backtest',
        session: '/api/spin?action=session',
      },

      timestamp: new Date().toISOString(),
    });
  } catch (error) {
    console.error('Spin API error:', error);
    return NextResponse.json(
      { success: false, error: error instanceof Error ? error.message : String(error) },
      { status: 500 },
    );
  }
}

// =============================================================================
// GET /api/spin — usage, session management, and spin adding
// =============================================================================

export async function GET(request: NextRequest) {
  const url = new URL(request.url);

  // ===== Session Management: ?action=session&sub=new|list|switch|delete|help =====
  const action = url.searchParams.get('action');
  if (action === 'session') {
    const sub = url.searchParams.get('sub') || 'help';
    const targetSid = url.searchParams.get('sessionId') || '';

    if (sub === 'new') {
      // Create new session
      const newSid = url.searchParams.get('name') || `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      // Clear engine state so new session starts fresh
      resetEngineCache();
      await dbService.clearEngineState().catch(() => {});
      return NextResponse.json({
        success: true,
        action: 'new_session',
        sessionId: newSid,
        message: `New session created: ${newSid}. Use this sessionId in future spin calls.`,
        usage: {
          addSpin: `/api/spin?number=17&sessionId=${newSid}`,
          addSpinBulk: `/api/spin?numbers=17,3,25&sessionId=${newSid}`,
        },
      });
    }

    if (sub === 'list') {
      // List all sessions
      const sessions = await dbService.listSessions().catch(() => []);
      return NextResponse.json({
        success: true,
        action: 'list_sessions',
        count: Array.isArray(sessions) ? sessions.length : 0,
        sessions,
      });
    }

    if (sub === 'switch' && targetSid) {
      // Switch to an existing session
      resetEngineCache();
      const engine = await getOrCreateEngine(targetSid);
      const stats = engine.getStats();
      return NextResponse.json({
        success: true,
        action: 'switch_session',
        sessionId: targetSid,
        stats: {
          totalSpins: stats.totalSpins,
          wins: stats.wins,
          losses: stats.losses,
          score: stats.score,
          winRate: stats.winRate,
        },
        message: `Switched to session: ${targetSid}`,
      });
    }

    if (sub === 'delete' && targetSid) {
      // Delete a session
      const result = await dbService.deleteSession(targetSid).catch(() => ({ spinsDeleted: 0, predictionsDeleted: 0, historyDeleted: 0 }));
      resetEngineCache();
      return NextResponse.json({
        success: true,
        action: 'delete_session',
        sessionId: targetSid,
        deleted: result,
        message: `Session deleted: ${targetSid}`,
      });
    }

    if (sub === 'current') {
      // Get current session info
      return NextResponse.json({
        success: true,
        action: 'current_session',
        sessionId: targetSid || DEFAULT_SESSION_ID,
        note: 'Pass ?sessionId=xxx to check a specific session',
      });
    }

    // Unknown sub-action → show session options
    return NextResponse.json({
      success: true,
      action: 'session',
      description: 'Session management via API',
      commands: {
        new: '/api/spin?action=session&sub=new',
        newNamed: '/api/spin?action=session&sub=new&name=my-session',
        list: '/api/spin?action=session&sub=list',
        switch: '/api/spin?action=session&sub=switch&sessionId=session-xxx',
        delete: '/api/spin?action=session&sub=delete&sessionId=session-xxx',
        current: '/api/spin?action=session&sub=current&sessionId=session-xxx',
      },
    });
  }

  // ===== Easy mode: ?number=17 (browser URL bar) =====
  // Usage: /api/spin?number=17
  // This lets you add a spin directly from the browser URL bar — no POST needed.
  const numParam = url.searchParams.get('number');
  const numsParam = url.searchParams.get('numbers');
  const sessionId = url.searchParams.get('sessionId') || DEFAULT_SESSION_ID;

  if (numParam !== null || numsParam !== null) {
    // Parse numbers
    const spinNumbers: number[] = [];
    if (numParam !== null) {
      const n = parseInt(numParam, 10);
      if (!isNaN(n) && n >= 0 && n <= 36) spinNumbers.push(n);
    }
    if (numsParam !== null) {
      for (const s of numsParam.split(',')) {
        const n = parseInt(s.trim(), 10);
        if (!isNaN(n) && n >= 0 && n <= 36) spinNumbers.push(n);
      }
    }

    if (spinNumbers.length === 0) {
      return NextResponse.json({ success: false, error: 'Invalid number. Use ?number=17 or ?numbers=17,3,25 (0-36)' }, { status: 400 });
    }

    // Reuse the POST logic by constructing a fake request
    const fakeBody = spinNumbers.length === 1
      ? { number: spinNumbers[0], sessionId }
      : { numbers: spinNumbers, sessionId };
    const fakeRequest = new NextRequest(request.url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(fakeBody),
    });
    return POST(fakeRequest);
  }

  // ===== No params → show usage =====
  return NextResponse.json({
    success: true,
    endpoint: '/api/spin',
    description: 'Add a spin and get the AI prediction back',
    methods: {
      'GET (easy)': {
        url: '/api/spin?number=17',
        note: 'Browser URL bar থেকে সরাসরি — শুধু URL লিখুন',
        bulk: '/api/spin?numbers=17,3,25,0,12',
      },
      'POST (standard)': {
        url: '/api/spin',
        body_single: { number: 17 },
        body_bulk: { numbers: [17, 3, 25] },
        optional: { sessionId: 'my-session' },
      },
    },
    examples: {
      browser_easy: '/api/spin?number=17',
      browser_bulk: '/api/spin?numbers=17,3,25,0,12',
      curl: 'curl -X POST /api/spin -H "Content-Type: application/json" -d \'{"number": 17}\'',
      javascript: 'fetch("/api/spin", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({number: 17}) })',
    },
    response_fields: {
      prediction: 'half (LOW/HIGH), confidence, betAction (BET/WAIT/SKIP)',
      engines: 'per-engine breakdown with weights, scores',
      stats: 'totalSpins, wins, losses, score, winRate',
      recentHistory: 'last 10 spins with results',
    },
  });
}
