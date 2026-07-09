// =============================================================================
// Ensemble Dashboard API — Phase 9
// =============================================================================
// Returns real-time dashboard data:
//   Current best/weak engine, weights, accuracy history, confidence history,
//   context, calibration, prediction count, WAIT/BET/SKIP %, overall hit rate
// =============================================================================

import { NextResponse } from 'next/server';
import { engineRegistry } from '@/lib/engines/engine-registry';
import { finalPredictionEngine } from '@/lib/engines/final-prediction-engine';
import { engineEvaluation } from '@/lib/engines/evaluation/engine-evaluation-service';
import { confidenceCalibrator } from '@/lib/engines/evaluation/confidence-calibrator';
import { predictionAudit } from '@/lib/engines/audit/prediction-audit-service';
import { metaLearner } from '@/lib/engines/meta-learner';
import * as dbService from '@/lib/roulette/db-service';

export async function GET() {
  try {
    const engineStats = engineRegistry.getAllStats();
    const evalReport = engineEvaluation.getLastReport();
    const calStats = confidenceCalibrator.getStats();
    const auditCount = await predictionAudit.count();
    const gateCounts = await predictionAudit.countByGateDecision();
    const totalGate = Object.values(gateCounts).reduce((a, b) => a + b, 0) || 1;

    // Get recent spins for context
    const allSpinsRaw = await dbService.getAllSpins().catch(() => []);
    const allNumbers = [...allSpinsRaw].reverse().map(s => s.number);

    // Current ensemble prediction
    const ensemblePred = finalPredictionEngine.predict(allNumbers, 0);

    // Current weights from meta learner
    const context = metaLearner.buildContext(allNumbers, 0);
    const metaAnalysis = metaLearner.computeWeights(engineRegistry.getAll(), context);

    // Best/worst engine
    const engineList = Object.values(engineStats);
    const sorted = [...engineList].sort((a, b) => b.accuracy - a.accuracy);
    const bestEngine = sorted[0] ?? null;
    const weakEngine = sorted[sorted.length - 1] ?? null;

    // Gate percentages
    const betPct = ((gateCounts['BET'] ?? 0) + (gateCounts['BET_MEDIUM'] ?? 0)) / totalGate;
    const waitPct = (gateCounts['WAIT'] ?? 0) / totalGate;
    const skipPct = (gateCounts['SKIP'] ?? 0) / totalGate;

    // Overall hit rate (from evaluated predictions)
    const evaluated = await predictionAudit.getEvaluated(1000);
    const hitRate = evaluated.length > 0
      ? evaluated.filter(r => r.isWin === true).length / evaluated.length : 0;

    return NextResponse.json({
      success: true,
      timestamp: new Date().toISOString(),
      // Engine stats
      engineCount: engineRegistry.count,
      engineIds: engineRegistry.getIds(),
      engineStats,
      // Best/worst
      bestEngine: bestEngine ? {
        id: bestEngine.engineId,
        accuracy: bestEngine.accuracy,
        health: bestEngine.healthScore >= 0.75 ? 'Excellent' : bestEngine.healthScore >= 0.6 ? 'Good' : bestEngine.healthScore >= 0.45 ? 'Stable' : bestEngine.healthScore >= 0.3 ? 'Weak' : 'Critical',
      } : null,
      weakEngine: weakEngine ? {
        id: weakEngine.engineId,
        accuracy: weakEngine.accuracy,
        health: weakEngine.healthScore >= 0.75 ? 'Excellent' : weakEngine.healthScore >= 0.6 ? 'Good' : weakEngine.healthScore >= 0.45 ? 'Stable' : weakEngine.healthScore >= 0.3 ? 'Weak' : 'Critical',
      } : null,
      // Current weights
      currentWeights: metaAnalysis.recommendedWeights,
      // Meta learner
      metaLearner: {
        bestEngine: metaAnalysis.bestEngine,
        contextKey: metaAnalysis.contextKey,
        context: metaAnalysis.context,
        predictionTotal: metaLearner.predictionTotal,
        contextPerformance: metaLearner.getContextPerformance(),
      },
      // Evaluation report
      evaluation: evalReport,
      // Calibration
      calibration: calStats,
      // Prediction counts
      predictionCount: auditCount,
      gateBreakdown: gateCounts,
      betPct,
      waitPct,
      skipPct,
      overallHitRate: hitRate,
      // Current ensemble prediction
      currentPrediction: ensemblePred,
    });
  } catch (e) {
    return NextResponse.json({ success: false, error: String(e) }, { status: 500 });
  }
}
