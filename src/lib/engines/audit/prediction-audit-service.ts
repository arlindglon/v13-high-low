// =============================================================================
// Prediction Audit Service — Phase 1
// =============================================================================
// Permanently logs every prediction with full detail to the PredictionAudit table.
// Also provides query methods for evaluation, dashboard, and backtesting.
// =============================================================================

import { db } from '@/lib/db';
import type { Color } from '../types';

export interface AuditRecord {
  spinId: number;
  sessionId: string;
  // Roulette
  roulettePrediction?: string;
  rouletteConfidence?: number;
  rouletteWeight?: number;
  // XGBoost
  xgboostPrediction?: string;
  xgboostProbability?: number;
  xgboostConfidence?: number;
  xgboostWeight?: number;
  // Pattern
  patternPrediction?: string;
  patternConfidence?: number;
  patternWeight?: number;
  patternMatched?: string;
  // Meta Learner
  metaLearnerDecision?: string;
  contextKey?: string;
  // AI Combined
  combinedLowScore?: number;
  combinedHighScore?: number;
  combinedConfidence?: number;
  combinedPrediction?: string;
  // Confidence Gate
  gateDecision?: string;
  // Survivor X
  sxDecision?: string;
  // Final
  finalPrediction?: string;
  finalConfidence?: number;
  // Result (filled later when outcome is known)
  actualColor?: string;
  actualNumber?: number;
  isWin?: boolean;
  resultReason?: string;
  explanation?: string;
}

class PredictionAuditService {
  /**
   * Log a prediction (before the outcome is known).
   * The actualColor/isWin fields are filled later via updateResult().
   */
  async log(record: AuditRecord): Promise<string | null> {
    try {
      const entry = await db.predictionAudit.create({
        data: {
          spinId: record.spinId,
          sessionId: record.sessionId,
          roulettePrediction: record.roulettePrediction ?? null,
          rouletteConfidence: record.rouletteConfidence ?? null,
          rouletteWeight: record.rouletteWeight ?? null,
          xgboostPrediction: record.xgboostPrediction ?? null,
          xgboostProbability: record.xgboostProbability ?? null,
          xgboostConfidence: record.xgboostConfidence ?? null,
          xgboostWeight: record.xgboostWeight ?? null,
          patternPrediction: record.patternPrediction ?? null,
          patternConfidence: record.patternConfidence ?? null,
          patternWeight: record.patternWeight?.toString() ?? null,
          patternMatched: record.patternMatched ?? null,
          metaLearnerDecision: record.metaLearnerDecision ?? null,
          contextKey: record.contextKey ?? null,
          combinedLowScore: record.combinedLowScore ?? null,
          combinedHighScore: record.combinedHighScore ?? null,
          combinedConfidence: record.combinedConfidence ?? null,
          combinedPrediction: record.combinedPrediction ?? null,
          gateDecision: record.gateDecision ?? null,
          sxDecision: record.sxDecision ?? null,
          finalPrediction: record.finalPrediction ?? null,
          finalConfidence: record.finalConfidence ?? null,
          explanation: record.explanation ?? null,
        },
      });
      return entry.id;
    } catch (e) {
      console.error('[Audit] log failed:', e);
      return null;
    }
  }

  /**
   * Update a prediction's result after the outcome is known.
   */
  async updateResult(
    spinId: number,
    sessionId: string,
    actualColor: string,
    actualNumber: number,
    isWin: boolean,
    resultReason: string,
  ): Promise<void> {
    try {
      // Find the most recent audit entry for this spin that doesn't have a result yet
      const entries = await db.predictionAudit.findMany({
        where: { spinId, sessionId, actualColor: null },
        orderBy: { createdAt: 'desc' },
        take: 1,
      });
      if (entries.length > 0) {
        await db.predictionAudit.update({
          where: { id: entries[0].id },
          data: { actualColor, actualNumber, isWin, resultReason },
        });
      }
    } catch (e) {
      console.error('[Audit] updateResult failed:', e);
    }
  }

  /**
   * Get recent audit entries (for dashboard).
   */
  async getRecent(limit: number = 100): Promise<any[]> {
    try {
      return await db.predictionAudit.findMany({
        orderBy: { createdAt: 'desc' },
        take: limit,
      });
    } catch {
      return [];
    }
  }

  /**
   * Get all entries for a session.
   */
  async getBySession(sessionId: string, limit: number = 500): Promise<any[]> {
    try {
      return await db.predictionAudit.findMany({
        where: { sessionId },
        orderBy: { createdAt: 'asc' },
        take: limit,
      });
    } catch {
      return [];
    }
  }

  /**
   * Get entries with results (for evaluation).
   */
  async getEvaluated(limit: number = 1000): Promise<any[]> {
    try {
      return await db.predictionAudit.findMany({
        where: { actualColor: { not: null } },
        orderBy: { createdAt: 'desc' },
        take: limit,
      });
    } catch {
      return [];
    }
  }

  /**
   * Count total predictions logged.
   */
  async count(): Promise<number> {
    try {
      return await db.predictionAudit.count();
    } catch {
      return 0;
    }
  }

  /**
   * Count predictions by gate decision.
   */
  async countByGateDecision(): Promise<Record<string, number>> {
    try {
      const all = await db.predictionAudit.findMany({
        select: { gateDecision: true },
      });
      const counts: Record<string, number> = {};
      for (const e of all) {
        const d = e.gateDecision ?? 'UNKNOWN';
        counts[d] = (counts[d] ?? 0) + 1;
      }
      return counts;
    } catch {
      return {};
    }
  }
}

export const predictionAudit = new PredictionAuditService();
