import { NextRequest, NextResponse } from 'next/server';
import * as dbService from '@/lib/roulette/db-service';

// =============================================================================
// /api/range-delete?secret=XXX
// =============================================================================
// Standalone API endpoint that deletes data when called with a valid secret.
// The secret can be:
//   • Range-bound: deletes data within the saved date range (resolves 'now')
//   • Unlimited (rangeId=null): deletes ALL data
//
// Secrets can have an expiry (expiresAt) or never expire (null).
// This lets external scripts/cron/webhooks trigger deletes without the UI.
// =============================================================================

export const runtime = 'nodejs';

export async function GET(request: NextRequest) {
  return handleDelete(request);
}

export async function POST(request: NextRequest) {
  return handleDelete(request);
}

async function handleDelete(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const secret = searchParams.get('secret') || '';

    if (!secret) {
      return NextResponse.json(
        { success: false, error: 'Missing secret. Usage: /api/range-delete?secret=YOUR_SECRET' },
        { status: 400 }
      );
    }

    // Validate the secret
    const secretInfo = await dbService.validateDeleteSecret(secret) as {
      secret: string;
      rangeId: string | null;
      label: string;
      expiresAt: string | null;
    } | null;

    if (!secretInfo) {
      return NextResponse.json(
        { success: false, error: 'Invalid or expired secret' },
        { status: 403 }
      );
    }

    let result: Record<string, unknown>;

    if (secretInfo.rangeId === null) {
      // UNLIMITED — delete ALL data (all sessions, all spins, everything)
      const sessions = await dbService.listSessions() as { sessionId: string }[];
      let totalSpins = 0;
      let totalPredictions = 0;
      let totalHistory = 0;
      for (const s of sessions) {
        const r = await dbService.deleteSession(s.sessionId) as { spinsDeleted: number; predictionsDeleted: number; historyDeleted: number };
        totalSpins += r.spinsDeleted || 0;
        totalPredictions += r.predictionsDeleted || 0;
        totalHistory += r.historyDeleted || 0;
      }
      // Clear pattern memory, miss patterns, system performance, engine state
      await dbService.clearAllData().catch(() => {});
      await dbService.clearEngineState().catch(() => {});
      result = {
        mode: 'unlimited',
        sessionsCleared: sessions.length,
        spinsDeleted: totalSpins,
        predictionsDeleted: totalPredictions,
        historyDeleted: totalHistory,
      };
    } else {
      // Range-bound — delete data within the saved range
      const ranges = await dbService.listSavedRanges() as { id: string; startDate: string; endDate: string; label: string }[];
      const range = ranges.find(r => r.id === secretInfo.rangeId);
      if (!range) {
        return NextResponse.json(
          { success: false, error: 'The saved range for this secret no longer exists' },
          { status: 404 }
        );
      }
      const endDate = range.endDate === 'now' ? new Date().toISOString().slice(0, 10) : range.endDate;
      const r = await dbService.deleteDataByDateRange(range.startDate, endDate);
      await dbService.clearEngineState().catch(() => {});
      result = {
        mode: 'range',
        rangeLabel: range.label,
        startDate: range.startDate,
        endDate,
        ...r as Record<string, unknown>,
      };
    }

    // Mark the secret as used
    await dbService.markSecretUsed(secret);

    return NextResponse.json({
      success: true,
      secretLabel: secretInfo.label,
      deletedAt: new Date().toISOString(),
      ...result,
    });
  } catch (error) {
    console.error('range-delete API error:', error);
    return NextResponse.json(
      { success: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 }
    );
  }
}
