import { NextRequest, NextResponse } from 'next/server';
import { getFinalPrediction, addFinalPredictionListener, setFinalPrediction, type FinalPredictionRecord } from '@/lib/final-prediction-store';
import { DEFAULT_SESSION_ID } from '@/lib/instance';

// =============================================================================
// GET /api/final-prediction
// =============================================================================
// Returns the LATEST Final Prediction (computed by the /api/roulette route on
// each addSpin). No recomputation — just reads the shared store.
//
// Supports Server-Sent Events (SSE) via `?stream=1` for live updates without
// polling. When `?stream=1`, the response is an SSE stream that pushes a new
// event every time the Final Prediction changes.
//
// Without `?stream=1`, returns a single JSON snapshot.
// =============================================================================

export async function GET(request: NextRequest) {
  const url = new URL(request.url);
  const stream = url.searchParams.get('stream') === '1';
  // Session-scoped: every record in the store is keyed by sessionId. Read it
  // from the query string (?sessionId=...) and fall back to THIS instance's
  // default session so two running copies never share the same default.
  const sessionId = url.searchParams.get('sessionId') || DEFAULT_SESSION_ID;

  // ===== JSON snapshot (default) =====
  if (!stream) {
    const record = getFinalPrediction(sessionId);
    return NextResponse.json({
      success: true,
      ...record,
      // Convenience fields
      finalPredictionText: record.finalPrediction ?? 'WAITING (need 6 spins)',
      updatedAt: record.timestamp,
    }, {
      headers: {
        'Cache-Control': 'no-store, no-cache, must-revalidate',
        'Access-Control-Allow-Origin': '*',
      },
    });
  }

  // ===== Server-Sent Events stream =====
  const encoder = new TextEncoder();
  const stream2 = new ReadableStream({
    start(controller) {
      // Push the current state immediately
      const initial = getFinalPrediction(sessionId);
      controller.enqueue(encoder.encode(`data: ${JSON.stringify(initial)}\n\n`));

      // Listen for changes (only for THIS session)
      const unsubscribe = addFinalPredictionListener(sessionId, () => {
        try {
          const rec = getFinalPrediction(sessionId);
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(rec)}\n\n`));
        } catch { /* stream closed */ }
      });

      // Heartbeat every 15s to keep the connection alive
      const heartbeat = setInterval(() => {
        try {
          controller.enqueue(encoder.encode(`: heartbeat\n\n`));
        } catch { /* closed */ }
      }, 15000);

      // Cleanup on close
      const cleanup = () => {
        clearInterval(heartbeat);
        unsubscribe();
        try { controller.close(); } catch { /* already closed */ }
      };
      // Store cleanup on the controller so cancel can access it
      (controller as unknown as { _cleanup?: () => void })._cleanup = cleanup;
    },
    cancel() {
      // handled per-queued cleanup above
    },
  });

  return new Response(stream2, {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-store, no-cache, must-revalidate',
      'Connection': 'keep-alive',
      'Access-Control-Allow-Origin': '*',
      'X-Accel-Buffering': 'no', // disable nginx buffering (for proxies)
    },
  });
}

// =============================================================================
// POST /api/final-prediction
// =============================================================================
// Called by the CLIENT after every spin to push the REAL Final Prediction
// (computed using the actual 83-model Survivor X ensemble, which only exists
// client-side). The server stores this in the shared store so GET serves the
// EXACT same prediction the user sees in the UI — no more API/UI mismatch.
// =============================================================================
export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const record: FinalPredictionRecord = {
      serialNumber: body.serialNumber ?? 0,
      spinNumber: body.spinNumber ?? 0,
      finalPrediction: body.finalPrediction ?? null,
      aiCombined: body.aiCombined ?? null,
      sxDecision: body.sxDecision ?? '—',
      source: body.source ?? '',
      timestamp: body.timestamp ?? new Date().toISOString(),
      wins: body.wins ?? 0,
      losses: body.losses ?? 0,
      streak: body.streak ?? 0,
      bestStreak: body.bestStreak ?? 0,
      lastResult: body.lastResult ?? null,
      sessionId: body.sessionId ?? DEFAULT_SESSION_ID,
    };
    setFinalPrediction(record);
    return NextResponse.json({ success: true, ...record });
  } catch (e) {
    return NextResponse.json({ success: false, error: 'Invalid body' }, { status: 400 });
  }
}

// Also support POST for simple "get current" via CORS preflight friendliness
export async function OPTIONS() {
  return new Response(null, {
    headers: {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
    },
  });
}
