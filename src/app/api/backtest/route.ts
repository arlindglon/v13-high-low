import { NextRequest, NextResponse } from 'next/server';
import { simulationService } from '@/lib/engines/simulation/simulation-service';

export async function GET(request: NextRequest) {
  try {
    const url = new URL(request.url);
    const limit = parseInt(url.searchParams.get('limit') || '1000', 10);
    const report = await simulationService.backtest(limit);
    return NextResponse.json({ success: true, ...report });
  } catch (e) {
    return NextResponse.json({ success: false, error: String(e) }, { status: 500 });
  }
}
