import { NextRequest, NextResponse } from 'next/server'
import { analyze } from '@/lib/roulette-analysis'

export const runtime = 'nodejs'

export async function POST(req: NextRequest) {
  try {
    const body = await req.json().catch(() => ({}))
    const raw: string = typeof body?.data === 'string' ? body.data : ''
    const result = analyze(raw)
    return NextResponse.json(result)
  } catch (e) {
    return NextResponse.json(
      { error: e instanceof Error ? e.message : 'Unknown error' },
      { status: 500 }
    )
  }
}

export async function GET() {
  return NextResponse.json({ ok: true, message: 'Roulette Survivor X analysis engine. POST { data: "win, miss, ..." }' })
}
