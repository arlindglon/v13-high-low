import { NextResponse } from 'next/server';
import { readFile } from 'fs/promises';
import path from 'path';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

/**
 * GET /api/supabase-sql
 * Returns the contents of /home/z/my-project/supabase-schema.sql as
 * plain text so the frontend can copy it to the clipboard for the user
 * to paste into the Supabase SQL Editor.
 */
export async function GET() {
  try {
    const sqlPath = path.join(process.cwd(), 'supabase-schema.sql');
    const sql = await readFile(sqlPath, 'utf8');
    return new NextResponse(sql, {
      status: 200,
      headers: {
        'Content-Type': 'text/plain; charset=utf-8',
        'Cache-Control': 'no-store, no-cache, must-revalidate',
      },
    });
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    return NextResponse.json(
      { error: `Failed to read supabase-schema.sql: ${msg}` },
      { status: 500 },
    );
  }
}
