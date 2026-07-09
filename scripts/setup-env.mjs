#!/usr/bin/env node
// =============================================================================
// Auto-creates .env with an absolute SQLite DATABASE_URL if missing.
// Runs automatically on `npm install` (postinstall) and at the start of
// `npm run dev:win`. Cross-platform (Linux / macOS / Windows).
// =============================================================================
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const root = process.cwd();
const envPath = join(root, '.env');

if (existsSync(envPath)) {
  // .env already present — never overwrite (user may have customised it).
  console.log('[setup-env] .env already exists — skipping.');
  process.exit(0);
}

// Make sure the db directory exists.
mkdirSync(join(root, 'db'), { recursive: true });

// Absolute, forward-slashed path to the template SQLite file.
// Works for Prisma CLI on both Linux and Windows.
const dbAbs = join(root, 'db', 'custom.db').replace(/\\/g, '/');

writeFileSync(
  envPath,
  [
    '# Auto-created by scripts/setup-env.mjs — do not commit.',
    '# Prisma CLI uses DATABASE_URL for `prisma db push` / `prisma generate`.',
    '# At RUNTIME, src/lib/instance.ts overrides it with a per-instance path:',
    '#   file:<projectRoot>/db/custom-<INSTANCE_ID>.db',
    '# so multiple running copies never share a DB file.',
    `DATABASE_URL="file:${dbAbs}"`,
    '',
    '# Port for `npm run dev:win` (default 3001).',
    '# Override:  set PORT=3002 && npm run dev:win   (CMD)',
    '#            $env:PORT=3002; npm run dev:win   (PowerShell)',
    '# PORT=3001',
    '',
  ].join('\n'),
);

console.log(`[setup-env] Created .env  (DATABASE_URL=file:${dbAbs})`);
