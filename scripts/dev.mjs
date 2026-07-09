#!/usr/bin/env node
// =============================================================================
// Zero-config dev launcher (Windows + any OS).
//   1. Ensures .env exists            (via setup-env.mjs)
//   2. prisma generate                (builds @prisma/client)
//   3. prisma db push                 (applies schema to the template DB)
//   4. Pre-creates per-instance DB    (copies template -> custom-<INSTANCE_ID>.db)
//   5. Starts `next dev -p <PORT>`    (with PORT + INSTANCE_ID in the env)
//
// Usage:   npm run dev:win
// Port:    defaults to 3001. Override with PORT env var:
//            set PORT=3002 && npm run dev:win      (CMD)
//            $env:PORT=3002; npm run dev:win       (PowerShell)
// =============================================================================
import { execSync, spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const root = process.cwd();
const PORT = process.env.PORT || '3001';
const INSTANCE_ID = process.env.INSTANCE_ID || PORT;

console.log('==========================================');
console.log(`[dev] Project     : ${root}`);
console.log(`[dev] Port        : ${PORT}`);
console.log(`[dev] Instance ID : ${INSTANCE_ID}`);
console.log('==========================================');

// 1. Ensure .env exists (no-op if already present).
try {
  execSync('node scripts/setup-env.mjs', { cwd: root, stdio: 'inherit' });
} catch {
  // fall through — prisma steps will surface a clearer error if .env is missing
}

// 2. prisma generate (builds the @prisma/client types/runtime).
console.log('[dev] Running prisma generate...');
try {
  execSync('npx --no-install prisma generate', { cwd: root, stdio: 'inherit' });
} catch {
  execSync('npx prisma generate', { cwd: root, stdio: 'inherit' });
}

// 3. prisma db push (creates / updates the template DB: db/custom.db).
console.log('[dev] Running prisma db push (template DB)...');
try {
  execSync('npx --no-install prisma db push --accept-data-loss', { cwd: root, stdio: 'inherit' });
} catch {
  execSync('npx prisma db push --accept-data-loss', { cwd: root, stdio: 'inherit' });
}

// 4. Pre-create the per-instance DB by copying the template, so the first
//    request doesn't pay the cost of running prisma db push at runtime.
mkdirSync(join(root, 'db'), { recursive: true });
const templateDb = join(root, 'db', 'custom.db');
const instanceDb = join(root, 'db', `custom-${INSTANCE_ID}.db`);
if (existsSync(templateDb) && statSync(templateDb).size > 0) {
  if (!existsSync(instanceDb) || statSync(instanceDb).size === 0) {
    copyFileSync(templateDb, instanceDb);
    console.log(`[dev] Created per-instance DB: db/custom-${INSTANCE_ID}.db`);
  } else {
    console.log(`[dev] Per-instance DB exists: db/custom-${INSTANCE_ID}.db`);
  }
} else {
  console.warn(
    '[dev] WARNING: template db/custom.db missing or empty — the app will ' +
      'create the instance DB on first request (slower first spin).',
  );
}

// 5. Start Next.js dev server with PORT + INSTANCE_ID explicitly in the env
//    so src/lib/instance.ts resolves the same instance id we just used.
console.log(`[dev] Starting Next.js dev server on port ${PORT}...`);
const child = spawn(
  'npx',
  ['next', 'dev', '-p', String(PORT)],
  {
    cwd: root,
    stdio: 'inherit',
    shell: true,
    env: {
      ...process.env,
      PORT: String(PORT),
      INSTANCE_ID: String(INSTANCE_ID),
    },
  },
);

child.on('exit', (code) => process.exit(code ?? 0));
