// =============================================================================
// Project Instance Identity & Isolation
// =============================================================================
// Every running copy of this project gets a UNIQUE instance id. All persistent
// state (SQLite DB file, default session id, engine state keys) is scoped to
// this instance id so that two copies running on different ports (3000, 3001,
// 3002) or different servers NEVER share or overwrite each other's data.
//
// Instance id resolution order:
//   1. INSTANCE_ID env var (explicit override)
//   2. PORT env var (each running copy on a different port)
//   3. 'default' (single-instance fallback — still gets its own DB file)
// =============================================================================

import path from 'node:path';
import fs from 'node:fs';
import { execSync } from 'node:child_process';

function computeInstanceId(): string {
  const raw =
    process.env.INSTANCE_ID ||
    process.env.PORT ||
    process.env.NEXT_PUBLIC_PORT ||
    'default';
  // Sanitize: keep it filesystem-safe (alphanumeric + dash + underscore).
  const safe = String(raw).replace(/[^a-zA-Z0-9_-]/g, '-').slice(0, 64);
  return safe || 'default';
}

export const INSTANCE_ID = computeInstanceId();

/** Project root = directory containing package.json (cwd at boot). */
export const PROJECT_ROOT =
  process.env.PROJECT_ROOT || process.cwd();

/** Per-instance database directory. */
export const DB_DIR = path.join(PROJECT_ROOT, 'db');

/** Per-instance SQLite file path. Each running copy gets its own file. */
export const DB_FILE = path.join(DB_DIR, `custom-${INSTANCE_ID}.db`);

/** Prisma datasource URL pointing at THIS instance's SQLite file.
 *  Backslashes are converted to forward slashes so the `file:` URL works on
 *  Windows as well as Linux/macOS. */
export const DB_URL = `file:${DB_FILE.replace(/\\/g, '/')}`;

/** Default session id for this instance (when a request omits sessionId). */
export const DEFAULT_SESSION_ID = `default-${INSTANCE_ID}`;

/**
 * Ensure this instance's SQLite DB file exists with the current Prisma schema.
 * Runs `prisma db push` once on first boot if the file is missing/empty.
 * Idempotent — no-op once the schema is in place.
 */
let schemaEnsured = false;
export function ensureSchema(): void {
  if (schemaEnsured) return;
  try {
    fs.mkdirSync(DB_DIR, { recursive: true });
    const exists = fs.existsSync(DB_FILE) && fs.statSync(DB_FILE).size > 0;
    if (!exists) {
      // Prefer copying the template DB (fast, no subprocess) if available —
      // the template is created by `npm run dev:win` / `db:setup`.
      const template = path.join(DB_DIR, 'custom.db');
      if (fs.existsSync(template) && fs.statSync(template).size > 0) {
        fs.copyFileSync(template, DB_FILE);
      } else {
        // No template yet — create the file then push the schema directly.
        // `npx` works cross-platform (bundled with npm, always on PATH).
        fs.writeFileSync(DB_FILE, Buffer.alloc(0));
        try {
          execSync('npx --no-install prisma db push --skip-generate --accept-data-loss', {
            cwd: PROJECT_ROOT,
            env: { ...process.env, DATABASE_URL: DB_URL },
            stdio: 'ignore',
            timeout: 90000,
            shell: true,
          });
        } catch {
          execSync('npx prisma db push --skip-generate --accept-data-loss', {
            cwd: PROJECT_ROOT,
            env: { ...process.env, DATABASE_URL: DB_URL },
            stdio: 'ignore',
            timeout: 90000,
            shell: true,
          });
        }
      }
    }
    schemaEnsured = true;
  } catch {
    // Last-resort: if everything above failed, leave the (possibly empty)
    // file in place so Prisma can still open it. The app will surface any
    // real schema error on the first query.
    schemaEnsured = true;
  }
}
