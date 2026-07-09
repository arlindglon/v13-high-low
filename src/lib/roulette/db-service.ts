// =============================================================================
// Database Service — Environment-Aware Dispatcher
// =============================================================================
// This file is the SINGLE entry point the API route uses
// (`import * as dbService from '@/lib/roulette/db-service'`).
//
// It auto-detects the deployment environment and delegates to the right backend:
//
//   • On Vercel (or whenever NEXT_PUBLIC_SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY
//     are set) → uses Supabase Postgres via `supabase-db-service.ts`.
//     This is REQUIRED on Vercel because serverless functions have an EPHEMERAL
//     filesystem — a local SQLite file would be wiped on every cold start /
//     redeploy, which is exactly why data "disappeared" after deployment.
//
//   • Locally (no Supabase env) → uses Prisma + SQLite via
//     `db-service-sqlite.ts`. Fast, zero-config, all data stays in
//     /home/z/my-project/db/custom.db.
//
// Both backends expose the SAME function signatures, so the route layer never
// needs to know which one is active.
// =============================================================================

import * as sqliteImpl from './db-service-sqlite';
import * as supabaseImpl from './supabase-db-service';

// Detect once at module load. We check the SAME env vars that the Supabase
// client actually reads (NEXT_PUBLIC_SUPABASE_URL + NEXT_PUBLIC_SUPABASE_ANON_KEY),
// plus the optional service-role key, so the dispatcher and client never
// disagree about which backend is active (previous versions checked a var the
// client did not read, causing a runtime crash when only one was set).
const hasSupabaseConfig =
  !!process.env.NEXT_PUBLIC_SUPABASE_URL &&
  (!!process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
    !!process.env.SUPABASE_SERVICE_ROLE_KEY);

// Use Supabase when configured. This makes Vercel deployments work (Vercel's
// filesystem is ephemeral so SQLite can't persist there) while keeping local
// development on zero-config SQLite when no Supabase creds are present.
const useSupabase = hasSupabaseConfig;

const impl = useSupabase ? supabaseImpl : sqliteImpl;

// =============================================================================
// Re-export everything from the active backend
// =============================================================================
// We use `export *` style by binding each named export to the chosen impl.
// Both backends export identical names + signatures, so this is type-safe.

export const saveSpin = impl.saveSpin.bind(impl);
export const getRecentSpins = impl.getRecentSpins.bind(impl);
export const getAllSpins = impl.getAllSpins.bind(impl);
export const getTotalSpinCount = impl.getTotalSpinCount.bind(impl);
export const savePrediction = impl.savePrediction.bind(impl);
export const verifyPendingPredictions = impl.verifyPendingPredictions.bind(impl);
export const savePatternMemory = impl.savePatternMemory.bind(impl);
export const loadAllPatternMemory = impl.loadAllPatternMemory.bind(impl);
export const getPatternWeight = impl.getPatternWeight.bind(impl);
export const recordMissPattern = impl.recordMissPattern.bind(impl);
export const getMissPatternsForPattern = impl.getMissPatternsForPattern.bind(impl);
export const getTopMissPatterns = impl.getTopMissPatterns.bind(impl);
export const generateLearningInsights = impl.generateLearningInsights.bind(impl);
export const recordSystemPerformance = impl.recordSystemPerformance.bind(impl);
export const getBestSystemForContext = impl.getBestSystemForContext.bind(impl);
export const updateGlobalStat = impl.updateGlobalStat.bind(impl);
export const getGlobalStat = impl.getGlobalStat.bind(impl);
export const bulkSavePatternMemory = impl.bulkSavePatternMemory.bind(impl);
export const getPersistentStats = impl.getPersistentStats.bind(impl);
export const areTablesAvailable = impl.areTablesAvailable.bind(impl);
export const resetTablesCache = impl.resetTablesCache.bind(impl);
export const getSetting = impl.getSetting.bind(impl);
export const setSetting = impl.setSetting.bind(impl);
export const savePredictionHistoryEntry = impl.savePredictionHistoryEntry.bind(impl);
export const loadPredictionHistory = impl.loadPredictionHistory.bind(impl);
export const getPredictionHistoryCount = impl.getPredictionHistoryCount.bind(impl);
export const ensurePredictionHistoryTable = impl.ensurePredictionHistoryTable.bind(impl);
export const saveEngineState = impl.saveEngineState.bind(impl);
export const loadEngineState = impl.loadEngineState.bind(impl);
export const getRecentVerifiedPredictions = impl.getRecentVerifiedPredictions.bind(impl);
export const clearAllData = impl.clearAllData.bind(impl);
export const deleteDataByDateRange = impl.deleteDataByDateRange.bind(impl);

// Session management
export const listSessions = (impl as { listSessions?: () => Promise<unknown[]> }).listSessions?.bind(impl) ?? (async () => []);
export const deleteSession = (impl as { deleteSession?: (sid: string) => Promise<unknown> }).deleteSession?.bind(impl) ?? (async (_sid: string) => ({ spinsDeleted: 0, predictionsDeleted: 0, historyDeleted: 0 }));
export const exportSession = (impl as { exportSession?: (sid: string) => Promise<unknown> }).exportSession?.bind(impl) ?? (async (_sid: string) => null);
export const importSessionData = (impl as { importSessionData?: (sid: string, spins: unknown[]) => Promise<number> }).importSessionData?.bind(impl) ?? (async (_sid: string, _spins: unknown[]) => 0);
export const getSpinsBySession = (impl as { getSpinsBySession?: (sid: string) => Promise<unknown[]> }).getSpinsBySession?.bind(impl) ?? (async (_sid: string) => []);
export const clearEngineState = (impl as { clearEngineState?: () => Promise<void> }).clearEngineState?.bind(impl) ?? (async () => {});

// Saved date range + delete secrets
export const saveDateRange = (impl as { saveDateRange?: (label: string, start: string, end: string) => Promise<unknown> }).saveDateRange?.bind(impl) ?? (async (_l: string, _s: string, _e: string) => ({}));
export const listSavedRanges = (impl as { listSavedRanges?: () => Promise<unknown[]> }).listSavedRanges?.bind(impl) ?? (async () => []);
export const deleteSavedRange = (impl as { deleteSavedRange?: (id: string) => Promise<void> }).deleteSavedRange?.bind(impl) ?? (async (_id: string) => {});
export const generateDeleteSecret = (impl as { generateDeleteSecret?: (opts: unknown) => Promise<unknown> }).generateDeleteSecret?.bind(impl) ?? (async (_opts: unknown) => ({}));
export const listDeleteSecrets = (impl as { listDeleteSecrets?: () => Promise<unknown[]> }).listDeleteSecrets?.bind(impl) ?? (async () => []);
export const validateDeleteSecret = (impl as { validateDeleteSecret?: (s: string) => Promise<unknown> }).validateDeleteSecret?.bind(impl) ?? (async (_s: string) => null);
export const markSecretUsed = (impl as { markSecretUsed?: (s: string) => Promise<void> }).markSecretUsed?.bind(impl) ?? (async (_s: string) => {});
export const deleteDeleteSecret = (impl as { deleteDeleteSecret?: (s: string) => Promise<void> }).deleteDeleteSecret?.bind(impl) ?? (async (_s: string) => {});

// =============================================================================
// Re-export shared types/interfaces (identical in both backends)
// =============================================================================
export type {
  MissPatternInfo,
  LearningInsight,
  PreventionRule,
  PatternMemoryData,
  PatternMemoryEntry,
  PredictionHistoryEntry,
  DateRangeDeleteResult,
} from './db-service-sqlite';

// Expose which backend is active (for logging / UI diagnostics)
export const ACTIVE_DB_BACKEND: 'supabase' | 'sqlite' = useSupabase ? 'supabase' : 'sqlite';
