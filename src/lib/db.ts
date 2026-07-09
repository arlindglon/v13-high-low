import { PrismaClient } from '@prisma/client'
import { INSTANCE_ID, DB_URL, ensureSchema } from './instance'

// Make sure THIS instance's SQLite file has the Prisma schema before the
// client opens it. Runs `prisma db push` on first boot, idempotent after.
ensureSchema()

// Key the global singleton by INSTANCE_ID so that even within one process,
// different instance ids (rare, but possible if env changes) get their own
// PrismaClient pointed at their own DB file. This also survives Next.js
// dev hot-reloads without re-running ensureSchema.
const globalForPrisma = globalThis as unknown as {
  __prismaClients?: Record<string, PrismaClient>
}

if (!globalForPrisma.__prismaClients) {
  globalForPrisma.__prismaClients = {}
}

if (!globalForPrisma.__prismaClients[INSTANCE_ID]) {
  globalForPrisma.__prismaClients[INSTANCE_ID] = new PrismaClient({
    datasourceUrl: DB_URL,
    log: process.env.NODE_ENV === 'production' ? ['error'] : ['error'],
  })
}

export const db = globalForPrisma.__prismaClients[INSTANCE_ID]
