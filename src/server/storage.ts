// Automatic disk-space guard ("storage janitor").
//
// Everything Gaia Sentinel stores lives in ONE SQLite file: data/gaia-sentinel.db (plus -wal / -shm side files).
// Scans already skip saving quiet stars ("Store only interesting results", on by default), and the
// "Prune Quiet Stars & Compact DB" button cleans up by hand. This module adds the parts that make it safe
// to leave a scan running unattended:
//   1. every 10 minutes (and before each scan batch) it removes downloaded star data nothing uses any more,
//      and trims old checkpoints / benchmark runs / ML models, without the slow full VACUUM;
//   2. an overall size limit: above it, the weakest untouched results are dropped first;
//   3. a free-disk guard: if the drive is nearly full, scans pause instead of filling it;
//   4. the database file actually shrinks after deletes (incremental auto-vacuum).
// Never deleted automatically: anything you triaged, annotated or sent to Gemini, known-planet matches,
// and the benchmark calibration set.
//
// Settings (optional, in .env):
//   GAIA_MAX_DB_MB          overall size limit for the database, default 5120 (5 GB)
//   GAIA_MIN_FREE_DISK_MB   pause scans when the drive has less free space than this, default 2048 (2 GB)

import fs from 'fs';
import path from 'path';
import { db, getDatabaseFilePath } from './db.ts';

const MB = 1024 * 1024;

function envNumber(name: string, fallback: number, min: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  return Number.isFinite(n) && n >= min ? n : fallback;
}

export function getStorageLimits(): { maxDbBytes: number; minFreeDiskBytes: number } {
  return {
    maxDbBytes: envNumber('GAIA_MAX_DB_MB', 5120, 50) * MB,
    minFreeDiskBytes: envNumber('GAIA_MIN_FREE_DISK_MB', 2048, 0) * MB,
  };
}

// Data younger than this is never touched, so a star that is being analysed right now is safe.
const GRACE_MS = 30 * 60_000;

// How many housekeeping rows to keep (same numbers as the manual "Prune & Compact" button).
const KEEP_CHECKPOINTS_PER_JOB = 200;
const KEEP_BENCHMARK_RUNS = 10;
const KEEP_ML_MODELS = 8;

// Deletes happen in chunks so a big cleanup never freezes the server for long.
const DELETE_CHUNK = 500;

// A candidate is "protected" (never deleted automatically) if it is a real detection that you
// interacted with, a match to a known planet, or part of the benchmark calibration set.
const USER_TOUCHED_SQL = `(
  triage_status != 'unreviewed'
  OR TRIM(COALESCE(user_notes, '')) != ''
  OR gemini_json IS NOT NULL
)`;
const PROTECTED_SQL = `(${USER_TOUCHED_SQL} OR novelty_status = 'known_planet' OR job_id = 'benchmark-calibration')`;

export interface StorageReport {
  databasePath: string;
  dbFileBytes: number; // .db + -wal + -shm on disk
  usedBytes: number; // bytes actually holding data inside the file
  maxDbBytes: number;
  freeDiskBytes: number | null;
  minFreeDiskBytes: number;
  lastCleanupAt: string | null;
  lastCleanup: CleanupResult | null;
  blockedReason: string | null;
}

export interface CleanupResult {
  overLimitCandidatesDeleted: number;
  starsDeleted: number;
  nasaRowsDeleted: number;
  checkpointsDeleted: number;
  benchmarkRunsDeleted: number;
  mlModelsDeleted: number;
  bytesBefore: number;
  bytesAfter: number;
  tookMs: number;
}

let lastCleanupAt: string | null = null;
let lastCleanup: CleanupResult | null = null;
let cleanupInFlight: Promise<CleanupResult> | null = null;

function fileSize(p: string): number {
  try {
    return fs.statSync(p).size;
  } catch {
    return 0;
  }
}

export function getDbFileBytes(): number {
  const p = getDatabaseFilePath();
  return fileSize(p) + fileSize(`${p}-wal`) + fileSize(`${p}-shm`);
}

/** Bytes of real data in the database (free pages that SQLite will reuse are not counted). */
export function getDbUsedBytes(): number {
  const pageSize = Number((db.prepare('PRAGMA page_size').get() as { page_size: number }).page_size);
  const pageCount = Number((db.prepare('PRAGMA page_count').get() as { page_count: number }).page_count);
  const freePages = Number((db.prepare('PRAGMA freelist_count').get() as { freelist_count: number }).freelist_count);
  return Math.max(0, pageCount - freePages) * pageSize;
}

export function getFreeDiskBytes(): number | null {
  try {
    const s = fs.statfsSync(path.dirname(getDatabaseFilePath()));
    return Number(s.bavail) * Number(s.bsize);
  } catch {
    return null;
  }
}

const yieldToEventLoop = () => new Promise<void>((r) => setImmediate(r));

/** Delete candidates selected by `selectIdsSql` (must return a column `id`) in chunks. */
async function deleteCandidatesInChunks(selectIdsSql: string, params: Array<string | number>, maxRows = Infinity): Promise<number> {
  let deleted = 0;
  while (deleted < maxRows) {
    const take = Math.min(DELETE_CHUNK, maxRows - deleted);
    const ids = (db.prepare(`${selectIdsSql} LIMIT ?`).all(...params, take) as Array<{ id: number }>).map((r) => Number(r.id));
    if (ids.length === 0) break;
    const placeholders = ids.map(() => '?').join(',');
    db.prepare(`DELETE FROM candidates WHERE id IN (${placeholders})`).run(...ids);
    deleted += ids.length;
    await yieldToEventLoop();
  }
  return deleted;
}

/**
 * Delete downloaded star data that no remaining candidate or ML training sample needs.
 * Only rows older than `cutoffIso` are touched, so a star that is being analysed right now is safe.
 */
async function deleteOrphanStars(cutoffIso: string): Promise<number> {
  let deleted = 0;
  for (;;) {
    const ids = (
      db
        .prepare(
          `SELECT s.source_id AS id FROM gaia_stars s
           WHERE s.fetched_at < ?
             AND NOT EXISTS (SELECT 1 FROM candidates c WHERE c.source_id = s.source_id)
             AND NOT EXISTS (SELECT 1 FROM ml_training_samples m WHERE m.source_id = s.source_id)
           LIMIT ?`
        )
        .all(cutoffIso, DELETE_CHUNK) as Array<{ id: string }>
    ).map((r) => String(r.id));
    if (ids.length === 0) break;
    db.prepare(`DELETE FROM gaia_stars WHERE source_id IN (${ids.map(() => '?').join(',')})`).run(...ids);
    deleted += ids.length;
    await yieldToEventLoop();
  }
  return deleted;
}

function pruneHousekeeping(): { checkpoints: number; benchmarks: number; models: number; nasa: (cutoffIso: string) => number } {
  const checkpoints = Number(
    db
      .prepare(
        `DELETE FROM scan_checkpoints WHERE id IN (
           SELECT id FROM (
             SELECT id, ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY id DESC) AS rn FROM scan_checkpoints
           ) WHERE rn > ?
         )`
      )
      .run(KEEP_CHECKPOINTS_PER_JOB).changes
  );
  const benchmarks = Number(
    db
      .prepare(
        `DELETE FROM benchmark_runs WHERE id NOT IN (
           SELECT id FROM benchmark_runs ORDER BY created_at DESC LIMIT ?
         )`
      )
      .run(KEEP_BENCHMARK_RUNS).changes
  );
  const models = Number(
    db
      .prepare(
        `DELETE FROM ml_models WHERE active = 0 AND id NOT IN (
           SELECT id FROM ml_models ORDER BY id DESC LIMIT ?
         )`
      )
      .run(KEEP_ML_MODELS).changes
  );
  const nasa = (cutoffIso: string) =>
    Number(
      db
        .prepare(
          `DELETE FROM nasa_crossmatches
           WHERE checked_at < ?
             AND NOT EXISTS (SELECT 1 FROM candidates c WHERE c.source_id = nasa_crossmatches.source_id)`
        )
        .run(cutoffIso).changes
    );
  return { checkpoints, benchmarks, models, nasa };
}

/** Hand freed space back to the operating system so the file on disk actually shrinks. */
function releaseFreeSpace(): void {
  try {
    db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
    const mode = Number((db.prepare('PRAGMA auto_vacuum').get() as { auto_vacuum: number }).auto_vacuum);
    if (mode === 2) {
      db.exec('PRAGMA incremental_vacuum;');
      db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
    }
  } catch {
    // Busy or locked: freed pages are still reused by SQLite, the file just doesn't shrink yet.
  }
}

async function runCleanupNow(): Promise<CleanupResult> {
  const started = Date.now();
  const { maxDbBytes } = getStorageLimits();
  const bytesBefore = getDbFileBytes();
  const cutoffIso = new Date(Date.now() - GRACE_MS).toISOString();

  // 1. Over the size limit? Drop the weakest untouched detections until we're at 90% of the limit.
  //    Ordinary eclipsing binaries go first, then everything else from the lowest score up.
  //    Candidates you triaged, annotated or sent to Gemini, and known-planet matches, are never dropped.
  //    Small steps (50 at a time) so we stop close to the target instead of overshooting.
  let overLimitCandidatesDeleted = 0;
  let starsDeleted = 0;
  const target = maxDbBytes * 0.9;
  if (getDbUsedBytes() > maxDbBytes) {
    for (let guard = 0; guard < 100_000 && getDbUsedBytes() > target; guard++) {
      const removed = await deleteCandidatesInChunks(
        `SELECT id FROM candidates WHERE NOT ${PROTECTED_SQL} AND updated_at < ?
         ORDER BY CASE WHEN primary_class IN ('quiet_star', 'eclipsing_binary') THEN 0 ELSE 1 END, combined_score ASC`,
        [cutoffIso],
        50
      );
      starsDeleted += await deleteOrphanStars(cutoffIso);
      overLimitCandidatesDeleted += removed;
      if (removed === 0) break;
    }
  }

  // 2. Downloaded star data that no remaining candidate needs, plus small housekeeping tables.
  starsDeleted += await deleteOrphanStars(cutoffIso);
  const hk = pruneHousekeeping();
  const nasaRowsDeleted = hk.nasa(cutoffIso);

  releaseFreeSpace();

  const result: CleanupResult = {
    overLimitCandidatesDeleted,
    starsDeleted,
    nasaRowsDeleted,
    checkpointsDeleted: hk.checkpoints,
    benchmarkRunsDeleted: hk.benchmarks,
    mlModelsDeleted: hk.models,
    bytesBefore,
    bytesAfter: getDbFileBytes(),
    tookMs: Date.now() - started,
  };
  lastCleanup = result;
  lastCleanupAt = new Date().toISOString();

  if (overLimitCandidatesDeleted + starsDeleted > 0) {
    console.log(
      `[storage] cleanup: removed ${overLimitCandidatesDeleted} low-score results (size limit), ` +
        `${starsDeleted} cached light curves; database ${(bytesBefore / MB).toFixed(1)} MB -> ${(result.bytesAfter / MB).toFixed(1)} MB`
    );
  }
  return result;
}

/** Run a cleanup pass. Concurrent callers share the same pass. */
export function runStorageCleanup(): Promise<CleanupResult> {
  if (!cleanupInFlight) {
    cleanupInFlight = runCleanupNow().finally(() => {
      cleanupInFlight = null;
    });
  }
  return cleanupInFlight;
}

/** Returns a human-readable reason why scanning must stop, or null if there is room. */
export function getStorageBlockReason(): string | null {
  const { maxDbBytes, minFreeDiskBytes } = getStorageLimits();
  const free = getFreeDiskBytes();
  if (free !== null && free < minFreeDiskBytes) {
    return (
      `Paused to protect your drive: only ${(free / MB).toFixed(0)} MB free (minimum ${(minFreeDiskBytes / MB).toFixed(0)} MB, ` +
      `setting GAIA_MIN_FREE_DISK_MB). Free some space, then resume.`
    );
  }
  const used = getDbUsedBytes();
  if (used > maxDbBytes) {
    return (
      `Paused: the database is ${(used / MB).toFixed(0)} MB, above the ${(maxDbBytes / MB).toFixed(0)} MB limit (setting GAIA_MAX_DB_MB), ` +
      `and everything left is a detection you reviewed or a known-planet match. Raise the limit or delete candidates, then resume.`
    );
  }
  return null;
}

/**
 * Called by the scanner before each batch: if space is short, clean up first; if it is still short, return the
 * reason so the scan can pause instead of filling the drive.
 */
export async function ensureStorageHeadroom(): Promise<string | null> {
  if (getStorageBlockReason() === null) return null;
  await runStorageCleanup();
  return getStorageBlockReason();
}

export function getStorageReport(): StorageReport {
  const { maxDbBytes, minFreeDiskBytes } = getStorageLimits();
  return {
    databasePath: getDatabaseFilePath(),
    dbFileBytes: getDbFileBytes(),
    usedBytes: getDbUsedBytes(),
    maxDbBytes,
    freeDiskBytes: getFreeDiskBytes(),
    minFreeDiskBytes,
    lastCleanupAt,
    lastCleanup,
    blockedReason: getStorageBlockReason(),
  };
}

/**
 * One-time switch of older databases to "incremental auto-vacuum", which lets the file shrink after cleanup.
 * Needs a full VACUUM (rewrites the file once), so it only runs at startup and only with enough free disk.
 */
function enableIncrementalVacuum(): void {
  const mode = Number((db.prepare('PRAGMA auto_vacuum').get() as { auto_vacuum: number }).auto_vacuum);
  if (mode === 2) return;
  const size = getDbFileBytes();
  const free = getFreeDiskBytes();
  if (free !== null && free < size * 2 + 256 * MB) {
    console.warn('[storage] Not enough free disk to compact the database right now; will retry on next start.');
    return;
  }
  const started = Date.now();
  if (size > 50 * MB) {
    console.log(`[storage] One-time database compaction (${(size / MB).toFixed(0)} MB), this can take a minute...`);
  }
  try {
    db.exec('PRAGMA auto_vacuum = INCREMENTAL;');
    db.exec('VACUUM;');
    db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
    if (size > 50 * MB) {
      console.log(`[storage] Compaction done in ${((Date.now() - started) / 1000).toFixed(1)} s: now ${(getDbFileBytes() / MB).toFixed(0)} MB.`);
    }
  } catch (err) {
    console.warn('[storage] Database compaction skipped:', err instanceof Error ? err.message : err);
  }
}

let timer: NodeJS.Timeout | null = null;

/** Start the janitor: clean once now, compact if needed, then clean every `intervalMinutes`. */
export async function startStorageJanitor(intervalMinutes = 10): Promise<void> {
  // Keep the -wal side file from growing without bound between checkpoints.
  db.exec('PRAGMA journal_size_limit = 67108864;');
  await runStorageCleanup().catch((err) => console.warn('[storage] cleanup failed:', err));
  enableIncrementalVacuum();
  const { maxDbBytes, minFreeDiskBytes } = getStorageLimits();
  console.log(
    `[storage] Database ${(getDbFileBytes() / MB).toFixed(1)} MB, limit ${(maxDbBytes / MB).toFixed(0)} MB; scans pause below ${(minFreeDiskBytes / MB).toFixed(0)} MB free disk.`
  );
  if (timer) clearInterval(timer);
  timer = setInterval(() => {
    runStorageCleanup().catch((err) => console.warn('[storage] cleanup failed:', err));
  }, intervalMinutes * 60_000);
  timer.unref();
}
