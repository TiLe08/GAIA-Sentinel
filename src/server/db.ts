import { DatabaseSync, type SQLInputValue } from 'node:sqlite';
import fs from 'fs';
import path from 'path';
import type {
  AnomalyClass,
  BenchmarkRunRecord,
  CandidateDetail,
  CandidateSummary,
  DatabaseDiskStats,
  DspAnalysisResult,
  GaiaStarRecord,
  GeminiDossier,
  MlModelMetrics,
  MlModelRecord,
  MlPoolSummary,
  MlTrainingSampleRecord,
  MultipleSystemAnalysis,
  NasaExoplanetMatch,
  ScanConfig,
  ScanJobRecord,
  StolasEngine,
  StolasMessage,
  StolasThreadDetail,
  StolasThreadSummary,
  TriageStatus,
} from '../shared/types.ts';
import { computeDiscoveryConfidence, deriveSpectralType, PC_TO_LY } from '../shared/astro.ts';

const DATA_DIR = path.resolve(process.cwd(), 'data');
const DB_PATH = path.resolve(DATA_DIR, 'gaia-sentinel.db');

// Ensure resolved database path stays strictly inside DATA_DIR
if (!DB_PATH.startsWith(DATA_DIR + path.sep)) {
  throw new Error('Resolved SQLite database path escapes confined data directory.');
}

fs.mkdirSync(DATA_DIR, { recursive: true });

// Uses Node's built-in node:sqlite (zero native C++ compilation — compatible with Node 22.13+ through 26+ on Windows)
export const db = new DatabaseSync(DB_PATH);
db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA foreign_keys = ON;
  PRAGMA busy_timeout = 5000;
`);

db.exec(`
  CREATE TABLE IF NOT EXISTS scan_jobs (
    id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'idle',
    last_source_id TEXT NOT NULL DEFAULT '0',
    batch_index INTEGER NOT NULL DEFAULT 0,
    processed_count INTEGER NOT NULL DEFAULT 0,
    anomalies_found INTEGER NOT NULL DEFAULT 0,
    known_matches INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS scan_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    batch_index INTEGER NOT NULL,
    last_source_id TEXT NOT NULL,
    stars_in_batch INTEGER NOT NULL,
    anomalies_in_batch INTEGER NOT NULL,
    error_message TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES scan_jobs(id) ON DELETE CASCADE
  );

  CREATE TABLE IF NOT EXISTS gaia_stars (
    source_id TEXT PRIMARY KEY,
    release TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS nasa_crossmatches (
    source_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    checked_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    release TEXT NOT NULL,
    primary_class TEXT NOT NULL,
    detected_categories_json TEXT NOT NULL DEFAULT '[]',
    multiplicity_order INTEGER NOT NULL DEFAULT 1,
    multiplicity_label TEXT NOT NULL DEFAULT 'Single',
    novelty_status TEXT NOT NULL,
    triage_status TEXT NOT NULL DEFAULT 'unreviewed',
    dsp_score REAL NOT NULL,
    ml_score REAL,
    combined_score REAL NOT NULL,
    bls_snr REAL NOT NULL DEFAULT 0,
    orbital_period_days REAL,
    transit_depth_ppm REAL,
    planet_radius_earth REAL,
    companion_min_mass_solar REAL,
    phot_g_mean_mag REAL,
    teff_k REAL,
    distance_pc REAL,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    summary_hypothesis TEXT NOT NULL,
    nasa_planet_name TEXT,
    nasa_discovery_method TEXT,
    dsp_json TEXT NOT NULL,
    nasa_json TEXT NOT NULL,
    gemini_json TEXT,
    user_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_id, job_id)
  );

  CREATE INDEX IF NOT EXISTS idx_candidates_score ON candidates(combined_score DESC);
  CREATE INDEX IF NOT EXISTS idx_candidates_class ON candidates(primary_class);
  CREATE INDEX IF NOT EXISTS idx_candidates_novelty ON candidates(novelty_status);

  CREATE TABLE IF NOT EXISTS ml_training_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    sub_category TEXT NOT NULL,
    provenance TEXT NOT NULL,
    features_json TEXT NOT NULL,
    created_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS ml_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    epochs INTEGER NOT NULL,
    learning_rate REAL NOT NULL,
    weights_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS benchmark_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    total_targets INTEGER NOT NULL,
    passed_count INTEGER NOT NULL,
    recovery_rate_percent REAL NOT NULL,
    results_json TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS stolas_threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    candidate_id INTEGER,
    source_id TEXT,
    engine TEXT NOT NULL DEFAULT 'gemini',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS stolas_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    model_used TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (thread_id) REFERENCES stolas_threads(id) ON DELETE CASCADE
  );

  CREATE INDEX IF NOT EXISTS idx_stolas_messages_thread ON stolas_messages(thread_id, id ASC);
  CREATE INDEX IF NOT EXISTS idx_stolas_threads_updated ON stolas_threads(updated_at DESC);
`);

// Idempotent schema migration for pre-existing local SQLite databases
const migrationColumns = [
  `ALTER TABLE candidates ADD COLUMN detected_categories_json TEXT NOT NULL DEFAULT '[]'`,
  `ALTER TABLE candidates ADD COLUMN multiplicity_order INTEGER NOT NULL DEFAULT 1`,
  `ALTER TABLE candidates ADD COLUMN multiplicity_label TEXT NOT NULL DEFAULT 'Single'`,
  `ALTER TABLE candidates ADD COLUMN detection_count INTEGER NOT NULL DEFAULT 1`,
  `ALTER TABLE candidates ADD COLUMN detected_job_ids_json TEXT NOT NULL DEFAULT '[]'`,
];
for (const sql of migrationColumns) {
  try {
    db.exec(sql);
  } catch {
    // Column already exists
  }
}
try {
  db.exec(`CREATE INDEX IF NOT EXISTS idx_candidates_multiplicity ON candidates(multiplicity_order DESC)`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_candidates_source_id ON candidates(source_id)`);
} catch {
  // Ignore if index already exists
}

// One-time idempotent deduplication of candidates by source_id across all jobs
// Keeps the richest canonical row, preserves watchlist/notes/Gemini dossier, and tracks detection_count & job IDs
try {
  const dupGroups = db
    .prepare(`SELECT source_id FROM candidates GROUP BY source_id HAVING COUNT(*) > 1`)
    .all() as Array<{ source_id: string }>;

  for (const grp of dupGroups) {
    const rows = db
      .prepare(`SELECT * FROM candidates WHERE source_id = ? ORDER BY updated_at DESC, id DESC`)
      .all(grp.source_id) as Record<string, unknown>[];
    if (rows.length <= 1) continue;

    // Pick canonical row: prefer watchlist, then has gemini_json, then highest combined_score, then newest
    const ranked = [...rows].sort((a, b) => {
      const aWatch = a.triage_status === 'watchlist' ? 1 : 0;
      const bWatch = b.triage_status === 'watchlist' ? 1 : 0;
      if (aWatch !== bWatch) return bWatch - aWatch;
      const aGem = a.gemini_json ? 1 : 0;
      const bGem = b.gemini_json ? 1 : 0;
      if (aGem !== bGem) return bGem - aGem;
      return Number(b.combined_score ?? 0) - Number(a.combined_score ?? 0);
    });
    const keeper = ranked[0];
    const jobIdSet = new Set<string>();
    let bestTriage = String(keeper.triage_status ?? 'unreviewed');
    let mergedNotes = String(keeper.user_notes ?? '').trim();
    let bestGemini = keeper.gemini_json ? String(keeper.gemini_json) : null;
    let totalDetections = 0;

    for (const r of rows) {
      if (r.job_id) jobIdSet.add(String(r.job_id));
      try {
        const parsedIds = JSON.parse(String(r.detected_job_ids_json ?? '[]'));
        if (Array.isArray(parsedIds)) {
          for (const jid of parsedIds) {
            if (typeof jid === 'string' && jid.trim()) jobIdSet.add(jid.trim());
          }
        }
      } catch {
        // ignore
      }
      totalDetections += Math.max(1, Number(r.detection_count ?? 1));
      if (bestTriage === 'unreviewed' && String(r.triage_status) !== 'unreviewed') {
        bestTriage = String(r.triage_status);
      }
      const note = String(r.user_notes ?? '').trim();
      if (note && !mergedNotes.includes(note)) {
        mergedNotes = mergedNotes ? `${mergedNotes}\n${note}` : note;
      }
      if (!bestGemini && r.gemini_json) {
        bestGemini = String(r.gemini_json);
      }
    }

    const jobIds = Array.from(jobIdSet);
    const finalCount = Math.max(jobIds.length, totalDetections, rows.length);
    const deleteIds = rows.filter((r) => Number(r.id) !== Number(keeper.id)).map((r) => Number(r.id));
    for (const did of deleteIds) {
      db.prepare(`DELETE FROM candidates WHERE id = ?`).run(did);
    }
    db.prepare(
      `UPDATE candidates SET triage_status = ?, user_notes = ?, gemini_json = ?, detection_count = ?, detected_job_ids_json = ? WHERE id = ?`
    ).run(bestTriage, mergedNotes, bestGemini, finalCount, JSON.stringify(jobIds), Number(keeper.id));
  }

  // Ensure single rows have their own job_id in detected_job_ids_json
  db.exec(`
    UPDATE candidates
    SET detected_job_ids_json = json_array(job_id)
    WHERE detected_job_ids_json = '[]' OR detected_job_ids_json IS NULL;
  `);
} catch {
  // Ignore deduplication errors on locked or fresh DB
}

// One-time idempotent reclassification of legacy candidates flagged as planets above the IAU 13 M_Jup (0.0124 M_sun) limit
try {
  const misclassified = db
    .prepare(
      `SELECT id, primary_class, detected_categories_json, multiplicity_order, companion_min_mass_solar, orbital_period_days
       FROM candidates
       WHERE primary_class = 'rv_astrometric_planet'
         AND companion_min_mass_solar IS NOT NULL
         AND companion_min_mass_solar >= 0.0124`
    )
    .all() as Array<{
    id: number;
    primary_class: string;
    detected_categories_json: string;
    multiplicity_order: number;
    companion_min_mass_solar: number;
    orbital_period_days: number | null;
  }>;

  for (const row of misclassified) {
    const m2 = Number(row.companion_min_mass_solar);
    const mJup = m2 * 1047.56;
    const pText = row.orbital_period_days ? `P = ${Number(row.orbital_period_days).toFixed(1)} d, ` : '';
    let cats: string[] = [];
    try {
      const parsed = JSON.parse(row.detected_categories_json || '[]');
      if (Array.isArray(parsed)) cats = parsed.map(String);
    } catch {
      cats = [];
    }
    cats = cats.filter((c) => c !== 'rv_astrometric_planet');

    if (m2 < 0.0764) {
      if (!cats.includes('brown_dwarf')) cats.unshift('brown_dwarf');
      const summary = `Brown dwarf companion candidate (${pText}M2 ~ ${mJup.toFixed(1)} M_Jup / ${m2.toFixed(4)} M_sun, 13–80 M_Jup deuterium-burning regime).`;
      db.prepare(
        `UPDATE candidates SET primary_class = 'brown_dwarf', detected_categories_json = ?, summary_hypothesis = ? WHERE id = ?`
      ).run(JSON.stringify(cats), summary, row.id);
    } else {
      const nextClass = Number(row.multiplicity_order ?? 1) >= 3 ? 'multiple_system' : 'eclipsing_binary';
      if (!cats.includes(nextClass)) cats.unshift(nextClass);
      const summary = `Low-mass M-dwarf stellar binary (${pText}M2 ~ ${mJup.toFixed(1)} M_Jup / ${m2.toFixed(3)} M_sun, above the 80 M_Jup brown-dwarf limit).`;
      db.prepare(
        `UPDATE candidates SET primary_class = ?, detected_categories_json = ?, summary_hypothesis = ? WHERE id = ?`
      ).run(nextClass, JSON.stringify(cats), summary, row.id);
    }
  }
} catch {
  // Ignore migration errors on locked or fresh DB
}

export function getDatabaseFilePath(): string {
  return DB_PATH;
}

export function multiplicityLabelFromOrder(order: number): string {
  if (order >= 8) return order === 8 ? 'Octuple' : `${order}-tuple (Octuple+)`;
  const labels = ['', 'Single', 'Binary', 'Triple', 'Quadruple', 'Quintuple', 'Sextuple', 'Septuple'];
  return labels[Math.max(1, Math.min(7, order))] ?? 'Single';
}

// --- Scan Jobs & Checkpoints ---

const insertJobStmt = db.prepare(`
  INSERT INTO scan_jobs (
    id, config_json, status, last_source_id, batch_index,
    processed_count, anomalies_found, known_matches, failed_count,
    last_error, created_at, updated_at
  ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
`);

const getJobStmt = db.prepare(`SELECT * FROM scan_jobs WHERE id = ?`);
const listJobsStmt = db.prepare(`SELECT * FROM scan_jobs ORDER BY updated_at DESC LIMIT 30`);

const updateJobProgressStmt = db.prepare(`
  UPDATE scan_jobs
  SET status = ?, last_source_id = ?, batch_index = ?,
      processed_count = ?, anomalies_found = ?, known_matches = ?,
      failed_count = ?, last_error = ?, updated_at = ?
  WHERE id = ?
`);

const insertCheckpointStmt = db.prepare(`
  INSERT INTO scan_checkpoints (
    job_id, batch_index, last_source_id, stars_in_batch, anomalies_in_batch, error_message, created_at
  ) VALUES (?, ?, ?, ?, ?, ?, ?)
`);

const listCheckpointsStmt = db.prepare(`
  SELECT * FROM scan_checkpoints WHERE job_id = ? ORDER BY id DESC LIMIT 40
`);

function mapJobRow(row: Record<string, unknown>): ScanJobRecord {
  const parsedConfig = JSON.parse(String(row.config_json)) as ScanConfig;
  if (parsedConfig.channels && parsedConfig.channels.multipleSystems === undefined) {
    parsedConfig.channels.multipleSystems = true;
  }
  if (parsedConfig.storeOnlyInteresting === undefined) {
    parsedConfig.storeOnlyInteresting = true;
  }
  return {
    id: String(row.id),
    config: parsedConfig,
    status: String(row.status) as ScanJobRecord['status'],
    lastSourceId: String(row.last_source_id),
    batchIndex: Number(row.batch_index),
    processedCount: Number(row.processed_count),
    anomaliesFound: Number(row.anomalies_found),
    knownMatches: Number(row.known_matches),
    failedCount: Number(row.failed_count),
    lastError: row.last_error ? String(row.last_error) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

export function getLatestCursorForCohort(
  release: string,
  cohort: string
): { lastSourceId: string; totalJobs: number; scannedStars: number } {
  const rows = db
    .prepare(`SELECT config_json, last_source_id, processed_count FROM scan_jobs`)
    .all() as Array<{ config_json: string; last_source_id: string; processed_count: number }>;

  let maxId = 0n;
  let totalJobs = 0;
  let scannedStars = 0;

  for (const row of rows) {
    try {
      const cfg = JSON.parse(row.config_json) as Partial<ScanConfig>;
      if (cfg.release === release && cfg.cohort === cohort) {
        totalJobs++;
        scannedStars += Number(row.processed_count ?? 0);
        const sid = String(row.last_source_id ?? '0').trim();
        if (/^\d{1,20}$/.test(sid)) {
          const val = BigInt(sid);
          if (val > maxId) maxId = val;
        }
      }
    } catch {
      continue;
    }
  }

  return {
    lastSourceId: maxId.toString(),
    totalJobs,
    scannedStars,
  };
}

export function createScanJob(id: string, config: ScanConfig, initialSourceId = '0'): ScanJobRecord {
  const now = new Date().toISOString();
  const safeCursor = /^\d{1,20}$/.test(initialSourceId.trim()) ? initialSourceId.trim() : '0';
  insertJobStmt.run(id, JSON.stringify(config), 'idle', safeCursor, 0, 0, 0, 0, 0, null, now, now);
  return getScanJob(id)!;
}

export function getScanJob(id: string): ScanJobRecord | null {
  const row = getJobStmt.get(id) as Record<string, unknown> | undefined;
  return row ? mapJobRow(row) : null;
}

export function listScanJobs(): ScanJobRecord[] {
  const rows = listJobsStmt.all() as Record<string, unknown>[];
  return rows.map(mapJobRow);
}

export function saveScanJobState(job: ScanJobRecord): void {
  updateJobProgressStmt.run(
    job.status,
    job.lastSourceId,
    job.batchIndex,
    job.processedCount,
    job.anomaliesFound,
    job.knownMatches,
    job.failedCount,
    job.lastError,
    new Date().toISOString(),
    job.id
  );
}

export function deleteScanJob(id: string): boolean {
  // Foreign key ON DELETE CASCADE removes associated scan_checkpoints automatically,
  // while candidates remain preserved in Curated Discoveries.
  const res = db.prepare(`DELETE FROM scan_jobs WHERE id = ?`).run(id);
  return Number(res.changes ?? 0) > 0;
}

export function deleteInactiveScanJobs(): number {
  const res = db.prepare(`DELETE FROM scan_jobs WHERE status != 'running'`).run();
  return Number(res.changes ?? 0);
}

export function recordBatchCheckpoint(params: {
  jobId: string;
  batchIndex: number;
  lastSourceId: string;
  starsInBatch: number;
  anomaliesInBatch: number;
  errorMessage?: string | null;
}): void {
  insertCheckpointStmt.run(
    params.jobId,
    params.batchIndex,
    params.lastSourceId,
    params.starsInBatch,
    params.anomaliesInBatch,
    params.errorMessage ?? null,
    new Date().toISOString()
  );
  // Keep at most the latest 50 checkpoints per scan job so overnight runs never bloat SQLite
  db.prepare(`
    DELETE FROM scan_checkpoints
    WHERE job_id = ?
      AND id NOT IN (
        SELECT id FROM scan_checkpoints WHERE job_id = ? ORDER BY id DESC LIMIT 50
      )
  `).run(params.jobId, params.jobId);
}

export function listJobCheckpoints(jobId: string): Array<{
  id: number;
  jobId: string;
  batchIndex: number;
  lastSourceId: string;
  starsInBatch: number;
  anomaliesInBatch: number;
  errorMessage: string | null;
  createdAt: string;
}> {
  const rows = listCheckpointsStmt.all(jobId) as Record<string, unknown>[];
  return rows.map((r) => ({
    id: Number(r.id),
    jobId: String(r.job_id),
    batchIndex: Number(r.batch_index),
    lastSourceId: String(r.last_source_id),
    starsInBatch: Number(r.stars_in_batch),
    anomaliesInBatch: Number(r.anomalies_in_batch),
    errorMessage: r.error_message ? String(r.error_message) : null,
    createdAt: String(r.created_at),
  }));
}

// --- Cached Gaia Stars & NASA Cross-Matches ---

const upsertStarStmt = db.prepare(`
  INSERT INTO gaia_stars (source_id, release, payload_json, fetched_at)
  VALUES (?, ?, ?, ?)
  ON CONFLICT(source_id) DO UPDATE SET
    release = excluded.release,
    payload_json = excluded.payload_json,
    fetched_at = excluded.fetched_at
`);

const getStarStmt = db.prepare(`SELECT * FROM gaia_stars WHERE source_id = ?`);

export function saveCachedStar(star: GaiaStarRecord): void {
  upsertStarStmt.run(star.sourceId, star.release, JSON.stringify(star), star.fetchedAt);
}

export function getCachedStar(sourceId: string): GaiaStarRecord | null {
  const row = getStarStmt.get(sourceId) as Record<string, unknown> | undefined;
  if (!row) return null;
  const parsed = JSON.parse(String(row.payload_json)) as GaiaStarRecord;
  return { ...parsed, dataSource: 'esa_cached' };
}

const upsertNasaStmt = db.prepare(`
  INSERT INTO nasa_crossmatches (source_id, payload_json, checked_at)
  VALUES (?, ?, ?)
  ON CONFLICT(source_id) DO UPDATE SET
    payload_json = excluded.payload_json,
    checked_at = excluded.checked_at
`);

const getNasaStmt = db.prepare(`SELECT * FROM nasa_crossmatches WHERE source_id = ?`);

export function saveCachedNasaMatch(sourceId: string, match: NasaExoplanetMatch): void {
  upsertNasaStmt.run(sourceId, JSON.stringify(match), match.checkedAt);
}

export function getCachedNasaMatch(sourceId: string): NasaExoplanetMatch | null {
  const row = getNasaStmt.get(sourceId) as Record<string, unknown> | undefined;
  if (!row) return null;
  return JSON.parse(String(row.payload_json)) as NasaExoplanetMatch;
}

// --- Candidates ---

const insertCandidateStmt = db.prepare(`
  INSERT INTO candidates (
    source_id, job_id, release, primary_class, detected_categories_json,
    multiplicity_order, multiplicity_label, novelty_status, triage_status,
    dsp_score, ml_score, combined_score, bls_snr, orbital_period_days,
    transit_depth_ppm, planet_radius_earth, companion_min_mass_solar,
    phot_g_mean_mag, teff_k, distance_pc, ra, dec, summary_hypothesis,
    nasa_planet_name, nasa_discovery_method, dsp_json, nasa_json,
    gemini_json, user_notes, detection_count, detected_job_ids_json,
    created_at, updated_at
  ) VALUES (
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?
  )
`);

const updateCanonicalCandidateStmt = db.prepare(`
  UPDATE candidates SET
    job_id = ?,
    release = ?,
    primary_class = ?,
    detected_categories_json = ?,
    multiplicity_order = ?,
    multiplicity_label = ?,
    novelty_status = ?,
    dsp_score = ?,
    ml_score = ?,
    combined_score = ?,
    bls_snr = ?,
    orbital_period_days = ?,
    transit_depth_ppm = ?,
    planet_radius_earth = ?,
    companion_min_mass_solar = ?,
    phot_g_mean_mag = ?,
    teff_k = ?,
    distance_pc = ?,
    ra = ?,
    dec = ?,
    summary_hypothesis = ?,
    nasa_planet_name = ?,
    nasa_discovery_method = ?,
    dsp_json = ?,
    nasa_json = ?,
    detection_count = ?,
    detected_job_ids_json = ?,
    updated_at = ?
  WHERE id = ?
`);

const getCandidateBySourceIdStmt = db.prepare(
  `SELECT id, job_id, detection_count, detected_job_ids_json FROM candidates WHERE source_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1`
);
const getCandidateByIdStmt = db.prepare(`SELECT * FROM candidates WHERE id = ?`);

function parseDetectedCategories(raw: unknown, fallbackPrimary: AnomalyClass): AnomalyClass[] {
  try {
    const parsed = JSON.parse(String(raw ?? '[]'));
    if (Array.isArray(parsed) && parsed.length > 0) {
      return parsed.map((x) => String(x) as AnomalyClass);
    }
  } catch {
    // Fallback below
  }
  return fallbackPrimary === 'quiet_star' ? [] : [fallbackPrimary];
}

function mapCandidateSummary(
  row: Record<string, unknown>,
  optionalStar?: GaiaStarRecord | null
): CandidateSummary {
  const primaryClass = String(row.primary_class) as AnomalyClass;
  const noveltyStatus = String(row.novelty_status) as CandidateSummary['noveltyStatus'];
  const multiplicityOrder = Math.max(1, Number(row.multiplicity_order ?? 1));
  const multiplicityLabel =
    row.multiplicity_label && String(row.multiplicity_label).length > 0
      ? String(row.multiplicity_label)
      : multiplicityLabelFromOrder(multiplicityOrder);

  const dspScore = Number(row.dsp_score);
  const mlScore = row.ml_score !== null && row.ml_score !== undefined ? Number(row.ml_score) : null;
  const blsSnr = Number(row.bls_snr ?? 0);
  const teffK = row.teff_k !== null && row.teff_k !== undefined ? Number(row.teff_k) : null;
  const distancePc =
    row.distance_pc !== null && row.distance_pc !== undefined ? Number(row.distance_pc) : null;
  const distanceLy =
    distancePc !== null && Number.isFinite(distancePc) && distancePc > 0
      ? Number((distancePc * PC_TO_LY).toFixed(1))
      : null;

  let binaryVetting: DspAnalysisResult['binaryVetting'] | null = null;
  let planetCount = 0;
  let detectionMethod: string = 'none';
  const detectionMethodsSet = new Set<string>();
  try {
    if (row.dsp_json) {
      const parsedDsp = JSON.parse(String(row.dsp_json)) as Partial<DspAnalysisResult>;
      binaryVetting = parsedDsp.binaryVetting ?? null;
      const peMethod = parsedDsp.physicalEstimates?.method;
      if (peMethod && peMethod !== 'none') {
        detectionMethod = peMethod;
        detectionMethodsSet.add(peMethod);
      }
      if (Array.isArray(parsedDsp.detectedBodies)) {
        planetCount = parsedDsp.detectedBodies.filter((b) => b.bodyType !== 'dust_clump').length;
        for (const b of parsedDsp.detectedBodies) {
          if (b.mechanism) detectionMethodsSet.add(b.mechanism);
          if (Array.isArray(b.corroboratingMechanisms)) {
            for (const cm of b.corroboratingMechanisms) detectionMethodsSet.add(cm);
          }
        }
        const firstOrbiting = parsedDsp.detectedBodies.find((b) => b.bodyType !== 'dust_clump');
        if (firstOrbiting?.mechanism) {
          detectionMethod = firstOrbiting.mechanism;
        } else if (parsedDsp.detectedBodies[0]?.mechanism && detectionMethod === 'none') {
          detectionMethod = parsedDsp.detectedBodies[0].mechanism;
        }
      } else if (
        primaryClass === 'transit_planet' ||
        primaryClass === 'rv_astrometric_planet' ||
        primaryClass === 'brown_dwarf' ||
        primaryClass === 'compact_binary'
      ) {
        planetCount = 1;
      }
      if (detectionMethod === 'none') {
        if (primaryClass === 'multiple_system') {
          detectionMethod = 'comoving_astrometry';
          detectionMethodsSet.add('comoving_astrometry');
        } else if (primaryClass === 'dust_dipper') {
          detectionMethod = 'aperiodic_dip';
          detectionMethodsSet.add('aperiodic_dip');
        } else if (primaryClass === 'spectral_anomaly') {
          detectionMethod = 'spectral';
          detectionMethodsSet.add('spectral');
        }
      }
    }
  } catch {
    binaryVetting = null;
  }

  // Extract official Gaia DR3/DR4 catalog flags from either optionalStar or the joined gaia_stars JSON columns
  const relLabel = String(row.release) === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';
  const starNssType =
    optionalStar?.nssOrbit?.nssSolutionType ??
    (typeof row.star_nss_type === 'string' && row.star_nss_type.trim() ? row.star_nss_type.trim() : null);
  const starDr4Exo =
    optionalStar?.dr4ExoplanetProba ??
    (row.star_dr4_exo !== null && row.star_dr4_exo !== undefined ? Number(row.star_dr4_exo) : null);
  const starDr4LowMass =
    optionalStar?.dr4LowMassProba ??
    (row.star_dr4_lowmass !== null && row.star_dr4_lowmass !== undefined ? Number(row.star_dr4_lowmass) : null);
  const starGaiaTransitP =
    optionalStar?.gaiaTransitHint?.transitPeriodDays ??
    (row.star_gaia_transit_p !== null && row.star_gaia_transit_p !== undefined
      ? Number(row.star_gaia_transit_p)
      : null);

  if (starNssType && (detectionMethod === 'rv_nss_orbit' || detectionMethod === 'astrometric_nss')) {
    detectionMethod = `${detectionMethod}:${starNssType}`;
  }

  const gaiaFlags: string[] = [];
  if (starNssType) gaiaFlags.push(`${relLabel} NSS (${starNssType})`);
  if (starDr4Exo !== null && starDr4Exo >= 0.4) {
    gaiaFlags.push(`Gaia DR4 Exoplanet Flag (${Math.round(starDr4Exo * 100)}%)`);
  }
  if (starDr4LowMass !== null && starDr4LowMass >= 0.4) {
    gaiaFlags.push(`Gaia DR4 Low-Mass Flag (${Math.round(starDr4LowMass * 100)}%)`);
  }
  if (starGaiaTransitP !== null && starGaiaTransitP > 0) {
    gaiaFlags.push(`${relLabel} vari_planetary_transit`);
  }

  let catalogHits: NasaExoplanetMatch['catalogHits'] = [];
  let designations: string[] = [];
  try {
    if (row.nasa_json) {
      const parsedNasa = JSON.parse(String(row.nasa_json)) as Partial<NasaExoplanetMatch>;
      if (Array.isArray(parsedNasa.catalogHits)) {
        catalogHits = [...parsedNasa.catalogHits];
      }
      if (Array.isArray(parsedNasa.designations)) {
        designations = parsedNasa.designations.filter((d): d is string => typeof d === 'string' && d.trim().length > 0);
      }
    }
  } catch {
    catalogHits = [];
    designations = [];
  }

  // Ensure Gaia catalog flags are visible even on legacy cached DB rows & correct stale 'novel' novelty
  const nssCatalogName = String(row.release) === 'gaiadr4' ? 'Gaia DR4 NSS' : 'Gaia DR3 NSS';
  if (starNssType && !catalogHits.some((h) => h.catalog === 'Gaia DR4 NSS' || h.catalog === 'Gaia DR3 NSS')) {
    catalogHits.push({
      catalog: nssCatalogName,
      identifier: starNssType,
      objectType:
        primaryClass === 'brown_dwarf'
          ? `${relLabel} NSS Substellar / Low-Mass Flag`
          : `${relLabel} Published NSS Orbit`,
      category: primaryClass === 'brown_dwarf' ? 'brown_dwarf' : 'planet_candidate',
      disposition: 'GAIA_NSS_PUBLISHED',
      details: row.orbital_period_days ? `P=${Number(row.orbital_period_days).toFixed(3)} d` : null,
      separationArcsec: 0,
    });
  }
  if (starGaiaTransitP !== null && starGaiaTransitP > 0 && !catalogHits.some((h) => h.catalog === 'Gaia Transit')) {
    catalogHits.push({
      catalog: 'Gaia Transit',
      identifier: `vari_planetary_transit (${starGaiaTransitP.toFixed(2)} d)`,
      objectType: `${relLabel} Published Planetary Transit Flag`,
      category: 'planet_candidate',
      disposition: 'GAIA_TRANSIT_FLAGGED',
      details: null,
      separationArcsec: 0,
    });
  }

  let effectiveNoveltyStatus = noveltyStatus;
  if (effectiveNoveltyStatus === 'novel') {
    const gaiaFlaggedNss =
      Boolean(starNssType) || (starDr4Exo !== null && starDr4Exo >= 0.4) || (starDr4LowMass !== null && starDr4LowMass >= 0.4);
    const gaiaFlaggedTransit = starGaiaTransitP !== null && starGaiaTransitP > 0;
    if (
      (gaiaFlaggedNss &&
        (primaryClass === 'brown_dwarf' ||
          primaryClass === 'rv_astrometric_planet' ||
          primaryClass === 'compact_binary')) ||
      (gaiaFlaggedTransit && primaryClass === 'transit_planet')
    ) {
      effectiveNoveltyStatus = 'known_candidate';
    }
  }

  let detectedJobIds: string[] = [];
  try {
    const parsedIds = JSON.parse(String(row.detected_job_ids_json ?? '[]'));
    if (Array.isArray(parsedIds)) {
      detectedJobIds = parsedIds.map(String).filter(Boolean);
    }
  } catch {
    detectedJobIds = row.job_id ? [String(row.job_id)] : [];
  }
  if (detectedJobIds.length === 0 && row.job_id) {
    detectedJobIds = [String(row.job_id)];
  }
  const detectionCount = Math.max(1, Number(row.detection_count ?? detectedJobIds.length));

  const conf = computeDiscoveryConfidence({
    primaryClass,
    noveltyStatus: effectiveNoveltyStatus,
    dspScore,
    mlScore,
    blsSnr,
    multiplicityOrder,
    nasaMatched: effectiveNoveltyStatus === 'known_planet' || Boolean(row.nasa_planet_name),
    binaryVetting,
    star: optionalStar ?? null,
  });

  return {
    id: Number(row.id),
    sourceId: String(row.source_id),
    jobId: String(row.job_id),
    release: String(row.release) as CandidateSummary['release'],
    primaryClass,
    detectedCategories: parseDetectedCategories(row.detected_categories_json, primaryClass),
    multiplicityOrder,
    multiplicityLabel,
    planetCount,
    detectionMethod,
    detectionMethods: Array.from(detectionMethodsSet),
    gaiaFlags,
    noveltyStatus: effectiveNoveltyStatus,
    triageStatus: String(row.triage_status) as TriageStatus,
    dspScore,
    mlScore,
    combinedScore: Number(row.combined_score),
    confidencePercent: conf.confidencePercent,
    confidenceTier: conf.confidenceTier,
    confidenceBasis: conf.confidenceBasis,
    spectralType: deriveSpectralType(
      teffK,
      optionalStar?.logg ?? (row.star_logg !== null && row.star_logg !== undefined ? Number(row.star_logg) : null),
      optionalStar?.bpRp ?? (row.star_bp_rp !== null && row.star_bp_rp !== undefined ? Number(row.star_bp_rp) : null)
    ),
    blsSnr,
    orbitalPeriodDays: row.orbital_period_days !== null && row.orbital_period_days !== undefined ? Number(row.orbital_period_days) : null,
    transitDepthPpm: row.transit_depth_ppm !== null && row.transit_depth_ppm !== undefined ? Number(row.transit_depth_ppm) : null,
    planetRadiusEarth: row.planet_radius_earth !== null && row.planet_radius_earth !== undefined ? Number(row.planet_radius_earth) : null,
    companionMinMassSolar:
      row.companion_min_mass_solar !== null && row.companion_min_mass_solar !== undefined
        ? Number(row.companion_min_mass_solar)
        : null,
    photGMeanMag: row.phot_g_mean_mag !== null && row.phot_g_mean_mag !== undefined ? Number(row.phot_g_mean_mag) : null,
    teffK,
    distancePc,
    distanceLy,
    ra: Number(row.ra),
    dec: Number(row.dec),
    summaryHypothesis: String(row.summary_hypothesis),
    nasaPlanetName: row.nasa_planet_name ? String(row.nasa_planet_name) : null,
    nasaDiscoveryMethod: row.nasa_discovery_method ? String(row.nasa_discovery_method) : null,
    catalogHits,
    designations,
    detectionCount,
    detectedJobIds,
    hasGeminiReview: Boolean(row.gemini_json),
    userNotes: String(row.user_notes ?? ''),
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

export function upsertCandidate(params: {
  star: GaiaStarRecord;
  jobId: string;
  dsp: DspAnalysisResult;
  nasaMatch: NasaExoplanetMatch;
  mlScore: number | null;
  noveltyStatus: CandidateSummary['noveltyStatus'];
}): number {
  const now = new Date().toISOString();
  const combinedScore =
    params.mlScore !== null
      ? Number((params.dsp.dspAnomalyScore * 0.6 + params.mlScore * 100 * 0.4).toFixed(2))
      : Number(params.dsp.dspAnomalyScore.toFixed(2));

  const detectedCategories = params.dsp.detectedCategories ?? (params.dsp.primaryClass === 'quiet_star' ? [] : [params.dsp.primaryClass]);
  const multOrder = params.dsp.multipleSystem?.multiplicityOrder ?? 1;
  const multLabel = params.dsp.multipleSystem?.multiplicityLabel ?? multiplicityLabelFromOrder(multOrder);

  // Automatic deduplication by source_id across successive jobs while preserving triage, notes & Gemini dossiers
  const existing = getCandidateBySourceIdStmt.get(params.star.sourceId) as
    | { id: number; job_id: string; detection_count: number; detected_job_ids_json: string }
    | undefined;

  if (existing) {
    const prevJobIds = new Set<string>();
    if (existing.job_id) prevJobIds.add(String(existing.job_id));
    try {
      const parsed = JSON.parse(String(existing.detected_job_ids_json ?? '[]'));
      if (Array.isArray(parsed)) {
        for (const jid of parsed) {
          if (typeof jid === 'string' && jid.trim()) prevJobIds.add(jid.trim());
        }
      }
    } catch {
      // ignore
    }
    const isNewJobHit = !prevJobIds.has(params.jobId);
    prevJobIds.add(params.jobId);
    const nextCount = isNewJobHit
      ? Math.max(prevJobIds.size, Number(existing.detection_count ?? 1) + 1)
      : Math.max(prevJobIds.size, Number(existing.detection_count ?? 1));

    updateCanonicalCandidateStmt.run(
      params.jobId,
      params.star.release,
      params.dsp.primaryClass,
      JSON.stringify(detectedCategories),
      multOrder,
      multLabel,
      params.noveltyStatus,
      Number(params.dsp.dspAnomalyScore.toFixed(2)),
      params.mlScore !== null ? Number(params.mlScore.toFixed(4)) : null,
      combinedScore,
      Number(params.dsp.blsSnr.toFixed(2)),
      params.dsp.physicalEstimates.orbitalPeriodDays,
      params.dsp.physicalEstimates.transitDepthPpm,
      params.dsp.physicalEstimates.planetRadiusEarth,
      params.dsp.physicalEstimates.companionMinMassSolar,
      params.star.photGMeanMag,
      params.star.teffK,
      params.star.distancePc,
      params.star.ra,
      params.star.dec,
      params.dsp.summaryHypothesis,
      params.nasaMatch.planetName,
      params.nasaMatch.discoveryMethod,
      JSON.stringify(params.dsp),
      JSON.stringify(params.nasaMatch),
      nextCount,
      JSON.stringify(Array.from(prevJobIds)),
      now,
      Number(existing.id)
    );
    return Number(existing.id);
  }

  const res = insertCandidateStmt.run(
    params.star.sourceId,
    params.jobId,
    params.star.release,
    params.dsp.primaryClass,
    JSON.stringify(detectedCategories),
    multOrder,
    multLabel,
    params.noveltyStatus,
    'unreviewed',
    Number(params.dsp.dspAnomalyScore.toFixed(2)),
    params.mlScore !== null ? Number(params.mlScore.toFixed(4)) : null,
    combinedScore,
    Number(params.dsp.blsSnr.toFixed(2)),
    params.dsp.physicalEstimates.orbitalPeriodDays,
    params.dsp.physicalEstimates.transitDepthPpm,
    params.dsp.physicalEstimates.planetRadiusEarth,
    params.dsp.physicalEstimates.companionMinMassSolar,
    params.star.photGMeanMag,
    params.star.teffK,
    params.star.distancePc,
    params.star.ra,
    params.star.dec,
    params.dsp.summaryHypothesis,
    params.nasaMatch.planetName,
    params.nasaMatch.discoveryMethod,
    JSON.stringify(params.dsp),
    JSON.stringify(params.nasaMatch),
    null,
    '',
    1,
    JSON.stringify([params.jobId]),
    now,
    now
  );

  return Number(res.lastInsertRowid ?? 0);
}

export function listCandidates(filters: {
  primaryClass?: string;
  release?: string;
  noveltyStatus?: string;
  triageStatus?: string;
  minScore?: number;
  minConfidence?: number;
  minMultiplicity?: number;
  multiHitOnly?: boolean;
  multiPlanetOnly?: boolean;
  search?: string;
  sortBy?: string;
  sortDir?: 'asc' | 'desc';
  limit?: number;
}): CandidateSummary[] {
  const where: string[] = [];
  const params: SQLInputValue[] = [];

  if (filters.primaryClass && filters.primaryClass !== 'all') {
    if (filters.primaryClass === 'planets_all') {
      where.push(
        `(primary_class IN ('transit_planet', 'rv_astrometric_planet') OR detected_categories_json LIKE '%"transit_planet"%' OR detected_categories_json LIKE '%"rv_astrometric_planet"%')`
      );
    } else if (filters.primaryClass === 'multiple_system') {
      where.push(
        `(primary_class = 'multiple_system' OR multiplicity_order >= 3 OR detected_categories_json LIKE '%"multiple_system"%')`
      );
    } else {
      where.push(`(primary_class = ? OR detected_categories_json LIKE ?)`);
      params.push(filters.primaryClass, `%"${filters.primaryClass}"%`);
    }
  }
  if (filters.release && filters.release !== 'all') {
    where.push('release = ?');
    params.push(filters.release);
  }
  if (filters.noveltyStatus && filters.noveltyStatus !== 'all') {
    if (filters.noveltyStatus === 'known_candidate') {
      where.push(`novelty_status IN ('known_candidate', 'novel')`);
    } else {
      where.push('novelty_status = ?');
      params.push(filters.noveltyStatus);
    }
  }
  if (filters.triageStatus && filters.triageStatus !== 'all') {
    where.push('triage_status = ?');
    params.push(filters.triageStatus);
  }
  if (typeof filters.minScore === 'number' && !Number.isNaN(filters.minScore) && filters.minScore > 0) {
    where.push('combined_score >= ?');
    params.push(filters.minScore);
  }
  if (typeof filters.minMultiplicity === 'number' && !Number.isNaN(filters.minMultiplicity) && filters.minMultiplicity >= 2) {
    where.push('multiplicity_order >= ?');
    params.push(filters.minMultiplicity);
  }
  if (filters.multiHitOnly) {
    where.push(`detected_categories_json LIKE '%,%'`);
  }
  if (filters.search && filters.search.trim().length > 0) {
    const q = `%${filters.search.trim()}%`;
    where.push(
      '(source_id LIKE ? OR nasa_planet_name LIKE ? OR summary_hypothesis LIKE ? OR multiplicity_label LIKE ? OR nasa_json LIKE ?)'
    );
    params.push(q, q, q, q, q);
  }

  const sortBy = filters.sortBy ?? 'confidence';
  const defaultDir: 'asc' | 'desc' =
    sortBy === 'distance' || sortBy === 'period' || sortBy === 'class' ? 'asc' : 'desc';
  const dir: 'ASC' | 'DESC' = (filters.sortDir ?? defaultDir) === 'asc' ? 'ASC' : 'DESC';

  const orderMap: Record<string, string> = {
    score: `combined_score ${dir}`,
    confidence: `combined_score ${dir}`,
    multiplicity: `multiplicity_order ${dir}, combined_score ${dir}`,
    planets_first: `CASE WHEN primary_class IN ('transit_planet', 'rv_astrometric_planet') THEN 0 WHEN detected_categories_json LIKE '%"transit_planet"%' OR detected_categories_json LIKE '%"rv_astrometric_planet"%' THEN 1 ELSE 2 END ${dir === 'DESC' ? 'ASC' : 'DESC'}, combined_score ${dir}`,
    snr: `bls_snr ${dir}`,
    distance: `CASE WHEN distance_pc IS NULL OR distance_pc <= 0 THEN 1 ELSE 0 END ASC, distance_pc ${dir}`,
    period: `CASE WHEN orbital_period_days IS NULL THEN 1 ELSE 0 END ASC, orbital_period_days ${dir}`,
    class: `primary_class ${dir}, combined_score DESC`,
    radius_mass: `CASE WHEN companion_min_mass_solar IS NULL AND planet_radius_earth IS NULL THEN 1 ELSE 0 END ASC, COALESCE(companion_min_mass_solar * 1000.0, planet_radius_earth) ${dir}`,
    catalog: `CASE WHEN nasa_planet_name IS NOT NULL THEN 0 WHEN nasa_json LIKE '%"catalogHits":[{%' THEN 1 ELSE 2 END ${dir === 'DESC' ? 'ASC' : 'DESC'}, combined_score DESC`,
    newest: `updated_at ${dir}`,
  };
  const orderClause = orderMap[sortBy] ?? `combined_score ${dir}`;
  const limit = Math.min(Math.max(Number(filters.limit ?? 1000), 1), 5000);
  const needsPostFilterOrSort =
    sortBy === 'confidence' ||
    sortBy === 'catalog' ||
    sortBy === 'radius_mass' ||
    Boolean(filters.multiPlanetOnly) ||
    Boolean(filters.noveltyStatus && filters.noveltyStatus !== 'all') ||
    (typeof filters.minConfidence === 'number' && !Number.isNaN(filters.minConfidence) && filters.minConfidence > 0);
  const sqlLimit = needsPostFilterOrSort ? Math.min(5000, Math.max(limit * 2, 1500)) : limit;

  const sql = `
    SELECT
      candidates.*,
      json_extract(gs.payload_json, '$.logg') AS star_logg,
      json_extract(gs.payload_json, '$.bpRp') AS star_bp_rp,
      json_extract(gs.payload_json, '$.nssOrbit.nssSolutionType') AS star_nss_type,
      json_extract(gs.payload_json, '$.dr4ExoplanetProba') AS star_dr4_exo,
      json_extract(gs.payload_json, '$.dr4LowMassProba') AS star_dr4_lowmass,
      json_extract(gs.payload_json, '$.gaiaTransitHint.transitPeriodDays') AS star_gaia_transit_p
    FROM candidates
    LEFT JOIN gaia_stars gs ON gs.source_id = candidates.source_id
    ${where.length > 0 ? `WHERE ${where.join(' AND ')}` : ''}
    ORDER BY ${orderClause}
    LIMIT ?
  `;

  const rows = db.prepare(sql).all(...params, sqlLimit) as Record<string, unknown>[];
  let mapped = rows.map((r) => mapCandidateSummary(r));

  if (filters.noveltyStatus && filters.noveltyStatus !== 'all') {
    mapped = mapped.filter((c) => c.noveltyStatus === filters.noveltyStatus);
  }
  if (typeof filters.minConfidence === 'number' && !Number.isNaN(filters.minConfidence) && filters.minConfidence > 0) {
    mapped = mapped.filter((c) => c.confidencePercent >= filters.minConfidence!);
  }
  if (filters.multiPlanetOnly) {
    mapped = mapped.filter((c) => (c.planetCount ?? 0) >= 2);
  }
  const sign = dir === 'ASC' ? 1 : -1;
  if (sortBy === 'confidence') {
    mapped.sort((a, b) => sign * (a.confidencePercent - b.confidencePercent) || sign * (a.combinedScore - b.combinedScore));
  } else if (sortBy === 'catalog') {
    const rankCat = (c: CandidateSummary) => {
      if (c.nasaPlanetName) return 3;
      if ((c.catalogHits?.length ?? 0) > 0) return 2;
      return 1;
    };
    mapped.sort((a, b) => sign * (rankCat(a) - rankCat(b)) || b.confidencePercent - a.confidencePercent);
  } else if (sortBy === 'radius_mass') {
    const metric = (c: CandidateSummary) => {
      if (c.companionMinMassSolar !== null) return c.companionMinMassSolar * 1000;
      if (c.planetRadiusEarth !== null) return c.planetRadiusEarth;
      return null;
    };
    mapped.sort((a, b) => {
      const ma = metric(a);
      const mb = metric(b);
      if (ma === null && mb === null) return 0;
      if (ma === null) return 1;
      if (mb === null) return -1;
      return sign * (ma - mb);
    });
  }
  return mapped.slice(0, limit);
}

export function getCandidateDetail(id: number): CandidateDetail | null {
  const row = getCandidateByIdStmt.get(id) as Record<string, unknown> | undefined;
  if (!row) return null;
  const star = getCachedStar(String(row.source_id));
  if (!star) return null;
  const summary = mapCandidateSummary(row, star);
  const parsedDsp = JSON.parse(String(row.dsp_json)) as DspAnalysisResult;

  // Backfill older cached candidate rows gracefully
  const fallbackMultiple: MultipleSystemAnalysis = parsedDsp.multipleSystem ?? {
    multiplicityOrder: summary.multiplicityOrder,
    multiplicityLabel: summary.multiplicityLabel,
    resolvedCompanions: star.coMovingCompanions ?? [],
    innerSubsystemsCount: star.nssOrbit ? 1 : 0,
    maxSeparationAu: 0,
    champagneAlert: summary.multiplicityOrder >= 8,
    summary:
      summary.multiplicityOrder > 1
        ? `${summary.multiplicityLabel} stellar architecture inferred from Gaia telemetry.`
        : 'Single host star with no bound co-moving Gaia neighbors detected within 50,000 AU.',
  };

  return {
    ...summary,
    star,
    dsp: {
      ...parsedDsp,
      detectedCategories: parsedDsp.detectedCategories ?? summary.detectedCategories,
      multipleSystem: fallbackMultiple,
    },
    nasaMatch: JSON.parse(String(row.nasa_json)) as NasaExoplanetMatch,
    geminiDossier: row.gemini_json ? (JSON.parse(String(row.gemini_json)) as GeminiDossier) : null,
  };
}

export function updateCandidateTriage(
  id: number,
  updates: { triageStatus?: TriageStatus; userNotes?: string }
): CandidateSummary | null {
  const existing = getCandidateByIdStmt.get(id) as Record<string, unknown> | undefined;
  if (!existing) return null;
  const nextStatus = updates.triageStatus ?? String(existing.triage_status);
  const nextNotes = updates.userNotes ?? String(existing.user_notes ?? '');
  db.prepare(`UPDATE candidates SET triage_status = ?, user_notes = ?, updated_at = ? WHERE id = ?`).run(
    nextStatus,
    nextNotes,
    new Date().toISOString(),
    id
  );
  const refreshed = getCandidateByIdStmt.get(id) as Record<string, unknown>;
  return mapCandidateSummary(refreshed);
}

export function deleteCandidate(id: number): boolean {
  const existing = getCandidateByIdStmt.get(id) as Record<string, unknown> | undefined;
  if (!existing) return false;
  // Preserve any STOLAS conversation history by detaching its candidate foreign link
  db.prepare(`UPDATE stolas_threads SET candidate_id = NULL WHERE candidate_id = ?`).run(id);
  const res = db.prepare(`DELETE FROM candidates WHERE id = ?`).run(id);
  return Number(res.changes ?? 0) > 0;
}

export function deleteCandidatesBulk(ids: number[]): number {
  const cleanIds = Array.from(new Set(ids.filter((n) => Number.isInteger(n) && n > 0)));
  if (cleanIds.length === 0) return 0;
  const placeholders = cleanIds.map(() => '?').join(',');
  db.prepare(`UPDATE stolas_threads SET candidate_id = NULL WHERE candidate_id IN (${placeholders})`).run(...cleanIds);
  const res = db.prepare(`DELETE FROM candidates WHERE id IN (${placeholders})`).run(...cleanIds);
  return Number(res.changes ?? 0);
}

export function deleteDismissedCandidates(): number {
  const rows = db.prepare(`SELECT id FROM candidates WHERE triage_status = 'dismissed'`).all() as Array<{ id: number }>;
  if (rows.length === 0) return 0;
  return deleteCandidatesBulk(rows.map((r) => Number(r.id)));
}

export function saveCandidateGeminiDossier(id: number, dossier: GeminiDossier): void {
  db.prepare(`UPDATE candidates SET gemini_json = ?, updated_at = ? WHERE id = ?`).run(
    JSON.stringify(dossier),
    new Date().toISOString(),
    id
  );
}

export function updateCandidateMlScore(id: number, mlScore: number, dspScore: number): void {
  const combined = Number((dspScore * 0.6 + mlScore * 100 * 0.4).toFixed(2));
  db.prepare(`UPDATE candidates SET ml_score = ?, combined_score = ?, updated_at = ? WHERE id = ?`).run(
    Number(mlScore.toFixed(4)),
    combined,
    new Date().toISOString(),
    id
  );
}

export function getAllCandidatesForRescoring(): Array<{
  id: number;
  dspScore: number;
  featureVector: number[];
}> {
  const rows = db.prepare(`SELECT id, dsp_score, dsp_json FROM candidates`).all() as Array<{
    id: number;
    dsp_score: number;
    dsp_json: string;
  }>;
  return rows.map((r) => {
    const dsp = JSON.parse(r.dsp_json) as DspAnalysisResult;
    return {
      id: Number(r.id),
      dspScore: Number(r.dsp_score),
      featureVector: dsp.featureVector,
    };
  });
}

// --- ML Samples & Models ---

export function upsertMlTrainingSample(params: {
  sourceId: string;
  label: 'planet_or_exotic' | 'false_positive_or_quiet';
  subCategory: string;
  provenance: string;
  features: number[];
}): void {
  db.prepare(`
    INSERT INTO ml_training_samples (source_id, label, sub_category, provenance, features_json, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(source_id) DO UPDATE SET
      label = excluded.label,
      sub_category = excluded.sub_category,
      provenance = excluded.provenance,
      features_json = excluded.features_json
  `).run(
    params.sourceId,
    params.label,
    params.subCategory,
    params.provenance,
    JSON.stringify(params.features),
    new Date().toISOString()
  );
}

/** Removes an automatically seeded sample (never one an analyst labelled by hand). */
export function deleteSeededMlTrainingSample(sourceId: string): void {
  db.prepare(
    `DELETE FROM ml_training_samples WHERE source_id = ? AND provenance != 'Analyst Manual Label'`
  ).run(sourceId);
}

/** Clears all automatically seeded samples while preserving every Analyst Manual Label. */
export function clearSeededMlTrainingSamples(): number {
  const res = db
    .prepare(`DELETE FROM ml_training_samples WHERE provenance != 'Analyst Manual Label'`)
    .run();
  return Number(res.changes ?? 0);
}

export function listMlTrainingSamples(): MlTrainingSampleRecord[] {
  const rows = db
    .prepare(`SELECT * FROM ml_training_samples ORDER BY id DESC`)
    .all() as Record<string, unknown>[];
  return rows.map((r) => ({
    id: Number(r.id),
    sourceId: String(r.source_id),
    label: String(r.label) as MlTrainingSampleRecord['label'],
    subCategory: String(r.sub_category),
    provenance: String(r.provenance),
    features: JSON.parse(String(r.features_json)) as number[],
    createdAt: String(r.created_at),
  }));
}

export function listMlTrainingSamplesPreview(limit = 150): MlTrainingSampleRecord[] {
  const safeLimit = Math.min(Math.max(Math.round(limit), 10), 500);
  const rows = db
    .prepare(`SELECT * FROM ml_training_samples ORDER BY id DESC LIMIT ?`)
    .all(safeLimit) as Record<string, unknown>[];
  return rows.map((r) => ({
    id: Number(r.id),
    sourceId: String(r.source_id),
    label: String(r.label) as MlTrainingSampleRecord['label'],
    subCategory: String(r.sub_category),
    provenance: String(r.provenance),
    features: JSON.parse(String(r.features_json)) as number[],
    createdAt: String(r.created_at),
  }));
}

export function listMlSampleSourceIds(): Set<string> {
  const rows = db.prepare(`SELECT source_id FROM ml_training_samples`).all() as Array<{
    source_id: string;
  }>;
  return new Set(rows.map((r) => String(r.source_id)));
}

export function getMlPoolSummary(): MlPoolSummary {
  const totals = db
    .prepare(`
      SELECT
        COUNT(*) AS total,
        SUM(CASE WHEN label = 'planet_or_exotic' THEN 1 ELSE 0 END) AS positives,
        SUM(CASE WHEN label != 'planet_or_exotic' THEN 1 ELSE 0 END) AS negatives,
        SUM(CASE WHEN provenance = 'Analyst Manual Label' THEN 1 ELSE 0 END) AS manual_labels
      FROM ml_training_samples
    `)
    .get() as Record<string, unknown>;

  const subRows = db
    .prepare(`SELECT sub_category, COUNT(*) AS c FROM ml_training_samples GROUP BY sub_category`)
    .all() as Array<{ sub_category: string; c: number }>;

  const bySubCategory: Record<string, number> = {};
  for (const r of subRows) {
    bySubCategory[String(r.sub_category)] = Number(r.c);
  }

  return {
    total: Number(totals?.total ?? 0),
    positives: Number(totals?.positives ?? 0),
    negatives: Number(totals?.negatives ?? 0),
    manualLabels: Number(totals?.manual_labels ?? 0),
    bySubCategory,
  };
}

export function saveTrainedMlModel(params: {
  name: string;
  architecture: string;
  sampleCount: number;
  epochs: number;
  learningRate: number;
  weightsJson: string;
  metrics: MlModelMetrics;
}): MlModelRecord {
  const now = new Date().toISOString();
  db.prepare(`UPDATE ml_models SET active = 0`).run();
  const res = db
    .prepare(`
      INSERT INTO ml_models (
        name, architecture, sample_count, epochs, learning_rate,
        weights_json, metrics_json, active, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
    `)
    .run(
      params.name,
      params.architecture,
      params.sampleCount,
      params.epochs,
      params.learningRate,
      params.weightsJson,
      JSON.stringify(params.metrics),
      now
    );

  // Keep only the active model + 9 most recent historical snapshots to prevent weight-blob buildup
  db.prepare(`
    DELETE FROM ml_models
    WHERE active = 0
      AND id NOT IN (SELECT id FROM ml_models ORDER BY id DESC LIMIT 10)
  `).run();

  return {
    id: Number(res.lastInsertRowid),
    name: params.name,
    architecture: params.architecture,
    sampleCount: params.sampleCount,
    epochs: params.epochs,
    learningRate: params.learningRate,
    metrics: params.metrics,
    active: true,
    createdAt: now,
  };
}

export function getActiveMlModel(): { record: MlModelRecord; weightsJson: string } | null {
  const row = db
    .prepare(`SELECT * FROM ml_models WHERE active = 1 ORDER BY id DESC LIMIT 1`)
    .get() as Record<string, unknown> | undefined;
  if (!row) return null;
  return {
    record: {
      id: Number(row.id),
      name: String(row.name),
      architecture: String(row.architecture),
      sampleCount: Number(row.sample_count),
      epochs: Number(row.epochs),
      learningRate: Number(row.learning_rate),
      metrics: JSON.parse(String(row.metrics_json)) as MlModelMetrics,
      active: Boolean(row.active),
      createdAt: String(row.created_at),
    },
    weightsJson: String(row.weights_json),
  };
}

export function listMlModels(): MlModelRecord[] {
  const rows = db.prepare(`SELECT * FROM ml_models ORDER BY id DESC LIMIT 15`).all() as Record<
    string,
    unknown
  >[];
  return rows.map((row) => ({
    id: Number(row.id),
    name: String(row.name),
    architecture: String(row.architecture),
    sampleCount: Number(row.sample_count),
    epochs: Number(row.epochs),
    learningRate: Number(row.learning_rate),
    metrics: JSON.parse(String(row.metrics_json)) as MlModelMetrics,
    active: Boolean(row.active),
    createdAt: String(row.created_at),
  }));
}

// --- Benchmarks ---

export function saveBenchmarkRun(run: BenchmarkRunRecord): void {
  db.prepare(`
    INSERT INTO benchmark_runs (id, created_at, total_targets, passed_count, recovery_rate_percent, results_json)
    VALUES (?, ?, ?, ?, ?, ?)
  `).run(
    run.id,
    run.createdAt,
    run.totalTargets,
    run.passedCount,
    run.recoveryRatePercent,
    JSON.stringify(run.results)
  );
}

export function listBenchmarkRuns(): BenchmarkRunRecord[] {
  const rows = db
    .prepare(`SELECT * FROM benchmark_runs ORDER BY created_at DESC LIMIT 10`)
    .all() as Record<string, unknown>[];
  return rows.map((r) => ({
    id: String(r.id),
    createdAt: String(r.created_at),
    totalTargets: Number(r.total_targets),
    passedCount: Number(r.passed_count),
    recoveryRatePercent: Number(r.recovery_rate_percent),
    results: JSON.parse(String(r.results_json)) as BenchmarkRunRecord['results'],
  }));
}

function safeFileSize(filePath: string): number {
  try {
    return fs.existsSync(filePath) ? fs.statSync(filePath).size : 0;
  } catch {
    return 0;
  }
}

export function getDatabaseDiskStats(): DatabaseDiskStats {
  const dbSizeBytes = safeFileSize(DB_PATH);
  const walSizeBytes = safeFileSize(`${DB_PATH}-wal`);
  const cachedStars = db.prepare(`SELECT COUNT(*) AS c FROM gaia_stars`).get() as { c: number };
  const unreferencedStars = db
    .prepare(`SELECT COUNT(*) AS c FROM gaia_stars WHERE source_id NOT IN (SELECT DISTINCT source_id FROM candidates)`)
    .get() as { c: number };
  const quietCands = db
    .prepare(`
      SELECT COUNT(*) AS c FROM candidates
      WHERE primary_class = 'quiet_star'
        AND triage_status != 'watchlist'
        AND novelty_status != 'known_planet'
        AND job_id != 'benchmark-calibration'
        AND TRIM(COALESCE(user_notes, '')) = ''
    `)
    .get() as { c: number };
  const mlSamples = db.prepare(`SELECT COUNT(*) AS c FROM ml_training_samples`).get() as { c: number };
  const mlModels = db.prepare(`SELECT COUNT(*) AS c FROM ml_models`).get() as { c: number };
  const nasaCache = db.prepare(`SELECT COUNT(*) AS c FROM nasa_crossmatches`).get() as { c: number };

  return {
    dbSizeBytes,
    walSizeBytes,
    totalSizeBytes: dbSizeBytes + walSizeBytes,
    cachedStarsCount: Number(cachedStars.c),
    unreferencedCachedStars: Number(unreferencedStars.c),
    quietCandidateCount: Number(quietCands.c),
    mlSampleCount: Number(mlSamples.c),
    mlModelCount: Number(mlModels.c),
    nasaCacheCount: Number(nasaCache.c),
  };
}

export function pruneAndCompactDatabase(options?: { removeQuietCandidates?: boolean }): {
  bytesBefore: number;
  bytesAfter: number;
  bytesReclaimed: number;
  quietCandidatesRemoved: number;
  orphanedStarsRemoved: number;
  orphanedNasaRemoved: number;
  oldModelsRemoved: number;
  oldCheckpointsRemoved: number;
  storage: DatabaseDiskStats;
} {
  const before = getDatabaseDiskStats();
  const removeQuiet = options?.removeQuietCandidates !== false;

  let quietCandidatesRemoved = 0;
  if (removeQuiet) {
    const res = db
      .prepare(`
        DELETE FROM candidates
        WHERE primary_class = 'quiet_star'
          AND triage_status != 'watchlist'
          AND novelty_status != 'known_planet'
          AND job_id != 'benchmark-calibration'
          AND TRIM(COALESCE(user_notes, '')) = ''
      `)
      .run();
    quietCandidatesRemoved = Number(res.changes ?? 0);
  }

  // Delete raw Gaia star telemetry blobs that are no longer referenced by any curated candidate
  const starsRes = db
    .prepare(`DELETE FROM gaia_stars WHERE source_id NOT IN (SELECT DISTINCT source_id FROM candidates)`)
    .run();
  const orphanedStarsRemoved = Number(starsRes.changes ?? 0);

  // Delete negative NASA cross-match rows for stars that were never kept as candidates
  const nasaRes = db
    .prepare(`DELETE FROM nasa_crossmatches WHERE source_id NOT IN (SELECT DISTINCT source_id FROM candidates)`)
    .run();
  const orphanedNasaRemoved = Number(nasaRes.changes ?? 0);

  // Trim old inactive ML snapshots beyond the latest 8 and old benchmark runs beyond 10
  const modelsRes = db
    .prepare(`
      DELETE FROM ml_models
      WHERE active = 0
        AND id NOT IN (SELECT id FROM ml_models ORDER BY id DESC LIMIT 8)
    `)
    .run();
  const oldModelsRemoved = Number(modelsRes.changes ?? 0);

  db.prepare(`
    DELETE FROM benchmark_runs
    WHERE id NOT IN (SELECT id FROM benchmark_runs ORDER BY created_at DESC LIMIT 10)
  `).run();

  const cpRes = db
    .prepare(`
      DELETE FROM scan_checkpoints
      WHERE id NOT IN (
        SELECT id FROM scan_checkpoints ORDER BY id DESC LIMIT 200
      )
    `)
    .run();
  const oldCheckpointsRemoved = Number(cpRes.changes ?? 0);

  // Reclaim disk pages and truncate WAL file back to zero
  try {
    db.exec(`PRAGMA wal_checkpoint(TRUNCATE); VACUUM;`);
  } catch {
    // Non-fatal if another read holds a brief lock
  }

  const after = getDatabaseDiskStats();
  return {
    bytesBefore: before.totalSizeBytes,
    bytesAfter: after.totalSizeBytes,
    bytesReclaimed: Math.max(0, before.totalSizeBytes - after.totalSizeBytes),
    quietCandidatesRemoved,
    orphanedStarsRemoved,
    orphanedNasaRemoved,
    oldModelsRemoved,
    oldCheckpointsRemoved,
    storage: after,
  };
}

export function getDashboardStats(): {
  totalCachedStars: number;
  totalCandidates: number;
  novelAnomalies: number;
  knownPlanetsMatched: number;
  compactBinaryCandidates: number;
  multipleSystemsFound: number;
  maxMultiplicityOrder: number;
  watchlistCount: number;
  activeJobs: number;
  databasePath: string;
  geminiConfigured: boolean;
  storage: DatabaseDiskStats;
} {
  const stars = db.prepare(`SELECT COUNT(*) AS c FROM gaia_stars`).get() as { c: number };
  const cands = db.prepare(`SELECT COUNT(*) AS c FROM candidates`).get() as { c: number };
  const novel = db
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE novelty_status = 'novel' AND primary_class NOT IN ('quiet_star', 'eclipsing_binary')`)
    .get() as { c: number };
  const known = db
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE novelty_status = 'known_planet'`)
    .get() as { c: number };
  const compact = db
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE primary_class = 'compact_binary' OR detected_categories_json LIKE '%"compact_binary"%'`)
    .get() as { c: number };
  const multiples = db
    .prepare(`SELECT COUNT(*) AS c, COALESCE(MAX(multiplicity_order), 1) AS max_m FROM candidates WHERE multiplicity_order >= 3`)
    .get() as { c: number; max_m: number };
  const watch = db
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE triage_status = 'watchlist'`)
    .get() as { c: number };
  const running = db
    .prepare(`SELECT COUNT(*) AS c FROM scan_jobs WHERE status = 'running'`)
    .get() as { c: number };

  const geminiKey = process.env.GEMINI_API_KEY?.trim() ?? '';
  const geminiConfigured = geminiKey.length > 0 && geminiKey !== 'MY_GEMINI_API_KEY';

  return {
    totalCachedStars: Number(stars.c),
    totalCandidates: Number(cands.c),
    novelAnomalies: Number(novel.c),
    knownPlanetsMatched: Number(known.c),
    compactBinaryCandidates: Number(compact.c),
    multipleSystemsFound: Number(multiples.c),
    maxMultiplicityOrder: Number(multiples.max_m ?? 1),
    watchlistCount: Number(watch.c),
    activeJobs: Number(running.c),
    databasePath: DB_PATH,
    geminiConfigured,
    storage: getDatabaseDiskStats(),
  };
}

export function getCachedStarCoverage(): {
  totalStars: number;
  byRelease: Record<string, number>;
  withEpochPhotometry: number;
  withXpSpectrum: number;
  withRvsSpectrum: number;
  withNssOrbit: number;
  withGaiaTransitHint: number;
  withCoMovingCompanions: number;
  avgLightCurvePoints: number;
  avgXpPoints: number;
} {
  const rows = db.prepare(`SELECT release, payload_json FROM gaia_stars`).all() as Array<{
    release: string;
    payload_json: string;
  }>;

  const byRelease: Record<string, number> = {};
  let withEpochPhotometry = 0;
  let withXpSpectrum = 0;
  let withRvsSpectrum = 0;
  let withNssOrbit = 0;
  let withGaiaTransitHint = 0;
  let withCoMovingCompanions = 0;
  let totalLcPoints = 0;
  let totalXpPoints = 0;

  for (const row of rows) {
    const rel = String(row.release || 'unknown');
    byRelease[rel] = (byRelease[rel] ?? 0) + 1;
    try {
      const star = JSON.parse(String(row.payload_json)) as GaiaStarRecord;
      if (Array.isArray(star.epochPhotometry) && star.epochPhotometry.length > 0) {
        withEpochPhotometry++;
        totalLcPoints += star.epochPhotometry.length;
      }
      if (Array.isArray(star.xpSpectrum) && star.xpSpectrum.length > 0) {
        withXpSpectrum++;
        totalXpPoints += star.xpSpectrum.length;
      }
      if (Array.isArray(star.rvsSpectrum) && star.rvsSpectrum.length > 0) {
        withRvsSpectrum++;
      }
      if (star.nssOrbit) withNssOrbit++;
      if (star.gaiaTransitHint) withGaiaTransitHint++;
      if (Array.isArray(star.coMovingCompanions) && star.coMovingCompanions.length > 0) {
        withCoMovingCompanions++;
      }
    } catch {
      // Ignore malformed cached payload
    }
  }

  return {
    totalStars: rows.length,
    byRelease,
    withEpochPhotometry,
    withXpSpectrum,
    withRvsSpectrum,
    withNssOrbit,
    withGaiaTransitHint,
    withCoMovingCompanions,
    avgLightCurvePoints: withEpochPhotometry > 0 ? Number((totalLcPoints / withEpochPhotometry).toFixed(1)) : 0,
    avgXpPoints: withXpSpectrum > 0 ? Number((totalXpPoints / withXpSpectrum).toFixed(1)) : 0,
  };
}

// ============================================================================
// STOLAS Conversational Thread & Message Persistence
// ============================================================================

export function listStolasThreads(limit = 60): StolasThreadSummary[] {
  const rows = db
    .prepare(
      `SELECT t.id, t.title, t.candidate_id, t.source_id, t.engine, t.created_at, t.updated_at,
              (SELECT COUNT(*) FROM stolas_messages m WHERE m.thread_id = t.id) AS message_count,
              (SELECT m.content FROM stolas_messages m WHERE m.thread_id = t.id ORDER BY m.id DESC LIMIT 1) AS last_content
       FROM stolas_threads t
       ORDER BY t.updated_at DESC
       LIMIT ?`
    )
    .all(Math.min(Math.max(limit, 1), 200)) as Record<string, unknown>[];

  return rows.map((r) => ({
    id: String(r.id),
    title: String(r.title),
    candidateId: r.candidate_id !== null && r.candidate_id !== undefined ? Number(r.candidate_id) : null,
    sourceId: r.source_id ? String(r.source_id) : null,
    engine: (String(r.engine) === 'local_ollama' ? 'local_ollama' : 'gemini') as StolasEngine,
    messageCount: Number(r.message_count ?? 0),
    lastMessagePreview: r.last_content ? String(r.last_content).slice(0, 140) : null,
    createdAt: String(r.created_at),
    updatedAt: String(r.updated_at),
  }));
}

export function findLatestStolasThreadForCandidate(candidateId: number): StolasThreadSummary | null {
  const row = db
    .prepare(
      `SELECT t.id, t.title, t.candidate_id, t.source_id, t.engine, t.created_at, t.updated_at,
              (SELECT COUNT(*) FROM stolas_messages m WHERE m.thread_id = t.id) AS message_count,
              (SELECT m.content FROM stolas_messages m WHERE m.thread_id = t.id ORDER BY m.id DESC LIMIT 1) AS last_content
       FROM stolas_threads t
       WHERE t.candidate_id = ?
       ORDER BY t.updated_at DESC
       LIMIT 1`
    )
    .get(candidateId) as Record<string, unknown> | undefined;

  if (!row) return null;
  return {
    id: String(row.id),
    title: String(row.title),
    candidateId: Number(row.candidate_id),
    sourceId: row.source_id ? String(row.source_id) : null,
    engine: (String(row.engine) === 'local_ollama' ? 'local_ollama' : 'gemini') as StolasEngine,
    messageCount: Number(row.message_count ?? 0),
    lastMessagePreview: row.last_content ? String(row.last_content).slice(0, 140) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

export function createStolasThread(params: {
  title: string;
  candidateId?: number | null;
  sourceId?: string | null;
  engine?: StolasEngine;
}): StolasThreadDetail {
  const id = `stolas-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const now = new Date().toISOString();
  const engine: StolasEngine = params.engine === 'local_ollama' ? 'local_ollama' : 'gemini';
  db.prepare(
    `INSERT INTO stolas_threads (id, title, candidate_id, source_id, engine, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`
  ).run(id, params.title.slice(0, 120), params.candidateId ?? null, params.sourceId ?? null, engine, now, now);

  return {
    id,
    title: params.title.slice(0, 120),
    candidateId: params.candidateId ?? null,
    sourceId: params.sourceId ?? null,
    engine,
    messageCount: 0,
    lastMessagePreview: null,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function getStolasThreadDetail(threadId: string): StolasThreadDetail | null {
  const row = db
    .prepare(`SELECT id, title, candidate_id, source_id, engine, created_at, updated_at FROM stolas_threads WHERE id = ?`)
    .get(threadId) as Record<string, unknown> | undefined;
  if (!row) return null;

  const msgRows = db
    .prepare(
      `SELECT id, thread_id, role, content, model_used, created_at FROM stolas_messages WHERE thread_id = ? ORDER BY id ASC`
    )
    .all(threadId) as Record<string, unknown>[];

  const messages: StolasMessage[] = msgRows.map((m) => ({
    id: Number(m.id),
    threadId: String(m.thread_id),
    role: m.role === 'user' ? 'user' : 'assistant',
    content: String(m.content),
    modelUsed: m.model_used ? String(m.model_used) : null,
    createdAt: String(m.created_at),
  }));

  return {
    id: String(row.id),
    title: String(row.title),
    candidateId: row.candidate_id !== null && row.candidate_id !== undefined ? Number(row.candidate_id) : null,
    sourceId: row.source_id ? String(row.source_id) : null,
    engine: (String(row.engine) === 'local_ollama' ? 'local_ollama' : 'gemini') as StolasEngine,
    messageCount: messages.length,
    lastMessagePreview: messages.length > 0 ? messages[messages.length - 1].content.slice(0, 140) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
    messages,
  };
}

export function appendStolasMessage(params: {
  threadId: string;
  role: 'user' | 'assistant';
  content: string;
  modelUsed?: string | null;
  engine?: StolasEngine;
}): StolasMessage {
  const now = new Date().toISOString();
  const res = db
    .prepare(
      `INSERT INTO stolas_messages (thread_id, role, content, model_used, created_at)
       VALUES (?, ?, ?, ?, ?)`
    )
    .run(params.threadId, params.role, params.content, params.modelUsed ?? null, now);

  if (params.engine) {
    db.prepare(`UPDATE stolas_threads SET updated_at = ?, engine = ? WHERE id = ?`).run(
      now,
      params.engine,
      params.threadId
    );
  } else {
    db.prepare(`UPDATE stolas_threads SET updated_at = ? WHERE id = ?`).run(now, params.threadId);
  }

  return {
    id: Number(res.lastInsertRowid ?? 0),
    threadId: params.threadId,
    role: params.role,
    content: params.content,
    modelUsed: params.modelUsed ?? null,
    createdAt: now,
  };
}

export function deleteStolasThread(threadId: string): void {
  db.prepare(`DELETE FROM stolas_messages WHERE thread_id = ?`).run(threadId);
  db.prepare(`DELETE FROM stolas_threads WHERE id = ?`).run(threadId);
}


