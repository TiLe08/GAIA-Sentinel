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
`);

// Idempotent schema migration for pre-existing local SQLite databases
const migrationColumns = [
  `ALTER TABLE candidates ADD COLUMN detected_categories_json TEXT NOT NULL DEFAULT '[]'`,
  `ALTER TABLE candidates ADD COLUMN multiplicity_order INTEGER NOT NULL DEFAULT 1`,
  `ALTER TABLE candidates ADD COLUMN multiplicity_label TEXT NOT NULL DEFAULT 'Single'`,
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
} catch {
  // Ignore if index already exists
}

// One-time idempotent cleanup of legacy duplicate benchmark candidate rows (job_id LIKE 'bench-%')
try {
  db.exec(`
    DELETE FROM candidates
    WHERE (job_id LIKE 'bench-%' OR job_id = 'benchmark-calibration')
      AND id NOT IN (
        SELECT MAX(id) FROM candidates
        WHERE job_id LIKE 'bench-%' OR job_id = 'benchmark-calibration'
        GROUP BY source_id
      );
    UPDATE candidates
    SET job_id = 'benchmark-calibration'
    WHERE job_id LIKE 'bench-%';
  `);
} catch {
  // Ignore cleanup errors on locked or fresh DB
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

export function createScanJob(id: string, config: ScanConfig): ScanJobRecord {
  const now = new Date().toISOString();
  insertJobStmt.run(id, JSON.stringify(config), 'idle', '0', 0, 0, 0, 0, 0, null, now, now);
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

const upsertCandidateStmt = db.prepare(`
  INSERT INTO candidates (
    source_id, job_id, release, primary_class, detected_categories_json,
    multiplicity_order, multiplicity_label, novelty_status, triage_status,
    dsp_score, ml_score, combined_score, bls_snr, orbital_period_days,
    transit_depth_ppm, planet_radius_earth, companion_min_mass_solar,
    phot_g_mean_mag, teff_k, distance_pc, ra, dec, summary_hypothesis,
    nasa_planet_name, nasa_discovery_method, dsp_json, nasa_json,
    gemini_json, user_notes, created_at, updated_at
  ) VALUES (
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?
  )
  ON CONFLICT(source_id, job_id) DO UPDATE SET
    primary_class = excluded.primary_class,
    detected_categories_json = excluded.detected_categories_json,
    multiplicity_order = excluded.multiplicity_order,
    multiplicity_label = excluded.multiplicity_label,
    novelty_status = excluded.novelty_status,
    dsp_score = excluded.dsp_score,
    ml_score = excluded.ml_score,
    combined_score = excluded.combined_score,
    bls_snr = excluded.bls_snr,
    orbital_period_days = excluded.orbital_period_days,
    transit_depth_ppm = excluded.transit_depth_ppm,
    planet_radius_earth = excluded.planet_radius_earth,
    companion_min_mass_solar = excluded.companion_min_mass_solar,
    summary_hypothesis = excluded.summary_hypothesis,
    nasa_planet_name = excluded.nasa_planet_name,
    nasa_discovery_method = excluded.nasa_discovery_method,
    dsp_json = excluded.dsp_json,
    nasa_json = excluded.nasa_json,
    updated_at = excluded.updated_at
`);

const getCandidateBySourceJobStmt = db.prepare(`SELECT id FROM candidates WHERE source_id = ? AND job_id = ?`);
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
  try {
    if (row.dsp_json) {
      const parsedDsp = JSON.parse(String(row.dsp_json)) as Partial<DspAnalysisResult>;
      binaryVetting = parsedDsp.binaryVetting ?? null;
    }
  } catch {
    binaryVetting = null;
  }

  const conf = computeDiscoveryConfidence({
    primaryClass,
    noveltyStatus,
    dspScore,
    mlScore,
    blsSnr,
    multiplicityOrder,
    nasaMatched: noveltyStatus === 'known_planet' || Boolean(row.nasa_planet_name),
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
    noveltyStatus,
    triageStatus: String(row.triage_status) as TriageStatus,
    dspScore,
    mlScore,
    combinedScore: Number(row.combined_score),
    confidencePercent: conf.confidencePercent,
    confidenceTier: conf.confidenceTier,
    confidenceBasis: conf.confidenceBasis,
    spectralType: deriveSpectralType(teffK, optionalStar?.logg ?? null),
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

  upsertCandidateStmt.run(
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
    now,
    now
  );

  const existing = getCandidateBySourceJobStmt.get(params.star.sourceId, params.jobId) as
    | { id: number }
    | undefined;
  return existing ? Number(existing.id) : 0;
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
  search?: string;
  sortBy?: string;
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
    where.push('novelty_status = ?');
    params.push(filters.noveltyStatus);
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
    where.push('(source_id LIKE ? OR nasa_planet_name LIKE ? OR summary_hypothesis LIKE ? OR multiplicity_label LIKE ?)');
    params.push(q, q, q, q);
  }

  const orderMap: Record<string, string> = {
    score: 'combined_score DESC',
    confidence: 'combined_score DESC',
    multiplicity: 'multiplicity_order DESC, combined_score DESC',
    planets_first: `CASE WHEN primary_class IN ('transit_planet', 'rv_astrometric_planet') THEN 0 WHEN detected_categories_json LIKE '%"transit_planet"%' OR detected_categories_json LIKE '%"rv_astrometric_planet"%' THEN 1 ELSE 2 END ASC, combined_score DESC`,
    snr: 'bls_snr DESC',
    distance: 'CASE WHEN distance_pc IS NULL OR distance_pc <= 0 THEN 1 ELSE 0 END ASC, distance_pc ASC',
    period: 'CASE WHEN orbital_period_days IS NULL THEN 1 ELSE 0 END ASC, orbital_period_days ASC',
    newest: 'updated_at DESC',
  };
  const orderClause = orderMap[filters.sortBy ?? 'score'] ?? 'combined_score DESC';
  const limit = Math.min(Math.max(Number(filters.limit ?? 250), 1), 1000);
  const needsPostFilterOrSort =
    filters.sortBy === 'confidence' ||
    (typeof filters.minConfidence === 'number' && !Number.isNaN(filters.minConfidence) && filters.minConfidence > 0);
  const sqlLimit = needsPostFilterOrSort ? Math.min(1000, Math.max(limit * 3, 500)) : limit;

  const sql = `
    SELECT * FROM candidates
    ${where.length > 0 ? `WHERE ${where.join(' AND ')}` : ''}
    ORDER BY ${orderClause}
    LIMIT ?
  `;

  const rows = db.prepare(sql).all(...params, sqlLimit) as Record<string, unknown>[];
  let mapped = rows.map((r) => mapCandidateSummary(r));

  if (typeof filters.minConfidence === 'number' && !Number.isNaN(filters.minConfidence) && filters.minConfidence > 0) {
    mapped = mapped.filter((c) => c.confidencePercent >= filters.minConfidence!);
  }
  if (filters.sortBy === 'confidence') {
    mapped.sort((a, b) => b.confidencePercent - a.confidencePercent || b.combinedScore - a.combinedScore);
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

