import Database from 'better-sqlite3';
import fs from 'fs';
import path from 'path';
import type {
  BenchmarkRunRecord,
  CandidateDetail,
  CandidateSummary,
  DspAnalysisResult,
  GaiaStarRecord,
  GeminiDossier,
  MlModelMetrics,
  MlModelRecord,
  MlTrainingSampleRecord,
  NasaExoplanetMatch,
  ScanConfig,
  ScanJobRecord,
  TriageStatus,
} from '../shared/types.ts';

const DATA_DIR = path.resolve(process.cwd(), 'data');
const DB_PATH = path.resolve(DATA_DIR, 'gaia-sentinel.db');

// Ensure resolved database path stays strictly inside DATA_DIR
if (!DB_PATH.startsWith(DATA_DIR + path.sep)) {
  throw new Error('Resolved SQLite database path escapes confined data directory.');
}

fs.mkdirSync(DATA_DIR, { recursive: true });

export const db = new Database(DB_PATH);
db.pragma('journal_mode = WAL');
db.pragma('foreign_keys = ON');
db.pragma('busy_timeout = 5000');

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

export function getDatabaseFilePath(): string {
  return DB_PATH;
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
  return {
    id: String(row.id),
    config: JSON.parse(String(row.config_json)) as ScanConfig,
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
    source_id, job_id, release, primary_class, novelty_status, triage_status,
    dsp_score, ml_score, combined_score, bls_snr, orbital_period_days,
    transit_depth_ppm, planet_radius_earth, companion_min_mass_solar,
    phot_g_mean_mag, teff_k, distance_pc, ra, dec, summary_hypothesis,
    nasa_planet_name, nasa_discovery_method, dsp_json, nasa_json,
    gemini_json, user_notes, created_at, updated_at
  ) VALUES (
    @source_id, @job_id, @release, @primary_class, @novelty_status, @triage_status,
    @dsp_score, @ml_score, @combined_score, @bls_snr, @orbital_period_days,
    @transit_depth_ppm, @planet_radius_earth, @companion_min_mass_solar,
    @phot_g_mean_mag, @teff_k, @distance_pc, @ra, @dec, @summary_hypothesis,
    @nasa_planet_name, @nasa_discovery_method, @dsp_json, @nasa_json,
    @gemini_json, @user_notes, @created_at, @updated_at
  )
  ON CONFLICT(source_id, job_id) DO UPDATE SET
    primary_class = excluded.primary_class,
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

function mapCandidateSummary(row: Record<string, unknown>): CandidateSummary {
  return {
    id: Number(row.id),
    sourceId: String(row.source_id),
    jobId: String(row.job_id),
    release: String(row.release) as CandidateSummary['release'],
    primaryClass: String(row.primary_class) as CandidateSummary['primaryClass'],
    noveltyStatus: String(row.novelty_status) as CandidateSummary['noveltyStatus'],
    triageStatus: String(row.triage_status) as TriageStatus,
    dspScore: Number(row.dsp_score),
    mlScore: row.ml_score !== null && row.ml_score !== undefined ? Number(row.ml_score) : null,
    combinedScore: Number(row.combined_score),
    blsSnr: Number(row.bls_snr ?? 0),
    orbitalPeriodDays: row.orbital_period_days !== null ? Number(row.orbital_period_days) : null,
    transitDepthPpm: row.transit_depth_ppm !== null ? Number(row.transit_depth_ppm) : null,
    planetRadiusEarth: row.planet_radius_earth !== null ? Number(row.planet_radius_earth) : null,
    companionMinMassSolar:
      row.companion_min_mass_solar !== null ? Number(row.companion_min_mass_solar) : null,
    photGMeanMag: row.phot_g_mean_mag !== null ? Number(row.phot_g_mean_mag) : null,
    teffK: row.teff_k !== null ? Number(row.teff_k) : null,
    distancePc: row.distance_pc !== null ? Number(row.distance_pc) : null,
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

  upsertCandidateStmt.run({
    source_id: params.star.sourceId,
    job_id: params.jobId,
    release: params.star.release,
    primary_class: params.dsp.primaryClass,
    novelty_status: params.noveltyStatus,
    triage_status: 'unreviewed',
    dsp_score: Number(params.dsp.dspAnomalyScore.toFixed(2)),
    ml_score: params.mlScore !== null ? Number(params.mlScore.toFixed(4)) : null,
    combined_score: combinedScore,
    bls_snr: Number(params.dsp.blsSnr.toFixed(2)),
    orbital_period_days: params.dsp.physicalEstimates.orbitalPeriodDays,
    transit_depth_ppm: params.dsp.physicalEstimates.transitDepthPpm,
    planet_radius_earth: params.dsp.physicalEstimates.planetRadiusEarth,
    companion_min_mass_solar: params.dsp.physicalEstimates.companionMinMassSolar,
    phot_g_mean_mag: params.star.photGMeanMag,
    teff_k: params.star.teffK,
    distance_pc: params.star.distancePc,
    ra: params.star.ra,
    dec: params.star.dec,
    summary_hypothesis: params.dsp.summaryHypothesis,
    nasa_planet_name: params.nasaMatch.planetName,
    nasa_discovery_method: params.nasaMatch.discoveryMethod,
    dsp_json: JSON.stringify(params.dsp),
    nasa_json: JSON.stringify(params.nasaMatch),
    gemini_json: null,
    user_notes: '',
    created_at: now,
    updated_at: now,
  });

  const existing = getCandidateBySourceJobStmt.get(params.star.sourceId, params.jobId) as
    | { id: number }
    | undefined;
  return existing ? Number(existing.id) : 0;
}

export function listCandidates(filters: {
  primaryClass?: string;
  noveltyStatus?: string;
  triageStatus?: string;
  minScore?: number;
  search?: string;
  sortBy?: string;
  limit?: number;
}): CandidateSummary[] {
  const where: string[] = [];
  const params: unknown[] = [];

  if (filters.primaryClass && filters.primaryClass !== 'all') {
    where.push('primary_class = ?');
    params.push(filters.primaryClass);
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
  if (filters.search && filters.search.trim().length > 0) {
    const q = `%${filters.search.trim()}%`;
    where.push('(source_id LIKE ? OR nasa_planet_name LIKE ? OR summary_hypothesis LIKE ?)');
    params.push(q, q, q);
  }

  const orderMap: Record<string, string> = {
    score: 'combined_score DESC',
    snr: 'bls_snr DESC',
    period: 'orbital_period_days ASC',
    newest: 'updated_at DESC',
  };
  const orderClause = orderMap[filters.sortBy ?? 'score'] ?? 'combined_score DESC';
  const limit = Math.min(Math.max(Number(filters.limit ?? 250), 1), 1000);

  const sql = `
    SELECT * FROM candidates
    ${where.length > 0 ? `WHERE ${where.join(' AND ')}` : ''}
    ORDER BY ${orderClause}
    LIMIT ?
  `;

  const rows = db.prepare(sql).all(...params, limit) as Record<string, unknown>[];
  return rows.map(mapCandidateSummary);
}

export function getCandidateDetail(id: number): CandidateDetail | null {
  const row = getCandidateByIdStmt.get(id) as Record<string, unknown> | undefined;
  if (!row) return null;
  const star = getCachedStar(String(row.source_id));
  if (!star) return null;
  const summary = mapCandidateSummary(row);
  return {
    ...summary,
    star,
    dsp: JSON.parse(String(row.dsp_json)) as DspAnalysisResult,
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

export function getDashboardStats(): {
  totalCachedStars: number;
  totalCandidates: number;
  novelAnomalies: number;
  knownPlanetsMatched: number;
  compactBinaryCandidates: number;
  watchlistCount: number;
  activeJobs: number;
  databasePath: string;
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
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE primary_class = 'compact_binary'`)
    .get() as { c: number };
  const watch = db
    .prepare(`SELECT COUNT(*) AS c FROM candidates WHERE triage_status = 'watchlist'`)
    .get() as { c: number };
  const running = db
    .prepare(`SELECT COUNT(*) AS c FROM scan_jobs WHERE status = 'running'`)
    .get() as { c: number };

  return {
    totalCachedStars: stars.c,
    totalCandidates: cands.c,
    novelAnomalies: novel.c,
    knownPlanetsMatched: known.c,
    compactBinaryCandidates: compact.c,
    watchlistCount: watch.c,
    activeJobs: running.c,
    databasePath: DB_PATH,
  };
}
