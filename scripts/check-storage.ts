// Offline check of the storage janitor (src/server/storage.ts) on a throw-away database.
// Run with: npm run check:storage   (does NOT touch your real data/ folder)
import fs from 'fs';
import os from 'os';
import path from 'path';

const work = fs.mkdtempSync(path.join(os.tmpdir(), 'gaia-storage-check-'));
process.chdir(work);
process.env.GAIA_MAX_DB_MB = '100000';
process.env.GAIA_MIN_FREE_DISK_MB = '0';

const { db } = await import('../src/server/db.ts');
const storage = await import('../src/server/storage.ts');

let failures = 0;
function check(label: string, ok: boolean) {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}`);
  if (!ok) failures++;
}

const old = new Date(Date.now() - 3600_000).toISOString();
const now = new Date().toISOString();
const big = 'x'.repeat(100_000); // stand-in for a downloaded light curve / DSP result
const insStar = db.prepare(`INSERT INTO gaia_stars VALUES (?, 'gaiadr3', ?, ?)`);
const insCand = db.prepare(`INSERT INTO candidates (source_id, job_id, release, primary_class, novelty_status, triage_status,
  dsp_score, combined_score, ra, dec, summary_hypothesis, dsp_json, nasa_json, gemini_json, user_notes, created_at, updated_at)
  VALUES (?, 'job1', 'gaiadr3', ?, ?, ?, 1, ?, 0, 0, 's', ?, '{}', NULL, ?, ?, ?)`);
let nextId = 1;
function add(cls: string, o: { t?: string; triage?: string; notes?: string; novelty?: string; score?: number } = {}) {
  const sid = String(nextId++);
  const t = o.t ?? old;
  insStar.run(sid, big, t);
  insCand.run(sid, cls, o.novelty ?? 'novel', o.triage ?? 'unreviewed', o.score ?? 10, big, o.notes ?? '', t, t);
  return sid;
}
const hasCand = (s: string) => Boolean(db.prepare('SELECT 1 FROM candidates WHERE source_id = ?').get(s));
const hasStar = (s: string) => Boolean(db.prepare('SELECT 1 FROM gaia_stars WHERE source_id = ?').get(s));

db.exec('BEGIN');
db.prepare(`INSERT INTO scan_jobs (id, config_json, created_at, updated_at) VALUES ('job1', '{}', ?, ?)`).run(old, old);
const oldQuiet = Array.from({ length: 300 }, () => add('quiet_star'));
const freshQuiet = add('quiet_star', { t: now });
const notedQuiet = add('quiet_star', { notes: 'look again' });
const knownPlanet = add('quiet_star', { novelty: 'known_planet' });
const watched = add('transit_planet', { triage: 'watchlist', score: 0 });
const detections = Array.from({ length: 100 }, (_, i) => add(i % 2 ? 'eclipsing_binary' : 'transit_planet', { score: 20 + i }));
insStar.run('orphan', big, old);
for (let i = 0; i < 300; i++) {
  db.prepare(`INSERT INTO scan_checkpoints (job_id, batch_index, last_source_id, stars_in_batch, anomalies_in_batch, created_at)
    VALUES ('job1', ?, '1', 1, 0, ?)`).run(i, old);
}
db.exec('COMMIT');

const before = storage.getDbFileBytes();
await storage.startStorageJanitor(9999);
const after = storage.getDbFileBytes();

check('nothing is dropped while under the size limit', oldQuiet.every((s) => hasCand(s) && hasStar(s)));
check('detections are kept with their raw data', detections.every((s) => hasCand(s) && hasStar(s)));
check('orphaned downloads are deleted', !hasStar('orphan'));
check('checkpoints capped per job', Number((db.prepare('SELECT COUNT(*) AS c FROM scan_checkpoints').get() as { c: number }).c) === 200);
check(`file shrinks on disk (${(before / 1e6).toFixed(0)} MB -> ${(after / 1e6).toFixed(0)} MB)`, after < before);

// Size limit: lower it below the current size and check the weakest untouched detections go first.
process.env.GAIA_MAX_DB_MB = '50';
db.exec('BEGIN');
const extra = Array.from({ length: 300 }, (_, i) => add('dust_dipper', { score: 200 + i }));
db.exec('COMMIT');
await storage.runStorageCleanup();
const limit = 50 * 1024 * 1024;
check('database back under the size limit', storage.getDbUsedBytes() <= limit);
check('watch-listed detection survives the size limit', hasCand(watched));
check('quiet star with your notes survives the size limit', hasCand(notedQuiet));
check('known-planet match survives the size limit', hasCand(knownPlanet) && hasStar(knownPlanet));
check('old quiet stars are dropped first', oldQuiet.every((s) => !hasCand(s) && !hasStar(s)));
check('a star analysed in the last 30 minutes is left alone', hasCand(freshQuiet));
check('eclipsing binaries are dropped before other detections', detections.filter((_, i) => i % 2).every((s) => !hasCand(s)));
check('highest-scoring detections survive', hasCand(extra[extra.length - 1]));

// Free-disk guard
process.env.GAIA_MIN_FREE_DISK_MB = String(Number.MAX_SAFE_INTEGER / 1024 / 1024);
check('scans pause when the drive is nearly full', (await storage.ensureStorageHeadroom()) !== null);

db.close();
fs.rmSync(work, { recursive: true, force: true });
console.log(failures === 0 ? '\nAll storage checks passed.' : `\n${failures} storage check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);
