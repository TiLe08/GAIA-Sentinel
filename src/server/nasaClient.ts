import { getCachedNasaMatch, saveCachedNasaMatch } from './db.ts';
import { validateSourceId } from './gaiaClient.ts';
import type { ExternalCatalogHit, NasaExoplanetMatch } from '../shared/types.ts';

const ALLOWED_CATALOG_HOSTS = new Set([
  'exoplanetarchive.ipac.caltech.edu',
  'simbad.harvard.edu',
]);
const NASA_TAP_URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync';
const SIMBAD_TAP_URL = 'https://simbad.harvard.edu/simbad/sim-tap/sync';

let simbadCircuitOpenUntil = 0;

function assertAllowedCatalogUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' || !ALLOWED_CATALOG_HOSTS.has(parsed.hostname)) {
    throw new Error(`Blocked request to non-allowlisted host: ${parsed.hostname}`);
  }
  return parsed;
}

function angularSeparationArcsec(ra1Deg: number, dec1Deg: number, ra2Deg: number, dec2Deg: number): number {
  const toRad = Math.PI / 180;
  const dRa = (ra2Deg - ra1Deg) * toRad * Math.cos(((dec1Deg + dec2Deg) * 0.5) * toRad);
  const dDec = (dec2Deg - dec1Deg) * toRad;
  return Math.sqrt(dRa * dRa + dDec * dDec) * (180 / Math.PI) * 3600;
}

interface NasaPsCompRow {
  pl_name?: string;
  hostname?: string;
  discoverymethod?: string;
  disc_year?: number;
  pl_orbper?: number;
  pl_rade?: number;
  pl_bmasse?: number;
  pl_eqt?: number;
  ra?: number;
  dec?: number;
  gaia_id?: string;
}

interface TessToiRow {
  toi?: number | string;
  tfopwg_disp?: string;
  pl_orbper?: number;
  pl_rade?: number;
  ra?: number;
  dec?: number;
}

interface KeplerKoiRow {
  kepoi_name?: string;
  kepler_name?: string;
  koi_disposition?: string;
  koi_period?: number;
  koi_prad?: number;
  ra?: number;
  dec?: number;
}

async function queryNasaTap<T = NasaPsCompRow>(adql: string, timeoutMs = 12000): Promise<T[]> {
  const url = `${NASA_TAP_URL}?query=${encodeURIComponent(adql)}&format=json`;
  assertAllowedCatalogUrl(url);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.2 (Astronomical Research Client)',
      },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      return [];
    }
    const data = (await resp.json()) as unknown;
    return Array.isArray(data) ? (data as T[]) : [];
  } catch {
    clearTimeout(timer);
    return [];
  }
}

function classifySimbadOtype(rawOtype: string, label: string): {
  category: ExternalCatalogHit['category'];
  readableType: string;
} {
  const code = rawOtype.trim();
  const upper = code.toUpperCase();
  const readable = label.trim() || code || 'Catalogued Source';

  if (/^(BD\*|BD\?|SUBS)/.test(upper) || /brown dwarf/i.test(readable)) {
    return { category: 'brown_dwarf', readableType: readable };
  }
  if (/^(PL|PL\?)/.test(upper) || /planet/i.test(readable)) {
    return { category: 'planet_candidate', readableType: readable };
  }
  if (/^(BH|BH\?|NS|NS\?|PSR|WD\*|WD\?|CV\*|XB|LMX|HMX|DN\*|NO\*|SY\*)/.test(upper) || /(black hole|neutron|pulsar|white dwarf|cataclysmic|x-ray binary)/i.test(readable)) {
    return { category: 'compact_remnant', readableType: readable };
  }
  if (/^(SB\*|EB\*|\*\*|EL\*|BY\*|RS\*|AL\*|WU\*|BE\*|RO\*|MUL)/.test(upper) || /(binary|double|multiple|eclipsing|spectroscopic)/i.test(readable)) {
    return { category: 'binary_multiple', readableType: readable };
  }
  if (/^(V\*|RR\*|CE\*|DS\*|MI\*|LP\*|PU\*|FL\*|OR\*|TT\*|UX\*|Y\*O|Y\*\?)/.test(upper) || /(variable|pulsat|flare|dipper|t tauri|young stellar|rr lyrae|cepheid)/i.test(readable)) {
    return { category: 'variable_star', readableType: readable };
  }
  if (/^(EM\*|BE\*|WR\*|C\*|S\*|BA\*|CH\*|CP\*|AM\*|AP\*|PE\*)/.test(upper) || /(emission|peculiar|carbon|wolf-rayet|chemically)/i.test(readable)) {
    return { category: 'spectral_peculiar', readableType: readable };
  }
  return { category: 'stellar', readableType: readable };
}

async function querySimbadCrossMatch(
  raDeg: number,
  decDeg: number
): Promise<ExternalCatalogHit[]> {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return [];
  if (Date.now() < simbadCircuitOpenUntil) return [];

  const adql = `SELECT TOP 3 b.main_id, b.otype, o.label, b.sp_type, b.nbref, b.ra, b.dec FROM basic AS b LEFT JOIN otypedef AS o ON b.otype = o.otype WHERE 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', ${raDeg.toFixed(6)}, ${decDeg.toFixed(6)}, 0.0025))`;
  const url = `${SIMBAD_TAP_URL}?REQUEST=doQuery&LANG=ADQL&FORMAT=json&QUERY=${encodeURIComponent(adql)}`;
  assertAllowedCatalogUrl(url);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 7000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.2 (Astronomical Research Client)',
      },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      if (resp.status === 502 || resp.status === 503 || resp.status === 429) {
        simbadCircuitOpenUntil = Date.now() + 30 * 60 * 1000;
      }
      return [];
    }
    const text = await resp.text();
    if (!text || text.trim().startsWith('<')) {
      simbadCircuitOpenUntil = Date.now() + 30 * 60 * 1000;
      return [];
    }
    const parsed = JSON.parse(text) as { metadata?: Array<{ name: string }>; data?: Array<Array<unknown>> };
    if (!Array.isArray(parsed.metadata) || !Array.isArray(parsed.data)) return [];
    const cols = parsed.metadata.map((m) => m.name.toLowerCase());

    const hits: ExternalCatalogHit[] = [];
    for (const row of parsed.data) {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < cols.length; i++) obj[cols[i]] = row[i];
      const mainId = typeof obj.main_id === 'string' ? obj.main_id.trim() : '';
      const otype = typeof obj.otype === 'string' ? obj.otype.trim() : '';
      const label = typeof obj.label === 'string' ? obj.label.trim() : '';
      const spType = typeof obj.sp_type === 'string' && obj.sp_type.trim() ? obj.sp_type.trim() : null;
      const nbref = typeof obj.nbref === 'number' ? obj.nbref : null;
      const sRa = typeof obj.ra === 'number' ? obj.ra : null;
      const sDec = typeof obj.dec === 'number' ? obj.dec : null;
      if (!mainId || sRa === null || sDec === null) continue;
      const sep = angularSeparationArcsec(raDeg, decDeg, sRa, sDec);
      if (sep > 8.0) continue;

      const { category, readableType } = classifySimbadOtype(otype, label);
      const detailParts: string[] = [];
      if (otype) detailParts.push(otype);
      if (spType) detailParts.push(spType);
      if (nbref !== null && nbref > 0) detailParts.push(`${nbref} refs`);

      hits.push({
        catalog: 'SIMBAD',
        identifier: mainId,
        objectType: readableType,
        category,
        disposition: otype || null,
        details: detailParts.length > 0 ? detailParts.join(' · ') : null,
        separationArcsec: Number(sep.toFixed(2)),
      });
    }
    hits.sort((a, b) => (a.separationArcsec ?? 99) - (b.separationArcsec ?? 99));
    return hits.slice(0, 1);
  } catch {
    clearTimeout(timer);
    simbadCircuitOpenUntil = Date.now() + 30 * 60 * 1000;
    return [];
  }
}

async function queryTessToiCrossMatch(raDeg: number, decDeg: number): Promise<ExternalCatalogHit[]> {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return [];
  const box = 0.0025; // ~9 arcsec
  const adql = `select toi,tfopwg_disp,pl_orbper,pl_rade,ra,dec from toi where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
  const rows = await queryNasaTap<TessToiRow>(adql, 8000);
  let best: { row: TessToiRow; sep: number } | null = null;
  for (const row of rows) {
    if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
    const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
    if (sep <= 8.0 && (!best || sep < best.sep)) best = { row, sep };
  }
  if (!best) return [];
  const disp = (best.row.tfopwg_disp ?? 'PC').toUpperCase();
  const category: ExternalCatalogHit['category'] =
    disp === 'CP' || disp === 'KP'
      ? 'planet_confirmed'
      : disp === 'FP' || disp === 'FA'
        ? 'binary_multiple'
        : 'planet_candidate';
  const details: string[] = [];
  if (typeof best.row.pl_orbper === 'number') details.push(`P=${best.row.pl_orbper.toFixed(2)} d`);
  if (typeof best.row.pl_rade === 'number') details.push(`Rp=${best.row.pl_rade.toFixed(1)} R⊕`);
  return [
    {
      catalog: 'TESS TOI',
      identifier: `TOI-${best.row.toi}`,
      objectType: disp === 'FP' ? 'TESS False Positive' : 'TESS Object of Interest',
      category,
      disposition: disp,
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: Number(best.sep.toFixed(2)),
    },
  ];
}

async function queryKeplerKoiCrossMatch(raDeg: number, decDeg: number): Promise<ExternalCatalogHit[]> {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return [];
  // Kepler primary field lies roughly RA 279..303, Dec 36..53 — skip instantly outside it
  if (raDeg < 275 || raDeg > 306 || decDeg < 34 || decDeg > 55) return [];
  const box = 0.0025;
  const adql = `select kepoi_name,kepler_name,koi_disposition,koi_period,koi_prad,ra,dec from cumulative where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
  const rows = await queryNasaTap<KeplerKoiRow>(adql, 8000);
  let best: { row: KeplerKoiRow; sep: number } | null = null;
  for (const row of rows) {
    if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
    const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
    if (sep <= 8.0 && (!best || sep < best.sep)) best = { row, sep };
  }
  if (!best) return [];
  const disp = (best.row.koi_disposition ?? 'CANDIDATE').toUpperCase();
  const category: ExternalCatalogHit['category'] =
    disp === 'CONFIRMED'
      ? 'planet_confirmed'
      : disp === 'FALSE POSITIVE'
        ? 'binary_multiple'
        : 'planet_candidate';
  const details: string[] = [];
  if (typeof best.row.koi_period === 'number') details.push(`P=${best.row.koi_period.toFixed(2)} d`);
  if (typeof best.row.koi_prad === 'number') details.push(`Rp=${best.row.koi_prad.toFixed(1)} R⊕`);
  return [
    {
      catalog: 'Kepler KOI',
      identifier: best.row.kepler_name || best.row.kepoi_name || 'KOI',
      objectType: disp === 'FALSE POSITIVE' ? 'Kepler False Positive' : 'Kepler Object of Interest',
      category,
      disposition: disp,
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: Number(best.sep.toFixed(2)),
    },
  ];
}

export async function crossMatchNasaExoplanetArchive(
  sourceId: string,
  raDeg: number,
  decDeg: number,
  options?: { persistCache?: boolean }
): Promise<NasaExoplanetMatch> {
  const persistCache = options?.persistCache !== false;
  const safeId = validateSourceId(sourceId);
  const cached = getCachedNasaMatch(safeId);
  if (cached && Array.isArray(cached.catalogHits)) {
    return cached;
  }

  const checkedAt = new Date().toISOString();
  const catalogHits: ExternalCatalogHit[] = [];

  // Run NASA Confirmed Planets, TESS TOI, Kepler KOI, and SIMBAD feature catalogues in parallel
  const idQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where gaia_dr3_id='Gaia DR3 ${safeId}' or gaia_dr2_id='Gaia DR2 ${safeId}'`;

  const [idRows, toiHits, koiHits, simbadHits] = await Promise.all([
    queryNasaTap<NasaPsCompRow>(idQuery),
    queryTessToiCrossMatch(raDeg, decDeg),
    queryKeplerKoiCrossMatch(raDeg, decDeg),
    querySimbadCrossMatch(raDeg, decDeg),
  ]);

  let nasaHitRow: NasaPsCompRow | null = null;
  let nasaMatchMethod: NasaExoplanetMatch['matchMethod'] = 'none';
  let nasaSepArcsec: number | null = null;

  if (idRows.length > 0) {
    nasaHitRow = idRows[0];
    nasaMatchMethod = 'gaia_id';
    nasaSepArcsec = 0;
  } else if (Number.isFinite(raDeg) && Number.isFinite(decDeg)) {
    const box = 0.002; // ~7.2 arcsec
    const coneQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
    const coneRows = await queryNasaTap<NasaPsCompRow>(coneQuery);

    let best: { row: NasaPsCompRow; sep: number } | null = null;
    for (const row of coneRows) {
      if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
      const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
      if (sep <= 6.0 && (!best || sep < best.sep)) {
        best = { row, sep };
      }
    }
    if (best) {
      nasaHitRow = best.row;
      nasaMatchMethod = 'cone_search';
      nasaSepArcsec = Number(best.sep.toFixed(2));
    }
  }

  if (nasaHitRow) {
    const details: string[] = [];
    if (nasaHitRow.discoverymethod) details.push(nasaHitRow.discoverymethod);
    if (typeof nasaHitRow.disc_year === 'number') details.push(String(nasaHitRow.disc_year));
    catalogHits.push({
      catalog: 'NASA Confirmed',
      identifier: nasaHitRow.pl_name ?? nasaHitRow.hostname ?? `Gaia ${safeId}`,
      objectType: 'Confirmed Exoplanet',
      category: 'planet_confirmed',
      disposition: 'CONFIRMED',
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: nasaSepArcsec,
    });
  }

  catalogHits.push(...toiHits, ...koiHits, ...simbadHits);

  const match: NasaExoplanetMatch = nasaHitRow
    ? {
        matched: true,
        matchMethod: nasaMatchMethod,
        planetName: nasaHitRow.pl_name ?? null,
        hostName: nasaHitRow.hostname ?? null,
        discoveryMethod: nasaHitRow.discoverymethod ?? null,
        discoveryYear: typeof nasaHitRow.disc_year === 'number' ? nasaHitRow.disc_year : null,
        orbitalPeriodDays: typeof nasaHitRow.pl_orbper === 'number' ? nasaHitRow.pl_orbper : null,
        planetRadiusEarth: typeof nasaHitRow.pl_rade === 'number' ? nasaHitRow.pl_rade : null,
        planetMassEarth: typeof nasaHitRow.pl_bmasse === 'number' ? nasaHitRow.pl_bmasse : null,
        equilibriumTempK: typeof nasaHitRow.pl_eqt === 'number' ? nasaHitRow.pl_eqt : null,
        separationArcsec: nasaSepArcsec,
        catalogHits,
        checkedAt,
      }
    : {
        matched: false,
        matchMethod: 'none',
        planetName: null,
        hostName: null,
        discoveryMethod: null,
        discoveryYear: null,
        orbitalPeriodDays: null,
        planetRadiusEarth: null,
        planetMassEarth: null,
        equilibriumTempK: null,
        separationArcsec: null,
        catalogHits,
        checkedAt,
      };

  if (persistCache) saveCachedNasaMatch(safeId, match);
  return match;
}

export async function fetchConfirmedPlanetGaiaIds(
  limit = 22
): Promise<Array<{ sourceId: string; planetName: string; discoveryMethod: string }>> {
  const safeLimit = Math.min(Math.max(Math.round(limit), 4), 4000);
  const magClause = safeLimit > 200 ? 'sy_gaiamag between 5.0 and 16.5' : 'sy_gaiamag between 7.0 and 14.5';
  const periodClause = safeLimit > 200 ? 'pl_orbper between 0.3 and 400' : 'pl_orbper between 0.5 and 35';
  const adql = `select top ${Math.min(6000, Math.round(safeLimit * 1.4))} gaia_dr3_id,pl_name,discoverymethod from pscomppars where gaia_dr3_id is not null and ${magClause} and ${periodClause} and discoverymethod in ('Transit','Radial Velocity','Astrometry') order by pl_rade desc`;
  const rows = await queryNasaTap(adql);

  const seen = new Set<string>();
  const results: Array<{ sourceId: string; planetName: string; discoveryMethod: string }> = [];

  for (const row of rows) {
    const rawGaia = (row as Record<string, unknown>).gaia_dr3_id;
    if (typeof rawGaia !== 'string') continue;
    const match = rawGaia.match(/(\d{10,20})/);
    if (!match) continue;
    try {
      const sourceId = validateSourceId(match[1]);
      if (seen.has(sourceId)) continue;
      seen.add(sourceId);
      results.push({
        sourceId,
        planetName: typeof row.pl_name === 'string' ? row.pl_name : `NASA Host ${sourceId.slice(-6)}`,
        discoveryMethod: typeof row.discoverymethod === 'string' ? row.discoverymethod : 'Transit',
      });
      if (results.length >= safeLimit) break;
    } catch {
      continue;
    }
  }

  return results;
}
