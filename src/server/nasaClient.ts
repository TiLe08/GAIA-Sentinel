import { getCachedNasaMatch, saveCachedNasaMatch } from './db.ts';
import { validateSourceId } from './gaiaClient.ts';
import type { NasaExoplanetMatch } from '../shared/types.ts';

const ALLOWED_NASA_HOST = 'exoplanetarchive.ipac.caltech.edu';
const NASA_TAP_URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync';

function assertAllowedNasaUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' || parsed.hostname !== ALLOWED_NASA_HOST) {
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

async function queryNasaTap(adql: string): Promise<NasaPsCompRow[]> {
  const url = `${NASA_TAP_URL}?query=${encodeURIComponent(adql)}&format=json`;
  assertAllowedNasaUrl(url);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 18000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.0 (Astronomical Research Client)',
      },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      return [];
    }
    const data = (await resp.json()) as unknown;
    return Array.isArray(data) ? (data as NasaPsCompRow[]) : [];
  } catch {
    clearTimeout(timer);
    return [];
  }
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
  if (cached) {
    return cached;
  }

  const checkedAt = new Date().toISOString();

  // 1. Exact Gaia ID match (NASA pscomppars uses gaia_dr3_id and gaia_dr2_id)
  const idQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where gaia_dr3_id='Gaia DR3 ${safeId}' or gaia_dr2_id='Gaia DR2 ${safeId}'`;
  const idRows = await queryNasaTap(idQuery);

  if (idRows.length > 0) {
    const hit = idRows[0];
    const match: NasaExoplanetMatch = {
      matched: true,
      matchMethod: 'gaia_id',
      planetName: hit.pl_name ?? null,
      hostName: hit.hostname ?? null,
      discoveryMethod: hit.discoverymethod ?? null,
      discoveryYear: typeof hit.disc_year === 'number' ? hit.disc_year : null,
      orbitalPeriodDays: typeof hit.pl_orbper === 'number' ? hit.pl_orbper : null,
      planetRadiusEarth: typeof hit.pl_rade === 'number' ? hit.pl_rade : null,
      planetMassEarth: typeof hit.pl_bmasse === 'number' ? hit.pl_bmasse : null,
      equilibriumTempK: typeof hit.pl_eqt === 'number' ? hit.pl_eqt : null,
      separationArcsec: 0,
      checkedAt,
    };
    if (persistCache) saveCachedNasaMatch(safeId, match);
    return match;
  }

  // 2. Precise 6-arcsecond coordinate cross-match fallback (catches DR2-to-DR3 ID reassignments)
  if (Number.isFinite(raDeg) && Number.isFinite(decDeg)) {
    const box = 0.002; // ~7.2 arcsec
    const minRa = (raDeg - box).toFixed(6);
    const maxRa = (raDeg + box).toFixed(6);
    const minDec = (decDeg - box).toFixed(6);
    const maxDec = (decDeg + box).toFixed(6);

    const coneQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where ra between ${minRa} and ${maxRa} and dec between ${minDec} and ${maxDec}`;
    const coneRows = await queryNasaTap(coneQuery);

    let best: { row: NasaPsCompRow; sep: number } | null = null;
    for (const row of coneRows) {
      if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
      const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
      if (sep <= 6.0 && (!best || sep < best.sep)) {
        best = { row, sep };
      }
    }

    if (best) {
      const hit = best.row;
      const match: NasaExoplanetMatch = {
        matched: true,
        matchMethod: 'cone_search',
        planetName: hit.pl_name ?? null,
        hostName: hit.hostname ?? null,
        discoveryMethod: hit.discoverymethod ?? null,
        discoveryYear: typeof hit.disc_year === 'number' ? hit.disc_year : null,
        orbitalPeriodDays: typeof hit.pl_orbper === 'number' ? hit.pl_orbper : null,
        planetRadiusEarth: typeof hit.pl_rade === 'number' ? hit.pl_rade : null,
        planetMassEarth: typeof hit.pl_bmasse === 'number' ? hit.pl_bmasse : null,
        equilibriumTempK: typeof hit.pl_eqt === 'number' ? hit.pl_eqt : null,
        separationArcsec: Number(best.sep.toFixed(2)),
        checkedAt,
      };
      if (persistCache) saveCachedNasaMatch(safeId, match);
      return match;
    }
  }

  const noneMatch: NasaExoplanetMatch = {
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
    checkedAt,
  };
  if (persistCache) saveCachedNasaMatch(safeId, noneMatch);
  return noneMatch;
}

export async function fetchConfirmedPlanetGaiaIds(
  limit = 22
): Promise<Array<{ sourceId: string; planetName: string; discoveryMethod: string }>> {
  const safeLimit = Math.min(Math.max(Math.round(limit), 4), 4000);
  // Fetch confirmed transiting, RV & astrometric planets with Gaia DR3 IDs; broader mag range when scaling to thousands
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
