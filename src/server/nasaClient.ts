import { getCachedNasaMatch, saveCachedNasaMatch } from './db.ts';
import { validateSourceId } from './gaiaClient.ts';
import type {
  AnomalyClass,
  DetectedPlanetaryBody,
  ExternalCatalogHit,
  GaiaStarRecord,
  KnownCatalogPlanet,
  NasaExoplanetMatch,
  NoveltyStatus,
} from '../shared/types.ts';

const ALLOWED_CATALOG_HOSTS = new Set([
  'exoplanetarchive.ipac.caltech.edu',
  'simbad.harvard.edu',
  'gea.esac.esa.int',
]);
const NASA_TAP_URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync';
const SIMBAD_TAP_URL = 'https://simbad.harvard.edu/simbad/sim-tap/sync';
const ESA_GAIA_TAP_URL = 'https://gea.esac.esa.int/tap-server/tap/sync';

let simbadCircuitOpenUntil = 0;
let esaCatalogCircuitOpenUntil = 0;

interface GaiaDr4BhEntry {
  sourceId: string;
  name: string | null;
  candidateId: string;
  confidenceLevel: number; // 1 = confirmed dormant BH, 2 = candidate, 3 = refuted
  m2Solar: number | null;
  periodDays: number | null;
  eccentricity: number | null;
  refuteReason: string | null;
  objectType?: string;
}

/**
 * Authoritative built-in seed of all 26 confirmed Gaia DR4 Dormant Black Holes
 * (gaiadr4.bh_two_body_orbit, Mazeh / Panuzzo / El-Badry et al. 2026) plus Gaia NS1
 * so duplicates are caught immediately even if ESA TAP is momentarily unreachable.
 */
const BUILTIN_DORMANT_COMPACT_OBJECTS: GaiaDr4BhEntry[] = [
  { sourceId: '4373465352415301632', name: 'Gaia-BH1', candidateId: 'Gaia-BHOI-001', confidenceLevel: 1, m2Solar: 9.62, periodDays: 185.59, eccentricity: 0.45, refuteReason: null },
  { sourceId: '5870569352746779008', name: 'Gaia-BH2', candidateId: 'Gaia-BHOI-002', confidenceLevel: 1, m2Solar: 8.94, periodDays: 1276.85, eccentricity: 0.52, refuteReason: null },
  { sourceId: '4318465066420528000', name: 'Gaia-BH3', candidateId: 'Gaia-BHOI-003', confidenceLevel: 1, m2Solar: 32.7, periodDays: 4399.63, eccentricity: 0.73, refuteReason: null },
  { sourceId: '6081751760764752640', name: 'Gaia-BH4', candidateId: 'Gaia-BHOI-004', confidenceLevel: 1, m2Solar: 8.29, periodDays: 1.88, eccentricity: null, refuteReason: null },
  { sourceId: '269409795101728128', name: 'Gaia-BH5', candidateId: 'Gaia-BHOI-005', confidenceLevel: 1, m2Solar: 12.84, periodDays: 1174.46, eccentricity: null, refuteReason: null },
  { sourceId: '482419939396318208', name: 'Gaia-BH6', candidateId: 'Gaia-BHOI-006', confidenceLevel: 1, m2Solar: 9.80, periodDays: 2950.68, eccentricity: null, refuteReason: null },
  { sourceId: '1107730481491145216', name: 'Gaia-BH7', candidateId: 'Gaia-BHOI-007', confidenceLevel: 1, m2Solar: 14.30, periodDays: 1821.13, eccentricity: null, refuteReason: null },
  { sourceId: '1857856724589659776', name: 'Gaia-BH8', candidateId: 'Gaia-BHOI-008', confidenceLevel: 1, m2Solar: 11.01, periodDays: 1828.48, eccentricity: null, refuteReason: null },
  { sourceId: '1967933059893033472', name: 'Gaia-BH9', candidateId: 'Gaia-BHOI-009', confidenceLevel: 1, m2Solar: 10.23, periodDays: 1333.26, eccentricity: null, refuteReason: null },
  { sourceId: '2047645660063606144', name: 'Gaia-BH10', candidateId: 'Gaia-BHOI-010', confidenceLevel: 1, m2Solar: 8.88, periodDays: 1820.08, eccentricity: null, refuteReason: null },
  { sourceId: '2078568806098099840', name: 'Gaia-BH11', candidateId: 'Gaia-BHOI-011', confidenceLevel: 1, m2Solar: 7.87, periodDays: 164.13, eccentricity: null, refuteReason: null },
  { sourceId: '2898663433685425024', name: 'Gaia-BH12', candidateId: 'Gaia-BHOI-012', confidenceLevel: 1, m2Solar: 9.40, periodDays: 1790.25, eccentricity: null, refuteReason: null },
  { sourceId: '3454703849879783936', name: 'Gaia-BH13', candidateId: 'Gaia-BHOI-013', confidenceLevel: 1, m2Solar: 6.03, periodDays: 1147.35, eccentricity: null, refuteReason: null },
  { sourceId: '4103755493819511168', name: 'Gaia-BH14', candidateId: 'Gaia-BHOI-014', confidenceLevel: 1, m2Solar: 9.74, periodDays: 1236.98, eccentricity: null, refuteReason: null },
  { sourceId: '4144158418573343744', name: 'Gaia-BH15', candidateId: 'Gaia-BHOI-015', confidenceLevel: 1, m2Solar: 37.40, periodDays: 2620.75, eccentricity: null, refuteReason: null },
  { sourceId: '4235627310590648832', name: 'Gaia-BH16', candidateId: 'Gaia-BHOI-016', confidenceLevel: 1, m2Solar: 7.59, periodDays: 925.48, eccentricity: null, refuteReason: null },
  { sourceId: '4306674419080509312', name: 'Gaia-BH17', candidateId: 'Gaia-BHOI-017', confidenceLevel: 1, m2Solar: 7.82, periodDays: 21.65, eccentricity: null, refuteReason: null },
  { sourceId: '4631221011454900864', name: 'Gaia-BH18', candidateId: 'Gaia-BHOI-018', confidenceLevel: 1, m2Solar: 17.23, periodDays: 1901.82, eccentricity: null, refuteReason: null },
  { sourceId: '4649839827835173120', name: 'Gaia-BH19', candidateId: 'Gaia-BHOI-019', confidenceLevel: 1, m2Solar: 7.05, periodDays: 621.99, eccentricity: null, refuteReason: null },
  { sourceId: '4794771545020267136', name: 'Gaia-BH20', candidateId: 'Gaia-BHOI-020', confidenceLevel: 1, m2Solar: 7.82, periodDays: 585.95, eccentricity: null, refuteReason: null },
  { sourceId: '4967649197068254080', name: 'Gaia-BH21', candidateId: 'Gaia-BHOI-021', confidenceLevel: 1, m2Solar: 10.24, periodDays: 172.78, eccentricity: null, refuteReason: null },
  { sourceId: '5318768172295153664', name: 'Gaia-BH22', candidateId: 'Gaia-BHOI-022', confidenceLevel: 1, m2Solar: 12.14, periodDays: 104.20, eccentricity: null, refuteReason: null },
  { sourceId: '5370984769776187008', name: 'Gaia-BH23', candidateId: 'Gaia-BHOI-023', confidenceLevel: 1, m2Solar: 7.49, periodDays: 2143.75, eccentricity: null, refuteReason: null },
  { sourceId: '5599968713481553664', name: 'Gaia-BH24', candidateId: 'Gaia-BHOI-024', confidenceLevel: 1, m2Solar: 9.16, periodDays: 2116.83, eccentricity: null, refuteReason: null },
  { sourceId: '5842914917272391424', name: 'Gaia-BH25', candidateId: 'Gaia-BHOI-025', confidenceLevel: 1, m2Solar: 7.37, periodDays: 1396.83, eccentricity: null, refuteReason: null },
  { sourceId: '6905816175086865792', name: 'Gaia-BH26', candidateId: 'Gaia-BHOI-026', confidenceLevel: 1, m2Solar: 8.13, periodDays: 1984.44, eccentricity: null, refuteReason: null },
  { sourceId: '6328149636482597888', name: 'Gaia-NS1', candidateId: 'Gaia-NS1', confidenceLevel: 1, m2Solar: 1.90, periodDays: 731.0, eccentricity: 0.12, refuteReason: null, objectType: 'Confirmed Dormant Neutron Star Binary (El-Badry+2024)' },
];

// In-memory full index of gaiadr4.bh_two_body_orbit (all ~126 confirmed/candidate/refuted BH rows)
let dr4BhCatalogMap: Map<string, GaiaDr4BhEntry> | null = null;
let dr4BhCatalogLoadedAt = 0;
let dr4BhCatalogLoading: Promise<Map<string, GaiaDr4BhEntry>> | null = null;

function buildSeededBhMap(): Map<string, GaiaDr4BhEntry> {
  const map = new Map<string, GaiaDr4BhEntry>();
  for (const entry of BUILTIN_DORMANT_COMPACT_OBJECTS) {
    map.set(entry.sourceId, entry);
  }
  return map;
}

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
        'User-Agent': 'GaiaSentinel/1.3 (Astronomical Research Client)',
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

async function queryEsaTapJson(adql: string, timeoutMs = 8000): Promise<Array<Record<string, unknown>>> {
  if (Date.now() < esaCatalogCircuitOpenUntil) return [];
  const url = `${ESA_GAIA_TAP_URL}?REQUEST=doQuery&LANG=ADQL&FORMAT=json&QUERY=${encodeURIComponent(adql)}`;
  assertAllowedCatalogUrl(url);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.3 (Astronomical Research Client)',
      },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      if (resp.status === 429 || resp.status === 502 || resp.status === 503) {
        esaCatalogCircuitOpenUntil = Date.now() + 15 * 60 * 1000;
      }
      return [];
    }
    const text = await resp.text();
    if (!text || text.trim().startsWith('<')) return [];
    const parsed = JSON.parse(text) as {
      metadata?: Array<{ name: string }>;
      data?: Array<Array<unknown>>;
    };
    if (!Array.isArray(parsed.metadata) || !Array.isArray(parsed.data)) return [];
    const cols = parsed.metadata.map((m) => m.name.toLowerCase());
    return parsed.data.map((row) => {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < cols.length; i++) obj[cols[i]] = row[i];
      return obj;
    });
  } catch {
    clearTimeout(timer);
    esaCatalogCircuitOpenUntil = Date.now() + 10 * 60 * 1000;
    return [];
  }
}

/**
 * Loads the complete gaiadr4.bh_two_body_orbit table (~126 rows: 26 confirmed dormant black holes +
 * ~100 candidates/refuted systems) once per 6 hours into memory, merged over the built-in seed.
 */
async function getGaiaDr4BhCatalog(): Promise<Map<string, GaiaDr4BhEntry>> {
  const now = Date.now();
  if (dr4BhCatalogMap && now - dr4BhCatalogLoadedAt < 6 * 60 * 60 * 1000) {
    return dr4BhCatalogMap;
  }
  if (dr4BhCatalogLoading) return dr4BhCatalogLoading;

  dr4BhCatalogLoading = (async () => {
    const map = buildSeededBhMap();
    const rows = await queryEsaTapJson(
      `SELECT source_id, gaia_black_hole_name, gaia_black_hole_candidate_id, confidence_level, m2, period, eccentricity, refute_reason FROM gaiadr4.bh_two_body_orbit`,
      10000
    );
    for (const r of rows) {
      const rawId = r.source_id !== null && r.source_id !== undefined ? String(r.source_id).trim() : '';
      if (!/^\d{8,20}$/.test(rawId)) continue;
      const confLevel = typeof r.confidence_level === 'number' ? r.confidence_level : 2;
      const name = typeof r.gaia_black_hole_name === 'string' && r.gaia_black_hole_name.trim() ? r.gaia_black_hole_name.trim() : null;
      const candidateId =
        typeof r.gaia_black_hole_candidate_id === 'string' && r.gaia_black_hole_candidate_id.trim()
          ? r.gaia_black_hole_candidate_id.trim()
          : name ?? `Gaia-BH-${rawId.slice(-6)}`;
      map.set(rawId, {
        sourceId: rawId,
        name,
        candidateId,
        confidenceLevel: confLevel,
        m2Solar: typeof r.m2 === 'number' && Number.isFinite(r.m2) ? r.m2 : null,
        periodDays: typeof r.period === 'number' && Number.isFinite(r.period) ? r.period : null,
        eccentricity: typeof r.eccentricity === 'number' && Number.isFinite(r.eccentricity) ? r.eccentricity : null,
        refuteReason: typeof r.refute_reason === 'string' && r.refute_reason.trim() ? r.refute_reason.trim() : null,
      });
    }
    dr4BhCatalogMap = map;
    dr4BhCatalogLoadedAt = Date.now();
    dr4BhCatalogLoading = null;
    return map;
  })();

  return dr4BhCatalogLoading;
}

/**
 * Checks Gaia DR4 official discovery tables to prevent rediscovering already-published
 * dormant black holes (gaiadr4.bh_two_body_orbit), ellipsoidal/photometric compact companions
 * (gaiadr4.vari_compact_companion), and Gaia DR4 exoplanet candidates (gaiadr4.gaia_exoplanet_candidates).
 */
async function queryGaiaDr4CatalogCrossMatch(safeId: string): Promise<ExternalCatalogHit[]> {
  const hits: ExternalCatalogHit[] = [];

  const [bhMap, compactRows, exoRows] = await Promise.all([
    getGaiaDr4BhCatalog(),
    queryEsaTapJson(
      `SELECT TOP 1 source_id, period, mod_min_mass_ratio, mod_min_mass_ratio_one_sigma FROM gaiadr4.vari_compact_companion WHERE source_id = ${safeId}`,
      6000
    ),
    queryEsaTapJson(
      `SELECT TOP 1 source_id, gaia_confirmed_id, gaia_candidate_id, known_system, origin, solution_type, comments FROM gaiadr4.gaia_exoplanet_candidates WHERE source_id = ${safeId}`,
      6000
    ),
  ]);

  const bh = bhMap.get(safeId);
  if (bh) {
    const details: string[] = [];
    if (bh.m2Solar !== null) details.push(`M2=${bh.m2Solar.toFixed(2)} M☉`);
    if (bh.periodDays !== null) details.push(`P=${bh.periodDays.toFixed(1)} d`);
    if (bh.eccentricity !== null) details.push(`e=${bh.eccentricity.toFixed(2)}`);
    if (bh.refuteReason) details.push(`Refuted: ${bh.refuteReason}`);

    if (bh.confidenceLevel === 1) {
      hits.push({
        catalog: 'Gaia DR4 BH',
        identifier: bh.name ?? bh.candidateId,
        objectType: bh.objectType ?? 'Confirmed Dormant Black Hole Binary (Gaia DR4)',
        category: 'compact_remnant',
        disposition: 'CONFIRMED_BH',
        details: details.length > 0 ? details.join(' · ') : null,
        separationArcsec: 0,
      });
    } else if (bh.confidenceLevel === 2) {
      hits.push({
        catalog: 'Gaia DR4 BH',
        identifier: bh.name ?? bh.candidateId,
        objectType: 'Gaia DR4 Dormant Black Hole Candidate',
        category: 'compact_remnant',
        disposition: 'CANDIDATE_BH',
        details: details.length > 0 ? details.join(' · ') : null,
        separationArcsec: 0,
      });
    } else {
      hits.push({
        catalog: 'Gaia DR4 BH',
        identifier: bh.candidateId,
        objectType: 'Gaia DR4 Refuted BH Candidate',
        category: 'binary_multiple',
        disposition: 'REFUTED_BH',
        details: details.length > 0 ? details.join(' · ') : null,
        separationArcsec: 0,
      });
    }
  }

  if (compactRows.length > 0) {
    const row = compactRows[0];
    const p = typeof row.period === 'number' && Number.isFinite(row.period) ? row.period : null;
    const q = typeof row.mod_min_mass_ratio === 'number' && Number.isFinite(row.mod_min_mass_ratio) ? row.mod_min_mass_ratio : null;
    const details: string[] = [];
    if (p !== null) details.push(`P=${p.toFixed(3)} d`);
    if (q !== null) details.push(`q_min=${q.toFixed(2)}`);
    hits.push({
      catalog: 'Gaia DR4 Compact',
      identifier: `DR4-VCC ${safeId.slice(-8)}`,
      objectType: 'Gaia DR4 Compact Companion Candidate (vari_compact_companion)',
      category: 'compact_remnant',
      disposition: 'COMPACT_CANDIDATE',
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: 0,
    });
  }

  if (exoRows.length > 0) {
    const row = exoRows[0];
    const confirmedId =
      typeof row.gaia_confirmed_id === 'string' && row.gaia_confirmed_id.trim()
        ? row.gaia_confirmed_id.trim()
        : null;
    const candId =
      typeof row.gaia_candidate_id === 'string' && row.gaia_candidate_id.trim()
        ? row.gaia_candidate_id.trim()
        : null;
    const knownSys =
      typeof row.known_system === 'string' && row.known_system.trim() ? row.known_system.trim() : null;
    const origin = typeof row.origin === 'string' && row.origin.trim() ? row.origin.trim() : null;
    const solType =
      typeof row.solution_type === 'string' && row.solution_type.trim() ? row.solution_type.trim() : null;

    const details: string[] = [];
    if (knownSys) details.push(`Known: ${knownSys}`);
    if (origin) details.push(origin);
    if (solType) details.push(solType);

    hits.push({
      catalog: 'Gaia DR4 Planet',
      identifier: confirmedId ?? knownSys ?? candId ?? `Gaia DR4 ${safeId.slice(-8)}`,
      objectType: confirmedId
        ? 'Gaia DR4 Confirmed Exoplanet'
        : 'Gaia DR4 Exoplanet Candidate (gaia_exoplanet_candidates)',
      category: confirmedId ? 'planet_confirmed' : 'planet_candidate',
      disposition: confirmedId ? 'CONFIRMED' : 'CANDIDATE',
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: 0,
    });
  }

  return hits;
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

/**
 * Cleans and ranks SIMBAD catalogue identifiers so recognizable stellar designations
 * (Proper Name, Bayer/Flamsteed, HD, HR, HIP, GJ/Gl, WD, V*, BD/CD/CPD, TYC, TIC, KIC, 2MASS)
 * appear first, while filtering out redundant Gaia DR2/DR3/DR4 copies of the same source_id.
 */
function normalizeAndRankDesignations(rawIds: string[], safeSourceId: string): string[] {
  const rankFor = (id: string): number => {
    if (/^NAME\s+/i.test(id)) return 1;
    if (/^\*\s+/.test(id)) return 2;
    if (/^HD\s+/i.test(id)) return 3;
    if (/^HR\s+/i.test(id)) return 4;
    if (/^HIP\s+/i.test(id)) return 5;
    if (/^(GJ|Gl|WD|PSR|Gaia-BH|Gaia-NS)\b/i.test(id)) return 6;
    if (/^V\*\s+/i.test(id)) return 7;
    if (/^(WASP|HAT-P|TrES|KELT|TOI|KOI|Kepler|K2|CoRoT|XO|Qatar|OGLE|NGTS)-/i.test(id)) return 8;
    if (/^(BD|CD|CPD)[+-]/i.test(id)) return 9;
    if (/^TYC\s+/i.test(id)) return 10;
    if (/^SAO\s+/i.test(id)) return 11;
    if (/^(TIC|KIC|EPIC)\s+/i.test(id)) return 12;
    if (/^(Wolf|Ross|LHS|LTT|NLTT|LP|G\s+\d)/i.test(id)) return 13;
    if (/^2MASS\s+/i.test(id)) return 14;
    if (/^(WISE|AllWISE|CatWISE|UCAC|GSC|PPM)/i.test(id)) return 15;
    return 25;
  };

  const seen = new Set<string>();
  const cleaned: Array<{ label: string; rank: number }> = [];

  for (const raw of rawIds) {
    if (typeof raw !== 'string') continue;
    const collapsed = raw.trim().replace(/\s+/g, ' ');
    if (!collapsed) continue;
    // Skip redundant Gaia IDs for the same source
    if (/^Gaia\s+DR[1234]\s+/i.test(collapsed) && collapsed.includes(safeSourceId)) continue;
    const rank = rankFor(collapsed);
    const display = collapsed.replace(/^NAME\s+/i, '').replace(/^\*\s+/, '').trim();
    const key = display.toLowerCase();
    if (!display || seen.has(key)) continue;
    seen.add(key);
    cleaned.push({ label: display, rank });
  }

  cleaned.sort((a, b) => a.rank - b.rank || a.label.localeCompare(b.label));
  return cleaned.slice(0, 14).map((c) => c.label);
}

async function querySimbadTapJson(adql: string, timeoutMs = 7000): Promise<Array<Record<string, unknown>>> {
  if (Date.now() < simbadCircuitOpenUntil) return [];
  const url = `${SIMBAD_TAP_URL}?REQUEST=doQuery&LANG=ADQL&FORMAT=json&QUERY=${encodeURIComponent(adql)}`;
  assertAllowedCatalogUrl(url);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.3 (Astronomical Research Client)',
      },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      if (resp.status === 502 || resp.status === 503 || resp.status === 429) {
        simbadCircuitOpenUntil = Date.now() + 20 * 60 * 1000;
      }
      return [];
    }
    const text = await resp.text();
    if (!text || text.trim().startsWith('<')) {
      simbadCircuitOpenUntil = Date.now() + 20 * 60 * 1000;
      return [];
    }
    const parsed = JSON.parse(text) as { metadata?: Array<{ name: string }>; data?: Array<Array<unknown>> };
    if (!Array.isArray(parsed.metadata) || !Array.isArray(parsed.data)) return [];
    const cols = parsed.metadata.map((m) => m.name.toLowerCase());
    return parsed.data.map((row) => {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < cols.length; i++) obj[cols[i]] = row[i];
      return obj;
    });
  } catch {
    clearTimeout(timer);
    simbadCircuitOpenUntil = Date.now() + 15 * 60 * 1000;
    return [];
  }
}

async function querySimbadCrossMatchAndDesignations(
  safeId: string,
  raDeg: number,
  decDeg: number
): Promise<{ hits: ExternalCatalogHit[]; designations: string[] }> {
  if (Date.now() < simbadCircuitOpenUntil) return { hits: [], designations: [] };

  let matchedOid: number | null = null;
  const hits: ExternalCatalogHit[] = [];

  // 1. Try exact Gaia DR3 / DR4 identifier match first, plus 9" cone search in parallel
  const byIdAdql = `SELECT TOP 1 b.oid, b.main_id, b.otype, o.label, b.sp_type, b.nbref, b.ra, b.dec FROM ident AS i JOIN basic AS b ON i.oidref = b.oid LEFT JOIN otypedef AS o ON b.otype = o.otype WHERE i.id IN ('Gaia DR3 ${safeId}', 'Gaia DR4 ${safeId}', 'Gaia DR2 ${safeId}')`;
  const byConeAdql =
    Number.isFinite(raDeg) && Number.isFinite(decDeg)
      ? `SELECT TOP 3 b.oid, b.main_id, b.otype, o.label, b.sp_type, b.nbref, b.ra, b.dec FROM basic AS b LEFT JOIN otypedef AS o ON b.otype = o.otype WHERE 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', ${raDeg.toFixed(6)}, ${decDeg.toFixed(6)}, 0.0025))`
      : null;

  const [idRows, coneRows] = await Promise.all([
    querySimbadTapJson(byIdAdql, 7000),
    byConeAdql ? querySimbadTapJson(byConeAdql, 7000) : Promise.resolve([]),
  ]);

  let chosenRow: Record<string, unknown> | null = null;
  let chosenSep = 0;

  if (idRows.length > 0) {
    chosenRow = idRows[0];
    const sRa = typeof chosenRow.ra === 'number' ? chosenRow.ra : null;
    const sDec = typeof chosenRow.dec === 'number' ? chosenRow.dec : null;
    chosenSep =
      sRa !== null && sDec !== null && Number.isFinite(raDeg) && Number.isFinite(decDeg)
        ? angularSeparationArcsec(raDeg, decDeg, sRa, sDec)
        : 0;
  } else {
    let best: { row: Record<string, unknown>; sep: number } | null = null;
    for (const row of coneRows) {
      const sRa = typeof row.ra === 'number' ? row.ra : null;
      const sDec = typeof row.dec === 'number' ? row.dec : null;
      if (sRa === null || sDec === null) continue;
      const sep = angularSeparationArcsec(raDeg, decDeg, sRa, sDec);
      if (sep <= 8.0 && (!best || sep < best.sep)) {
        best = { row, sep };
      }
    }
    if (best) {
      chosenRow = best.row;
      chosenSep = best.sep;
    }
  }

  if (chosenRow) {
    matchedOid = typeof chosenRow.oid === 'number' ? chosenRow.oid : null;
    const mainId = typeof chosenRow.main_id === 'string' ? chosenRow.main_id.trim().replace(/\s+/g, ' ') : '';
    const otype = typeof chosenRow.otype === 'string' ? chosenRow.otype.trim() : '';
    const label = typeof chosenRow.label === 'string' ? chosenRow.label.trim() : '';
    const spType = typeof chosenRow.sp_type === 'string' && chosenRow.sp_type.trim() ? chosenRow.sp_type.trim() : null;
    const nbref = typeof chosenRow.nbref === 'number' ? chosenRow.nbref : null;

    if (mainId) {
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
        separationArcsec: Number(chosenSep.toFixed(2)),
      });
    }
  }

  // 2. Fetch all cross-catalogue designations (HD, HIP, HR, Bayer, GJ, TYC, TIC, BD/CD, 2MASS, etc.)
  let designations: string[] = [];
  if (matchedOid !== null) {
    const identRows = await querySimbadTapJson(
      `SELECT TOP 40 id FROM ident WHERE oidref = ${Math.trunc(matchedOid)}`,
      6000
    );
    const rawIds = identRows
      .map((r) => (typeof r.id === 'string' ? r.id : ''))
      .filter(Boolean);
    if (chosenRow && typeof chosenRow.main_id === 'string') {
      rawIds.unshift(chosenRow.main_id);
    }
    designations = normalizeAndRankDesignations(rawIds, safeId);
  }

  return { hits, designations };
}

async function queryTessToiCrossMatch(
  raDeg: number,
  decDeg: number
): Promise<{ hits: ExternalCatalogHit[]; planets: KnownCatalogPlanet[] }> {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return { hits: [], planets: [] };
  const box = 0.0025; // ~9 arcsec
  const adql = `select toi,tfopwg_disp,pl_orbper,pl_rade,ra,dec from toi where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
  const rows = await queryNasaTap<TessToiRow>(adql, 8000);
  const matchedRows: Array<{ row: TessToiRow; sep: number }> = [];
  for (const row of rows) {
    if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
    const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
    if (sep <= 8.0) matchedRows.push({ row, sep });
  }
  if (matchedRows.length === 0) return { hits: [], planets: [] };

  matchedRows.sort((a, b) => (a.row.pl_orbper ?? 9e9) - (b.row.pl_orbper ?? 9e9));
  const seen = new Set<string>();
  const hits: ExternalCatalogHit[] = [];
  const planets: KnownCatalogPlanet[] = [];

  for (const { row, sep } of matchedRows) {
    const id = `TOI-${row.toi}`;
    if (seen.has(id)) continue;
    seen.add(id);
    const disp = (row.tfopwg_disp ?? 'PC').toUpperCase();
    const category: ExternalCatalogHit['category'] =
      disp === 'CP' || disp === 'KP'
        ? 'planet_confirmed'
        : disp === 'FP' || disp === 'FA'
          ? 'binary_multiple'
          : 'planet_candidate';
    const details: string[] = [];
    if (typeof row.pl_orbper === 'number') details.push(`P=${row.pl_orbper.toFixed(2)} d`);
    if (typeof row.pl_rade === 'number') details.push(`Rp=${row.pl_rade.toFixed(1)} R⊕`);
    hits.push({
      catalog: 'TESS TOI',
      identifier: id,
      objectType: disp === 'FP' ? 'TESS False Positive' : 'TESS Object of Interest',
      category,
      disposition: disp,
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: Number(sep.toFixed(2)),
    });
    if (category !== 'binary_multiple') {
      planets.push({
        name: id,
        catalog: 'TESS TOI',
        disposition: category === 'planet_confirmed' ? 'CONFIRMED' : 'CANDIDATE',
        discoveryMethod: 'Transit',
        discoveryYear: null,
        orbitalPeriodDays: typeof row.pl_orbper === 'number' ? row.pl_orbper : null,
        radiusEarth: typeof row.pl_rade === 'number' ? row.pl_rade : null,
        massEarth: null,
        equilibriumTempK: null,
      });
    }
  }
  return { hits: hits.slice(0, 12), planets: planets.slice(0, 12) };
}

async function queryKeplerKoiCrossMatch(
  raDeg: number,
  decDeg: number
): Promise<{ hits: ExternalCatalogHit[]; planets: KnownCatalogPlanet[] }> {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return { hits: [], planets: [] };
  // Kepler primary field lies roughly RA 279..303, Dec 36..53 — skip instantly outside it
  if (raDeg < 275 || raDeg > 306 || decDeg < 34 || decDeg > 55) return { hits: [], planets: [] };
  const box = 0.0025;
  const adql = `select kepoi_name,kepler_name,koi_disposition,koi_period,koi_prad,ra,dec from cumulative where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
  const rows = await queryNasaTap<KeplerKoiRow>(adql, 8000);
  const matchedRows: Array<{ row: KeplerKoiRow; sep: number }> = [];
  for (const row of rows) {
    if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
    const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
    if (sep <= 8.0) matchedRows.push({ row, sep });
  }
  if (matchedRows.length === 0) return { hits: [], planets: [] };

  matchedRows.sort((a, b) => (a.row.koi_period ?? 9e9) - (b.row.koi_period ?? 9e9));
  const seen = new Set<string>();
  const hits: ExternalCatalogHit[] = [];
  const planets: KnownCatalogPlanet[] = [];

  for (const { row, sep } of matchedRows) {
    const id = row.kepler_name || row.kepoi_name || 'KOI';
    if (seen.has(id)) continue;
    seen.add(id);
    const disp = (row.koi_disposition ?? 'CANDIDATE').toUpperCase();
    const category: ExternalCatalogHit['category'] =
      disp === 'CONFIRMED'
        ? 'planet_confirmed'
        : disp === 'FALSE POSITIVE'
          ? 'binary_multiple'
          : 'planet_candidate';
    const details: string[] = [];
    if (typeof row.koi_period === 'number') details.push(`P=${row.koi_period.toFixed(2)} d`);
    if (typeof row.koi_prad === 'number') details.push(`Rp=${row.koi_prad.toFixed(1)} R⊕`);
    hits.push({
      catalog: 'Kepler KOI',
      identifier: id,
      objectType: disp === 'FALSE POSITIVE' ? 'Kepler False Positive' : 'Kepler Object of Interest',
      category,
      disposition: disp,
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: Number(sep.toFixed(2)),
    });
    if (category !== 'binary_multiple') {
      planets.push({
        name: id,
        catalog: 'Kepler KOI',
        disposition: category === 'planet_confirmed' ? 'CONFIRMED' : 'CANDIDATE',
        discoveryMethod: 'Transit',
        discoveryYear: null,
        orbitalPeriodDays: typeof row.koi_period === 'number' ? row.koi_period : null,
        radiusEarth: typeof row.koi_prad === 'number' ? row.koi_prad : null,
        massEarth: null,
        equilibriumTempK: null,
      });
    }
  }
  return { hits: hits.slice(0, 12), planets: planets.slice(0, 12) };
}

/**
 * Extracts official ESA Gaia DR3 / DR4 published catalog flags already present on a star record
 * (nss_two_body_orbit, nss_masses low-mass/exoplanet probabilities, vari_planetary_transit,
 * vari_compact_companion, vari_classifier_result) so Gaia-flagged systems are never mislabeled as novel.
 */
export function extractGaiaCatalogFlags(star: GaiaStarRecord | null | undefined): ExternalCatalogHit[] {
  if (!star) return [];
  const hits: ExternalCatalogHit[] = [];
  const relLabel = star.release === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';
  const nssCatalog: ExternalCatalogHit['catalog'] =
    star.release === 'gaiadr4' ? 'Gaia DR4 NSS' : 'Gaia DR3 NSS';

  const orbits =
    star.nssOrbits && star.nssOrbits.length > 0
      ? star.nssOrbits
      : star.nssOrbit
        ? [star.nssOrbit]
        : [];

  for (const orb of orbits.slice(0, 3)) {
    if (!orb.nssSolutionType && !orb.periodDays) continue;
    const solType = orb.nssSolutionType || 'TwoBodyOrbit';
    const isPlanetFlag =
      (star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined && star.dr4ExoplanetProba >= 0.4) ||
      /TargetedSearchValidated|AlternativeValidated/i.test(solType);
    const isLowMassBdFlag =
      !isPlanetFlag &&
      star.dr4LowMassProba !== null &&
      star.dr4LowMassProba !== undefined &&
      star.dr4LowMassProba >= 0.4;
    const isCompactFlag =
      star.dr4CompactMassRatio !== null &&
      star.dr4CompactMassRatio !== undefined &&
      star.dr4CompactMassRatio >= 1.35;

    const category: ExternalCatalogHit['category'] = isCompactFlag
      ? 'compact_remnant'
      : isPlanetFlag
        ? 'planet_candidate'
        : isLowMassBdFlag
          ? 'brown_dwarf'
          : 'planet_candidate';

    const detailsParts: string[] = [];
    if (orb.periodDays) detailsParts.push(`P=${orb.periodDays.toFixed(3)} d`);
    if (orb.semiAmplitudeKmS) detailsParts.push(`K1=${orb.semiAmplitudeKmS.toFixed(2)} km/s`);
    if (orb.eccentricity !== null && orb.eccentricity !== undefined) detailsParts.push(`e=${orb.eccentricity.toFixed(2)}`);
    if (orb.significance) detailsParts.push(`sig=${orb.significance.toFixed(1)}`);
    if (star.dr4LowMassProba != null && star.dr4LowMassProba >= 0.4) {
      detailsParts.push(`P_lowmass=${(star.dr4LowMassProba * 100).toFixed(0)}%`);
    }
    if (star.dr4ExoplanetProba != null && star.dr4ExoplanetProba >= 0.4) {
      detailsParts.push(`P_exo=${(star.dr4ExoplanetProba * 100).toFixed(0)}%`);
    }

    hits.push({
      catalog: nssCatalog,
      identifier: `${solType}${orb.periodDays ? ` (${orb.periodDays.toFixed(2)} d)` : ''}`,
      objectType: isLowMassBdFlag
        ? `${relLabel} NSS Substellar / Low-Mass Flag`
        : isPlanetFlag
          ? `${relLabel} NSS Exoplanet / Orbital Flag`
          : `${relLabel} Published NSS Orbit`,
      category,
      disposition: 'GAIA_NSS_PUBLISHED',
      details: detailsParts.length > 0 ? detailsParts.join(' · ') : null,
      separationArcsec: 0,
    });
  }

  // Gaia DR4 nss_masses probability flags even if nssOrbit was absent
  if (orbits.length === 0) {
    if (star.dr4ExoplanetProba != null && star.dr4ExoplanetProba >= 0.4) {
      hits.push({
        catalog: 'Gaia DR4 Planet',
        identifier: `nss_masses (P_exo=${(star.dr4ExoplanetProba * 100).toFixed(0)}%)`,
        objectType: 'Gaia DR4 HRD Exoplanet Candidate Flag',
        category: 'planet_candidate',
        disposition: 'GAIA_DR4_FLAGGED',
        details: star.dr4Mass2Solar ? `M2=${(star.dr4Mass2Solar * 1047.56).toFixed(1)} M_Jup` : null,
        separationArcsec: 0,
      });
    } else if (star.dr4LowMassProba != null && star.dr4LowMassProba >= 0.4) {
      hits.push({
        catalog: 'Gaia DR4 NSS',
        identifier: `nss_masses (P_lowmass=${(star.dr4LowMassProba * 100).toFixed(0)}%)`,
        objectType: 'Gaia DR4 Low-Mass / Brown Dwarf Flag',
        category: 'brown_dwarf',
        disposition: 'GAIA_DR4_FLAGGED',
        details: star.dr4Mass2Solar ? `M2=${(star.dr4Mass2Solar * 1047.56).toFixed(1)} M_Jup` : null,
        separationArcsec: 0,
      });
    }
  }

  if (star.gaiaTransitHint?.transitPeriodDays) {
    hits.push({
      catalog: 'Gaia Transit',
      identifier: `vari_planetary_transit (${star.gaiaTransitHint.transitPeriodDays.toFixed(3)} d)`,
      objectType: `${relLabel} Published Planetary Transit Flag`,
      category: 'planet_candidate',
      disposition: 'GAIA_TRANSIT_FLAGGED',
      details: star.gaiaTransitHint.transitDepthMmags
        ? `depth=${star.gaiaTransitHint.transitDepthMmags.toFixed(2)} mmag`
        : null,
      separationArcsec: 0,
    });
  }

  if (star.dr4CompactMassRatio != null && star.dr4CompactMassRatio >= 1.35) {
    hits.push({
      catalog: 'Gaia DR4 Compact',
      identifier: `vari_compact_companion (q>=${star.dr4CompactMassRatio.toFixed(2)})`,
      objectType: 'Gaia DR4 Compact Companion Flag',
      category: 'compact_remnant',
      disposition: 'GAIA_DR4_FLAGGED',
      details: star.dr4CompactPeriodDays ? `P=${star.dr4CompactPeriodDays.toFixed(3)} d` : null,
      separationArcsec: 0,
    });
  }

  if (star.dr4VariableBestClass && /^(ECL|EA|EB|EW|SB)/i.test(star.dr4VariableBestClass)) {
    hits.push({
      catalog: nssCatalog,
      identifier: `vari_classifier (${star.dr4VariableBestClass})`,
      objectType: `${relLabel} Variability Classifier Flag`,
      category: 'binary_multiple',
      disposition: 'GAIA_VARI_FLAGGED',
      details: null,
      separationArcsec: 0,
    });
  }

  return hits;
}

/**
 * Merges official Gaia DR3/DR4 catalog flags into NasaExoplanetMatch.catalogHits without duplicating entries.
 */
export function mergeGaiaCatalogHits(
  match: NasaExoplanetMatch,
  star: GaiaStarRecord | null | undefined
): NasaExoplanetMatch {
  const gaiaFlags = extractGaiaCatalogFlags(star);
  if (gaiaFlags.length === 0) return match;
  const existing = match.catalogHits ?? [];
  const merged: ExternalCatalogHit[] = [...existing];
  for (const gf of gaiaFlags) {
    const dup = merged.some(
      (h) => h.catalog === gf.catalog && h.identifier.toLowerCase() === gf.identifier.toLowerCase()
    );
    if (!dup) merged.push(gf);
  }
  return { ...match, catalogHits: merged };
}

/**
 * Authoritative novelty classifier across NASA Confirmed Planets, Gaia DR4 Dormant Black Holes
 * & Compact Companions, Gaia DR3/DR4 NSS Two-Body Orbits & Mass Flags, Gaia vari_planetary_transit,
 * TESS TOI, Kepler KOI, and SIMBAD.
 */
export function deriveNoveltyStatus(
  primaryClass: AnomalyClass,
  match: NasaExoplanetMatch,
  star?: GaiaStarRecord | null
): NoveltyStatus {
  const gaiaFlagHits = extractGaiaCatalogFlags(star);
  const hits = [...(match.catalogHits ?? []), ...gaiaFlagHits];

  const hasConfirmedPlanet =
    match.matched || hits.some((h) => h.category === 'planet_confirmed');
  if (hasConfirmedPlanet) return 'known_planet';

  const hasKnownCompact = hits.some((h) => h.category === 'compact_remnant');
  if (hasKnownCompact) return 'known_compact';

  // Official Gaia NSS two-body orbits (SB1, Orbital, AstroSpectroSB1), nss_masses low-mass/exoplanet
  // probability flags, and vari_planetary_transit entries mean Gaia ITSELF already flagged the companion!
  const hasGaiaNssFlag = gaiaFlagHits.some(
    (h) => h.catalog === 'Gaia DR4 NSS' || h.catalog === 'Gaia DR3 NSS' || h.catalog === 'Gaia DR4 Planet'
  );
  const hasGaiaTransitFlag = gaiaFlagHits.some((h) => h.catalog === 'Gaia Transit');
  const companionAlreadyGaiaFlagged =
    (hasGaiaNssFlag &&
      (primaryClass === 'brown_dwarf' ||
        primaryClass === 'rv_astrometric_planet' ||
        primaryClass === 'compact_binary')) ||
    (hasGaiaTransitFlag && primaryClass === 'transit_planet');

  const hasKnownCandidate =
    companionAlreadyGaiaFlagged ||
    hits.some((h) => h.category === 'planet_candidate' || h.category === 'brown_dwarf');
  if (hasKnownCandidate) return 'known_candidate';

  const hasCatalogBinary = hits.some((h) => h.category === 'binary_multiple');
  if (primaryClass === 'eclipsing_binary' || hasCatalogBinary) return 'known_binary';

  return 'novel';
}

export async function crossMatchNasaExoplanetArchive(
  sourceId: string,
  raDeg: number,
  decDeg: number,
  options?: { persistCache?: boolean; forceRefresh?: boolean }
): Promise<NasaExoplanetMatch> {
  const persistCache = options?.persistCache !== false;
  const forceRefresh = options?.forceRefresh === true;
  const safeId = validateSourceId(sourceId);
  const cached = getCachedNasaMatch(safeId);
  if (
    !forceRefresh &&
    cached &&
    Array.isArray(cached.catalogHits) &&
    cached.gaiaDr4Checked === true &&
    Array.isArray(cached.designations)
  ) {
    return cached;
  }

  const checkedAt = new Date().toISOString();
  const catalogHits: ExternalCatalogHit[] = [];

  // Run NASA Confirmed Planets, Gaia DR4 BH/Compact/Exoplanet, TESS TOI, Kepler KOI, and SIMBAD + designations in parallel
  const idQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where gaia_dr3_id='Gaia DR3 ${safeId}' or gaia_dr2_id='Gaia DR2 ${safeId}'`;

  const [idRows, dr4Hits, toiResult, koiResult, simbadResult] = await Promise.all([
    queryNasaTap<NasaPsCompRow>(idQuery),
    queryGaiaDr4CatalogCrossMatch(safeId),
    queryTessToiCrossMatch(raDeg, decDeg),
    queryKeplerKoiCrossMatch(raDeg, decDeg),
    querySimbadCrossMatchAndDesignations(safeId, raDeg, decDeg),
  ]);

  const nasaMatchedRows: Array<{ row: NasaPsCompRow; sep: number }> = [];
  let nasaMatchMethod: NasaExoplanetMatch['matchMethod'] = 'none';

  if (idRows.length > 0) {
    nasaMatchMethod = 'gaia_id';
    for (const row of idRows) {
      nasaMatchedRows.push({ row, sep: 0 });
    }
  } else if (Number.isFinite(raDeg) && Number.isFinite(decDeg)) {
    const box = 0.002; // ~7.2 arcsec
    const coneQuery = `select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_bmasse,pl_eqt,ra,dec,gaia_dr3_id from pscomppars where ra between ${(raDeg - box).toFixed(6)} and ${(raDeg + box).toFixed(6)} and dec between ${(decDeg - box).toFixed(6)} and ${(decDeg + box).toFixed(6)}`;
    const coneRows = await queryNasaTap<NasaPsCompRow>(coneQuery);

    for (const row of coneRows) {
      if (typeof row.ra !== 'number' || typeof row.dec !== 'number') continue;
      const sep = angularSeparationArcsec(raDeg, decDeg, row.ra, row.dec);
      if (sep <= 6.0) {
        nasaMatchedRows.push({ row, sep: Number(sep.toFixed(2)) });
      }
    }
    if (nasaMatchedRows.length > 0) {
      nasaMatchMethod = 'cone_search';
    }
  }

  // Deduplicate NASA confirmed rows by planet name and sort innermost -> outermost by period
  const seenNasaNames = new Set<string>();
  const uniqueNasaRows = nasaMatchedRows
    .filter(({ row }) => {
      const key = (row.pl_name ?? row.hostname ?? '').toLowerCase();
      if (!key || seenNasaNames.has(key)) return false;
      seenNasaNames.add(key);
      return true;
    })
    .sort((a, b) => (a.row.pl_orbper ?? 9e9) - (b.row.pl_orbper ?? 9e9));

  const nasaHitRow = uniqueNasaRows[0]?.row ?? null;
  const nasaSepArcsec = uniqueNasaRows[0]?.sep ?? null;
  const planets: KnownCatalogPlanet[] = [];

  for (const { row, sep } of uniqueNasaRows.slice(0, 12)) {
    const details: string[] = [];
    if (row.discoverymethod) details.push(row.discoverymethod);
    if (typeof row.disc_year === 'number') details.push(String(row.disc_year));
    if (typeof row.pl_orbper === 'number') details.push(`P=${row.pl_orbper.toFixed(2)} d`);
    catalogHits.push({
      catalog: 'NASA Confirmed',
      identifier: row.pl_name ?? row.hostname ?? `Gaia ${safeId}`,
      objectType: 'Confirmed Exoplanet',
      category: 'planet_confirmed',
      disposition: 'CONFIRMED',
      details: details.length > 0 ? details.join(' · ') : null,
      separationArcsec: sep,
    });
    planets.push({
      name: row.pl_name ?? row.hostname ?? `Gaia ${safeId} b`,
      catalog: 'NASA Confirmed',
      disposition: 'CONFIRMED',
      discoveryMethod: row.discoverymethod ?? null,
      discoveryYear: typeof row.disc_year === 'number' ? row.disc_year : null,
      orbitalPeriodDays: typeof row.pl_orbper === 'number' ? row.pl_orbper : null,
      radiusEarth: typeof row.pl_rade === 'number' ? row.pl_rade : null,
      massEarth: typeof row.pl_bmasse === 'number' ? row.pl_bmasse : null,
      equilibriumTempK: typeof row.pl_eqt === 'number' ? row.pl_eqt : null,
    });
  }

  // Merge non-duplicate TESS TOI & Kepler KOI planets (skip if same period already in NASA Confirmed)
  for (const extPlanet of [...toiResult.planets, ...koiResult.planets]) {
    const dupPeriod =
      extPlanet.orbitalPeriodDays !== null &&
      planets.some(
        (existing) =>
          existing.orbitalPeriodDays !== null &&
          Math.abs(existing.orbitalPeriodDays - extPlanet.orbitalPeriodDays!) /
            Math.max(0.05, existing.orbitalPeriodDays) <
            0.06
      );
    if (!dupPeriod) {
      planets.push(extPlanet);
    }
  }
  planets.sort((a, b) => (a.orbitalPeriodDays ?? 9e9) - (b.orbitalPeriodDays ?? 9e9));

  catalogHits.push(...dr4Hits, ...toiResult.hits, ...koiResult.hits, ...simbadResult.hits);

  // Merge any named planet host or Gaia-BH designation into the star's designation list
  const extraDesig: string[] = [];
  for (const h of dr4Hits) {
    if (h.catalog === 'Gaia DR4 BH' && /^Gaia-(BH|NS)/i.test(h.identifier)) {
      extraDesig.push(h.identifier);
    }
  }
  if (nasaHitRow?.hostname) extraDesig.push(nasaHitRow.hostname);
  for (const h of toiResult.hits) extraDesig.push(h.identifier);
  for (const h of koiResult.hits) extraDesig.push(h.identifier);

  const designations = normalizeAndRankDesignations(
    [...extraDesig, ...simbadResult.designations],
    safeId
  );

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
        planets,
        catalogHits,
        designations,
        gaiaDr4Checked: true,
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
        planets,
        catalogHits,
        designations,
        gaiaDr4Checked: true,
        checkedAt,
      };

  if (persistCache) saveCachedNasaMatch(safeId, match);
  return match;
}

/**
 * Cross-matches each individually detected orbiting body (b, c, d...) against the known
 * multi-planet catalog list AND official Gaia DR3/DR4 NSS / Transit flags so users can
 * immediately distinguish Gaia/NASA-flagged companions from genuinely newly uncovered bodies.
 */
export function annotateBodiesWithCatalogMatches(
  bodies: DetectedPlanetaryBody[] | undefined,
  match: NasaExoplanetMatch | null | undefined,
  star?: GaiaStarRecord | null
): DetectedPlanetaryBody[] {
  if (!bodies || bodies.length === 0) return [];
  const catalogPlanets: KnownCatalogPlanet[] = [...(match?.planets ?? [])];
  // Fallback for cached pre-multi-planet NasaExoplanetMatch rows
  if (catalogPlanets.length === 0 && match?.matched && match.planetName) {
    catalogPlanets.push({
      name: match.planetName,
      catalog: 'NASA Confirmed',
      disposition: 'CONFIRMED',
      discoveryMethod: match.discoveryMethod ?? null,
      discoveryYear: match.discoveryYear ?? null,
      orbitalPeriodDays: match.orbitalPeriodDays ?? null,
      radiusEarth: match.planetRadiusEarth ?? null,
      massEarth: match.planetMassEarth ?? null,
      equilibriumTempK: match.equilibriumTempK ?? null,
    });
  }

  const relLabel = star?.release === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';
  const starNssOrbits =
    star?.nssOrbits && star.nssOrbits.length > 0
      ? star.nssOrbits
      : star?.nssOrbit
        ? [star.nssOrbit]
        : [];

  return bodies.map((body) => {
    if (body.noveltyTag && body.matchedCatalogName) return body;
    if (body.bodyType === 'dust_clump') {
      return { ...body, noveltyTag: 'novel', matchedCatalogName: null };
    }
    if (body.periodDays && body.periodDays > 0 && catalogPlanets.length > 0) {
      for (const cp of catalogPlanets) {
        if (!cp.orbitalPeriodDays || cp.orbitalPeriodDays <= 0) continue;
        const ratio = body.periodDays / cp.orbitalPeriodDays;
        const isMatch =
          Math.abs(ratio - 1) <= 0.08 ||
          Math.abs(ratio - 2) <= 0.06 ||
          Math.abs(ratio - 0.5) <= 0.04;
        if (isMatch) {
          return {
            ...body,
            noveltyTag: cp.disposition === 'CONFIRMED' ? 'known_confirmed' : 'known_candidate',
            matchedCatalogName: cp.name,
          };
        }
      }
    }
    // Single-planet compact remnant check against Gaia DR4 BH catalog hits
    if (body.bodyType === 'compact_remnant') {
      const bhHit = (match?.catalogHits ?? []).find((h) => h.category === 'compact_remnant');
      if (bhHit) {
        return { ...body, noveltyTag: 'known_confirmed', matchedCatalogName: bhHit.identifier };
      }
    }
    // Check official Gaia DR3/DR4 NSS published orbits (SB1, Orbital, AstroSpectroSB1, nss_masses)
    if (
      (body.mechanism === 'rv_nss_orbit' || body.mechanism === 'astrometric_nss') &&
      star
    ) {
      const matchedOrb =
        body.periodDays != null
          ? starNssOrbits.find(
              (o) =>
                o.periodDays != null &&
                Math.abs(o.periodDays - body.periodDays!) / Math.max(0.05, o.periodDays) <= 0.06
            )
          : starNssOrbits[0];
      if (matchedOrb) {
        return {
          ...body,
          noveltyTag: 'known_candidate',
          matchedCatalogName: `${relLabel} NSS (${matchedOrb.nssSolutionType || 'Orbit'})`,
        };
      }
      if ((star.dr4ExoplanetProba ?? 0) >= 0.4 || (star.dr4LowMassProba ?? 0) >= 0.4) {
        return {
          ...body,
          noveltyTag: 'known_candidate',
          matchedCatalogName: 'Gaia DR4 nss_masses',
        };
      }
    }
    // Check official Gaia vari_planetary_transit catalog hint
    if (
      (body.mechanism === 'gaia_transit_catalog' || body.mechanism === 'transit_bls') &&
      star?.gaiaTransitHint?.transitPeriodDays &&
      body.periodDays != null
    ) {
      const ratio = body.periodDays / star.gaiaTransitHint.transitPeriodDays;
      if (Math.abs(ratio - 1) <= 0.06) {
        return {
          ...body,
          noveltyTag: 'known_candidate',
          matchedCatalogName: `${relLabel} vari_planetary_transit`,
        };
      }
    }
    return { ...body, noveltyTag: 'novel', matchedCatalogName: null };
  });
}

export interface ConfirmedPlanetHostSeed {
  sourceId: string;
  planetName: string;
  hostName: string;
  discoveryMethod: string;
  planetCount: number;
  hasTtv: boolean;
}

export async function fetchConfirmedPlanetGaiaIds(
  limit = 22
): Promise<ConfirmedPlanetHostSeed[]> {
  const safeLimit = Math.min(Math.max(Math.round(limit), 4), 4000);
  const magClause = safeLimit > 200 ? 'sy_gaiamag between 5.0 and 16.5' : 'sy_gaiamag between 6.5 and 15.0';
  const periodClause = safeLimit > 200 ? 'pl_orbper between 0.3 and 600' : 'pl_orbper between 0.5 and 60';

  // Reserve ~38% of NASA host seeds for verified multi-planet systems (sy_pnum >= 2, prioritizing
  // high-multiplicity & TTV systems) so the neural network trains on real multi-planet architectures
  const multiTarget = Math.max(4, Math.round(safeLimit * 0.38));
  const singleTarget = Math.max(4, safeLimit - multiTarget);

  const multiAdql = `select top ${Math.min(2500, Math.round(multiTarget * 2.5))} gaia_dr3_id,hostname,pl_name,discoverymethod,sy_pnum,ttv_flag from pscomppars where gaia_dr3_id is not null and sy_pnum >= 2 and ${magClause} and discoverymethod in ('Transit','Radial Velocity','Astrometry') order by sy_pnum desc, ttv_flag desc, sy_gaiamag asc`;
  const singleAdql = `select top ${Math.min(5000, Math.round(singleTarget * 1.5))} gaia_dr3_id,hostname,pl_name,discoverymethod,sy_pnum,ttv_flag from pscomppars where gaia_dr3_id is not null and ${magClause} and ${periodClause} and discoverymethod in ('Transit','Radial Velocity','Astrometry') order by pl_rade desc`;

  const [multiRows, singleRows] = await Promise.all([
    queryNasaTap(multiAdql).catch(() => [] as Record<string, unknown>[]),
    queryNasaTap(singleAdql).catch(() => [] as Record<string, unknown>[]),
  ]);

  const seen = new Set<string>();
  const parseRows = (
    rows: ReadonlyArray<NasaPsCompRow | Record<string, unknown>>,
    maxOut: number
  ): ConfirmedPlanetHostSeed[] => {
    const out: ConfirmedPlanetHostSeed[] = [];
    for (const rawRow of rows) {
      const row = rawRow as Record<string, unknown>;
      const rawGaia = row.gaia_dr3_id;
      if (typeof rawGaia !== 'string') continue;
      const match = rawGaia.match(/(\d{10,20})/);
      if (!match) continue;
      try {
        const sourceId = validateSourceId(match[1]);
        if (seen.has(sourceId)) continue;
        seen.add(sourceId);
        const pnumRaw = Number(row.sy_pnum);
        const planetCount = Number.isFinite(pnumRaw) && pnumRaw >= 1 ? Math.round(pnumRaw) : 1;
        const hostName =
          typeof row.hostname === 'string' && row.hostname.trim()
            ? row.hostname.trim()
            : `NASA Host ${sourceId.slice(-6)}`;
        out.push({
          sourceId,
          hostName,
          planetName: typeof row.pl_name === 'string' ? row.pl_name : hostName,
          discoveryMethod: typeof row.discoverymethod === 'string' ? row.discoverymethod : 'Transit',
          planetCount,
          hasTtv: Number(row.ttv_flag) === 1,
        });
        if (out.length >= maxOut) break;
      } catch {
        continue;
      }
    }
    return out;
  };

  const multiHosts = parseRows(multiRows, multiTarget);
  const singleHosts = parseRows(singleRows, safeLimit - multiHosts.length);

  // Interleave multi-planet & single-planet hosts so even small wave harvests stay balanced
  const interleaved: ConfirmedPlanetHostSeed[] = [];
  let mi = 0;
  let si = 0;
  while (interleaved.length < safeLimit && (mi < multiHosts.length || si < singleHosts.length)) {
    if (mi < multiHosts.length) interleaved.push(multiHosts[mi++]);
    if (si < singleHosts.length && interleaved.length < safeLimit) interleaved.push(singleHosts[si++]);
    if (si < singleHosts.length && interleaved.length < safeLimit) interleaved.push(singleHosts[si++]);
  }

  return interleaved;
}
