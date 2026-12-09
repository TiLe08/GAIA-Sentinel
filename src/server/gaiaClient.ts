import { getCachedStar, saveCachedStar } from './db.ts';
import zlib from 'node:zlib';
import { decodeDataLinkBody, isGzip, isZip, unzipEntries } from './archiveDecode.ts';
import { fetchProductsFromEsaCdn, type CdnProgressInfo } from './gaiaCdnClient.ts';
import type {
  GaiaRelease,
  GaiaStarRecord,
  GaiaTransitHint,
  NssOrbitData,
  PhotometryPoint,
  ScanConfig,
  SpectrumPoint,
  StellarCompanionComponent,
} from '../shared/types.ts';

const ALLOWED_ARCHIVE_HOSTS = new Set([
  'gea.esac.esa.int',
  'gaia.ari.uni-heidelberg.de',
  'irsa.ipac.caltech.edu',
]);
const GAIA_TAP_URL = 'https://gea.esac.esa.int/tap-server/tap/sync';
const ARI_GAIA_TAP_URL = 'https://gaia.ari.uni-heidelberg.de/tap/sync';
const IRSA_TAP_URL = 'https://irsa.ipac.caltech.edu/TAP/sync';
const GAIA_DATALINK_URL = 'https://gea.esac.esa.int/data-server/data';

// Circuit breakers & transport telemetry so failing/slow ESA endpoints route directly to working mirrors for 60 min
const CIRCUIT_OPEN_MS = 60 * 60 * 1000; // 60 minutes
let dataLinkCircuitOpenUntil = 0;
let lastDataLinkError: string | null = null;
let esaTapCircuitOpenUntil = 0;
let lastEsaTapError: string | null = null;

const transportStats = {
  esaTapHits: 0,
  ariTapHits: 0,
  irsaTapHits: 0,
  dataLinkHits: 0,
  cdnBulkHits: 0,
};

export interface ArchiveTransportStatus {
  activePhotometrySource: 'esa_cdn77_bulk' | 'esa_datalink';
  dataLinkBypassed: boolean;
  dataLinkBypassRemainingSec: number;
  lastDataLinkError: string | null;
  esaTapBypassed: boolean;
  esaTapBypassRemainingSec: number;
  lastEsaTapError: string | null;
  mirrors: {
    esaTapHits: number;
    ariDr4TapHits: number;
    irsaDr3TapHits: number;
    dataLinkHits: number;
    cdnBulkHits: number;
  };
}

export function getArchiveTransportStatus(): ArchiveTransportStatus {
  const dlRemainingMs = Math.max(0, dataLinkCircuitOpenUntil - Date.now());
  const tapRemainingMs = Math.max(0, esaTapCircuitOpenUntil - Date.now());
  return {
    activePhotometrySource: dlRemainingMs > 0 ? 'esa_cdn77_bulk' : 'esa_datalink',
    dataLinkBypassed: dlRemainingMs > 0,
    dataLinkBypassRemainingSec: Math.ceil(dlRemainingMs / 1000),
    lastDataLinkError,
    esaTapBypassed: tapRemainingMs > 0,
    esaTapBypassRemainingSec: Math.ceil(tapRemainingMs / 1000),
    lastEsaTapError,
    mirrors: {
      esaTapHits: transportStats.esaTapHits,
      ariDr4TapHits: transportStats.ariTapHits,
      irsaDr3TapHits: transportStats.irsaTapHits,
      dataLinkHits: transportStats.dataLinkHits,
      cdnBulkHits: transportStats.cdnBulkHits,
    },
  };
}

function tripDataLinkCircuit(reason: string): void {
  const wasOpen = Date.now() < dataLinkCircuitOpenUntil;
  dataLinkCircuitOpenUntil = Date.now() + CIRCUIT_OPEN_MS;
  lastDataLinkError = reason;
  if (!wasOpen) {
    console.warn(
      `[gaia-datalink] ESA DataLink unavailable (${reason}). Pinning ESA CDN77 bulk edge (cdn.gea.esac.esa.int) for 60 min.`
    );
  }
}

export function isDataLinkCircuitOpen(): boolean {
  return Date.now() < dataLinkCircuitOpenUntil;
}

function tripEsaTapCircuit(reason: string): void {
  const wasOpen = Date.now() < esaTapCircuitOpenUntil;
  esaTapCircuitOpenUntil = Date.now() + CIRCUIT_OPEN_MS;
  lastEsaTapError = reason;
  if (!wasOpen) {
    console.warn(
      `[gaia-tap] ESA Gaia TAP unavailable (${reason}). Pinning ARI Heidelberg DR4 / NASA IRSA DR3 mirrors for 60 min.`
    );
  }
}

export function isEsaTapCircuitOpen(): boolean {
  return Date.now() < esaTapCircuitOpenUntil;
}

export function getActiveTapMirrorLabel(release: GaiaRelease): string {
  if (isEsaTapCircuitOpen()) {
    return release === 'gaiadr4' ? 'ARI Heidelberg DR4 TAP' : 'NASA/Caltech IRSA DR3 TAP';
  }
  return `ESA ${release.toUpperCase()} TAP`;
}

export interface BenchmarkSpec {
  sourceId: string;
  labelName: string;
  expectedCategory:
    | 'known_transiting_planet'
    | 'known_rv_or_nss_orbit'
    | 'known_compact_binary'
    | 'ordinary_eclipsing_binary';
  publishedPeriodDays: number | null;
  publishedRadiusEarth: number | null;
  publishedCompanionMassSolar: number | null;
}

// Verified real Gaia DR3 source IDs for ground-truth calibration
export const BENCHMARK_SPECS: BenchmarkSpec[] = [
  {
    sourceId: '5411736896952029568',
    labelName: 'WASP-19 b (Hot Jupiter)',
    expectedCategory: 'known_transiting_planet',
    publishedPeriodDays: 0.78884,
    publishedRadiusEarth: 15.6,
    publishedCompanionMassSolar: null,
  },
  {
    sourceId: '4955371367334610048',
    labelName: 'WASP-18 b (Ultra-Short-Period Hot Jupiter)',
    expectedCategory: 'known_transiting_planet',
    publishedPeriodDays: 0.94145,
    publishedRadiusEarth: 13.9,
    publishedCompanionMassSolar: null,
  },
  {
    sourceId: '1827242816201846144',
    labelName: 'HD 189733 b (Hot Jupiter)',
    expectedCategory: 'known_transiting_planet',
    publishedPeriodDays: 2.21858,
    publishedRadiusEarth: 12.7,
    publishedCompanionMassSolar: null,
  },
  {
    sourceId: '4373465352415301632',
    labelName: 'Gaia BH1 (Dormant Black Hole Binary)',
    expectedCategory: 'known_compact_binary',
    publishedPeriodDays: 185.59,
    publishedRadiusEarth: null,
    publishedCompanionMassSolar: 9.62,
  },
  {
    sourceId: '637329067477530368',
    labelName: 'HD 81040 b (Gaia DR3 Astrometric/RV Planet)',
    expectedCategory: 'known_rv_or_nss_orbit',
    publishedPeriodDays: 1002.7,
    publishedRadiusEarth: null,
    publishedCompanionMassSolar: 0.0069,
  },
];

export function validateSourceId(raw: string): string {
  const cleaned = raw.trim().replace(/^Gaia\s+DR[234]\s+/i, '');
  if (!/^\d{8,20}$/.test(cleaned)) {
    throw new Error(`Invalid Gaia source_id format: ${raw.slice(0, 32)}`);
  }
  return cleaned;
}

export function validateRelease(release: string): GaiaRelease {
  if (release === 'gaiadr3' || release === 'gaiadr4') {
    return release;
  }
  return 'gaiadr3';
}

function clampFinite(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(Math.max(value, min), max);
}

function assertAllowedGaiaUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' || !ALLOWED_ARCHIVE_HOSTS.has(parsed.hostname)) {
    throw new Error(`Blocked request to non-allowlisted host: ${parsed.hostname}`);
  }
  return parsed;
}

// When ESA answers "busy" (HTTP 429/502/503), every request in the app pauses until this
// time, instead of each parallel request retrying on its own schedule and piling on.
let esaCooldownUntil = 0;

function noteEsaBusy(delayMs: number): void {
  esaCooldownUntil = Math.max(esaCooldownUntil, Date.now() + delayMs);
}

async function waitForEsaCooldown(): Promise<void> {
  const wait = esaCooldownUntil - Date.now();
  if (wait > 0) await new Promise((r) => setTimeout(r, wait));
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && (err.name === 'AbortError' || /abort/i.test(err.message));
}

async function fetchWithRetry(
  url: string,
  init: RequestInit,
  timeoutMs = 25000,
  retries = 2
): Promise<Response> {
  const parsed = assertAllowedGaiaUrl(url);
  const isEsaHost = parsed.hostname === 'gea.esac.esa.int';
  let lastErr: unknown = null;

  for (let attempt = 0; attempt <= retries; attempt++) {
    if (isEsaHost) {
      await waitForEsaCooldown();
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, {
        ...init,
        signal: controller.signal,
        headers: {
          'User-Agent': 'GaiaSentinel/1.2 (Astronomical Research Client)',
          ...(init.headers ?? {}),
        },
      });
      clearTimeout(timer);

      if (response.status === 429 || response.status === 503 || response.status === 502) {
        const retryAfterS = Number(response.headers.get('retry-after'));
        const delay = Number.isFinite(retryAfterS) && retryAfterS > 0 ? retryAfterS * 1000 : 2500 * 2 ** attempt;
        if (isEsaHost) {
          noteEsaBusy(delay);
        } else if (attempt < retries) {
          await new Promise((r) => setTimeout(r, delay));
        }
        if (attempt < retries) {
          await response.body?.cancel().catch(() => undefined);
          continue;
        }
      }
      return response;
    } catch (err) {
      clearTimeout(timer);
      lastErr = err;
      if (isAbortError(err)) break;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Archive request failed for ${parsed.hostname}`);
}

export async function runGaiaTapQuery(adql: string): Promise<Array<Record<string, unknown>>> {
  const isDr4Query = /\bgaiadr4\./i.test(adql);
  const isMultiJoin = /\bJOIN\b/i.test(adql);
  const esaBypassed = isEsaTapCircuitOpen();

  // When ESA TAP circuit breaker is open, skip ESA entirely on DR4 queries so batches never stall re-probing ESA.
  const endpoints = isDr4Query
    ? esaBypassed
      ? [{ url: ARI_GAIA_TAP_URL, label: 'ARI Heidelberg DR4 TAP', key: 'ari' as const, timeoutMs: 16000, retries: 1 }]
      : isMultiJoin
        ? [
            { url: GAIA_TAP_URL, label: 'ESA Gaia DR4 TAP', key: 'esa' as const, timeoutMs: 14000, retries: 0 },
            { url: ARI_GAIA_TAP_URL, label: 'ARI Heidelberg DR4 TAP', key: 'ari' as const, timeoutMs: 14000, retries: 0 },
          ]
        : [
            { url: GAIA_TAP_URL, label: 'ESA Gaia DR4 TAP', key: 'esa' as const, timeoutMs: 10000, retries: 0 },
            { url: ARI_GAIA_TAP_URL, label: 'ARI Heidelberg DR4 TAP', key: 'ari' as const, timeoutMs: 16000, retries: 1 },
          ]
    : [{ url: GAIA_TAP_URL, label: 'ESA Gaia TAP', key: 'esa' as const, timeoutMs: 14000, retries: 1 }];

  let lastErr: unknown = null;
  for (const ep of endpoints) {
    try {
      const rows = await runTapOnEndpoint(ep.url, ep.label, adql, ep.timeoutMs, ep.retries);
      if (ep.key === 'ari') transportStats.ariTapHits++;
      else transportStats.esaTapHits++;
      return rows;
    } catch (err) {
      lastErr = err;
      const errMsg = err instanceof Error ? err.message : String(err);
      if (ep.key === 'esa') {
        tripEsaTapCircuit(errMsg);
      }
      if (endpoints.length > 1) {
        console.warn(`[gaia-tap] ${ep.label} failed (${errMsg}); failing over...`);
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('All Gaia TAP mirrors failed');
}

async function runIrsaTapQuery(adql: string): Promise<Array<Record<string, unknown>>> {
  const rows = await runTapOnEndpoint(IRSA_TAP_URL, 'NASA/Caltech IRSA TAP', adql, 25000, 2);
  transportStats.irsaTapHits++;
  return rows;
}

async function runTapOnEndpoint(
  endpointUrl: string,
  label: string,
  adql: string,
  timeoutMs = 25000,
  retries = 2
): Promise<Array<Record<string, unknown>>> {
  // Always prefer CSV on all TAP mirrors: Gaia 64-bit source_ids (19 digits) lose
  // precision in JS JSON.parse() IEEE-754 doubles (rounding the last 3-4 digits to 000),
  // which breaks exact source_id matching for DataLink and CDN77 bulk shards.
  try {
    return await runGaiaTapQueryInFormat(endpointUrl, label, adql, 'csv', timeoutMs, retries);
  } catch (err) {
    if (err instanceof TapHttpError || endpointUrl !== GAIA_TAP_URL) throw err;
    try {
      return await runGaiaTapQueryInFormat(endpointUrl, label, adql, 'json', timeoutMs, retries);
    } catch (jsonErr) {
      throw new Error(
        `${err instanceof Error ? err.message : String(err)} | JSON retry: ${jsonErr instanceof Error ? jsonErr.message : String(jsonErr)}`
      );
    }
  }
}

class TapHttpError extends Error {}

async function runGaiaTapQueryInFormat(
  endpointUrl: string,
  label: string,
  adql: string,
  format: 'json' | 'csv',
  timeoutMs = 25000,
  retries = 2
): Promise<Array<Record<string, unknown>>> {
  const body = new URLSearchParams({
    REQUEST: 'doQuery',
    LANG: 'ADQL',
    FORMAT: format,
    QUERY: adql,
  });

  let response: Response;
  try {
    response = await fetchWithRetry(
      endpointUrl,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: body.toString(),
      },
      timeoutMs,
      retries
    );
  } catch (err) {
    throw new TapHttpError(`Could not reach ${label}: ${err instanceof Error ? err.message : String(err)}`);
  }

  const text = await response.text().catch(() => '');
  if (response.status === 503 || response.status === 502 || response.status === 429) {
    throw new TapHttpError(
      `The ESA Gaia archive is temporarily unavailable or overloaded (HTTP ${response.status}), even after 3 retries. ` +
        'This is a problem on ESA\'s side, not in Gaia Sentinel. Please try again later.'
    );
  }
  if (!response.ok) {
    throw new TapHttpError(
      `ESA Gaia TAP returned HTTP ${response.status}: ${text.slice(0, 300).replace(/\s+/g, ' ') || response.statusText}`
    );
  }

  const snippet = text.slice(0, 200).replace(/\s+/g, ' ');
  if (format === 'csv') {
    if (text.trim().startsWith('<')) {
      throw new Error(`${label} sent XML instead of CSV: ${snippet}`);
    }
    return parseCsvLines(text).map((row) => {
      const obj: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(row)) obj[k] = v === '' ? null : v;
      return obj;
    });
  }

  let payload: {
    metadata?: Array<{ name: string }>;
    data?: Array<Array<unknown>>;
  };
  try {
    // Quote unquoted 16+ digit integer tokens before JSON.parse so 64-bit Gaia source_ids stay exact
    const safeJsonText = text.replace(/([[,:\s])(\d{16,})(?=[,\]\s}])/g, '$1"$2"');
    payload = JSON.parse(safeJsonText);
  } catch {
    // e.g. an XML/VOTable error document, or an HTML maintenance page
    throw new Error(`${label} answer was not JSON: ${snippet}`);
  }

  // Previously a JSON answer of an unexpected shape silently became "0 rows", which is
  // indistinguishable from "no stars matched". Fail loudly instead.
  if (!Array.isArray(payload.metadata) || !Array.isArray(payload.data)) {
    throw new Error(`${label} JSON had an unexpected shape: ${snippet}`);
  }

  const columns = payload.metadata.map((m) => m.name.toLowerCase());
  return payload.data.map((row) => {
    const obj: Record<string, unknown> = {};
    for (let i = 0; i < columns.length; i++) {
      obj[columns[i]] = row[i];
    }
    return obj;
  });
}

function toNum(v: unknown): number | null {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function toBool(v: unknown): boolean {
  if (typeof v === 'boolean') return v;
  if (typeof v === 'string') return v.toLowerCase() === 'true' || v === '1' || v === 't';
  return Boolean(v);
}

function estimateTeffFromBpRp(bpRp: number | null): number | null {
  if (bpRp === null || !Number.isFinite(bpRp)) return null;
  const clamped = Math.min(Math.max(bpRp, -0.3), 4.2);
  // Smooth empirical Gaia BP-RP -> Teff relation
  const teff = 5600 / (0.62 + 0.36 * clamped + 0.04 * clamped * clamped);
  return Math.round(Math.min(22000, Math.max(2600, teff)));
}

function estimateMassFromTeff(teff: number | null): number | null {
  if (!teff) return null;
  if (teff >= 9000) return 2.2;
  if (teff >= 7200) return 1.6;
  if (teff >= 6200) return 1.25;
  if (teff >= 5400) return 1.0;
  if (teff >= 4500) return 0.78;
  if (teff >= 3600) return 0.52;
  return 0.28;
}

function parseRelatedSourceIds(raw: unknown): string[] {
  if (Array.isArray(raw)) {
    return raw.map((x) => String(x)).filter((s) => /^\d{8,20}$/.test(s));
  }
  if (typeof raw === 'string' && raw.trim().length > 0) {
    return raw
      .replace(/^[[{(]|[\]})]$/g, '')
      .split(/[\s,;]+/)
      .map((s) => s.trim())
      .filter((s) => /^\d{8,20}$/.test(s));
  }
  return [];
}

function mapTapRowToBaseStar(row: Record<string, unknown>, release: GaiaRelease): GaiaStarRecord {
  const sourceId = String(row.source_id);
  const parallax = toNum(row.parallax);
  const distancePc = parallax !== null && parallax > 0.05 ? Number((1000 / parallax).toFixed(2)) : null;

  const solType = row.nss_solution_type ?? row.solution_type;
  let nssOrbit: NssOrbitData | null = null;
  if (solType || (row.nss_period !== null && row.nss_period !== undefined)) {
    const p = toNum(row.nss_period);
    if (p !== null && p > 0) {
      nssOrbit = {
        nssSolutionType: String(solType ?? 'Orbital'),
        periodDays: p,
        periodError: toNum(row.nss_period_error),
        eccentricity: toNum(row.nss_eccentricity),
        semiAmplitudeKmS: toNum(row.nss_semi_amplitude_primary),
        aThieleInnes: toNum(row.a_thiele_innes),
        bThieleInnes: toNum(row.b_thiele_innes),
        fThieleInnes: toNum(row.f_thiele_innes),
        gThieleInnes: toNum(row.g_thiele_innes),
        significance: toNum(row.nss_significance),
      };
    }
  }

  let gaiaTransitHint: GaiaTransitHint | null = null;
  if (row.transit_period !== null && row.transit_period !== undefined) {
    const tp = toNum(row.transit_period);
    if (tp !== null && tp > 0) {
      gaiaTransitHint = {
        transitPeriodDays: tp,
        transitReferenceTime: toNum(row.transit_reference_time),
        transitDurationHours: toNum(row.transit_duration),
        transitDepthMmags: toNum(row.transit_depth),
        numInTransit: toNum(row.num_in_transit),
      };
    }
  }

  const bpRp = toNum(row.bp_rp);
  const teff =
    toNum(row.teff) ?? toNum(row.teff_gspphot) ?? toNum(row.teff_gspspec) ?? estimateTeffFromBpRp(bpRp);
  const radius = toNum(row.radius_flame) ?? toNum(row.radius_gspphot);
  const dr4Mass1 = toNum(row.dr4_m1);
  const dr4Mass2 = toNum(row.dr4_m2);
  const mass = toNum(row.mass_flame) ?? dr4Mass1;
  const dr4ExoplanetProba = toNum(row.dr4_exoplanet_proba);
  const dr4LowMassProba = toNum(row.dr4_lowmass_proba);
  const dr4FluxRatio = toNum(row.dr4_fluxratio);
  const dr4MultiplicityPairs = toNum(row.dr4_num_pairs);
  const dr4RelatedSourceIds = parseRelatedSourceIds(row.dr4_related_sources);
  const dr4CompactMassRatio = toNum(row.dr4_compact_mass_ratio);
  const dr4CompactPeriodDays = toNum(row.dr4_compact_period);
  const dr4VariableBestClass =
    typeof row.phot_variable_best_class === 'string' && row.phot_variable_best_class.trim().length > 0
      ? row.phot_variable_best_class.trim()
      : null;

  return {
    sourceId,
    release,
    ra: toNum(row.ra) ?? 0,
    dec: toNum(row.dec) ?? 0,
    parallaxMas: parallax,
    parallaxErrorMas: toNum(row.parallax_error),
    pmRaMasYr: toNum(row.pmra),
    pmDecMasYr: toNum(row.pmdec),
    pmRaErrorMasYr: toNum(row.pmra_error),
    pmDecErrorMasYr: toNum(row.pmdec_error),
    distancePc,
    photGMeanMag: toNum(row.phot_g_mean_mag),
    bpRp,
    ruwe: toNum(row.ruwe),
    teffK: teff,
    logg: toNum(row.logg) ?? toNum(row.logg_gspphot),
    feh: toNum(row.mh) ?? toNum(row.mh_gspphot),
    radiusSolar: radius,
    massSolar: mass,
    luminositySolar: toNum(row.lum_flame),
    radialVelocityKmS: toNum(row.radial_velocity),
    radialVelocityErrorKmS: toNum(row.radial_velocity_error),
    rvAmplitudeRobustKmS: toNum(row.rv_amplitude_robust),
    hasEpochPhotometry: toBool(row.has_epoch_photometry),
    hasXpSampled: toBool(row.has_xp_sampled),
    hasRvs: toBool(row.has_rvs),
    nssOrbit,
    nssOrbits: nssOrbit ? [nssOrbit] : undefined,
    gaiaTransitHint,
    coMovingCompanions: [],
    dr4ExoplanetProba,
    dr4LowMassProba,
    dr4Mass1Solar: dr4Mass1,
    dr4Mass2Solar: dr4Mass2,
    dr4FluxRatio,
    dr4MultiplicityPairs,
    dr4RelatedSourceIds,
    dr4CompactMassRatio,
    dr4CompactPeriodDays,
    dr4VariableBestClass,
    photometrySourceRelease: null,
    epochPhotometry: [],
    xpSpectrum: [],
    rvsSpectrum: [],
    fetchedAt: new Date().toISOString(),
    dataSource: 'esa_live',
  };
}

function appendUniqueNssOrbit(list: NssOrbitData[], orbit: NssOrbitData | null): void {
  if (!orbit || !orbit.periodDays || orbit.periodDays <= 0) return;
  const dup = list.some(
    (existing) =>
      existing.periodDays !== null &&
      Math.abs(existing.periodDays - orbit.periodDays!) / Math.max(0.1, existing.periodDays) < 0.025 &&
      existing.nssSolutionType === orbit.nssSolutionType
  );
  if (!dup) list.push(orbit);
}

function mergeTapRowsToBaseStars(rows: Array<Record<string, unknown>>, release: GaiaRelease): GaiaStarRecord[] {
  const byId = new Map<string, GaiaStarRecord>();
  for (const row of rows) {
    const star = mapTapRowToBaseStar(row, release);
    const existing = byId.get(star.sourceId);
    if (!existing) {
      byId.set(star.sourceId, star);
      continue;
    }
    const mergedOrbits: NssOrbitData[] = [...(existing.nssOrbits ?? (existing.nssOrbit ? [existing.nssOrbit] : []))];
    appendUniqueNssOrbit(mergedOrbits, star.nssOrbit);
    mergedOrbits.sort((a, b) => (b.significance ?? 0) - (a.significance ?? 0));

    const preferNew =
      (star.dr4ExoplanetProba ?? 0) > (existing.dr4ExoplanetProba ?? 0) ||
      (star.nssOrbit && !existing.nssOrbit);
    const chosen = preferNew ? { ...existing, ...star } : { ...existing };
    chosen.nssOrbits = mergedOrbits.length > 0 ? mergedOrbits : undefined;
    chosen.nssOrbit = mergedOrbits[0] ?? chosen.nssOrbit;
    if (!chosen.gaiaTransitHint && star.gaiaTransitHint) chosen.gaiaTransitHint = star.gaiaTransitHint;
    byId.set(star.sourceId, chosen);
  }
  return Array.from(byId.values());
}

// Splits one CSV line, respecting double-quoted fields (Gaia's array columns such as
// "[1.2, 3.4, ...]" contain commas and are quoted, so a plain split(',') breaks them).
function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out.map((v) => v.trim());
}

function parseCsvLines(csvText: string): Array<Record<string, string>> {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));
  if (lines.length < 2) return [];

  const headers = splitCsvLine(lines[0]).map((h) => h.toLowerCase());
  const rows: Array<Record<string, string>> = [];

  for (let i = 1; i < lines.length; i++) {
    const parts = splitCsvLine(lines[i]);
    if (parts.length < headers.length) continue;
    const obj: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = parts[c] ?? '';
    }
    rows.push(obj);
  }
  return rows;
}

// Gaia retired the DataLink DATA_STRUCTURE values this app used ("RAW", and "COMBINED"
// before that) in the 14 Oct 2026 archive release: INDIVIDUAL -> DATAMODEL_STANDARD and
// RAW -> DATAMODEL_GAIA. Requests with the old values stopped returning data, so every
// star ended up with an empty light curve and spectrum and nothing could ever be detected.
// We ask for the current one-point-per-row layout. (The legacy "INDIVIDUAL" name now
// answers HTTP 500, so it is no longer tried.)
const DATALINK_STRUCTURES = ['DATAMODEL_STANDARD'] as const;
const dataLinkWarned = new Set<string>();

// DataLink can take well over 30 s per request while the archive is busy (Gaia DR4 went
// live in December 2026), so give each download plenty of time and don't pile up
// parallel requests, which only makes every one of them slower.
const DATALINK_TIMEOUT_MS = 120_000;
const DATALINK_MAX_PARALLEL = 2;
let dataLinkActive = 0;
const dataLinkQueue: Array<() => void> = [];

async function withDataLinkSlot<T>(fn: () => Promise<T>): Promise<T> {
  if (dataLinkActive >= DATALINK_MAX_PARALLEL) {
    await new Promise<void>((resolve) => dataLinkQueue.push(resolve));
  }
  dataLinkActive++;
  try {
    return await fn();
  } finally {
    dataLinkActive--;
    dataLinkQueue.shift()?.();
  }
}

export interface DataLinkAttemptReport {
  url: string;
  status: number | null;
  contentType: string | null;
  bytes: number;
  preview: string;
  rows: number;
  error: string | null;
}

export async function fetchDataLinkCsvDetailed(
  sourceId: string,
  release: GaiaRelease,
  retrievalType: 'EPOCH_PHOTOMETRY' | 'XP_SAMPLED' | 'RVS'
): Promise<{ rows: Array<Record<string, string>>; attempts: DataLinkAttemptReport[] }> {
  const safeId = validateSourceId(sourceId);
  const releasePrefix = release === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';
  const attempts: DataLinkAttemptReport[] = [];

  // 1. Try ESA DataLink unless its 503 circuit breaker is already open
  if (!isDataLinkCircuitOpen()) {
    const idForms = [`${releasePrefix} ${safeId}`, safeId];
    for (const structure of DATALINK_STRUCTURES) {
      for (const idForm of idForms) {
        const previous = attempts[attempts.length - 1];
        if (idForm === safeId && !(previous?.status && previous.status >= 400 && previous.status < 500)) {
          continue;
        }
        const params = new URLSearchParams({
          RETRIEVAL_TYPE: retrievalType,
          ID: idForm,
          RELEASE: releasePrefix,
          FORMAT: 'csv',
          DATA_STRUCTURE: structure,
        });
        if (retrievalType === 'EPOCH_PHOTOMETRY') params.set('VALID_DATA', 'true');
        const url = `${GAIA_DATALINK_URL}?${params.toString()}`;
        const report: DataLinkAttemptReport = {
          url,
          status: null,
          contentType: null,
          bytes: 0,
          preview: '',
          rows: 0,
          error: null,
        };
        attempts.push(report);
        const started = Date.now();
        try {
          // Use a fast probe timeout so a stalled/503 DataLink fails over quickly to ESA CDN77
          const probeTimeout = 14_000;
          const resp = await withDataLinkSlot(() => fetchWithRetry(url, { method: 'GET' }, probeTimeout, 0));
          report.status = resp.status;
          report.contentType = resp.headers.get('content-type');
          const buf = Buffer.from(await resp.arrayBuffer());
          report.bytes = buf.length;
          if (resp.status === 503 || resp.status === 502 || resp.status === 429) {
            report.error = `HTTP ${resp.status}`;
            tripDataLinkCircuit(`HTTP ${resp.status}`);
            break;
          }
          let text = '';
          try {
            text = decodeDataLinkBody(buf, retrievalType);
          } catch (err) {
            report.error = `could not unpack response: ${err instanceof Error ? err.message : String(err)}`;
            continue;
          }
          report.preview = text.slice(0, 300);
          if (!resp.ok) {
            report.error = `HTTP ${resp.status}`;
            continue;
          }
          if (!text || text.trim().startsWith('<')) {
            report.error = 'response was not CSV';
            continue;
          }
          const parsed = parseCsvLines(text);
          report.rows = parsed.length;
          if (parsed.length > 0) {
            transportStats.dataLinkHits++;
            return { rows: parsed, attempts };
          }
          report.error = 'CSV had no data rows';
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          report.error = /abort/i.test(msg)
            ? `no answer from ESA DataLink within ${Math.round((Date.now() - started) / 1000)} s (timed out)`
            : msg;
          tripDataLinkCircuit(report.error);
          break;
        }
      }
    }
  }

  // 2. Automatic ESA CDN77 bulk-shard fallback (shared Gaia source_id works for both DR3 and DR4 targets when DataLink is 503)
  const cdnRes = await fetchProductsFromEsaCdn(retrievalType, [safeId]);
  const rows = cdnRes.rowsById.get(safeId) ?? [];
  attempts.push({
    url: cdnRes.shardUrls[0] ?? 'https://cdn.gea.esac.esa.int/Gaia/gdr3/',
    status: rows.length > 0 ? 200 : cdnRes.errors.length > 0 ? 502 : 204,
    contentType: 'application/gzip (ESA CDN77 bulk shard)',
    bytes: 0,
    preview: rows.length > 0 ? `Extracted ${rows.length} bulk array row from ESA CDN77 shard` : '',
    rows: rows.length,
    error: rows.length > 0 ? null : cdnRes.errors[0] ?? 'Star not present in ESA CDN77 bulk shard',
  });
  if (rows.length > 0) {
    transportStats.cdnBulkHits++;
    return { rows, attempts };
  }

  return { rows: [], attempts };
}

async function fetchDataLinkCsv(
  sourceId: string,
  release: GaiaRelease,
  retrievalType: 'EPOCH_PHOTOMETRY' | 'XP_SAMPLED' | 'RVS'
): Promise<Array<Record<string, string>>> {
  const safeId = validateSourceId(sourceId);
  const releasePrefix = release === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';
  const { rows, attempts } = await fetchDataLinkCsvDetailed(sourceId, release, retrievalType);
  markAttempted(retrievalType, release, safeId);
  if (rows.length > 0) return rows;
  const problems = attempts.map(
    (a) => `${new URL(a.url).searchParams.get('DATA_STRUCTURE')}: ${a.error ?? 'no data'} ${a.preview.slice(0, 100).replace(/\s+/g, ' ')}`
  );

  // Don't fail silently: an empty light curve makes every detector return nothing.
  const warnKey = `${retrievalType}:${problems.map((p) => p.split(':')[1]).join('|')}`;
  if (problems.length > 0 && !dataLinkWarned.has(warnKey)) {
    dataLinkWarned.add(warnKey);
    console.warn(
      `[gaia-datalink] No ${retrievalType} data for ${releasePrefix} ${safeId}. ${problems.join(' ; ')}`
    );
  }
  return [];
}

// Parses "[1.0, 2.0, NaN]" / "(1.0,2.0)" / "1.0 2.0" array cells used by the DATAMODEL_GAIA layout.
function parseArrayCell(cell: string | undefined): Array<number | null> {
  if (!cell) return [];
  const inner = cell.trim().replace(/^[[(]|[\])]$/g, '');
  if (inner.length === 0) return [];
  return inner.split(/[\s,]+/).filter((v) => v.length > 0).map((v) => toNum(v));
}

export function parseEpochPhotometryRows(rows: Array<Record<string, string>>): PhotometryPoint[] {
  const points: PhotometryPoint[] = [];
  for (const r of rows) {
    // Array layout (DATAMODEL_GAIA, formerly RAW): one row per source, one array per column.
    if (r.g_transit_time !== undefined && (r.g_transit_time.includes('[') || r.g_transit_time.includes('('))) {
      const bands: Array<{ band: 'G' | 'BP' | 'RP'; t: string; f: string; fe: string; m: string; rej?: string }> = [
        { band: 'G', t: 'g_transit_time', f: 'g_transit_flux', fe: 'g_transit_flux_error', m: 'g_transit_mag', rej: 'variability_flag_g_reject' },
        { band: 'BP', t: 'bp_obs_time', f: 'bp_flux', fe: 'bp_flux_error', m: 'bp_mag', rej: 'variability_flag_bp_reject' },
        { band: 'RP', t: 'rp_obs_time', f: 'rp_flux', fe: 'rp_flux_error', m: 'rp_mag', rej: 'variability_flag_rp_reject' },
      ];
      for (const b of bands) {
        const ts = parseArrayCell(r[b.t]);
        const fs = parseArrayCell(r[b.f]);
        const fes = parseArrayCell(r[b.fe]);
        const ms = parseArrayCell(r[b.m]);
        const rejs = b.rej ? (r[b.rej] ?? '').replace(/^[[(]|[\])]$/g, '').split(/[\s,]+/) : [];
        for (let i = 0; i < ts.length; i++) {
          const time = ts[i];
          const flux = fs[i] ?? null;
          if (time === null || flux === null || flux <= 0) continue;
          points.push({
            time,
            band: b.band,
            mag: ms[i] ?? 15,
            flux,
            fluxError: Math.max(fes[i] ?? flux * 0.005, 1e-6),
            rejectedByPhotometry: false,
            rejectedByVariability: toBool(rejs[i] ?? 'false'),
          });
        }
      }
      continue;
    }

    // Flat layout (DATAMODEL_STANDARD, formerly INDIVIDUAL): one photometric point per row.
    const bandRaw = (r.band ?? 'G').toUpperCase();
    const band: 'G' | 'BP' | 'RP' = bandRaw === 'BP' ? 'BP' : bandRaw === 'RP' ? 'RP' : 'G';
    const time = toNum(r.time ?? r.g_transit_time ?? r.bp_obs_time ?? r.rp_obs_time);
    const flux = toNum(r.flux ?? r.g_transit_flux);
    const mag = toNum(r.mag ?? r.g_transit_mag);
    const fluxError = toNum(r.flux_error ?? r.g_transit_flux_error) ?? (flux ? flux * 0.005 : 1);

    if (time === null || flux === null || flux <= 0) continue;
    points.push({
      time,
      band,
      mag: mag ?? 15,
      flux,
      fluxError: Math.max(fluxError, 1e-6),
      rejectedByPhotometry: toBool(r.rejected_by_photometry),
      rejectedByVariability: toBool(r.rejected_by_variability),
    });
  }
  points.sort((a, b) => a.time - b.time);
  return points;
}

export function parseSpectrumRows(
  rows: Array<Record<string, string>>,
  kind: 'XP_SAMPLED' | 'RVS' = 'XP_SAMPLED'
): SpectrumPoint[] {
  const points: SpectrumPoint[] = [];
  for (const r of rows) {
    // Array-per-row bulk format from ESA CDN77 (XpSampledMeanSpectrum / RvsMeanSpectrum)
    if (r.flux !== undefined && (r.flux.includes('[') || r.flux.includes('('))) {
      const fluxes = parseArrayCell(r.flux);
      const errs = parseArrayCell(r.flux_error);
      const isRvs = kind === 'RVS' || fluxes.length > 1000;
      // Gaia DR3 XP sampled grid: 336..1020 nm (step 2.0 nm, 343 pts); RVS grid: 846..870 nm (step 0.01 nm, 2401 pts)
      const startNm = isRvs ? 846.0 : 336.0;
      const stepNm = isRvs ? 0.01 : 2.0;
      const stride = isRvs && fluxes.length > 800 ? 4 : 1;
      for (let i = 0; i < fluxes.length; i += stride) {
        const flux = fluxes[i];
        if (flux === null) continue;
        const fluxError = errs[i] ?? Math.abs(flux) * 0.02;
        points.push({
          wavelengthNm: Number((startNm + i * stepNm).toFixed(2)),
          flux,
          fluxError: Math.max(Math.abs(fluxError), 1e-22),
        });
      }
      continue;
    }

    // Flat one-point-per-row format from DataLink DATAMODEL_STANDARD
    const wavelengthNm = toNum(r.wavelength ?? r.lambda);
    const flux = toNum(r.flux);
    const fluxError = toNum(r.flux_error) ?? (flux ? Math.abs(flux) * 0.02 : 1e-18);
    if (wavelengthNm === null || flux === null) continue;
    points.push({
      wavelengthNm,
      flux,
      fluxError: Math.max(Math.abs(fluxError), 1e-22),
    });
  }
  points.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  return points;
}

function angularSeparationArcsec(ra1Deg: number, dec1Deg: number, ra2Deg: number, dec2Deg: number): number {
  const dRa = (ra2Deg - ra1Deg) * Math.cos(((dec1Deg + dec2Deg) * 0.5 * Math.PI) / 180);
  const dDec = dec2Deg - dec1Deg;
  return Math.sqrt(dRa * dRa + dDec * dDec) * 3600;
}

// Queries ESA Gaia TAP for gravitationally bound co-moving, co-distant stellar companions (binaries up to octuple+ hierarchies!)
export async function fetchCoMovingCompanions(
  star: GaiaStarRecord
): Promise<StellarCompanionComponent[]> {
  if (
    star.parallaxMas === null ||
    star.parallaxMas < 0.5 ||
    star.pmRaMasYr === null ||
    star.pmRaMasYr === undefined ||
    star.pmDecMasYr === null ||
    star.pmDecMasYr === undefined
  ) {
    return [];
  }

  const release = validateRelease(star.release);
  const safeId = validateSourceId(star.sourceId);
  const ra = clampFinite(star.ra, 0, 360, 0);
  const dec = clampFinite(star.dec, -90, 90, 0);
  const plx = star.parallaxMas;
  const plxErr = Math.max(star.parallaxErrorMas ?? 0.1, 0.05);

  // Search up to 50,000 AU projected separation, bounded between 0.015 deg and 0.18 deg
  const maxRadiusDeg = Math.min(0.18, Math.max(0.015, (50000 * plx) / 3_600_000));
  const plxTol = Math.max(0.45, 3.2 * Math.sqrt(plxErr * plxErr + 0.15 * 0.15));
  // Bound orbital tangential velocity < ~6 km/s -> delta_pm < 6 * plx / 4.74 + 2.0 mas/yr
  const pmTol = Math.min(18, (6.0 * plx) / 4.74 + 2.0);
  const teffSelect = release === 'gaiadr4' ? 'gs.teff,' : 'gs.teff_gspphot,';

  const adql = `
    SELECT TOP 12
      gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
      gs.pmra, gs.pmdec, gs.phot_g_mean_mag, gs.bp_rp, ${teffSelect} gs.ruwe
    FROM ${release}.gaia_source AS gs
    WHERE 1 = CONTAINS(POINT('ICRS', gs.ra, gs.dec), CIRCLE('ICRS', ${ra}, ${dec}, ${maxRadiusDeg.toFixed(5)}))
      AND gs.source_id != ${safeId}
      AND gs.parallax BETWEEN ${(plx - plxTol).toFixed(4)} AND ${(plx + plxTol).toFixed(4)}
      AND gs.pmra BETWEEN ${(star.pmRaMasYr - pmTol).toFixed(4)} AND ${(star.pmRaMasYr + pmTol).toFixed(4)}
      AND gs.pmdec BETWEEN ${(star.pmDecMasYr - pmTol).toFixed(4)} AND ${(star.pmDecMasYr + pmTol).toFixed(4)}
  `;

  const pmRa = star.pmRaMasYr;
  const pmDec = star.pmDecMasYr;

  try {
    let rows: Array<Record<string, unknown>> = [];
    const buildIrsaCompanionAdql = () => `
      SELECT TOP 12
        source_id, ra, dec, parallax, parallax_error,
        pmra, pmdec, phot_g_mean_mag, bp_rp, teff_gspphot, ruwe
      FROM gaia_dr3_source
      WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', ${ra}, ${dec}, ${maxRadiusDeg.toFixed(5)}))
        AND source_id != ${safeId}
        AND parallax BETWEEN ${(plx - plxTol).toFixed(4)} AND ${(plx + plxTol).toFixed(4)}
        AND pmra BETWEEN ${(pmRa - pmTol).toFixed(4)} AND ${(pmRa + pmTol).toFixed(4)}
        AND pmdec BETWEEN ${(pmDec - pmTol).toFixed(4)} AND ${(pmDec + pmTol).toFixed(4)}
    `;
    if (release === 'gaiadr3' && isEsaTapCircuitOpen()) {
      rows = await runIrsaTapQuery(buildIrsaCompanionAdql());
    } else {
      try {
        rows = await runGaiaTapQuery(adql);
      } catch (esaErr) {
        // If ESA TAP is overloaded on DR3, seamlessly fail over to NASA/Caltech IRSA's official gaia_dr3_source mirror
        if (release === 'gaiadr3') {
          rows = await runIrsaTapQuery(buildIrsaCompanionAdql());
        } else {
          throw esaErr;
        }
      }
    }
    const companions: StellarCompanionComponent[] = [];
    const distPc = 1000 / plx;
    const labels = ['B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L'];

    for (const row of rows) {
      const cRa = toNum(row.ra);
      const cDec = toNum(row.dec);
      const cPlx = toNum(row.parallax);
      const cPmRa = toNum(row.pmra);
      const cPmDec = toNum(row.pmdec);
      if (cRa === null || cDec === null || cPlx === null || cPmRa === null || cPmDec === null) continue;

      const pmDiff = Math.hypot(cPmRa - star.pmRaMasYr, cPmDec - star.pmDecMasYr);
      if (pmDiff > pmTol) continue;

      const cPlxErr = Math.max(toNum(row.parallax_error) ?? 0.15, 0.05);
      const pairPlxTol = Math.max(0.4, 3.2 * Math.hypot(plxErr, cPlxErr));
      const plxDiff = Math.abs(cPlx - plx);
      if (plxDiff > pairPlxTol) continue;

      const sepArcsec = angularSeparationArcsec(ra, dec, cRa, cDec);
      const sepAu = sepArcsec * distPc;
      if (sepAu > 60000) continue;

      const bpRp = toNum(row.bp_rp);
      const teffK = toNum(row.teff_gspphot) ?? estimateTeffFromBpRp(bpRp);
      const massSolar = estimateMassFromTeff(teffK);

      companions.push({
        sourceId: String(row.source_id),
        label: `Component ${labels[companions.length] ?? String(companions.length + 2)}`,
        componentType: 'resolved_comoving',
        separationArcsec: Number(sepArcsec.toFixed(2)),
        projectedSepAu: Math.round(sepAu),
        photGMeanMag: toNum(row.phot_g_mean_mag),
        bpRp,
        teffK,
        massSolar,
        pmDiffMasYr: Number(pmDiff.toFixed(2)),
        parallaxDiffMas: Number(plxDiff.toFixed(3)),
      });
    }

    companions.sort((a, b) => a.projectedSepAu - b.projectedSepAu);
    companions.forEach((c, idx) => {
      c.label = `Component ${labels[idx] ?? String(idx + 2)}`;
    });
    return companions;
  } catch {
    return [];
  }
}

// --- Batched DataLink downloads ---
// ESA's DataLink service accepts a comma-separated list of up to 5,000 source_ids per
// request (Gaia Archive FAQ). Downloading star by star sent ~3 requests per star; a batch
// sends 1 request per product type for the whole batch.
const DATALINK_BATCH_SIZE = 50;
const DATALINK_RECHECK_MS = 15 * 60 * 1000;
const dataLinkAttempted = new Map<string, number>();

type DataLinkProduct = 'EPOCH_PHOTOMETRY' | 'XP_SAMPLED' | 'RVS';

function attemptKey(type: DataLinkProduct, release: GaiaRelease, sourceId: string): string {
  return `${type}:${release}:${sourceId}`;
}

/** True if this product was already requested for this star recently (whether or not ESA had data). */
function recentlyAttempted(type: DataLinkProduct, release: GaiaRelease, sourceId: string): boolean {
  const at = dataLinkAttempted.get(attemptKey(type, release, sourceId));
  return at !== undefined && Date.now() - at < DATALINK_RECHECK_MS;
}

function markAttempted(type: DataLinkProduct, release: GaiaRelease, sourceId: string): void {
  dataLinkAttempted.set(attemptKey(type, release, sourceId), Date.now());
}

function extractSourceIdFromName(name: string): string | null {
  const m = name.match(/(\d{6,20})(?!.*\d{6,20})/);
  return m ? m[1] : null;
}

function wantsProduct(star: GaiaStarRecord, type: DataLinkProduct): boolean {
  if (type === 'EPOCH_PHOTOMETRY') return star.hasEpochPhotometry || star.release === 'gaiadr4';
  if (type === 'XP_SAMPLED') return star.hasXpSampled || star.release === 'gaiadr4';
  return star.hasRvs;
}

function hasProduct(star: GaiaStarRecord, type: DataLinkProduct): boolean {
  if (type === 'EPOCH_PHOTOMETRY') return star.epochPhotometry.length > 0;
  if (type === 'XP_SAMPLED') return star.xpSpectrum.length > 0;
  return star.rvsSpectrum.length > 0;
}

/**
 * Downloads light curves / spectra for many stars with one DataLink request per product
 * type (in chunks of 50 ids) and stores them in the local cache, so the per-star
 * enrichStarWithDataLink() calls that follow don't contact ESA again.
 */
export async function prefetchDataLinkBatch(
  stars: GaiaStarRecord[],
  options: {
    fetchPhotometry: boolean;
    fetchSpectra: boolean;
    persistToStarCache?: boolean;
    onProgress?: (info: CdnProgressInfo) => void;
  }
): Promise<{ requests: number; starsFilled: number }> {
  const persist = options.persistToStarCache !== false;
  const types: DataLinkProduct[] = [];
  if (options.fetchPhotometry) types.push('EPOCH_PHOTOMETRY');
  if (options.fetchSpectra) types.push('XP_SAMPLED', 'RVS');
  let requests = 0;
  const filled = new Set<string>();

  for (const release of ['gaiadr3', 'gaiadr4'] as GaiaRelease[]) {
    const ofRelease = stars.filter((s) => s.release === release);
    if (ofRelease.length === 0) continue;
    const releasePrefix = release === 'gaiadr4' ? 'Gaia DR4' : 'Gaia DR3';

    for (const type of types) {
      const need = ofRelease.filter((s) => {
        if (!wantsProduct(s, type) || recentlyAttempted(type, release, s.sourceId)) return false;
        if (hasProduct(s, type)) return false;
        const cached = getCachedStar(s.sourceId);
        if (cached && hasProduct(cached, type)) {
          if (type === 'EPOCH_PHOTOMETRY') s.epochPhotometry = cached.epochPhotometry;
          else if (type === 'XP_SAMPLED') s.xpSpectrum = cached.xpSpectrum;
          else s.rvsSpectrum = cached.rvsSpectrum;
          return false;
        }
        return true;
      });

      // When DataLink is bypassed, group ALL remaining stars in a single CDN77 call so
      // shared HEALPix8 bulk shards are streamed once instead of once per small DataLink chunk.
      for (let i = 0; i < need.length; ) {
        const chunkSize = isDataLinkCircuitOpen()
          ? Math.max(1, need.length - i)
          : DATALINK_BATCH_SIZE;
        const chunk = need.slice(i, i + chunkSize);
        i += chunk.length;
        const ids = chunk.map((s) => validateSourceId(s.sourceId));
        let rowsById = new Map<string, Array<Record<string, string>>>();
        let fetchedViaCdn = false;

        // 1. Try ESA DataLink ONLY if its circuit breaker is closed
        if (!isDataLinkCircuitOpen()) {
          const params = new URLSearchParams({
            RETRIEVAL_TYPE: type,
            ID: ids.join(','),
            RELEASE: releasePrefix,
            FORMAT: 'csv',
            DATA_STRUCTURE: DATALINK_STRUCTURES[0],
            USE_ZIP_ALWAYS: 'true',
          });
          if (type === 'EPOCH_PHOTOMETRY') params.set('VALID_DATA', 'true');
          const url = `${GAIA_DATALINK_URL}?${params.toString()}`;
          requests++;

          try {
            const batchTimeout = 8_000;
            const resp = await withDataLinkSlot(() =>
              fetchWithRetry(url, { method: 'GET' }, batchTimeout, 0)
            );
            const buf = Buffer.from(await resp.arrayBuffer());
            if (resp.status === 503 || resp.status === 502 || resp.status === 429) {
              tripDataLinkCircuit(`HTTP ${resp.status}`);
              throw new Error(`HTTP ${resp.status}`);
            }
            if (!resp.ok) {
              throw new Error(`HTTP ${resp.status} ${buf.toString('utf8', 0, 120).replace(/\s+/g, ' ')}`);
            }
            const plain = isGzip(buf) ? zlib.gunzipSync(buf) : buf;
            const entries = isZip(plain) ? unzipEntries(plain) : [{ name: '', data: plain }];
            for (const entry of entries) {
              const rows = parseCsvLines(decodeDataLinkBody(entry.data));
              const fileId = extractSourceIdFromName(entry.name);
              for (const row of rows) {
                const id = row.source_id || fileId;
                if (!id) continue;
                const list = rowsById.get(id) ?? [];
                list.push(row);
                rowsById.set(id, list);
              }
            }
            if (rowsById.size === 0 && ids.length >= 2) {
              tripDataLinkCircuit('ESA DataLink returned empty product payload');
            } else {
              transportStats.dataLinkHits += rowsById.size;
              for (const id of ids) markAttempted(type, release, id);
            }
          } catch (err) {
            const msg = isAbortError(err) ? 'timed out' : err instanceof Error ? err.message : String(err);
            tripDataLinkCircuit(msg);
          }
        }

        // 2. If DataLink was bypassed or failed, stream from ESA CDN77 static bulk shards
        // (Shared Gaia source_ids allow DR4 stars to seamlessly retrieve archive epoch photometry/spectra!)
        if (rowsById.size === 0 && isDataLinkCircuitOpen()) {
          requests++;
          const cdnRes = await fetchProductsFromEsaCdn(type, ids, options.onProgress);
          rowsById = cdnRes.rowsById;
          fetchedViaCdn = true;
          if (rowsById.size > 0) {
            transportStats.cdnBulkHits += rowsById.size;
            console.info(
              `[gaia-cdn77] Hydrated ${rowsById.size}/${ids.length} ${release.toUpperCase()} ${type} stars via ESA CDN77 bulk edge (${cdnRes.shardUrls.length} shard${cdnRes.shardUrls.length === 1 ? '' : 's'}).`
            );
          } else if (cdnRes.errors.length > 0) {
            console.warn(`[gaia-cdn77] Bulk ${type} fallback reported errors: ${cdnRes.errors[0]}`);
          }
          for (const id of ids) markAttempted(type, release, id);
        }

        for (const star of chunk) {
          const rows = rowsById.get(star.sourceId);
          if (!rows || rows.length === 0) continue;
          const nowIso = new Date().toISOString();
          if (type === 'EPOCH_PHOTOMETRY') {
            star.epochPhotometry = parseEpochPhotometryRows(rows);
            star.photometrySourceRelease = fetchedViaCdn ? 'gaiadr3' : release;
          } else if (type === 'XP_SAMPLED') {
            star.xpSpectrum = parseSpectrumRows(rows, 'XP_SAMPLED');
          } else {
            star.rvsSpectrum = parseSpectrumRows(rows, 'RVS');
          }
          star.fetchedAt = nowIso;

          if (persist) {
            const cached = getCachedStar(star.sourceId);
            const target: GaiaStarRecord = cached
              ? {
                  ...cached,
                  nssOrbit: cached.nssOrbit ?? star.nssOrbit,
                  gaiaTransitHint: cached.gaiaTransitHint ?? star.gaiaTransitHint,
                  epochPhotometry:
                    type === 'EPOCH_PHOTOMETRY' ? star.epochPhotometry : cached.epochPhotometry,
                  photometrySourceRelease:
                    type === 'EPOCH_PHOTOMETRY'
                      ? star.photometrySourceRelease
                      : cached.photometrySourceRelease,
                  xpSpectrum: type === 'XP_SAMPLED' ? star.xpSpectrum : cached.xpSpectrum,
                  rvsSpectrum: type === 'RVS' ? star.rvsSpectrum : cached.rvsSpectrum,
                  fetchedAt: nowIso,
                }
              : { ...star };
            saveCachedStar(target);
          }
          filled.add(star.sourceId);
        }
      }
    }
  }
  return { requests, starsFilled: filled.size };
}

export async function enrichStarWithDataLink(
  star: GaiaStarRecord,
  options: {
    fetchPhotometry: boolean;
    fetchSpectra: boolean;
    fetchCompanions?: boolean;
    persistToStarCache?: boolean;
  }
): Promise<GaiaStarRecord> {
  const persist = options.persistToStarCache !== false;
  const cached = getCachedStar(star.sourceId);
  const needsCompanions = Boolean(options.fetchCompanions);
  const cachedHasCompanions = cached !== null && Array.isArray(cached.coMovingCompanions);

  const rel = validateRelease(star.release);
  const triedLc = recentlyAttempted('EPOCH_PHOTOMETRY', rel, star.sourceId);
  const triedXp = recentlyAttempted('XP_SAMPLED', rel, star.sourceId);
  const triedRvs = recentlyAttempted('RVS', rel, star.sourceId);

  const mergedBase: GaiaStarRecord = cached
    ? {
        ...cached,
        pmRaMasYr: cached.pmRaMasYr ?? star.pmRaMasYr,
        pmDecMasYr: cached.pmDecMasYr ?? star.pmDecMasYr,
        parallaxErrorMas: cached.parallaxErrorMas ?? star.parallaxErrorMas,
        nssOrbit: cached.nssOrbit ?? star.nssOrbit,
        gaiaTransitHint: cached.gaiaTransitHint ?? star.gaiaTransitHint,
        epochPhotometry:
          cached.epochPhotometry.length > 0 ? cached.epochPhotometry : star.epochPhotometry,
        xpSpectrum: cached.xpSpectrum.length > 0 ? cached.xpSpectrum : star.xpSpectrum,
        rvsSpectrum: cached.rvsSpectrum.length > 0 ? cached.rvsSpectrum : star.rvsSpectrum,
      }
    : { ...star };

  if (
    (!options.fetchPhotometry || !star.hasEpochPhotometry || mergedBase.epochPhotometry.length > 0 || triedLc) &&
    (!options.fetchSpectra || !star.hasXpSampled || mergedBase.xpSpectrum.length > 0 || triedXp) &&
    (!options.fetchSpectra || !star.hasRvs || mergedBase.rvsSpectrum.length > 0 || triedRvs) &&
    (!needsCompanions || cachedHasCompanions || Array.isArray(mergedBase.coMovingCompanions))
  ) {
    return mergedBase;
  }

  const enriched: GaiaStarRecord = mergedBase;
  const tasks: Array<Promise<void>> = [];

  if (options.fetchPhotometry && (star.hasEpochPhotometry || star.release === 'gaiadr4') && enriched.epochPhotometry.length === 0 && !triedLc) {
    tasks.push(
      fetchDataLinkCsv(star.sourceId, star.release, 'EPOCH_PHOTOMETRY').then((rows) => {
        enriched.epochPhotometry = parseEpochPhotometryRows(rows);
      })
    );
  }

  if (options.fetchSpectra && (star.hasXpSampled || star.release === 'gaiadr4') && enriched.xpSpectrum.length === 0 && !triedXp) {
    tasks.push(
      fetchDataLinkCsv(star.sourceId, star.release, 'XP_SAMPLED').then((rows) => {
        enriched.xpSpectrum = parseSpectrumRows(rows, 'XP_SAMPLED');
      })
    );
  }

  if (options.fetchSpectra && star.hasRvs && enriched.rvsSpectrum.length === 0 && !triedRvs) {
    tasks.push(
      fetchDataLinkCsv(star.sourceId, star.release, 'RVS').then((rows) => {
        enriched.rvsSpectrum = parseSpectrumRows(rows, 'RVS');
      })
    );
  }

  if (needsCompanions) {
    tasks.push(
      fetchCoMovingCompanions(enriched).then((comps) => {
        enriched.coMovingCompanions = comps;
      })
    );
  }

  await Promise.all(tasks);
  enriched.fetchedAt = new Date().toISOString();
  if (persist) {
    saveCachedStar(enriched);
  }
  return enriched;
}

function getCoreSelectColumns(release: GaiaRelease): string {
  if (release === 'gaiadr4') {
    return `
      gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
      gs.pmra, gs.pmdec, gs.pmra_error, gs.pmdec_error,
      gs.phot_g_mean_mag, gs.bp_rp, gs.ruwe,
      gs.teff, gs.logg, gs.mh,
      gs.radial_velocity, gs.radial_velocity_error,
      gs.phot_variable_best_class,
      'True' AS has_epoch_photometry, 'True' AS has_xp_sampled, 'False' AS has_rvs
    `;
  }
  return `
    gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
    gs.pmra, gs.pmdec, gs.pmra_error, gs.pmdec_error,
    gs.phot_g_mean_mag, gs.bp_rp, gs.ruwe,
    gs.teff_gspphot, gs.logg_gspphot, gs.mh_gspphot, gs.radial_velocity,
    gs.radial_velocity_error, gs.rv_amplitude_robust,
    gs.has_epoch_photometry, gs.has_xp_sampled, gs.has_rvs,
    ap.radius_flame, ap.radius_gspphot, ap.mass_flame, ap.lum_flame, ap.teff_gspspec
  `;
}

function getNssSelectColumns(release: GaiaRelease): string {
  const solCol = release === 'gaiadr4' ? 'nss.solution_type AS nss_solution_type' : 'nss.nss_solution_type';
  const dr4Extras =
    release === 'gaiadr4'
      ? `,
      nm.m1 AS dr4_m1, nm.m2 AS dr4_m2, nm.fluxratio AS dr4_fluxratio,
      nm.exoplanet_candidate_hrd_proba AS dr4_exoplanet_proba,
      nm.lowmass_candidate_hrd_proba AS dr4_lowmass_proba,
      nmul.number_of_pairs AS dr4_num_pairs, nmul.related_sources AS dr4_related_sources,
      vcc.mod_min_mass_ratio AS dr4_compact_mass_ratio, vcc.period AS dr4_compact_period`
      : '';
  return `
    ${solCol}, nss.period AS nss_period, nss.period_error AS nss_period_error,
    nss.eccentricity AS nss_eccentricity, nss.semi_amplitude_primary AS nss_semi_amplitude_primary,
    nss.a_thiele_innes, nss.b_thiele_innes, nss.f_thiele_innes, nss.g_thiele_innes,
    nss.significance AS nss_significance${dr4Extras}
  `;
}

function getAstroJoin(release: GaiaRelease): string {
  return release === 'gaiadr3'
    ? `LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON gs.source_id = ap.source_id`
    : `
      LEFT JOIN gaiadr4.nss_masses AS nm ON gs.source_id = nm.source_id
      LEFT JOIN gaiadr4.nss_multiplicity AS nmul ON gs.source_id = nmul.source_id
      LEFT JOIN gaiadr4.vari_compact_companion AS vcc ON gs.source_id = vcc.source_id
    `;
}

export async function fetchGaiaBatchMetadata(
  config: ScanConfig,
  lastSourceId: string
): Promise<GaiaStarRecord[]> {
  const release = validateRelease(config.release);
  const batchSize = Math.round(clampFinite(config.batchSize, 1, 50, 10));
  const cursorId = /^\d+$/.test(lastSourceId) ? lastSourceId : '0';
  const minMag = clampFinite(config.minMag, 1, 22, 6);
  const maxMag = clampFinite(config.maxMag, minMag, 22, 16);

  if (config.cohort === 'custom_ids') {
    const validIds = config.customSourceIds
      .map((id) => {
        try {
          return validateSourceId(id);
        } catch {
          return null;
        }
      })
      .filter((id): id is string => id !== null)
      .filter((id) => BigInt(id) > BigInt(cursorId))
      .sort((a, b) => (BigInt(a) < BigInt(b) ? -1 : 1))
      .slice(0, batchSize);

    if (validIds.length === 0) return [];
    const stars = await fetchStarsBySourceIds(validIds, release);
    stars.sort((a, b) => (BigInt(a.sourceId) < BigInt(b.sourceId) ? -1 : 1));
    return stars;
  }

  // Fast 2-stage indexed query for Gaia DR4: selects ordered source_ids from a single indexed
  // DR4 catalog table (returns in <400ms on ARI Heidelberg & ESA TAP without multi-join stalls),
  // then hydrates all 6 DR4 catalogs (gaia_source, nss_two_body_orbit, vari_planetary_transit,
  // nss_masses, nss_multiplicity, vari_compact_companion) via primary-key IN lookup!
  if (release === 'gaiadr4') {
    let idAdql = '';
    if (config.cohort === 'planetary_transit') {
      idAdql = `
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.vari_planetary_transit
        WHERE source_id > ${cursorId}
        ORDER BY source_id ASC
      `;
    } else if (config.cohort === 'nss_orbits') {
      idAdql = `
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.nss_masses
        WHERE source_id > ${cursorId}
          AND (exoplanet_candidate_hrd_proba >= 0.35 OR lowmass_candidate_hrd_proba >= 0.5 OR (m2 >= 1.5 AND (fluxratio IS NULL OR fluxratio < 0.05)))
        ORDER BY source_id ASC
      `;
    } else if (config.cohort === 'sky_cone') {
      const raDeg = clampFinite(config.raDeg, 0, 360, 290.667);
      const decDeg = clampFinite(config.decDeg, -90, 90, 44.5);
      const radiusDeg = clampFinite(config.radiusDeg, 0.05, 5.0, 0.75);
      idAdql = `
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.gaia_source
        WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', ${raDeg}, ${decDeg}, ${radiusDeg}))
          AND phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
          AND source_id > ${cursorId}
        ORDER BY source_id ASC
      `;
    } else if (config.cohort === 'spectral_survey') {
      idAdql = `
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.gaia_source
        WHERE source_id > ${cursorId}
          AND phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
          AND parallax > 2.0
        ORDER BY source_id ASC
      `;
    } else {
      // multi_sweep on DR4: rich nearby stars with solid parallax & magnitude bounds
      idAdql = `
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.gaia_source
        WHERE source_id > ${cursorId}
          AND phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
          AND parallax > 2.5
        ORDER BY source_id ASC
      `;
    }

    let idRows = await runGaiaTapQuery(idAdql);
    // If nss_masses reached end of filtered cursor, fall back seamlessly to nss_two_body_orbit
    if (idRows.length === 0 && config.cohort === 'nss_orbits') {
      idRows = await runGaiaTapQuery(`
        SELECT TOP ${batchSize} source_id
        FROM gaiadr4.nss_two_body_orbit
        WHERE source_id > ${cursorId}
          AND period IS NOT NULL
        ORDER BY source_id ASC
      `);
    }

    const ids = idRows
      .map((r) => String(r.source_id ?? ''))
      .filter((s) => /^\d{8,20}$/.test(s));
    if (ids.length === 0) return [];
    const hydrated = await fetchStarsBySourceIds(ids, 'gaiadr4');
    hydrated.sort((a, b) => (BigInt(a.sourceId) < BigInt(b.sourceId) ? -1 : 1));
    return hydrated;
  }

  // Gaia DR3 direct single-query path (with NASA IRSA failover)
  const coreCols = getCoreSelectColumns(release);
  const nssCols = getNssSelectColumns(release);
  const astroJoin = getAstroJoin(release);
  let adql = '';

  if (config.cohort === 'multi_sweep') {
    adql = `
      SELECT TOP ${batchSize}
        ${coreCols},
        ${nssCols},
        vpt.transit_period, vpt.transit_reference_time, vpt.transit_duration, vpt.transit_depth, vpt.num_in_transit
      FROM gaiadr3.gaia_source AS gs
      ${astroJoin}
      LEFT JOIN gaiadr3.nss_two_body_orbit AS nss ON gs.source_id = nss.source_id
      LEFT JOIN gaiadr3.vari_planetary_transit AS vpt ON gs.source_id = vpt.source_id
      WHERE gs.source_id > ${cursorId}
        AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
        AND gs.parallax > 2.5
        AND (gs.has_epoch_photometry = 'True' OR gs.has_xp_sampled = 'True')
      ORDER BY gs.source_id ASC
    `;
  } else if (config.cohort === 'planetary_transit') {
    adql = `
      SELECT TOP ${batchSize}
        ${coreCols},
        ${nssCols},
        vpt.transit_period, vpt.transit_reference_time, vpt.transit_duration, vpt.transit_depth, vpt.num_in_transit
      FROM gaiadr3.vari_planetary_transit AS vpt
      JOIN gaiadr3.gaia_source AS gs ON vpt.source_id = gs.source_id
      ${astroJoin}
      LEFT JOIN gaiadr3.nss_two_body_orbit AS nss ON gs.source_id = nss.source_id
      WHERE gs.source_id > ${cursorId}
        AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
      ORDER BY gs.source_id ASC
    `;
  } else if (config.cohort === 'nss_orbits') {
    adql = `
      SELECT TOP ${batchSize}
        ${coreCols},
        ${nssCols},
        vpt.transit_period, vpt.transit_reference_time, vpt.transit_duration, vpt.transit_depth, vpt.num_in_transit
      FROM gaiadr3.nss_two_body_orbit AS nss
      JOIN gaiadr3.gaia_source AS gs ON nss.source_id = gs.source_id
      ${astroJoin}
      LEFT JOIN gaiadr3.vari_planetary_transit AS vpt ON gs.source_id = vpt.source_id
      WHERE gs.source_id > ${cursorId}
        AND nss.period IS NOT NULL
        AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
      ORDER BY gs.source_id ASC
    `;
  } else if (config.cohort === 'spectral_survey') {
    adql = `
      SELECT TOP ${batchSize}
        ${coreCols},
        ${nssCols}
      FROM gaiadr3.gaia_source AS gs
      ${astroJoin}
      LEFT JOIN gaiadr3.nss_two_body_orbit AS nss ON gs.source_id = nss.source_id
      WHERE gs.source_id > ${cursorId}
        AND gs.has_xp_sampled = 'True'
        AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
        AND gs.parallax > 2.0
      ORDER BY gs.source_id ASC
    `;
  } else {
    const raDeg = clampFinite(config.raDeg, 0, 360, 290.667);
    const decDeg = clampFinite(config.decDeg, -90, 90, 44.5);
    const radiusDeg = clampFinite(config.radiusDeg, 0.05, 5.0, 0.75);

    adql = `
      SELECT TOP ${batchSize}
        ${coreCols},
        ${nssCols},
        vpt.transit_period, vpt.transit_reference_time, vpt.transit_duration, vpt.transit_depth, vpt.num_in_transit
      FROM gaiadr3.gaia_source AS gs
      ${astroJoin}
      LEFT JOIN gaiadr3.nss_two_body_orbit AS nss ON gs.source_id = nss.source_id
      LEFT JOIN gaiadr3.vari_planetary_transit AS vpt ON gs.source_id = vpt.source_id
      WHERE 1 = CONTAINS(POINT('ICRS', gs.ra, gs.dec), CIRCLE('ICRS', ${raDeg}, ${decDeg}, ${radiusDeg}))
        AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}
        AND (gs.has_epoch_photometry = 'True' OR gs.has_xp_sampled = 'True')
        AND gs.source_id > ${cursorId}
      ORDER BY gs.source_id ASC
    `;
  }

  const runDr3IrsaFallback = async (): Promise<GaiaStarRecord[]> => {
    const irsaCols = `
      gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
      gs.pmra, gs.pmdec, gs.pmra_error, gs.pmdec_error,
      gs.phot_g_mean_mag, gs.bp_rp, gs.ruwe,
      gs.teff_gspphot, gs.logg_gspphot, gs.mh_gspphot, gs.radial_velocity,
      gs.radial_velocity_error, gs.rv_amplitude_robust,
      gs.has_epoch_photometry, gs.has_xp_sampled, gs.has_rvs,
      ap.radius_flame, ap.radius_gspphot, ap.mass_flame, ap.lum_flame, ap.teff_gspspec
    `;
    let irsaWhere = `gs.source_id > ${cursorId} AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag}`;
    if (config.cohort === 'multi_sweep') {
      irsaWhere += ` AND gs.parallax > 2.5 AND (gs.has_epoch_photometry = 'true' OR gs.has_xp_sampled = 'true')`;
    } else if (config.cohort === 'spectral_survey') {
      irsaWhere += ` AND gs.parallax > 2.0 AND gs.has_xp_sampled = 'true'`;
    } else {
      const raDeg = clampFinite(config.raDeg, 0, 360, 290.667);
      const decDeg = clampFinite(config.decDeg, -90, 90, 44.5);
      const radiusDeg = clampFinite(config.radiusDeg, 0.05, 5.0, 0.75);
      irsaWhere = `1 = CONTAINS(POINT('ICRS', gs.ra, gs.dec), CIRCLE('ICRS', ${raDeg}, ${decDeg}, ${radiusDeg})) AND gs.phot_g_mean_mag BETWEEN ${minMag} AND ${maxMag} AND (gs.has_epoch_photometry = 'true' OR gs.has_xp_sampled = 'true') AND gs.source_id > ${cursorId}`;
    }
    const irsaAdql = `
      SELECT TOP ${batchSize} ${irsaCols}
      FROM gaia_dr3_source AS gs
      LEFT JOIN gaia_dr3_astrophys_param AS ap ON gs.source_id = ap.source_id
      WHERE ${irsaWhere}
      ORDER BY gs.source_id ASC
    `;
    const irsaRows = await runIrsaTapQuery(irsaAdql);
    return irsaRows.map((row) => mapTapRowToBaseStar(row, release));
  };

  const canUseIrsa =
    config.cohort === 'multi_sweep' || config.cohort === 'sky_cone' || config.cohort === 'spectral_survey';

  if (canUseIrsa && isEsaTapCircuitOpen()) {
    return runDr3IrsaFallback();
  }

  try {
    const rows = await runGaiaTapQuery(adql);
    return mergeTapRowsToBaseStars(rows, release);
  } catch (esaErr) {
    if (canUseIrsa) {
      console.warn(
        `[gaia-tap] ESA TAP failed for ${config.cohort}; failing over to NASA/Caltech IRSA gaia_dr3_source mirror.`
      );
      return runDr3IrsaFallback();
    }
    throw esaErr;
  }
}

// Fast parallel single-table DR4 hydration on ARI Heidelberg (avoids ARI's 6-table LEFT JOIN timeouts)
async function hydrateDr4StarsViaAri(chunk: string[]): Promise<GaiaStarRecord[]> {
  const idList = chunk.join(',');
  const qSafe = async (adql: string): Promise<Array<Record<string, unknown>>> => {
    try {
      const rows = await runTapOnEndpoint(ARI_GAIA_TAP_URL, 'ARI Heidelberg DR4 TAP', adql, 14000, 1);
      transportStats.ariTapHits++;
      return rows;
    } catch {
      return [];
    }
  };

  const [coreRows, nssRows, transitRows, massRows, multRows, compactRows] = await Promise.all([
    qSafe(`
      SELECT
        source_id, ra, dec, parallax, parallax_error,
        pmra, pmdec, pmra_error, pmdec_error,
        phot_g_mean_mag, bp_rp, ruwe,
        teff, logg, mh,
        radial_velocity, radial_velocity_error,
        phot_variable_best_class,
        'True' AS has_epoch_photometry, 'True' AS has_xp_sampled, 'False' AS has_rvs
      FROM gaiadr4.gaia_source
      WHERE source_id IN (${idList})
    `),
    qSafe(`
      SELECT
        source_id, solution_type AS nss_solution_type,
        period AS nss_period, period_error AS nss_period_error,
        eccentricity AS nss_eccentricity, semi_amplitude_primary AS nss_semi_amplitude_primary,
        a_thiele_innes, b_thiele_innes, f_thiele_innes, g_thiele_innes,
        significance AS nss_significance
      FROM gaiadr4.nss_two_body_orbit
      WHERE source_id IN (${idList})
    `),
    qSafe(`
      SELECT
        source_id, transit_period, transit_reference_time,
        transit_duration, transit_depth, num_in_transit
      FROM gaiadr4.vari_planetary_transit
      WHERE source_id IN (${idList})
    `),
    qSafe(`
      SELECT
        source_id, m1 AS dr4_m1, m2 AS dr4_m2, fluxratio AS dr4_fluxratio,
        exoplanet_candidate_hrd_proba AS dr4_exoplanet_proba,
        lowmass_candidate_hrd_proba AS dr4_lowmass_proba
      FROM gaiadr4.nss_masses
      WHERE source_id IN (${idList})
    `),
    qSafe(`
      SELECT
        source_id, number_of_pairs AS dr4_num_pairs, related_sources AS dr4_related_sources
      FROM gaiadr4.nss_multiplicity
      WHERE source_id IN (${idList})
    `),
    qSafe(`
      SELECT
        source_id, mod_min_mass_ratio AS dr4_compact_mass_ratio, period AS dr4_compact_period
      FROM gaiadr4.vari_compact_companion
      WHERE source_id IN (${idList})
    `),
  ]);

  const indexBest = (rows: Array<Record<string, unknown>>, rankCol?: string) => {
    const map = new Map<string, Record<string, unknown>>();
    for (const r of rows) {
      const id = String(r.source_id ?? '');
      if (!id) continue;
      const prev = map.get(id);
      if (!prev) {
        map.set(id, r);
      } else if (rankCol && (toNum(r[rankCol]) ?? -Infinity) > (toNum(prev[rankCol]) ?? -Infinity)) {
        map.set(id, r);
      }
    }
    return map;
  };

  const nssListById = new Map<string, NssOrbitData[]>();
  for (const r of nssRows) {
    const id = String(r.source_id ?? '');
    const p = toNum(r.nss_period);
    if (!id || p === null || p <= 0) continue;
    const list = nssListById.get(id) ?? [];
    appendUniqueNssOrbit(list, {
      nssSolutionType: String(r.nss_solution_type ?? 'Orbital'),
      periodDays: p,
      periodError: toNum(r.nss_period_error),
      eccentricity: toNum(r.nss_eccentricity),
      semiAmplitudeKmS: toNum(r.nss_semi_amplitude_primary),
      aThieleInnes: toNum(r.a_thiele_innes),
      bThieleInnes: toNum(r.b_thiele_innes),
      fThieleInnes: toNum(r.f_thiele_innes),
      gThieleInnes: toNum(r.g_thiele_innes),
      significance: toNum(r.nss_significance),
    });
    nssListById.set(id, list);
  }
  const nssById = indexBest(nssRows, 'nss_significance');
  const transitById = indexBest(transitRows, 'num_in_transit');
  const massById = indexBest(massRows, 'dr4_exoplanet_proba');
  const multById = indexBest(multRows, 'dr4_num_pairs');
  const compactById = indexBest(compactRows, 'dr4_compact_mass_ratio');

  return coreRows.map((core) => {
    const id = String(core.source_id ?? '');
    const merged: Record<string, unknown> = {
      ...core,
      ...(nssById.get(id) ?? {}),
      ...(transitById.get(id) ?? {}),
      ...(massById.get(id) ?? {}),
      ...(multById.get(id) ?? {}),
      ...(compactById.get(id) ?? {}),
    };
    const star = mapTapRowToBaseStar(merged, 'gaiadr4');
    const allOrbits = nssListById.get(id);
    if (allOrbits && allOrbits.length > 0) {
      allOrbits.sort((a, b) => (b.significance ?? 0) - (a.significance ?? 0));
      star.nssOrbits = allOrbits;
      star.nssOrbit = allOrbits[0];
    }
    return star;
  });
}

let lastTapError: string | null = null;

/** The most recent ESA TAP error seen by fetchStarsBySourceIds (null if none yet). */
export function getLastTapError(): string | null {
  return lastTapError;
}

export async function fetchStarsBySourceIds(
  sourceIds: string[],
  release: GaiaRelease = 'gaiadr4',
  options: { bypassCache?: boolean } = {}
): Promise<GaiaStarRecord[]> {
  const validIds = Array.from(
    new Set(
      sourceIds
        .map((id) => {
          try {
            return validateSourceId(id);
          } catch {
            return null;
          }
        })
        .filter((id): id is string => id !== null)
    )
  );
  if (validIds.length === 0) return [];

  const allStars: GaiaStarRecord[] = [];
  const uncachedIds: string[] = [];

  for (const id of validIds) {
    const cached = options.bypassCache ? null : getCachedStar(id);
    if (cached && cached.release === release) {
      allStars.push(cached);
    } else {
      uncachedIds.push(id);
    }
  }

  if (uncachedIds.length === 0) return allStars;

  const coreCols = getCoreSelectColumns(release);
  const nssCols = getNssSelectColumns(release);
  const astroJoin = getAstroJoin(release);

  // Chunk IN (...) clauses to 15 IDs so TAP returns reliably even under load
  for (let i = 0; i < uncachedIds.length; i += 15) {
    const chunk = uncachedIds.slice(i, i + 15);

    // If ESA TAP circuit breaker is open, skip ESA immediately and hydrate on the pinned fast mirror!
    if (isEsaTapCircuitOpen()) {
      if (release === 'gaiadr4') {
        const ariStars = await hydrateDr4StarsViaAri(chunk);
        allStars.push(...ariStars);
        continue;
      }
      try {
        const irsaAdql = `
          SELECT
            gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
            gs.pmra, gs.pmdec, gs.pmra_error, gs.pmdec_error,
            gs.phot_g_mean_mag, gs.bp_rp, gs.ruwe,
            gs.teff_gspphot, gs.logg_gspphot, gs.mh_gspphot, gs.radial_velocity,
            gs.radial_velocity_error, gs.rv_amplitude_robust,
            gs.has_epoch_photometry, gs.has_xp_sampled, gs.has_rvs,
            ap.radius_flame, ap.radius_gspphot, ap.mass_flame, ap.lum_flame, ap.teff_gspspec
          FROM gaia_dr3_source AS gs
          LEFT JOIN gaia_dr3_astrophys_param AS ap ON gs.source_id = ap.source_id
          WHERE gs.source_id IN (${chunk.join(',')})
        `;
        const irsaRows = await runIrsaTapQuery(irsaAdql);
        allStars.push(...irsaRows.map((row) => mapTapRowToBaseStar(row, release)));
        continue;
      } catch (irsaErr) {
        console.warn(
          `[gaia-tap] NASA IRSA DR3 lookup failed for ${chunk.length} source_id(s): ${irsaErr instanceof Error ? irsaErr.message : String(irsaErr)}`
        );
        continue;
      }
    }

    const adql = `
      SELECT
        ${coreCols},
        ${nssCols},
        vpt.transit_period, vpt.transit_reference_time, vpt.transit_duration, vpt.transit_depth, vpt.num_in_transit
      FROM ${release}.gaia_source AS gs
      ${astroJoin}
      LEFT JOIN ${release}.nss_two_body_orbit AS nss ON gs.source_id = nss.source_id
      LEFT JOIN ${release}.vari_planetary_transit AS vpt ON gs.source_id = vpt.source_id
      WHERE gs.source_id IN (${chunk.join(',')})
    `;
    try {
      const rows = await runGaiaTapQuery(adql);
      allStars.push(...mergeTapRowsToBaseStars(rows, release));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      lastTapError = msg;
      if (release === 'gaiadr4') {
        const ariStars = await hydrateDr4StarsViaAri(chunk);
        if (ariStars.length > 0) {
          allStars.push(...ariStars);
          continue;
        }
      } else {
        try {
          const irsaAdql = `
            SELECT
              gs.source_id, gs.ra, gs.dec, gs.parallax, gs.parallax_error,
              gs.pmra, gs.pmdec, gs.pmra_error, gs.pmdec_error,
              gs.phot_g_mean_mag, gs.bp_rp, gs.ruwe,
              gs.teff_gspphot, gs.logg_gspphot, gs.mh_gspphot, gs.radial_velocity,
              gs.radial_velocity_error, gs.rv_amplitude_robust,
              gs.has_epoch_photometry, gs.has_xp_sampled, gs.has_rvs,
              ap.radius_flame, ap.radius_gspphot, ap.mass_flame, ap.lum_flame, ap.teff_gspspec
            FROM gaia_dr3_source AS gs
            LEFT JOIN gaia_dr3_astrophys_param AS ap ON gs.source_id = ap.source_id
            WHERE gs.source_id IN (${chunk.join(',')})
          `;
          const irsaRows = await runIrsaTapQuery(irsaAdql);
          allStars.push(...irsaRows.map((row) => mapTapRowToBaseStar(row, release)));
          continue;
        } catch (irsaErr) {
          console.warn(
            `[gaia-tap] ESA TAP and NASA IRSA failover both failed for ${chunk.length} source_id(s): ${msg} | IRSA: ${irsaErr instanceof Error ? irsaErr.message : String(irsaErr)}`
          );
          continue;
        }
      }
      console.warn(`[gaia-tap] ${release.toUpperCase()} star lookup failed for ${chunk.length} source_id(s): ${msg}`);
    }
  }
  return allStars;
}

export async function fetchLiveEclipsingBinarySample(limit = 3): Promise<GaiaStarRecord[]> {
  const safeLimit = Math.round(clampFinite(limit, 1, 25, 3));
  const idRows = await runGaiaTapQuery(`
    SELECT TOP ${safeLimit} source_id
    FROM gaiadr3.vari_eclipsing_binary
    WHERE frequency BETWEEN 0.3 AND 2.5
  `);
  const ids = idRows.map((r) => String(r.source_id));
  return fetchStarsBySourceIds(ids, 'gaiadr3');
}

export async function fetchLivePlanetaryTransitSample(limit = 14): Promise<GaiaStarRecord[]> {
  const safeLimit = Math.round(clampFinite(limit, 1, 25, 14));
  const idRows = await runGaiaTapQuery(`
    SELECT TOP ${safeLimit} source_id
    FROM gaiadr3.vari_planetary_transit
    WHERE num_in_transit >= 4
  `);
  const ids = idRows.map((r) => String(r.source_id));
  return fetchStarsBySourceIds(ids, 'gaiadr3');
}

export async function fetchLiveVariableDecoySample(
  limit = 10
): Promise<Array<{ star: GaiaStarRecord; variClass: string }>> {
  const safeLimit = Math.round(clampFinite(limit, 1, 20, 10));
  const idRows = await runGaiaTapQuery(`
    SELECT TOP ${safeLimit} source_id
    FROM gaiadr3.vari_rrlyrae
  `);
  const ids = idRows.map((r) => String(r.source_id));
  const stars = await fetchStarsBySourceIds(ids, 'gaiadr3');
  return stars.map((star) => ({ star, variClass: 'RR_LYRAE' }));
}
