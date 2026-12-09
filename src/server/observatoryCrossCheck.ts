import type { ObservatoryCrossCheckResult } from '../shared/types.ts';

const ALLOWED_OBS_HOSTS = new Set([
  'mast.stsci.edu',
  'irsa.ipac.caltech.edu',
  'exoplanetarchive.ipac.caltech.edu',
  'simbad.harvard.edu',
]);

function assertAllowedObsUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' || !ALLOWED_OBS_HOSTS.has(parsed.hostname)) {
    throw new Error(`Blocked observatory request to non-allowlisted host: ${parsed.hostname}`);
  }
  return parsed;
}

function angularSeparationArcsec(ra1: number, dec1: number, ra2: number, dec2: number): number {
  const toRad = Math.PI / 180;
  const dRa = (ra2 - ra1) * toRad * Math.cos(((dec1 + dec2) * 0.5) * toRad);
  const dDec = (dec2 - dec1) * toRad;
  return Math.sqrt(dRa * dRa + dDec * dDec) * (180 / Math.PI) * 3600;
}

function numOrNull(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const n = Number(val);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function strOrNull(val: unknown): string | null {
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : null;
}

async function fetchJsonWithTimeout<T>(url: string, init?: RequestInit, timeoutMs = 9500): Promise<T | null> {
  assertAllowedObsUrl(url);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        'User-Agent': 'GaiaSentinel/1.3 (Multi-Observatory Cross-Check Client)',
        ...(init?.headers ?? {}),
      },
    });
    clearTimeout(timer);
    if (!resp.ok) return null;
    return (await resp.json()) as T;
  } catch {
    clearTimeout(timer);
    return null;
  }
}

// 1. STScI MAST TESSCut — exact TESS sectors, cameras & CCDs covering (RA, Dec)
async function queryTessSectors(ra: number, dec: number): Promise<ObservatoryCrossCheckResult['tessSectors']> {
  const url = `https://mast.stsci.edu/tesscut/api/v0.1/sector?ra=${ra.toFixed(6)}&dec=${dec.toFixed(6)}`;
  const data = await fetchJsonWithTimeout<{
    results?: Array<{ sectorName?: string; sector?: string; camera?: string; ccd?: string }>;
  }>(url, undefined, 9000);
  if (!data || !Array.isArray(data.results)) {
    return { checked: false, sectors: [], error: 'MAST TESSCut did not respond in time.' };
  }
  const sectors = data.results
    .map((r) => ({
      sector: Number(r.sector ?? 0),
      camera: Number(r.camera ?? 0),
      ccd: Number(r.ccd ?? 0),
      sectorName: r.sectorName ?? `S${r.sector ?? '?'}`,
    }))
    .filter((s) => Number.isFinite(s.sector) && s.sector > 0)
    .sort((a, b) => a.sector - b.sector);
  return { checked: true, sectors };
}

// 2. STScI MAST TESS Input Catalog (TIC v8.2) — TIC ID, Tmag, 2MASS JHK, Teff/R/M, crowding ratio
async function queryMastTic(ra: number, dec: number): Promise<ObservatoryCrossCheckResult['tic']> {
  const payload = JSON.stringify({
    service: 'Mast.Catalogs.Tic.Cone',
    params: { ra: Number(ra.toFixed(6)), dec: Number(dec.toFixed(6)), radius: 0.004 },
    format: 'json',
    pagesize: 5,
    page: 1,
    removenullcolumns: false,
  });
  const body = `request=${encodeURIComponent(payload)}`;
  const data = await fetchJsonWithTimeout<{
    status?: string;
    data?: Array<Record<string, unknown>>;
  }>(
    'https://mast.stsci.edu/api/v0/invoke',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body,
    },
    10000
  );
  if (!data || !Array.isArray(data.data)) {
    return { checked: false, matched: false, error: 'MAST TIC catalog unavailable.' };
  }
  let best: { row: Record<string, unknown>; sep: number } | null = null;
  for (const row of data.data) {
    const rRa = numOrNull(row.ra);
    const rDec = numOrNull(row.dec);
    if (rRa === null || rDec === null) continue;
    const sep = angularSeparationArcsec(ra, dec, rRa, rDec);
    if (sep <= 10 && (!best || sep < best.sep)) {
      best = { row, sep };
    }
  }
  if (!best) return { checked: true, matched: false };

  const r = best.row;
  const ticId = strOrNull(r.ID !== undefined && r.ID !== null ? String(r.ID) : null);
  return {
    checked: true,
    matched: true,
    ticId,
    separationArcsec: Number(best.sep.toFixed(2)),
    tmag: numOrNull(r.Tmag),
    vmag: numOrNull(r.Vmag),
    bmag: numOrNull(r.Bmag),
    jmag: numOrNull(r.Jmag),
    hmag: numOrNull(r.Hmag),
    kmag: numOrNull(r.Kmag),
    teffK: numOrNull(r.Teff),
    logg: numOrNull(r.logg),
    radiusSolar: numOrNull(r.rad),
    massSolar: numOrNull(r.mass),
    luminosityClass: strOrNull(r.lumclass),
    contaminationRatio: numOrNull(r.contratio),
    kicId: r.KIC !== null && r.KIC !== undefined ? String(r.KIC) : null,
    twomassId: strOrNull(r.TWOMASS),
  };
}

// 3. NASA/IPAC IRSA AllWISE Mid-Infrared (W1..W4 dust/IR excess verification with strict SNR & upper-limit vetting)
async function queryAllWise(ra: number, dec: number): Promise<ObservatoryCrossCheckResult['allWise']> {
  const adql = `SELECT TOP 3 designation,ra,dec,w1mpro,w2mpro,w3mpro,w4mpro,w1sigmpro,w2sigmpro,w3sigmpro,w4sigmpro,w1snr,w2snr,w3snr,w4snr,ph_qual,cc_flags,j_m_2mass,h_m_2mass,k_m_2mass FROM allwise_p3as_psd WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',${ra.toFixed(6)},${dec.toFixed(6)},0.0025))=1`;
  const url = `https://irsa.ipac.caltech.edu/TAP/sync?QUERY=${encodeURIComponent(adql)}&FORMAT=json`;
  const raw = await fetchJsonWithTimeout<{
    VOTABLE?: {
      RESOURCE_ARRAY?: Array<{
        TABLE?: {
          FIELD_ARRAY?: Array<{ '<xmlattr>'?: { name?: string } }>;
          DATA?: { TABLEDATA?: Array<Array<string | number>> };
        };
      }>;
    };
  }>(url, undefined, 9500);

  const table = raw?.VOTABLE?.RESOURCE_ARRAY?.[0]?.TABLE;
  if (!table) {
    return { checked: false, matched: false, error: 'IRSA AllWISE TAP unavailable.' };
  }
  const fields = (table.FIELD_ARRAY ?? []).map((f) => (f['<xmlattr>' ]?.name ?? '').toLowerCase());
  const rows = table.DATA?.TABLEDATA ?? [];
  if (rows.length === 0) return { checked: true, matched: false };

  let best: { obj: Record<string, unknown>; sep: number } | null = null;
  for (const row of rows) {
    const obj: Record<string, unknown> = {};
    for (let i = 0; i < fields.length; i++) obj[fields[i]] = row[i];
    const rRa = numOrNull(obj.ra);
    const rDec = numOrNull(obj.dec);
    if (rRa === null || rDec === null) continue;
    const sep = angularSeparationArcsec(ra, dec, rRa, rDec);
    if (sep <= 8.5 && (!best || sep < best.sep)) best = { obj, sep };
  }
  if (!best) return { checked: true, matched: false };

  const o = best.obj;
  const w1 = numOrNull(o.w1mpro);
  const w2 = numOrNull(o.w2mpro);
  const w3 = numOrNull(o.w3mpro);
  const w4 = numOrNull(o.w4mpro);
  const w1Sig = numOrNull(o.w1sigmpro);
  const w2Sig = numOrNull(o.w2sigmpro);
  const w3Sig = numOrNull(o.w3sigmpro);
  const w4Sig = numOrNull(o.w4sigmpro);
  const w1Snr = numOrNull(o.w1snr);
  const w2Snr = numOrNull(o.w2snr);
  const w3Snr = numOrNull(o.w3snr);
  const w4Snr = numOrNull(o.w4snr);
  const phQual = strOrNull(o.ph_qual);
  const ccFlags = strOrNull(o.cc_flags);

  // In AllWISE, undetected bands (ph_qual = 'U', sigmpro = null, or SNR < 3) still carry a 95% confidence
  // magnitude UPPER LIMIT in w3mpro/w4mpro. Treating an upper limit as a detection creates huge fake W1-W4 dust excesses!
  const isBandReliable = (
    mag: number | null,
    sig: number | null,
    snr: number | null,
    bandIdx: number
  ): boolean => {
    if (mag === null || sig === null || sig <= 0) return false;
    if (snr !== null && snr < 3.0) return false;
    const pq = phQual && phQual.length > bandIdx ? phQual[bandIdx].toUpperCase() : null;
    if (pq && pq !== 'A' && pq !== 'B') return false;
    const cc = ccFlags && ccFlags.length > bandIdx ? ccFlags[bandIdx] : null;
    if (cc && cc !== '0') return false;
    return true;
  };

  const w1Reliable = isBandReliable(w1, w1Sig, w1Snr, 0);
  const w2Reliable = isBandReliable(w2, w2Sig, w2Snr, 1);
  const w3Reliable = isBandReliable(w3, w3Sig, w3Snr, 2);
  const w4Reliable = isBandReliable(w4, w4Sig, w4Snr, 3);
  const w4UpperLimit = w4 !== null && !w4Reliable;

  const w1MinusW2 = w1Reliable && w2Reliable && w1 !== null && w2 !== null ? Number((w1 - w2).toFixed(3)) : null;
  const w1MinusW3 = w1Reliable && w3Reliable && w1 !== null && w3 !== null ? Number((w1 - w3).toFixed(3)) : null;
  const w1MinusW4 = w1Reliable && w4Reliable && w1 !== null && w4 !== null ? Number((w1 - w4).toFixed(3)) : null;

  return {
    checked: true,
    matched: true,
    designation: strOrNull(o.designation),
    separationArcsec: Number(best.sep.toFixed(2)),
    w1,
    w2,
    w3,
    w4,
    w1Snr,
    w2Snr,
    w3Snr,
    w4Snr,
    phQual,
    ccFlags,
    w3Reliable,
    w4Reliable,
    w4UpperLimit,
    w1MinusW2,
    w1MinusW3,
    w1MinusW4,
  };
}

// 4. NASA Exoplanet Archive (TESS TOI, Kepler KOI, K2 Candidates)
async function queryNasaMissions(ra: number, dec: number): Promise<ObservatoryCrossCheckResult['nasaMissions']> {
  const box = 0.0028;
  const queryTap = async (adql: string) => {
    const url = `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=${encodeURIComponent(adql)}&format=json`;
    const rows = await fetchJsonWithTimeout<Array<Record<string, unknown>>>(url, undefined, 8500);
    return Array.isArray(rows) ? rows : null;
  };

  const inKeplerField = ra >= 275 && ra <= 306 && dec >= 34 && dec <= 55;
  const [toiRows, koiRows, k2Rows] = await Promise.all([
    queryTap(
      `select toi,tfopwg_disp,pl_orbper,pl_rade,pl_trandep,ra,dec from toi where ra between ${(ra - box).toFixed(6)} and ${(ra + box).toFixed(6)} and dec between ${(dec - box).toFixed(6)} and ${(dec + box).toFixed(6)}`
    ),
    inKeplerField
      ? queryTap(
          `select kepoi_name,kepler_name,koi_disposition,koi_period,koi_prad,ra,dec from cumulative where ra between ${(ra - box).toFixed(6)} and ${(ra + box).toFixed(6)} and dec between ${(dec - box).toFixed(6)} and ${(dec + box).toFixed(6)}`
        )
      : Promise.resolve([]),
    queryTap(
      `select epic_hostname,pl_name,disposition,pl_orbper,pl_rade,ra,dec from k2pandc where ra between ${(ra - box).toFixed(6)} and ${(ra + box).toFixed(6)} and dec between ${(dec - box).toFixed(6)} and ${(dec + box).toFixed(6)}`
    ),
  ]);

  const records: ObservatoryCrossCheckResult['nasaMissions']['records'] = [];
  for (const r of toiRows ?? []) {
    const rRa = numOrNull(r.ra);
    const rDec = numOrNull(r.dec);
    if (rRa === null || rDec === null) continue;
    const sep = angularSeparationArcsec(ra, dec, rRa, rDec);
    if (sep > 9) continue;
    records.push({
      mission: 'TESS TOI',
      identifier: `TOI-${r.toi}`,
      disposition: strOrNull(r.tfopwg_disp) ?? 'PC',
      periodDays: numOrNull(r.pl_orbper),
      radiusEarth: numOrNull(r.pl_rade),
      separationArcsec: Number(sep.toFixed(2)),
    });
  }
  for (const r of koiRows ?? []) {
    const rRa = numOrNull(r.ra);
    const rDec = numOrNull(r.dec);
    if (rRa === null || rDec === null) continue;
    const sep = angularSeparationArcsec(ra, dec, rRa, rDec);
    if (sep > 9) continue;
    records.push({
      mission: 'Kepler KOI',
      identifier: strOrNull(r.kepler_name) ?? strOrNull(r.kepoi_name) ?? 'KOI',
      disposition: strOrNull(r.koi_disposition) ?? 'CANDIDATE',
      periodDays: numOrNull(r.koi_period),
      radiusEarth: numOrNull(r.koi_prad),
      separationArcsec: Number(sep.toFixed(2)),
    });
  }
  for (const r of k2Rows ?? []) {
    const rRa = numOrNull(r.ra);
    const rDec = numOrNull(r.dec);
    if (rRa === null || rDec === null) continue;
    const sep = angularSeparationArcsec(ra, dec, rRa, rDec);
    if (sep > 9) continue;
    records.push({
      mission: 'K2',
      identifier: strOrNull(r.pl_name) ?? strOrNull(r.epic_hostname) ?? 'K2 Target',
      disposition: strOrNull(r.disposition) ?? 'CANDIDATE',
      periodDays: numOrNull(r.pl_orbper),
      radiusEarth: numOrNull(r.pl_rade),
      separationArcsec: Number(sep.toFixed(2)),
    });
  }

  return {
    checked: toiRows !== null || k2Rows !== null,
    records,
  };
}

// 5. CDS SIMBAD Multi-Wavelength Archive Audit (X-ray, UV, Radio, Spectroscopic surveys & literature refs)
async function querySimbadObservatoryAudit(
  sourceId: string,
  ra: number,
  dec: number
): Promise<ObservatoryCrossCheckResult['multiWavelength']> {
  const querySimbad = async (adql: string): Promise<Array<Record<string, unknown>> | null> => {
    const url = `https://simbad.harvard.edu/simbad/sim-tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=json&QUERY=${encodeURIComponent(adql)}`;
    const parsed = await fetchJsonWithTimeout<{
      metadata?: Array<{ name: string }>;
      data?: Array<Array<unknown>>;
    }>(url, undefined, 8000);
    if (!parsed || !Array.isArray(parsed.metadata) || !Array.isArray(parsed.data)) return null;
    const cols = parsed.metadata.map((m) => m.name.toLowerCase());
    return parsed.data.map((row) => {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < cols.length; i++) obj[cols[i]] = row[i];
      return obj;
    });
  };

  const basicRows = await querySimbad(
    `SELECT TOP 1 b.oid, b.main_id, b.otype, b.sp_type, b.nbref, b.rvz_radvel, b.ra, b.dec FROM ident AS i JOIN basic AS b ON i.oidref = b.oid WHERE i.id IN ('Gaia DR3 ${sourceId}', 'Gaia DR4 ${sourceId}', 'Gaia DR2 ${sourceId}')`
  );
  let target = basicRows && basicRows.length > 0 ? basicRows[0] : null;
  if (!target) {
    const coneRows = await querySimbad(
      `SELECT TOP 2 b.oid, b.main_id, b.otype, b.sp_type, b.nbref, b.rvz_radvel, b.ra, b.dec FROM basic AS b WHERE 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', ${ra.toFixed(6)}, ${dec.toFixed(6)}, 0.0025))`
    );
    if (coneRows && coneRows.length > 0) target = coneRows[0];
    if (basicRows === null && coneRows === null) {
      return {
        checked: false,
        simbadMainId: null,
        literatureRefs: 0,
        simbadRadialVelocityKmS: null,
        xrayCounterparts: [],
        uvCounterparts: [],
        spectroscopicSurveys: [],
        radioCounterparts: [],
      };
    }
  }

  if (!target) {
    return {
      checked: true,
      simbadMainId: null,
      literatureRefs: 0,
      simbadRadialVelocityKmS: null,
      xrayCounterparts: [],
      uvCounterparts: [],
      spectroscopicSurveys: [],
      radioCounterparts: [],
    };
  }

  const oid = numOrNull(target.oid);
  const identRows = oid !== null ? await querySimbad(`SELECT TOP 60 id FROM ident WHERE oidref = ${Math.trunc(oid)}`) : [];
  const ids = (identRows ?? []).map((r) => strOrNull(r.id)?.replace(/\s+/g, ' ') ?? '').filter(Boolean);

  const xrayCounterparts = ids.filter((id) =>
    /^(1RXS|2RXS|RX\s|1E\s|2E\s|4XMM|3XMM|2XMM|XMMSL|2CXO|CXO|CXOG|1SXPS|2SXPS|SWIFT|eRASS|1eRASS|EXO\s|MAXI|IGR\s|4U\s|2A\s|XMM)/i.test(
      id
    )
  );
  const uvCounterparts = ids.filter((id) => /^(GALEX|2EUVE|EUVE|FUSE|TD1)/i.test(id));
  const spectroscopicSurveys = ids.filter((id) =>
    /^(SDSS|APOGEE|2M\d|LAMOST|GALAH|RAVE|GES\s|SPOCS|SEGUE|DESI|BOSS|ELODIE|HARPS|HIRES)/i.test(id)
  );
  const radioCounterparts = ids.filter((id) => /^(NVSS|FIRST|VLASS|SUMSS|AT20G|TGSS|RACS|PSR)/i.test(id));

  return {
    checked: true,
    simbadMainId: strOrNull(target.main_id)?.replace(/\s+/g, ' ') ?? null,
    literatureRefs: numOrNull(target.nbref) ?? 0,
    simbadRadialVelocityKmS: numOrNull(target.rvz_radvel),
    xrayCounterparts: xrayCounterparts.slice(0, 6),
    uvCounterparts: uvCounterparts.slice(0, 4),
    spectroscopicSurveys: spectroscopicSurveys.slice(0, 6),
    radioCounterparts: radioCounterparts.slice(0, 4),
  };
}

export async function runObservatoryCrossCheck(params: {
  sourceId: string;
  ra: number;
  dec: number;
  gaiaTeffK: number | null;
  gaiaPrimaryClass: string;
}): Promise<ObservatoryCrossCheckResult> {
  const { sourceId, ra, dec, gaiaTeffK, gaiaPrimaryClass } = params;

  const [tessSectors, tic, allWise, nasaMissions, multiWavelength] = await Promise.all([
    queryTessSectors(ra, dec),
    queryMastTic(ra, dec),
    queryAllWise(ra, dec),
    queryNasaMissions(ra, dec),
    querySimbadObservatoryAudit(sourceId, ra, dec),
  ]);

  const findings: string[] = [];

  if (tessSectors.checked) {
    if (tessSectors.sectors.length > 0) {
      const sList = tessSectors.sectors.map((s) => `S${s.sector}`).join(', ');
      findings.push(
        `TESS observed this coordinate in ${tessSectors.sectors.length} sector${tessSectors.sectors.length === 1 ? '' : 's'} (${sList}) — archival TESS light curves can independently verify transits or variability.`
      );
    } else {
      findings.push('No TESS FFI sector coverage found at this sky position yet (outside TESS footprints to date).');
    }
  }

  if (tic.matched) {
    if (tic.contaminationRatio != null) {
      if (tic.contaminationRatio > 0.25) {
        findings.push(
          `High TESS crowding contamination (contratio = ${tic.contaminationRatio.toFixed(3)}) — watch for blended background eclipsing binaries in 21"/px TESS apertures.`
        );
      } else if (tic.contaminationRatio < 0.05) {
        findings.push(
          `Clean TESS field isolation (TIC ${tic.ticId}, contratio = ${tic.contaminationRatio.toFixed(4)}, Tmag = ${tic.tmag?.toFixed(2) ?? 'N/A'}) — low risk of nearby-star photometric blending.`
        );
      }
    }
    if (tic.teffK != null && gaiaTeffK != null) {
      const diff = Math.abs(tic.teffK - gaiaTeffK);
      if (diff > 450) {
        findings.push(
          `Stellar Teff discrepancy between TIC (${Math.round(tic.teffK)} K) and Gaia (${Math.round(gaiaTeffK)} K, Δ=${Math.round(diff)} K) — check reddening or unresolved binary light.`
        );
      }
    }
    if (tic.kicId) {
      findings.push(`Inside the primary Kepler footprint (KIC ${tic.kicId}) — long-baseline 4-year Kepler photometry may exist on MAST.`);
    }
  }

  if (allWise.matched) {
    const isBdHost = gaiaPrimaryClass === 'brown_dwarf';
    if (allWise.w4Reliable && allWise.w1MinusW4 != null && allWise.w1MinusW4 > 0.8) {
      if (isBdHost && allWise.w1MinusW4 < 2.2) {
        findings.push(
          `AllWISE moderate mid-IR color (W1−W4 = ${allWise.w1MinusW4.toFixed(2)} mag, W4 SNR ${allWise.w4Snr?.toFixed(1) ?? '—'}) — plausible thermal IR contribution from the orbiting brown dwarf companion rather than an independent dust belt.`
        );
      } else {
        findings.push(
          `Vetted AllWISE mid-IR excess detected (W1−W4 = ${allWise.w1MinusW4.toFixed(2)} mag, W4 SNR ${allWise.w4Snr?.toFixed(1) ?? '—'}, qual ${allWise.phQual ?? '—'}) — supports warm circumstellar dust/debris emission.`
        );
      }
    } else if (allWise.w3Reliable && allWise.w1MinusW3 != null && allWise.w1MinusW3 > 0.5) {
      findings.push(
        isBdHost
          ? `AllWISE W1−W3 = ${allWise.w1MinusW3.toFixed(2)} mag (W3 SNR ${allWise.w3Snr?.toFixed(1) ?? '—'}) — mild warm IR glow consistent with a cool brown dwarf companion.`
          : `AllWISE W1−W3 = ${allWise.w1MinusW3.toFixed(2)} mag (W3 SNR ${allWise.w3Snr?.toFixed(1) ?? '—'}) shows warm 12 μm excess (possible warm dust or cool companion).`
      );
    } else if (allWise.w1MinusW2 != null && allWise.w1MinusW2 > 0.25) {
      findings.push(
        isBdHost
          ? `AllWISE W1−W2 = ${allWise.w1MinusW2.toFixed(2)} mag — mild near-IR excess consistent with thermal emission from the brown dwarf companion.`
          : `AllWISE W1−W2 = ${allWise.w1MinusW2.toFixed(2)} mag shows mild warm IR excess (check for hot dust, cool companion, or YSO disk).`
      );
    } else if (allWise.w1MinusW2 != null) {
      const upperNote = allWise.w4UpperLimit
        ? ` (W4 is a non-detection upper limit, qual ${allWise.phQual ?? 'U'} — rejected as dust excess)`
        : '';
      findings.push(
        `AllWISE mid-IR colors are photospheric (W1−W2 = ${allWise.w1MinusW2.toFixed(2)}${allWise.w1MinusW4 != null ? `, W1−W4 = ${allWise.w1MinusW4.toFixed(2)}` : ''} mag)${upperNote} — no circumstellar dust excess.`
      );
    }
  }

  if (multiWavelength.xrayCounterparts.length > 0) {
    if (gaiaPrimaryClass === 'compact_binary') {
      findings.push(
        `X-ray counterpart detected (${multiWavelength.xrayCounterparts.slice(0, 2).join(', ')}) — could indicate active accretion (X-ray binary) or coronal activity rather than a purely dormant BH.`
      );
    } else {
      findings.push(
        `Archival X-ray source associated in SIMBAD (${multiWavelength.xrayCounterparts.slice(0, 2).join(', ')}) — likely active chromosphere/corona, youth, or interacting binary.`
      );
    }
  } else if (gaiaPrimaryClass === 'compact_binary' && multiWavelength.checked) {
    findings.push('No archival Chandra/XMM/ROSAT/Swift X-ray counterpart in SIMBAD — consistent with a quiescent/dormant compact remnant.');
  }

  if (nasaMissions.records.length > 0) {
    findings.push(
      `External transit-mission alert found: ${nasaMissions.records.map((r) => `${r.mission} ${r.identifier} (${r.disposition})`).join('; ')}.`
    );
  }

  const mastUrl = `https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=${encodeURIComponent(`${ra.toFixed(5)} ${dec.toFixed(5)}`)}`;
  const exofopUrl = tic.ticId
    ? `https://exofop.ipac.caltech.edu/tess/target.php?id=${encodeURIComponent(tic.ticId)}`
    : `https://exofop.ipac.caltech.edu/tess/gototicid.php?target=${encodeURIComponent(`${ra.toFixed(5)} ${dec.toFixed(5)}`)}`;
  const irsaUrl = `https://irsa.ipac.caltech.edu/applications/finderchart/?__action=layout.showDropDown&locstr=${encodeURIComponent(`${ra.toFixed(5)} ${dec.toFixed(5)}`)}`;

  return {
    checkedAt: new Date().toISOString(),
    tessSectors,
    tic,
    allWise,
    nasaMissions,
    multiWavelength,
    findings,
    links: {
      mastPortal: mastUrl,
      exofopTess: exofopUrl,
      irsaFinder: irsaUrl,
    },
  };
}
