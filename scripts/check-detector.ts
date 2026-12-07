// Offline sanity check for the detection pipeline (no internet needed).
// Builds fake Gaia-like light curves (sparse, ~70-100 points over ~1000 days) for
// quiet stars, hot Jupiters and eclipsing binaries, runs them through the real DSP
// code, and prints how each group was classified.
//
//   npm run check:detector
//
// A healthy pipeline flags (almost) no quiet stars, finds most planets, and labels
// the eclipsing binaries as binaries rather than planets.
import { runMultiModalDsp, type DspParams } from '../src/server/dspEngine.ts';
import type { GaiaStarRecord, PhotometryPoint } from '../src/shared/types.ts';

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(1e-9, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

type Kind = 'quiet' | 'planet' | 'eb';

function fakeStar(kind: Kind, seed: number): GaiaStarRecord {
  const rng = mulberry32(seed);
  const times: number[] = [];
  // Gaia scans a star in "visits": two field-of-view passes ~1.8 h apart, at random times
  const visits = 30 + Math.floor(rng() * 15);
  for (let i = 0; i < visits; i++) {
    const t0 = 1700 + rng() * 1000;
    times.push(t0, t0 + 0.0741);
    if (rng() < 0.4) times.push(t0 + 0.25 + rng() * 0.1);
  }
  times.sort((a, b) => a - b);

  const period = 0.8 + rng() * 4.2;
  const epoch = 1700 + rng() * period;
  const durFrac = 0.1 / period; // ~2.4 hour transit
  const depth = kind === 'planet' ? 0.012 + rng() * 0.01 : 0.2;
  const noise = 0.0012; // ~1.2 mmag, typical for G ~ 12

  const photometry: PhotometryPoint[] = times.map((time) => {
    let ph = ((time - epoch) / period) % 1;
    if (ph < 0) ph += 1;
    let f = 1;
    if (kind !== 'quiet') {
      if (ph < durFrac / 2 || ph > 1 - durFrac / 2) f -= depth;
      if (kind === 'eb' && Math.abs(ph - 0.5) < durFrac / 2) f -= depth * 0.5; // secondary eclipse
    }
    f *= 1 + gauss(rng) * noise;
    return {
      time,
      band: 'G',
      mag: 12,
      flux: 1e5 * f,
      fluxError: 1e5 * noise,
      rejectedByPhotometry: false,
      rejectedByVariability: false,
    };
  });

  return {
    sourceId: String(1_000_000_000_000_000 + seed),
    release: 'gaiadr3',
    ra: 10,
    dec: 10,
    parallaxMas: 5,
    parallaxErrorMas: 0.02,
    pmRaMasYr: 1,
    pmDecMasYr: 1,
    pmRaErrorMasYr: 0.02,
    pmDecErrorMasYr: 0.02,
    distancePc: 200,
    photGMeanMag: 12,
    bpRp: 0.8,
    ruwe: 1.0,
    teffK: 5800,
    logg: 4.4,
    feh: 0,
    radiusSolar: 1,
    massSolar: 1,
    luminositySolar: 1,
    radialVelocityKmS: null,
    radialVelocityErrorKmS: null,
    rvAmplitudeRobustKmS: null,
    hasEpochPhotometry: true,
    hasXpSampled: false,
    hasRvs: false,
    nssOrbit: null,
    gaiaTransitHint: null,
    coMovingCompanions: [],
    epochPhotometry: photometry,
    xpSpectrum: [],
    rvsSpectrum: [],
    fetchedAt: new Date().toISOString(),
    dataSource: 'esa_live',
  } as GaiaStarRecord;
}

const params: DspParams = {
  detrendSigma: 3.5,
  detrendWindow: 35,
  blsMinPeriodDays: 0.4,
  blsMaxPeriodDays: 15,
  channels: { photometry: true, rvAndOrbits: true, spectra: true, compactBinaries: true, multipleSystems: false },
};

const perGroup = Number(process.argv[2] ?? 30);
for (const kind of ['quiet', 'planet', 'eb'] as Kind[]) {
  const counts: Record<string, number> = {};
  const started = Date.now();
  for (let i = 0; i < perGroup; i++) {
    const res = runMultiModalDsp(fakeStar(kind, 1000 + i * 7919 + kind.length), params);
    counts[res.primaryClass] = (counts[res.primaryClass] ?? 0) + 1;
  }
  const ms = ((Date.now() - started) / perGroup).toFixed(0);
  console.log(`${kind.padEnd(7)} (${perGroup} stars, ${ms} ms/star):`, counts);
}
