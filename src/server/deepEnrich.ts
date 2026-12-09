import { saveCachedStar } from './db.ts';
import { runMultiModalDsp } from './dspEngine.ts';
import {
  fetchCoMovingCompanions,
  fetchDataLinkCsvDetailed,
  fetchStarsBySourceIds,
  parseEpochPhotometryRows,
  parseSpectrumRows,
} from './gaiaClient.ts';
import { predictWithActiveModel } from './mlEngine.ts';
import { crossMatchNasaExoplanetArchive, deriveNoveltyStatus } from './nasaClient.ts';
import { runObservatoryCrossCheck } from './observatoryCrossCheck.ts';
import type {
  CandidateDetail,
  DspAnalysisResult,
  GaiaRelease,
  GaiaStarRecord,
  NasaExoplanetMatch,
  NoveltyStatus,
  ObservatoryCrossCheckResult,
} from '../shared/types.ts';

export interface DeepEnrichResult {
  enrichedStar: GaiaStarRecord;
  dsp: DspAnalysisResult;
  nasaMatch: NasaExoplanetMatch;
  mlScore: number | null;
  noveltyStatus: NoveltyStatus;
  crossCheck: ObservatoryCrossCheckResult;
  sourcesQueried: string[];
  addedItems: string[];
}

function mergeStarMetadata(
  base: GaiaStarRecord,
  donor: GaiaStarRecord,
  label: string,
  addedItems: string[]
): GaiaStarRecord {
  const next: GaiaStarRecord = { ...base };
  const newlyFilled: string[] = [];

  const fillNum = <K extends keyof GaiaStarRecord>(key: K, fieldLabel: string) => {
    if ((next[key] === null || next[key] === undefined) && donor[key] !== null && donor[key] !== undefined) {
      next[key] = donor[key];
      newlyFilled.push(fieldLabel);
    }
  };

  fillNum('parallaxMas', 'parallax');
  fillNum('parallaxErrorMas', 'parallax_err');
  fillNum('pmRaMasYr', 'pmRA');
  fillNum('pmDecMasYr', 'pmDec');
  fillNum('pmRaErrorMasYr', 'pmRA_err');
  fillNum('pmDecErrorMasYr', 'pmDec_err');
  fillNum('distancePc', 'distance');
  fillNum('photGMeanMag', 'G mag');
  fillNum('bpRp', 'BP-RP');
  fillNum('ruwe', 'RUWE');
  fillNum('teffK', 'Teff');
  fillNum('logg', 'log g');
  fillNum('feh', '[Fe/H]');
  fillNum('radiusSolar', 'R*');
  fillNum('massSolar', 'M*');
  fillNum('luminositySolar', 'L*');
  fillNum('radialVelocityKmS', 'RV');
  fillNum('radialVelocityErrorKmS', 'RV_err');
  fillNum('rvAmplitudeRobustKmS', 'RV_amp');

  // DR4 dedicated classification/mass columns
  fillNum('dr4ExoplanetProba', 'DR4 planet prob');
  fillNum('dr4LowMassProba', 'DR4 low-mass prob');
  fillNum('dr4Mass1Solar', 'DR4 M1');
  fillNum('dr4Mass2Solar', 'DR4 M2');
  fillNum('dr4FluxRatio', 'DR4 flux ratio');
  fillNum('dr4MultiplicityPairs', 'DR4 mult. pairs');
  fillNum('dr4CompactMassRatio', 'DR4 compact q');
  fillNum('dr4CompactPeriodDays', 'DR4 compact P');

  if (!next.dr4VariableBestClass && donor.dr4VariableBestClass) {
    next.dr4VariableBestClass = donor.dr4VariableBestClass;
    newlyFilled.push('DR4 vari class');
  }
  if ((!next.dr4RelatedSourceIds || next.dr4RelatedSourceIds.length === 0) && donor.dr4RelatedSourceIds?.length) {
    next.dr4RelatedSourceIds = donor.dr4RelatedSourceIds;
    newlyFilled.push(`${donor.dr4RelatedSourceIds.length} DR4 related IDs`);
  }

  if (!next.nssOrbit && donor.nssOrbit) {
    next.nssOrbit = donor.nssOrbit;
    addedItems.push(
      `${label}: NSS ${donor.nssOrbit.nssSolutionType} orbit${
        donor.nssOrbit.periodDays ? ` (P=${donor.nssOrbit.periodDays.toFixed(2)} d)` : ''
      }`
    );
  }
  if (!next.gaiaTransitHint && donor.gaiaTransitHint) {
    next.gaiaTransitHint = donor.gaiaTransitHint;
    addedItems.push(
      `${label}: Gaia transit hint${
        donor.gaiaTransitHint.transitPeriodDays ? ` (P=${donor.gaiaTransitHint.transitPeriodDays.toFixed(3)} d)` : ''
      }`
    );
  }

  if (donor.hasEpochPhotometry) next.hasEpochPhotometry = true;
  if (donor.hasXpSampled) next.hasXpSampled = true;
  if (donor.hasRvs) next.hasRvs = true;

  if (newlyFilled.length > 0) {
    addedItems.push(`${label}: backfilled ${newlyFilled.join(', ')}`);
  }

  return next;
}

export async function enrichCandidateFromAllSources(detail: CandidateDetail): Promise<DeepEnrichResult> {
  const sourcesQueried: string[] = [];
  const addedItems: string[] = [];
  const primaryRel: GaiaRelease = detail.star.release;
  const altRel: GaiaRelease = primaryRel === 'gaiadr4' ? 'gaiadr3' : 'gaiadr4';

  let star: GaiaStarRecord = {
    ...detail.star,
    epochPhotometry: [...detail.star.epochPhotometry],
    xpSpectrum: [...detail.star.xpSpectrum],
    rvsSpectrum: [...detail.star.rvsSpectrum],
    coMovingCompanions: detail.star.coMovingCompanions ? [...detail.star.coMovingCompanions] : undefined,
  };

  // Phase 1: Parallel live archive queries across Gaia DR4/DR3 TAP, MAST TESS/TIC, IRSA AllWISE, NASA Exoplanet Archive, and SIMBAD
  sourcesQueried.push(
    `Gaia ${primaryRel.toUpperCase()} TAP`,
    `Gaia ${altRel.toUpperCase()} TAP`,
    'MAST TESSCut & TIC v8.2',
    'IRSA AllWISE Mid-IR',
    'NASA Exoplanet Archive (PS/TOI/KOI/K2)',
    'CDS SIMBAD'
  );

  const [primaryTapRes, altTapRes, crossCheckRes, nasaMatchRes] = await Promise.allSettled([
    fetchStarsBySourceIds([star.sourceId], primaryRel, { bypassCache: true }),
    fetchStarsBySourceIds([star.sourceId], altRel, { bypassCache: true }),
    runObservatoryCrossCheck({
      sourceId: star.sourceId,
      ra: star.ra,
      dec: star.dec,
      gaiaTeffK: star.teffK,
      gaiaPrimaryClass: detail.primaryClass,
    }),
    crossMatchNasaExoplanetArchive(star.sourceId, star.ra, star.dec, {
      persistCache: true,
      forceRefresh: true,
    }),
  ]);

  if (primaryTapRes.status === 'fulfilled' && primaryTapRes.value.length > 0) {
    star = mergeStarMetadata(star, primaryTapRes.value[0], `Gaia ${primaryRel.toUpperCase()}`, addedItems);
  }
  if (altTapRes.status === 'fulfilled' && altTapRes.value.length > 0) {
    star = mergeStarMetadata(star, altTapRes.value[0], `Gaia ${altRel.toUpperCase()}`, addedItems);
  }

  const crossCheck: ObservatoryCrossCheckResult =
    crossCheckRes.status === 'fulfilled'
      ? crossCheckRes.value
      : {
          checkedAt: new Date().toISOString(),
          tessSectors: { checked: false, sectors: [], error: 'Query failed' },
          tic: { checked: false, matched: false, error: 'Query failed' },
          allWise: { checked: false, matched: false, error: 'Query failed' },
          nasaMissions: { checked: false, records: [] },
          multiWavelength: {
            checked: false,
            simbadMainId: null,
            literatureRefs: 0,
            simbadRadialVelocityKmS: null,
            xrayCounterparts: [],
            uvCounterparts: [],
            spectroscopicSurveys: [],
            radioCounterparts: [],
          },
          findings: [],
          links: {
            mastPortal: `https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=${encodeURIComponent(`${star.ra.toFixed(5)} ${star.dec.toFixed(5)}`)}`,
            exofopTess: `https://exofop.ipac.caltech.edu/tess/gototicid.php?target=${encodeURIComponent(`${star.ra.toFixed(5)} ${star.dec.toFixed(5)}`)}`,
            irsaFinder: `https://irsa.ipac.caltech.edu/applications/finderchart/?__action=layout.showDropDown&locstr=${encodeURIComponent(`${star.ra.toFixed(5)} ${star.dec.toFixed(5)}`)}`,
          },
        };

  const prevDesigCount = detail.nasaMatch.designations?.length ?? 0;
  const prevHitCount = detail.nasaMatch.catalogHits?.length ?? 0;
  const nasaMatch: NasaExoplanetMatch =
    nasaMatchRes.status === 'fulfilled' ? nasaMatchRes.value : detail.nasaMatch;
  const newDesigCount = nasaMatch.designations?.length ?? 0;
  const newHitCount = nasaMatch.catalogHits?.length ?? 0;
  if (newDesigCount > prevDesigCount) {
    addedItems.push(`SIMBAD/Catalogues: +${newDesigCount - prevDesigCount} star designation(s)`);
  }
  if (newHitCount > prevHitCount) {
    addedItems.push(`External Catalogues: +${newHitCount - prevHitCount} cross-match hit(s)`);
  }

  // Phase 2: Backfill missing Gaia stellar parameters & transit ephemeris from MAST TIC v8, SIMBAD, and NASA Missions
  if (crossCheck.tic.matched) {
    const ticFilled: string[] = [];
    if (star.teffK === null && crossCheck.tic.teffK != null) {
      star.teffK = crossCheck.tic.teffK;
      ticFilled.push(`Teff=${Math.round(crossCheck.tic.teffK)} K`);
    }
    if (star.logg === null && crossCheck.tic.logg != null) {
      star.logg = crossCheck.tic.logg;
      ticFilled.push(`logg=${crossCheck.tic.logg.toFixed(2)}`);
    }
    if (star.radiusSolar === null && crossCheck.tic.radiusSolar != null) {
      star.radiusSolar = crossCheck.tic.radiusSolar;
      ticFilled.push(`R*=${crossCheck.tic.radiusSolar.toFixed(2)} R☉`);
    }
    if (star.massSolar === null && crossCheck.tic.massSolar != null) {
      star.massSolar = crossCheck.tic.massSolar;
      ticFilled.push(`M*=${crossCheck.tic.massSolar.toFixed(2)} M☉`);
    }
    if (star.luminositySolar === null && star.radiusSolar !== null && star.teffK !== null) {
      star.luminositySolar = Number(
        (star.radiusSolar * star.radiusSolar * Math.pow(star.teffK / 5778, 4)).toFixed(4)
      );
      ticFilled.push(`L*=${star.luminositySolar.toFixed(2)} L☉`);
    }
    if (ticFilled.length > 0) {
      addedItems.push(`MAST TIC v8 (${crossCheck.tic.ticId ?? 'matched'}): ${ticFilled.join(', ')}`);
    }
  }

  if (star.radialVelocityKmS === null && crossCheck.multiWavelength.simbadRadialVelocityKmS != null) {
    star.radialVelocityKmS = crossCheck.multiWavelength.simbadRadialVelocityKmS;
    addedItems.push(
      `CDS SIMBAD: systemic RV = ${crossCheck.multiWavelength.simbadRadialVelocityKmS.toFixed(2)} km/s`
    );
  }

  if (!star.gaiaTransitHint) {
    const missionWithPeriod = crossCheck.nasaMissions.records.find(
      (r) => r.periodDays != null && r.periodDays > 0
    );
    if (missionWithPeriod && missionWithPeriod.periodDays) {
      let estDepthMmags: number | null = null;
      if (missionWithPeriod.radiusEarth != null && missionWithPeriod.radiusEarth > 0) {
        const rStarEarth = Math.max(0.15, star.radiusSolar ?? 1.0) * 109.1;
        const depthFrac = Math.pow(missionWithPeriod.radiusEarth / rStarEarth, 2);
        if (Number.isFinite(depthFrac) && depthFrac > 0) {
          estDepthMmags = Number((depthFrac * 1085.7).toFixed(4));
        }
      }
      star.gaiaTransitHint = {
        transitPeriodDays: missionWithPeriod.periodDays,
        transitReferenceTime: null,
        transitDurationHours: null,
        transitDepthMmags: estDepthMmags,
        numInTransit: null,
      };
      addedItems.push(
        `${missionWithPeriod.mission} (${missionWithPeriod.identifier}): injected transit period P=${missionWithPeriod.periodDays.toFixed(4)} d`
      );
    } else if (nasaMatch.matched && nasaMatch.orbitalPeriodDays && nasaMatch.orbitalPeriodDays > 0) {
      star.gaiaTransitHint = {
        transitPeriodDays: nasaMatch.orbitalPeriodDays,
        transitReferenceTime: null,
        transitDurationHours: null,
        transitDepthMmags: null,
        numInTransit: null,
      };
      addedItems.push(
        `NASA Exoplanet Archive (${nasaMatch.planetName ?? 'confirmed'}): injected orbital period P=${nasaMatch.orbitalPeriodDays.toFixed(4)} d`
      );
    }
  }

  // Phase 3: Cross-Release Gaia DataLink / ESA CDN77 deep product fetch (epoch photometry, XP/RVS spectra) + Co-moving companions
  const productTasks: Array<Promise<void>> = [];

  if (star.epochPhotometry.length === 0) {
    sourcesQueried.push('Gaia DataLink/CDN77 Epoch Photometry (DR4 + DR3)');
    productTasks.push(
      (async () => {
        for (const rel of [primaryRel, altRel]) {
          try {
            const { rows } = await fetchDataLinkCsvDetailed(star.sourceId, rel, 'EPOCH_PHOTOMETRY');
            const parsed = parseEpochPhotometryRows(rows);
            if (parsed.length > 0) {
              star.epochPhotometry = parsed;
              star.hasEpochPhotometry = true;
              star.photometrySourceRelease = rel;
              addedItems.push(`Gaia ${rel.toUpperCase()} DataLink: retrieved ${parsed.length} epoch photometry points`);
              return;
            }
          } catch {
            // Try next release
          }
        }
      })()
    );
  }

  if (star.xpSpectrum.length === 0) {
    sourcesQueried.push('Gaia DataLink/CDN77 XP Spectrum (DR4 + DR3)');
    productTasks.push(
      (async () => {
        for (const rel of [primaryRel, altRel]) {
          try {
            const { rows } = await fetchDataLinkCsvDetailed(star.sourceId, rel, 'XP_SAMPLED');
            const parsed = parseSpectrumRows(rows, 'XP_SAMPLED');
            if (parsed.length > 0) {
              star.xpSpectrum = parsed;
              star.hasXpSampled = true;
              addedItems.push(`Gaia ${rel.toUpperCase()} DataLink: retrieved ${parsed.length}-point BP/RP XP spectrum`);
              return;
            }
          } catch {
            // Try next release
          }
        }
      })()
    );
  }

  if (star.rvsSpectrum.length === 0) {
    sourcesQueried.push('Gaia DataLink/CDN77 RVS Spectrum');
    productTasks.push(
      (async () => {
        for (const rel of [primaryRel, altRel]) {
          try {
            const { rows } = await fetchDataLinkCsvDetailed(star.sourceId, rel, 'RVS');
            const parsed = parseSpectrumRows(rows, 'RVS');
            if (parsed.length > 0) {
              star.rvsSpectrum = parsed;
              star.hasRvs = true;
              addedItems.push(`Gaia ${rel.toUpperCase()} DataLink: retrieved ${parsed.length}-point RVS spectrum`);
              return;
            }
          } catch {
            // Try next release
          }
        }
      })()
    );
  }

  // Always check co-moving Gaia companions if we don't have any yet
  const existingCompIds = new Set((star.coMovingCompanions ?? []).map((c) => c.sourceId));
  sourcesQueried.push('Gaia TAP Co-Moving Companion Search');
  productTasks.push(
    (async () => {
      try {
        const fetched = await fetchCoMovingCompanions(star);
        const brandNew = fetched.filter((c) => !existingCompIds.has(c.sourceId));
        if (brandNew.length > 0) {
          star.coMovingCompanions = [...(star.coMovingCompanions ?? []), ...brandNew];
          addedItems.push(
            `Gaia TAP Astrometry: discovered ${brandNew.length} bound co-moving companion star${
              brandNew.length === 1 ? '' : 's'
            }`
          );
        } else if (!star.coMovingCompanions) {
          star.coMovingCompanions = fetched;
        }
      } catch {
        // non-fatal
      }
    })()
  );

  await Promise.all(productTasks);

  // Summarize external observatory findings even when Gaia already had full parameters
  if (crossCheck.tessSectors.sectors.length > 0) {
    addedItems.push(
      `MAST TESSCut: confirmed ${crossCheck.tessSectors.sectors.length} TESS sector(s) (${crossCheck.tessSectors.sectors
        .slice(0, 6)
        .map((s) => `S${s.sector}`)
        .join(', ')}${crossCheck.tessSectors.sectors.length > 6 ? '…' : ''})`
    );
  }
  if (crossCheck.allWise.matched) {
    const wiseSummary = [
      crossCheck.allWise.w1 != null ? `W1=${crossCheck.allWise.w1.toFixed(2)}` : null,
      crossCheck.allWise.w1MinusW4 != null ? `W1-W4=${crossCheck.allWise.w1MinusW4.toFixed(2)}` : null,
    ]
      .filter(Boolean)
      .join(', ');
    if (wiseSummary) {
      addedItems.push(`IRSA AllWISE Mid-IR: ${wiseSummary} mag (fed into SED & dust vetting)`);
    }
  }

  star.fetchedAt = new Date().toISOString();
  star.dataSource = 'esa_live';

  // Phase 4: Re-run full Multi-Modal DSP + AllWISE mid-IR dust integration + Neural ML + Novelty status
  const dsp = runMultiModalDsp(star, {
    detrendSigma: 3.5,
    detrendWindow: 35,
    blsMinPeriodDays: 0.4,
    blsMaxPeriodDays: 20,
    channels: {
      photometry: true,
      rvAndOrbits: true,
      spectra: true,
      compactBinaries: true,
      multipleSystems: true,
    },
  });

  // Integrate live AllWISE mid-IR dust excess directly into DSP spectral analysis & vetting notes
  if (crossCheck.allWise.matched) {
    const w14 = crossCheck.allWise.w1MinusW4;
    const w12 = crossCheck.allWise.w1MinusW2;
    if (w14 != null && w14 > 0.6) {
      const wiseIrIndex = Number(Math.min(1.5, Math.max(0, (w14 - 0.35) / 1.8)).toFixed(3));
      if (wiseIrIndex > dsp.spectralAnalysis.infraredExcessIndex) {
        dsp.spectralAnalysis.infraredExcessIndex = wiseIrIndex;
      }
      dsp.binaryVetting.notes.push(
        `AllWISE mid-IR excess (W1-W4 = ${w14.toFixed(2)} mag) corroborates warm circumstellar dust/debris emission.`
      );
      if (w14 > 1.0 && !dsp.detectedCategories.includes('dust_dipper')) {
        dsp.detectedCategories.push('dust_dipper');
      }
    } else if (w12 != null && w12 > 0.25) {
      const wiseIrIndex = Number(Math.min(1.2, Math.max(0, w12 * 0.9)).toFixed(3));
      if (wiseIrIndex > dsp.spectralAnalysis.infraredExcessIndex) {
        dsp.spectralAnalysis.infraredExcessIndex = wiseIrIndex;
      }
      dsp.binaryVetting.notes.push(
        `AllWISE near/mid-IR excess (W1-W2 = ${w12.toFixed(2)} mag) indicates warm circumstellar material or cool companion.`
      );
    }
  }

  // Persist enriched star telemetry into local cache
  saveCachedStar(star);

  const mlScore = predictWithActiveModel(dsp.featureVector);
  const noveltyStatus = deriveNoveltyStatus(dsp.primaryClass, nasaMatch);

  return {
    enrichedStar: star,
    dsp,
    nasaMatch,
    mlScore,
    noveltyStatus,
    crossCheck,
    sourcesQueried,
    addedItems,
  };
}
