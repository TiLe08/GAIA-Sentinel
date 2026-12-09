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
import {
  annotateBodiesWithCatalogMatches,
  crossMatchNasaExoplanetArchive,
  deriveNoveltyStatus,
  mergeGaiaCatalogHits,
} from './nasaClient.ts';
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

  const donorOrbits = donor.nssOrbits && donor.nssOrbits.length > 0 ? donor.nssOrbits : donor.nssOrbit ? [donor.nssOrbit] : [];
  if (donorOrbits.length > 0) {
    const existingOrbits = [...(next.nssOrbits ?? (next.nssOrbit ? [next.nssOrbit] : []))];
    let addedOrbCount = 0;
    for (const orb of donorOrbits) {
      if (!orb.periodDays || orb.periodDays <= 0) continue;
      const dup = existingOrbits.some(
        (ex) =>
          ex.periodDays !== null &&
          Math.abs(ex.periodDays - orb.periodDays!) / Math.max(0.1, ex.periodDays) < 0.03 &&
          ex.nssSolutionType === orb.nssSolutionType
      );
      if (!dup) {
        existingOrbits.push(orb);
        addedOrbCount++;
      }
    }
    if (addedOrbCount > 0) {
      existingOrbits.sort((a, b) => (b.significance ?? 0) - (a.significance ?? 0));
      next.nssOrbits = existingOrbits;
      next.nssOrbit = existingOrbits[0];
      addedItems.push(
        `${label}: +${addedOrbCount} NSS orbit solution${addedOrbCount === 1 ? '' : 's'} (${existingOrbits
          .map((o) => `${o.nssSolutionType} P=${o.periodDays?.toFixed(1) ?? '?'} d`)
          .join(', ')})`
      );
    }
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

  // Note: Do NOT inject unvetted or non-transiting external catalog periods into star.gaiaTransitHint
  // before epoch photometry is fetched; external periods must only guide BLS on actual light curves
  // and must never fabricate a phantom transiting planet on stars without epoch photometry.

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
      crossCheck.allWise.w1MinusW2 != null ? `W1-W2=${crossCheck.allWise.w1MinusW2.toFixed(2)}` : null,
      crossCheck.allWise.w4Reliable && crossCheck.allWise.w1MinusW4 != null
        ? `W1-W4=${crossCheck.allWise.w1MinusW4.toFixed(2)} (SNR ${crossCheck.allWise.w4Snr?.toFixed(1) ?? '—'})`
        : crossCheck.allWise.w4UpperLimit
          ? `W4=upper-limit (excluded)`
          : null,
    ]
      .filter(Boolean)
      .join(', ');
    if (wiseSummary) {
      addedItems.push(`IRSA AllWISE Mid-IR: ${wiseSummary} mag (vetted for SNR & upper limits)`);
    }
  }

  // Only pass an external transit period hint if we ACTUALLY have Gaia epoch photometry (>= 12 epochs)
  // AND the external record is a non-false-positive transiting planet/candidate (never RV-only or FP/EB!).
  const isVettedTransitDisposition = (disp: string | null | undefined): boolean => {
    const u = (disp ?? '').toUpperCase().trim();
    if (!u) return false;
    if (/^(FP|FA|EB|APC|FALSE|REFUTED|NOT)/i.test(u)) return false;
    return /^(CP|KP|PC|CONFIRMED|CANDIDATE)/i.test(u);
  };
  let externalTransitHintApplied = false;
  const originalGaiaTransitHint = star.gaiaTransitHint;
  if (!star.gaiaTransitHint && star.epochPhotometry.length >= 12) {
    const validMission = crossCheck.nasaMissions.records.find(
      (r) => r.periodDays != null && r.periodDays > 0 && isVettedTransitDisposition(r.disposition)
    );
    if (validMission && validMission.periodDays) {
      star.gaiaTransitHint = {
        transitPeriodDays: validMission.periodDays,
        transitReferenceTime: null,
        transitDurationHours: null,
        transitDepthMmags: null,
        numInTransit: null,
      };
      externalTransitHintApplied = true;
      addedItems.push(
        `${validMission.mission} (${validMission.identifier}, ${validMission.disposition}): guided BLS search around P=${validMission.periodDays.toFixed(4)} d`
      );
    } else if (
      nasaMatch.matched &&
      nasaMatch.orbitalPeriodDays &&
      nasaMatch.orbitalPeriodDays > 0 &&
      /transit/i.test(nasaMatch.discoveryMethod ?? '')
    ) {
      star.gaiaTransitHint = {
        transitPeriodDays: nasaMatch.orbitalPeriodDays,
        transitReferenceTime: null,
        transitDurationHours: null,
        transitDepthMmags: null,
        numInTransit: null,
      };
      externalTransitHintApplied = true;
      addedItems.push(
        `NASA Exoplanet Archive (${nasaMatch.planetName ?? 'confirmed'}, Transit): guided BLS search around P=${nasaMatch.orbitalPeriodDays.toFixed(4)} d`
      );
    }
  }

  star.fetchedAt = new Date().toISOString();
  star.dataSource = 'esa_live';

  // Compute baseline-adaptive optimal BLS upper period bound & detrending window
  let adaptiveMaxP = 60;
  if (star.epochPhotometry.length >= 12) {
    const times = star.epochPhotometry.map((p) => p.time).sort((a, b) => a - b);
    const baseline = Math.max(10, times[times.length - 1] - times[0]);
    adaptiveMaxP = Math.max(15, Math.min(200, Math.round(baseline * 0.75)));
  }

  // Phase 4: Re-run full Multi-Modal DSP + Vetted AllWISE mid-IR integration + Neural ML + Gaia-Flag-Aware Novelty
  const dsp = runMultiModalDsp(star, {
    detrendSigma: 3.5,
    detrendWindow: 35,
    blsMinPeriodDays: 0.4,
    blsMaxPeriodDays: adaptiveMaxP,
    channels: {
      photometry: true,
      rvAndOrbits: true,
      spectra: true,
      compactBinaries: true,
      multipleSystems: true,
    },
  });

  // Restore original star.gaiaTransitHint if an external search hint didn't belong to Gaia's own catalog
  if (externalTransitHintApplied) {
    star.gaiaTransitHint = originalGaiaTransitHint;
  }

  const enrichedNasaMatch = mergeGaiaCatalogHits(nasaMatch, star);
  dsp.detectedBodies = annotateBodiesWithCatalogMatches(dsp.detectedBodies, enrichedNasaMatch, star);

  // Integrate ONLY vetted, high-SNR AllWISE mid-IR detections (never W4 upper limits!)
  // If the star hosts a brown dwarf or cool M-dwarf companion without photometric dust dimming,
  // attribute mild/moderate IR excess to the companion's thermal emission rather than fabricating a dust belt.
  if (crossCheck.allWise.matched) {
    const w14 = crossCheck.allWise.w4Reliable ? crossCheck.allWise.w1MinusW4 : null;
    const w13 = crossCheck.allWise.w3Reliable ? crossCheck.allWise.w1MinusW3 : null;
    const w12 = crossCheck.allWise.w1MinusW2;
    const w4Snr = crossCheck.allWise.w4Snr ?? 0;
    const hasBrownDwarf =
      dsp.primaryClass === 'brown_dwarf' ||
      dsp.detectedCategories.includes('brown_dwarf') ||
      (dsp.detectedBodies ?? []).some((b) => b.bodyType === 'brown_dwarf');
    const hasPhotometricDipping = dsp.aperiodicDipScore >= 40;

    if (w14 != null && w14 > 0.8) {
      if (hasBrownDwarf && !hasPhotometricDipping && w14 < 2.2) {
        dsp.binaryVetting.notes.push(
          `Moderate AllWISE mid-IR color (W1-W4 = ${w14.toFixed(2)} mag, W4 SNR ${w4Snr.toFixed(1)}) is consistent with thermal infrared emission from the orbiting brown dwarf rather than an independent circumstellar dust belt.`
        );
      } else {
        const wiseIrIndex = Number(Math.min(1.5, Math.max(0, (w14 - 0.5) / 1.8)).toFixed(3));
        if (wiseIrIndex > dsp.spectralAnalysis.infraredExcessIndex) {
          dsp.spectralAnalysis.infraredExcessIndex = wiseIrIndex;
        }
        dsp.binaryVetting.notes.push(
          `Vetted AllWISE mid-IR excess (W1-W4 = ${w14.toFixed(2)} mag, W4 SNR ${w4Snr.toFixed(1)}, qual ${crossCheck.allWise.phQual ?? '—'}) corroborates warm circumstellar dust/debris emission.`
        );
        const dustThreshold = hasBrownDwarf ? 2.2 : 1.4;
        if (w4Snr >= 5.0 && w14 > dustThreshold && !dsp.detectedCategories.includes('dust_dipper')) {
          dsp.detectedCategories.push('dust_dipper');
        }
      }
    } else if (w13 != null && w13 > 0.55) {
      if (hasBrownDwarf && !hasPhotometricDipping) {
        dsp.binaryVetting.notes.push(
          `Mild AllWISE 12 μm excess (W1-W3 = ${w13.toFixed(2)} mag) is consistent with infrared glow from the brown dwarf companion.`
        );
      } else {
        const wiseIrIndex = Number(Math.min(1.1, Math.max(0, (w13 - 0.35) * 0.9)).toFixed(3));
        if (wiseIrIndex > dsp.spectralAnalysis.infraredExcessIndex) {
          dsp.spectralAnalysis.infraredExcessIndex = wiseIrIndex;
        }
        dsp.binaryVetting.notes.push(
          `Vetted AllWISE 12 μm excess (W1-W3 = ${w13.toFixed(2)} mag, W3 SNR ${crossCheck.allWise.w3Snr?.toFixed(1) ?? '—'}) suggests warm dust or a cool companion.`
        );
      }
    } else if (w12 != null && w12 > 0.28) {
      if (hasBrownDwarf && !hasPhotometricDipping) {
        dsp.binaryVetting.notes.push(
          `Mild AllWISE near-IR color (W1-W2 = ${w12.toFixed(2)} mag) is consistent with thermal emission from the orbiting brown dwarf companion.`
        );
      } else {
        const wiseIrIndex = Number(Math.min(0.8, Math.max(0, (w12 - 0.15) * 0.85)).toFixed(3));
        if (wiseIrIndex > dsp.spectralAnalysis.infraredExcessIndex) {
          dsp.spectralAnalysis.infraredExcessIndex = wiseIrIndex;
        }
        dsp.binaryVetting.notes.push(
          `AllWISE near/mid-IR color (W1-W2 = ${w12.toFixed(2)} mag) indicates warm circumstellar material or a cool unresolved companion.`
        );
      }
    } else if (crossCheck.allWise.w4UpperLimit) {
      dsp.binaryVetting.notes.push(
        `AllWISE W4 (22 μm) is an undetected upper limit (qual ${crossCheck.allWise.phQual ?? 'U'}, SNR ${crossCheck.allWise.w4Snr?.toFixed(1) ?? '<2'}) — properly excluded so noise cannot mimic a dust belt.`
      );
    }
  }

  // Persist enriched star telemetry into local cache
  saveCachedStar(star);

  const mlScore = predictWithActiveModel(dsp.featureVector);
  const noveltyStatus = deriveNoveltyStatus(dsp.primaryClass, enrichedNasaMatch, star);

  return {
    enrichedStar: star,
    dsp,
    nasaMatch: enrichedNasaMatch,
    mlScore,
    noveltyStatus,
    crossCheck,
    sourcesQueried,
    addedItems,
  };
}
