import { GoogleGenAI, Type } from '@google/genai';
import {
  SOLAR_TO_JUPITER_MASS,
  computeFollowUpFeasibility,
  explainSpectralFeature,
  icrsToGalactic,
} from '../shared/astro.ts';
import type {
  CandidateDetail,
  GeminiDossier,
  LocalOllamaStatus,
  StolasEngine,
  StolasMessage,
} from '../shared/types.ts';

const GEMINI_MODEL = 'gemini-4-hydrogen';
const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';

function createGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Set your API key in Settings > Secrets to consult STOLAS via Gemini.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

/**
 * Validates that any optional local Ollama URL stays strictly on localhost / 127.0.0.1
 * (prevents SSRF to arbitrary internal/external network addresses).
 */
export function sanitizeLocalOllamaUrl(raw?: string | null): string {
  if (!raw || !raw.trim()) return DEFAULT_OLLAMA_URL;
  try {
    const u = new URL(raw.trim());
    if (
      (u.protocol === 'http:' || u.protocol === 'https:') &&
      (u.hostname === '127.0.0.1' || u.hostname === 'localhost' || u.hostname === '::1')
    ) {
      return `${u.protocol}//${u.host}`;
    }
  } catch {
    // Fall back to default loopback
  }
  return DEFAULT_OLLAMA_URL;
}

export async function probeLocalOllamaStatus(rawUrl?: string | null): Promise<LocalOllamaStatus> {
  const baseUrl = sanitizeLocalOllamaUrl(rawUrl);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1600);
  try {
    const resp = await fetch(`${baseUrl}/api/tags`, { signal: controller.signal });
    if (!resp.ok) {
      return {
        reachable: false,
        baseUrl,
        models: [],
        recommendedModel: null,
        error: `Ollama returned HTTP ${resp.status}`,
      };
    }
    const data = (await resp.json()) as { models?: Array<{ name?: string }> };
    const models = (data.models ?? []).map((m) => String(m.name ?? '')).filter(Boolean);
    const preferred =
      models.find((m) => /qwen.*(14b|7b|8b)/i.test(m)) ??
      models.find((m) => /qwen/i.test(m)) ??
      models[0] ??
      null;
    return {
      reachable: true,
      baseUrl,
      models,
      recommendedModel: preferred,
      error: null,
    };
  } catch {
    return {
      reachable: false,
      baseUrl,
      models: [],
      recommendedModel: null,
      error: 'No local Ollama daemon detected at 127.0.0.1:11434 (expected when running in cloud preview or without Ollama).',
    };
  } finally {
    clearTimeout(timeout);
  }
}

export function buildCandidateTelemetryDigest(candidate: CandidateDetail): Record<string, unknown> {
  const gal = icrsToGalactic(candidate.star.ra, candidate.star.dec);
  const isXp = candidate.star.xpSpectrum.length >= 12;
  const explainedSpectral = [
    ...candidate.dsp.spectralAnalysis.emissionLinesDetected.map((e) =>
      explainSpectralFeature({
        wavelengthNm: e.wavelengthNm,
        sigma: e.sigma,
        polarity: 'emission',
        species: e.likelySpecies,
        teffK: candidate.star.teffK,
        logg: candidate.star.logg,
        galLatDeg: gal.bDeg,
        isXpSpectrum: isXp,
      })
    ),
    ...candidate.dsp.spectralAnalysis.absorptionAnomalies.map((a) =>
      explainSpectralFeature({
        wavelengthNm: a.wavelengthNm,
        sigma: a.sigma,
        polarity: 'absorption',
        species: a.likelySpecies,
        teffK: candidate.star.teffK,
        logg: candidate.star.logg,
        galLatDeg: gal.bDeg,
        isXpSpectrum: isXp,
      })
    ),
  ];

  const m2Solar = candidate.dsp.physicalEstimates.companionMinMassSolar;
  const m2Jup = m2Solar !== null && Number.isFinite(m2Solar) ? Number((m2Solar * SOLAR_TO_JUPITER_MASS).toFixed(2)) : null;

  const feasibility = computeFollowUpFeasibility({
    ra: candidate.star.ra,
    dec: candidate.star.dec,
    photGMeanMag: candidate.star.photGMeanMag,
    distancePc: candidate.star.distancePc,
    hostMassSolar: candidate.star.massSolar,
    primaryClass: candidate.primaryClass,
    periodDays: candidate.dsp.physicalEstimates.orbitalPeriodDays,
    semiMajorAxisAu: candidate.dsp.physicalEstimates.semiMajorAxisAu,
    eccentricity: candidate.star.nssOrbit?.eccentricity ?? null,
    transitDepthPpm: candidate.dsp.blsDepthPpm,
    planetRadiusEarth: candidate.dsp.physicalEstimates.planetRadiusEarth,
    companionMinMassSolar: m2Solar,
    measuredRvSemiAmpKmS: candidate.star.nssOrbit?.semiAmplitudeKmS ?? null,
  });

  return {
    sourceId: `Gaia ${candidate.release.toUpperCase()} ${candidate.sourceId}`,
    coordinates: {
      raDeg: candidate.star.ra,
      decDeg: candidate.star.dec,
      galacticL: gal.lDeg,
      galacticB: gal.bDeg,
    },
    stellarHost: {
      photGMeanMag: candidate.star.photGMeanMag,
      bpRpColor: candidate.star.bpRp,
      distancePc: candidate.star.distancePc,
      parallaxMas: candidate.star.parallaxMas,
      parallaxErrorMas: candidate.star.parallaxErrorMas,
      pmRaMasYr: candidate.star.pmRaMasYr,
      pmDecMasYr: candidate.star.pmDecMasYr,
      teffK: candidate.star.teffK,
      logg: candidate.star.logg,
      feh: candidate.star.feh,
      radiusSolar: candidate.star.radiusSolar,
      massSolar: candidate.star.massSolar,
      ruwe: candidate.star.ruwe,
      rvKmS: candidate.star.radialVelocityKmS,
      rvAmplitudeRobustKmS: candidate.star.rvAmplitudeRobustKmS,
    },
    photometrySummary: {
      epochCount: candidate.star.epochPhotometry.length,
      blsPeriodDays: candidate.dsp.blsPeriodDays,
      blsDepthPpm: candidate.dsp.blsDepthPpm,
      blsDurationHours: candidate.dsp.blsDurationHours,
      blsSnr: candidate.dsp.blsSnr,
      lombScarglePower: candidate.dsp.lombScarglePower,
      aperiodicDipCount: candidate.dsp.aperiodicDipCount,
      deepestDipPercent: candidate.dsp.deepestDipPercent,
      dipAsymmetryIndex: candidate.dsp.dipAsymmetryIndex,
    },
    nssOrbit: candidate.star.nssOrbit,
    nssOrbits: candidate.star.nssOrbits ?? (candidate.star.nssOrbit ? [candidate.star.nssOrbit] : []),
    detectedPlanetaryBodies: candidate.dsp.detectedBodies ?? [],
    ttvAnalysis: candidate.dsp.ttvAnalysis ?? null,
    binaryVetting: candidate.dsp.binaryVetting,
    spectralSummary: {
      pointsAnalyzed: candidate.dsp.spectralAnalysis.pointsAnalyzed,
      maxDeviationSigma: candidate.dsp.spectralAnalysis.maxDeviationSigma,
      infraredExcessIndex: candidate.dsp.spectralAnalysis.infraredExcessIndex,
      spectralAnomalyScore: candidate.dsp.spectralAnalysis.spectralAnomalyScore,
      interpretedFeatures: explainedSpectral,
    },
    physicalEstimates: {
      ...candidate.dsp.physicalEstimates,
      companionMinMassJupiter: m2Jup,
    },
    followUpFeasibility: feasibility,
    multipleSystem: candidate.dsp.multipleSystem,
    pipelineScores: {
      primaryClass: candidate.primaryClass,
      detectedCategories: candidate.detectedCategories,
      multiplicityOrder: candidate.multiplicityOrder,
      multiplicityLabel: candidate.multiplicityLabel,
      confidencePercent: candidate.confidencePercent,
      confidenceTier: candidate.confidenceTier,
      dspScore: candidate.dspScore,
      mlNeuralProbability: candidate.mlScore,
      combinedScore: candidate.combinedScore,
    },
    catalogueCrossMatch: candidate.nasaMatch,
    priorStolasPrognosis: candidate.geminiDossier ?? null,
    userNotes: candidate.userNotes || null,
  };
}

const STOLAS_SYSTEM_INSTRUCTION = [
  'You are STOLAS, an observational astrophysics triage advisor embedded inside the Gaia Sentinel workstation.',
  'Persona: calm, scholarly, exact, and deeply skeptical of false positives. Speak directly like a seasoned observatory astronomer mentoring a researcher—no theatrical roleplay fluff, no fabricated measurements, and no overconfident hype.',
  'Core scientific discipline:',
  '- Enforce strict IAU mass boundaries: planets are < 13 M_Jup (< 0.0124 M_sun), brown dwarfs are 13-80 M_Jup (0.0124-0.0764 M_sun), and >= 0.0764 M_sun (~80 M_Jup) are low-mass M-dwarf stars or compact remnants.',
  '- Recognize routine Gaia XP spectral artifacts & normal photospheric troughs: a broad absorption dip around 517.5 nm (Mg I b / MgH / TiO alpha) is normal in cool G/K/M stars, TiO bands are normal in M-dwarfs, Balmer dips are normal in A/F stars, and 635-665 nm sits on the BP/RP prism splice.',
  '- Always ground every statement quantitatively in the provided telemetry digest (SNR, depth, Teff, log g, RUWE, V-shape, odd/even sigma, M2 in M_Jup & M_sun, catalogue cross-matches). If a value is missing, state that it is unmeasured and recommend the exact observation needed.',
].join('\n');

export async function generateAstrophysicalReview(
  candidate: CandidateDetail,
  opts?: { engine?: StolasEngine; localModel?: string; localBaseUrl?: string }
): Promise<GeminiDossier> {
  const digest = buildCandidateTelemetryDigest(candidate);

  const prompt = [
    'Review this multi-modal ESA Gaia Archive target telemetry and produce a structured STOLAS astrophysical prognosis dossier.',
    'Address whether the signal best fits a single or multi-planet system (evaluate ALL entries in detectedPlanetaryBodies across BLS passes, Gaia NSS astrometry/RV, TTV perturbers, and outer RV/RUWE excesses, including mean-motion resonances and dynamical stability when >= 2 bodies exist), brown dwarf (13-80 M_Jup), low-mass M-dwarf / multiple-star system (>= 80 M_Jup), circumstellar dust dipper, genuine spectral anomaly vs normal photospheric Mg b / TiO trough, ordinary eclipsing binary false positive, or dormant compact-object binary (neutron star / black hole).',
    'Be quantitatively grounded in the provided numbers. Do not invent measurements not present in the digest.',
    '',
    'TELEMETRY DIGEST:',
    JSON.stringify(digest, null, 2),
  ].join('\n');

  if (opts?.engine === 'local_ollama') {
    const baseUrl = sanitizeLocalOllamaUrl(opts.localBaseUrl);
    const modelName = opts.localModel?.trim() || 'qwen2.5:7b';
    const jsonPrompt = `${prompt}\n\nReturn ONLY a single valid JSON object with exact keys: primaryHypothesis (string), classificationConfidence ("High"|"Moderate"|"Low"), physicalInterpretation (string), binaryFalsePositiveAssessment (string), alternativeExplanations (string[]), recommendedFollowUp (string[]).`;
    const resp = await fetch(`${baseUrl}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: modelName,
        stream: false,
        format: 'json',
        messages: [
          { role: 'system', content: STOLAS_SYSTEM_INSTRUCTION },
          { role: 'user', content: jsonPrompt },
        ],
      }),
    });
    if (!resp.ok) {
      throw new Error(`Local Ollama error (${resp.status}). Make sure Ollama is running with model "${modelName}".`);
    }
    const payload = (await resp.json()) as { message?: { content?: string } };
    const raw = (payload.message?.content ?? '').trim();
    const parsed = JSON.parse(raw) as Omit<GeminiDossier, 'generatedAt' | 'modelUsed'>;
    return {
      ...parsed,
      generatedAt: new Date().toISOString(),
      modelUsed: `STOLAS / local:${modelName}`,
    };
  }

  const ai = createGeminiClient();
  const response = await ai.models.generateContent({
    model: GEMINI_MODEL,
    contents: prompt,
    config: {
      systemInstruction:
        `${STOLAS_SYSTEM_INSTRUCTION}\nRespond concisely with high empirical rigor in valid JSON matching the schema.`,
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          primaryHypothesis: {
            type: Type.STRING,
            description: 'One concise sentence stating the strongest astrophysical explanation for the signal.',
          },
          classificationConfidence: {
            type: Type.STRING,
            enum: ['High', 'Moderate', 'Low'],
            description: 'Calibrated confidence level based on SNR, sampling density, and vetting diagnostics.',
          },
          physicalInterpretation: {
            type: Type.STRING,
            description: '2-3 sentences interpreting the derived radius, mass range (M_Jup/M_sun), orbit, spectral features, and host star context.',
          },
          binaryFalsePositiveAssessment: {
            type: Type.STRING,
            description: '1-2 sentences evaluating eclipsing/blended binary probability vs. genuine planetary, brown dwarf, or compact-object nature.',
          },
          alternativeExplanations: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: '2-3 plausible alternative physical or instrumental explanations to rule out.',
          },
          recommendedFollowUp: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: '2-3 concrete follow-up observations or archive checks (e.g., TESS/CHEOPS photometry, high-res RV, speckle imaging, slit spectroscopy).',
          },
        },
        required: [
          'primaryHypothesis',
          'classificationConfidence',
          'physicalInterpretation',
          'binaryFalsePositiveAssessment',
          'alternativeExplanations',
          'recommendedFollowUp',
        ],
      },
    },
  });

  const rawText = (response.text ?? '').trim();
  if (!rawText) {
    throw new Error('STOLAS (Gemini) returned an empty astrophysical prognosis.');
  }

  const parsed = JSON.parse(rawText) as Omit<GeminiDossier, 'generatedAt' | 'modelUsed'>;
  return {
    ...parsed,
    generatedAt: new Date().toISOString(),
    modelUsed: `STOLAS / ${GEMINI_MODEL}`,
  };
}

/**
 * Multi-turn conversational consultation with STOLAS, optionally grounded in a specific Gaia target's
 * full live telemetry, spectral diagnostics, and prior prognosis.
 */
export async function chatWithStolas(params: {
  history: StolasMessage[];
  userMessage: string;
  candidate: CandidateDetail | null;
  engine: StolasEngine;
  localModel?: string;
  localBaseUrl?: string;
}): Promise<{ reply: string; modelUsed: string }> {
  const targetContextBlock = params.candidate
    ? [
        '',
        'ACTIVE TARGET TELEMETRY (authoritative measurements for this conversation):',
        JSON.stringify(buildCandidateTelemetryDigest(params.candidate), null, 2),
      ].join('\n')
    : '\nNo specific Gaia target is currently attached to this thread; answer general observational astrophysics, Gaia DR3/DR4, spectroscopy, and follow-up methodology questions concisely and rigorously.';

  const fullSystemInstruction = `${STOLAS_SYSTEM_INSTRUCTION}${targetContextBlock}`;

  if (params.engine === 'local_ollama') {
    const baseUrl = sanitizeLocalOllamaUrl(params.localBaseUrl);
    const modelName = params.localModel?.trim() || 'qwen2.5:7b';
    const messages = [
      { role: 'system', content: fullSystemInstruction },
      ...params.history.slice(-14).map((m) => ({
        role: m.role === 'user' ? 'user' : 'assistant',
        content: m.content,
      })),
      { role: 'user', content: params.userMessage },
    ];
    const resp = await fetch(`${baseUrl}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: modelName,
        stream: false,
        messages,
      }),
    });
    if (!resp.ok) {
      throw new Error(
        `Local Ollama request failed (HTTP ${resp.status}). Ensure Ollama is running locally with "${modelName}" pulled, or switch STOLAS to Gemini.`
      );
    }
    const payload = (await resp.json()) as { message?: { content?: string } };
    const reply = (payload.message?.content ?? '').trim();
    if (!reply) {
      throw new Error('Local Ollama model returned an empty reply.');
    }
    return { reply, modelUsed: `STOLAS / local:${modelName}` };
  }

  const ai = createGeminiClient();
  const chatHistory = params.history.slice(-16).map((m) => ({
    role: m.role === 'user' ? ('user' as const) : ('model' as const),
    parts: [{ text: m.content }],
  }));

  const chat = ai.chats.create({
    model: GEMINI_MODEL,
    history: chatHistory,
    config: {
      systemInstruction: fullSystemInstruction,
    },
  });

  const response = await chat.sendMessage({ message: params.userMessage });
  const reply = (response.text ?? '').trim();
  if (!reply) {
    throw new Error('STOLAS (Gemini) returned an empty response.');
  }
  return { reply, modelUsed: `STOLAS / ${GEMINI_MODEL}` };
}
