import { GoogleGenAI, Type } from '@google/genai';
import type { CandidateDetail, GeminiDossier } from '../shared/types.ts';

const GEMINI_MODEL = 'gemini-4-hydrogen';

function createGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Set your API key in Settings > Secrets to enable Gemini astrophysical review.'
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

export async function generateAstrophysicalReview(candidate: CandidateDetail): Promise<GeminiDossier> {
  const ai = createGeminiClient();

  const digest = {
    sourceId: `Gaia ${candidate.release.toUpperCase()} ${candidate.sourceId}`,
    coordinatesDeg: { ra: candidate.star.ra, dec: candidate.star.dec },
    stellarHost: {
      photGMeanMag: candidate.star.photGMeanMag,
      bpRpColor: candidate.star.bpRp,
      distancePc: candidate.star.distancePc,
      teffK: candidate.star.teffK,
      logg: candidate.star.logg,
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
    binaryVetting: candidate.dsp.binaryVetting,
    spectralSummary: {
      pointsAnalyzed: candidate.dsp.spectralAnalysis.pointsAnalyzed,
      maxDeviationSigma: candidate.dsp.spectralAnalysis.maxDeviationSigma,
      infraredExcessIndex: candidate.dsp.spectralAnalysis.infraredExcessIndex,
      emissionLines: candidate.dsp.spectralAnalysis.emissionLinesDetected,
      absorptionAnomalies: candidate.dsp.spectralAnalysis.absorptionAnomalies,
    },
    physicalEstimates: candidate.dsp.physicalEstimates,
    multipleSystem: candidate.dsp.multipleSystem,
    pipelineScores: {
      primaryClass: candidate.primaryClass,
      detectedCategories: candidate.detectedCategories,
      multiplicityOrder: candidate.multiplicityOrder,
      multiplicityLabel: candidate.multiplicityLabel,
      dspScore: candidate.dspScore,
      mlNeuralProbability: candidate.mlScore,
      combinedScore: candidate.combinedScore,
    },
    nasaExoplanetCrossMatch: candidate.nasaMatch,
  };

  const prompt = [
    'Review this multi-modal ESA Gaia Archive target telemetry and synthesize an objective astrophysics triage dossier.',
    'Address whether the signal best fits a transiting exoplanet, non-transiting RV/astrometric companion, hierarchical multiple-star system (triple up to octuple+), circumstellar dust dipper, spectral anomaly, ordinary eclipsing binary false positive, or dormant compact-object binary (neutron star / black hole).',
    'Be quantitatively grounded in the provided numbers (SNR, depth, radius, mass function, RUWE, V-shape ratio, odd/even sigma, secondary eclipse SNR, co-moving multiplicity, NASA cross-match). Do not invent measurements not present in the digest.',
    '',
    'TELEMETRY DIGEST:',
    JSON.stringify(digest, null, 2),
  ].join('\n');

  const response = await ai.models.generateContent({
    model: GEMINI_MODEL,
    contents: prompt,
    config: {
      systemInstruction:
        'You are a senior observational astrophysicist specializing in ESA Gaia photometry, astrometric/spectroscopic binaries, exoplanet false-positive vetting, and compact remnants. Respond concisely with high empirical rigor in valid JSON matching the schema.',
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
            description: '2-3 sentences interpreting the derived radius, mass range, orbit, spectral features, and host star context.',
          },
          binaryFalsePositiveAssessment: {
            type: Type.STRING,
            description: '1-2 sentences evaluating eclipsing/blended binary probability vs. genuine planetary or compact-object nature.',
          },
          alternativeExplanations: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: '2-3 plausible alternative physical or instrumental explanations to rule out.',
          },
          recommendedFollowUp: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: '2-3 concrete follow-up observations or archive checks (e.g., TESS/CHEOPS photometry, high-res RV, Gaia XP continuum, archival X-ray/radio).',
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
    throw new Error('Gemini returned an empty astrophysical review response.');
  }

  const parsed = JSON.parse(rawText) as Omit<GeminiDossier, 'generatedAt' | 'modelUsed'>;
  return {
    ...parsed,
    generatedAt: new Date().toISOString(),
    modelUsed: GEMINI_MODEL,
  };
}
