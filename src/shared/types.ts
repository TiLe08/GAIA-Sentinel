export type GaiaRelease = 'gaiadr3' | 'gaiadr4';

export type ScanCohort =
  | 'multi_sweep'
  | 'planetary_transit'
  | 'nss_orbits'
  | 'sky_cone'
  | 'spectral_survey'
  | 'custom_ids'
  | 'benchmark';

export type ScanStatus = 'idle' | 'running' | 'paused' | 'completed' | 'error';

export type AnomalyClass =
  | 'transit_planet'
  | 'rv_astrometric_planet'
  | 'brown_dwarf'
  | 'multiple_system'
  | 'dust_dipper'
  | 'spectral_anomaly'
  | 'compact_binary'
  | 'eclipsing_binary'
  | 'quiet_star';

export type NoveltyStatus = 'novel' | 'known_planet' | 'known_compact' | 'known_binary' | 'known_candidate';

export type TriageStatus = 'unreviewed' | 'watchlist' | 'dismissed';

export type ConfidenceTier = 'Confirmed' | 'Very High' | 'High' | 'Moderate' | 'Tentative' | 'Low';

export interface PhotometryPoint {
  time: number; // BJD - 2455197.5 (Gaia TBJD)
  band: 'G' | 'BP' | 'RP';
  mag: number;
  flux: number;
  fluxError: number;
  rejectedByPhotometry: boolean;
  rejectedByVariability: boolean;
}

export interface SpectrumPoint {
  wavelengthNm: number;
  flux: number;
  fluxError: number;
}

export interface NssOrbitData {
  nssSolutionType: string;
  periodDays: number | null;
  periodError: number | null;
  eccentricity: number | null;
  semiAmplitudeKmS: number | null;
  aThieleInnes: number | null;
  bThieleInnes: number | null;
  fThieleInnes: number | null;
  gThieleInnes: number | null;
  significance: number | null;
}

export interface GaiaTransitHint {
  transitPeriodDays: number | null;
  transitReferenceTime: number | null;
  transitDurationHours: number | null;
  transitDepthMmags: number | null;
  numInTransit: number | null;
}

export interface StellarCompanionComponent {
  sourceId: string;
  label: string;
  componentType: 'resolved_comoving' | 'unresolved_nss' | 'compact_remnant' | 'eclipsing_inner' | 'ruwe_unresolved';
  separationArcsec: number;
  projectedSepAu: number;
  photGMeanMag: number | null;
  bpRp: number | null;
  teffK: number | null;
  massSolar: number | null;
  pmDiffMasYr: number | null;
  parallaxDiffMas: number | null;
}

export interface MultipleSystemAnalysis {
  multiplicityOrder: number; // 1 = Single, 2 = Binary, 3 = Triple, ..., 8+ = Octuple+
  multiplicityLabel: string; // 'Single' | 'Binary' | 'Triple' | ... | 'Octuple+'
  resolvedCompanions: StellarCompanionComponent[];
  innerSubsystemsCount: number;
  maxSeparationAu: number;
  champagneAlert: boolean; // True when multiplicityOrder >= 8 (Octuple+ system!)
  summary: string;
}

export interface GaiaStarRecord {
  sourceId: string;
  release: GaiaRelease;
  ra: number;
  dec: number;
  parallaxMas: number | null;
  parallaxErrorMas?: number | null;
  pmRaMasYr?: number | null;
  pmDecMasYr?: number | null;
  pmRaErrorMasYr?: number | null;
  pmDecErrorMasYr?: number | null;
  distancePc: number | null;
  photGMeanMag: number | null;
  bpRp: number | null;
  ruwe: number | null;
  teffK: number | null;
  logg: number | null;
  feh: number | null;
  radiusSolar: number | null;
  massSolar: number | null;
  luminositySolar: number | null;
  radialVelocityKmS: number | null;
  radialVelocityErrorKmS: number | null;
  rvAmplitudeRobustKmS: number | null;
  hasEpochPhotometry: boolean;
  hasXpSampled: boolean;
  hasRvs: boolean;
  nssOrbit: NssOrbitData | null;
  /** All distinct Gaia NSS orbital solutions when a star has multiple orbits (e.g. Astrometric + SB1 or DR4 multiplicity) */
  nssOrbits?: NssOrbitData[];
  gaiaTransitHint: GaiaTransitHint | null;
  coMovingCompanions?: StellarCompanionComponent[];
  // Gaia DR4 dedicated catalog enrichments (nss_masses, nss_multiplicity, vari_compact_companion)
  dr4ExoplanetProba?: number | null;
  dr4LowMassProba?: number | null;
  dr4Mass1Solar?: number | null;
  dr4Mass2Solar?: number | null;
  dr4FluxRatio?: number | null;
  dr4MultiplicityPairs?: number | null;
  dr4RelatedSourceIds?: string[];
  dr4CompactMassRatio?: number | null;
  dr4CompactPeriodDays?: number | null;
  dr4VariableBestClass?: string | null;
  photometrySourceRelease?: GaiaRelease | null;
  epochPhotometry: PhotometryPoint[];
  xpSpectrum: SpectrumPoint[];
  rvsSpectrum: SpectrumPoint[];
  fetchedAt: string;
  dataSource: 'esa_live' | 'esa_cached';
}

export interface DetrendedPoint {
  time: number;
  rawFluxNorm: number;
  detrendedFlux: number;
  baselineFlux: number;
  phase: number;
  isOutlier: boolean;
  band: 'G' | 'BP' | 'RP';
}

export interface PeriodogramPeak {
  periodDays: number;
  power: number;
}

export interface BinaryVettingMetrics {
  vShapeRatio: number; // ~0 = box/U-shaped (planet), ~1 = V-shaped (grazing/EB)
  oddEvenDepthSigma: number; // > 3 suggests alternating primary/secondary eclipses
  secondaryEclipseSnr: number; // > 3.5 at phase 0.5 suggests luminous companion
  ruweElevated: boolean; // RUWE > 1.4 indicates astrometric wobble / binary
  opticalExcessDetected: boolean; // Brighter than single-star isochrone
  compactObjectCandidate: boolean; // Invisible companion M2 >= 1.4 M_sun with no optical excess
  compactObjectClass: 'none' | 'white_dwarf_or_ns' | 'neutron_star_candidate' | 'black_hole_candidate';
  verdict: 'planet_consistent' | 'ordinary_binary_rejected' | 'compact_binary_elevated' | 'inconclusive';
  notes: string[];
}

export type BodyDetectionMechanism =
  | 'transit_bls'
  | 'transit_bls_multipass'
  | 'gaia_transit_catalog'
  | 'rv_nss_orbit'
  | 'astrometric_nss'
  | 'multi_mechanism'
  | 'ttv_perturber'
  | 'rv_excess_outer'
  | 'astrometric_ruwe_outer'
  | 'dust_clump'
  | 'catalog_external';

export interface DetectedPlanetaryBody {
  /** Standard exoplanet/companion letter designation sorted innermost -> outermost ('b', 'c', 'd', ...) */
  designation: string;
  bodyType: 'planet' | 'brown_dwarf' | 'compact_remnant' | 'dust_clump';
  mechanism: BodyDetectionMechanism;
  /** Additional corroborating mechanisms if the same period was confirmed across channels (e.g. Transit + RV) */
  corroboratingMechanisms?: BodyDetectionMechanism[];
  /** BLS search pass number (1 = primary transit, 2..4 = iterative masked secondary transits) */
  blsPassIndex?: number | null;
  periodDays: number | null;
  epochBjd: number | null;
  eccentricity: number | null;
  semiMajorAxisAu: number | null;
  radiusEarth: number | null;
  radiusJupiter: number | null;
  massMinEarth: number | null;
  massMaxEarth: number | null;
  massSolar: number | null;
  massJupiter: number | null;
  /** Bulk density in g/cm^3 when BOTH transit radius and dynamical mass are measured */
  bulkDensityGCm3?: number | null;
  transitDepthPpm: number | null;
  transitDurationHours: number | null;
  snrOrSignificance: number;
  significanceUnit: 'SNR' | 'NSS_sig' | 'TTV_sigma' | 'RV_sigma' | 'RUWE' | 'Dip_score' | 'Catalog';
  equilibriumTempK: number | null;
  equilibriumTempC: number | null;
  insolationEarth: number | null;
  habitableZoneStatus: 'Hot Interior' | 'Habitable Zone' | 'Cold Exterior' | null;
  vettingStatus: 'planet_consistent' | 'tentative_perturber' | 'brown_dwarf' | 'compact_remnant' | 'dust_structure';
  /** Per-body cross-match against known NASA / TESS / Kepler planet periods */
  noveltyTag?: 'novel' | 'known_confirmed' | 'known_candidate';
  matchedCatalogName?: string | null;
  summary: string;
}

export interface TtvAnalysisResult {
  analyzed: boolean;
  transitEpochsMeasured: number;
  ttvRmsMinutes: number | null;
  maxOminusCMinutes: number | null;
  significanceSigma: number;
  perturberFlagged: boolean;
  epochResiduals?: Array<{ epochIndex: number; expectedTime: number; oMinusCMinutes: number }>;
  note: string;
}

export interface PhysicalEstimates {
  orbitalPeriodDays: number | null;
  transitDepthPpm: number | null;
  transitDurationHours: number | null;
  planetRadiusEarth: number | null;
  planetRadiusJupiter: number | null;
  massMinEarth: number | null;
  massMaxEarth: number | null;
  massMinJupiter: number | null;
  massMaxJupiter: number | null;
  semiMajorAxisAu: number | null;
  equilibriumTempK: number | null;
  equilibriumTempC?: number | null;
  insolationEarth?: number | null;
  habitableZoneStatus?: 'Hot Interior' | 'Habitable Zone' | 'Cold Exterior' | null;
  massFunctionSolar: number | null;
  companionMinMassSolar: number | null;
  method: 'transit_bls' | 'rv_nss_orbit' | 'astrometric_nss' | 'aperiodic_dip' | 'spectral' | 'none';
}

export interface SpectralAnalysisResult {
  pointsAnalyzed: number;
  continuumRms: number;
  maxDeviationSigma: number;
  emissionLinesDetected: Array<{ wavelengthNm: number; sigma: number; likelySpecies: string }>;
  absorptionAnomalies: Array<{ wavelengthNm: number; sigma: number; likelySpecies: string }>;
  infraredExcessIndex: number; // positive = dust / disk excess
  spectralAnomalyScore: number; // 0..100
  continuumModel: Array<{ wavelengthNm: number; modelFlux: number; residualSigma: number }>;
}

export interface DspAnalysisResult {
  detrendedPoints: DetrendedPoint[];
  periodogram: PeriodogramPeak[];
  blsPeriodDays: number | null;
  blsEpoch: number | null;
  blsDepthPpm: number | null;
  blsDurationHours: number | null;
  blsSnr: number;
  lombScarglePeriodDays: number | null;
  lombScarglePower: number;
  aperiodicDipScore: number; // 0..100 (dust clouds / dippers)
  aperiodicDipCount: number;
  deepestDipPercent: number;
  dipAsymmetryIndex: number; // > 0.35 indicates dust-cloud / comet-like asymmetric ingress/egress
  binaryVetting: BinaryVettingMetrics;
  spectralAnalysis: SpectralAnalysisResult;
  multipleSystem: MultipleSystemAnalysis;
  physicalEstimates: PhysicalEstimates;
  /** All distinct orbiting substellar/compact/dust bodies detected across all mechanisms (sorted innermost -> outermost as b, c, d...) */
  detectedBodies?: DetectedPlanetaryBody[];
  /** Transit Timing Variation (TTV) residual analysis on primary transiting planet for unseen perturbers */
  ttvAnalysis?: TtvAnalysisResult;
  dspAnomalyScore: number; // 0..100
  primaryClass: AnomalyClass;
  detectedCategories: AnomalyClass[];
  summaryHypothesis: string;
  featureVector: number[]; // 36-dim normalized vector for MLP (backward-compatible with 32-dim models)
}

export interface ExternalCatalogHit {
  catalog:
    | 'NASA Confirmed'
    | 'Gaia DR4 BH'
    | 'Gaia DR4 Compact'
    | 'Gaia DR4 Planet'
    | 'Gaia DR4 NSS'
    | 'Gaia DR3 NSS'
    | 'Gaia Transit'
    | 'TESS TOI'
    | 'Kepler KOI'
    | 'SIMBAD';
  identifier: string;
  objectType: string;
  category:
    | 'planet_confirmed'
    | 'planet_candidate'
    | 'brown_dwarf'
    | 'binary_multiple'
    | 'compact_remnant'
    | 'variable_star'
    | 'spectral_peculiar'
    | 'stellar';
  disposition?: string | null;
  details?: string | null;
  separationArcsec?: number | null;
}

export interface KnownCatalogPlanet {
  name: string;
  catalog: 'NASA Confirmed' | 'TESS TOI' | 'Kepler KOI';
  disposition: 'CONFIRMED' | 'CANDIDATE';
  discoveryMethod: string | null;
  discoveryYear: number | null;
  orbitalPeriodDays: number | null;
  radiusEarth: number | null;
  massEarth: number | null;
  equilibriumTempK: number | null;
}

export interface NasaExoplanetMatch {
  matched: boolean;
  matchMethod: 'gaia_id' | 'cone_search' | 'none';
  planetName: string | null;
  hostName: string | null;
  discoveryMethod: string | null;
  discoveryYear: number | null;
  orbitalPeriodDays: number | null;
  planetRadiusEarth: number | null;
  planetMassEarth: number | null;
  equilibriumTempK: number | null;
  separationArcsec: number | null;
  /** Full list of ALL confirmed planets / TOIs / KOIs known to orbit this host star */
  planets?: KnownCatalogPlanet[];
  catalogHits?: ExternalCatalogHit[];
  /** Known cross-catalogue designations for the host star (HD, HIP, HR, Bayer/Flamsteed, GJ, TYC, TIC, 2MASS, etc.) */
  designations?: string[];
  /** Schema marker indicating Gaia DR4 BH/Compact/Exoplanet + SIMBAD designation cross-match has been executed */
  gaiaDr4Checked?: boolean;
  checkedAt: string;
}

export interface GeminiDossier {
  primaryHypothesis: string;
  classificationConfidence: 'High' | 'Moderate' | 'Low';
  physicalInterpretation: string;
  binaryFalsePositiveAssessment: string;
  alternativeExplanations: string[];
  recommendedFollowUp: string[];
  generatedAt: string;
  modelUsed: string;
}

export interface CandidateSummary {
  id: number;
  sourceId: string;
  jobId: string;
  release: GaiaRelease;
  primaryClass: AnomalyClass;
  detectedCategories: AnomalyClass[];
  multiplicityOrder: number;
  multiplicityLabel: string;
  /** Number of distinct orbiting planetary/substellar bodies detected around this host star */
  planetCount?: number;
  /** Primary discovery / detection method used by our pipeline (e.g. transit_bls, rv_nss_orbit, astrometric_nss) */
  detectionMethod?: string;
  /** All distinct detection methods active across detected bodies */
  detectionMethods?: string[];
  /** Official Gaia DR3/DR4 catalog flags present on the host star (e.g. 'Gaia DR4 NSS (SB1)') */
  gaiaFlags?: string[];
  noveltyStatus: NoveltyStatus;
  triageStatus: TriageStatus;
  dspScore: number;
  mlScore: number | null;
  combinedScore: number;
  confidencePercent: number;
  confidenceTier: ConfidenceTier;
  confidenceBasis: string;
  blsSnr: number;
  orbitalPeriodDays: number | null;
  transitDepthPpm: number | null;
  planetRadiusEarth: number | null;
  companionMinMassSolar: number | null;
  photGMeanMag: number | null;
  teffK: number | null;
  spectralType?: string | null;
  distancePc: number | null;
  distanceLy: number | null;
  ra: number;
  dec: number;
  summaryHypothesis: string;
  nasaPlanetName: string | null;
  nasaDiscoveryMethod: string | null;
  catalogHits?: ExternalCatalogHit[];
  designations?: string[];
  detectionCount?: number;
  detectedJobIds?: string[];
  hasGeminiReview: boolean;
  userNotes: string;
  createdAt: string;
  updatedAt: string;
}

export interface CandidateDetail extends CandidateSummary {
  star: GaiaStarRecord;
  dsp: DspAnalysisResult;
  nasaMatch: NasaExoplanetMatch;
  geminiDossier: GeminiDossier | null;
}

export interface ScanConfig {
  name: string;
  release: GaiaRelease;
  cohort: ScanCohort;
  batchSize: number;
  maxStars: number;
  raDeg: number;
  decDeg: number;
  radiusDeg: number;
  minMag: number;
  maxMag: number;
  customSourceIds: string[];
  detrendSigma: number;
  detrendWindow: number;
  blsMinPeriodDays: number;
  blsMaxPeriodDays: number;
  channels: {
    photometry: boolean;
    rvAndOrbits: boolean;
    spectra: boolean;
    compactBinaries: boolean;
    multipleSystems: boolean;
  };
  autoGeminiTopScore: boolean;
  storeOnlyInteresting?: boolean;
  continueFromLastCursor?: boolean;
  startSourceId?: string;
}

export interface DatabaseDiskStats {
  dbSizeBytes: number;
  walSizeBytes: number;
  totalSizeBytes: number;
  cachedStarsCount: number;
  unreferencedCachedStars: number;
  quietCandidateCount: number;
  mlSampleCount: number;
  mlModelCount: number;
  nasaCacheCount: number;
}

export interface MlPoolSummary {
  total: number;
  positives: number;
  negatives: number;
  manualLabels: number;
  bySubCategory: Record<string, number>;
}

export interface MlSeedProgress {
  active: boolean;
  stopRequested: boolean;
  phase: string;
  detail: string;
  targetCount: number;
  wave: number;
  totalAdded: number;
  positiveAdded: number;
  negativeAdded: number;
  skippedNoLightCurve: number;
  completedShards: number;
  totalShards: number;
  matchedStars: number;
  processedStars: number;
  totalTasks: number;
  startedAtMs: number;
  elapsedSec: number;
  lastError: string | null;
  lastSummary: {
    addedCount: number;
    positiveCount: number;
    negativeCount: number;
    withLightCurveCount: number;
    skippedNoLightCurveCount: number;
    clearedCount: number;
    stoppedEarly: boolean;
    breakdown: {
      confirmedPlanets: number;
      multiPlanetHosts?: number;
      compactBinaries: number;
      eclipsingBinaries: number;
      variableDecoys: number;
      ordinaryBinaries: number;
      quietControls: number;
    };
  } | null;
}

export interface MlTrainProgress {
  active: boolean;
  stopRequested: boolean;
  phase: string;
  detail: string;
  currentRound: number;
  totalRounds: number;
  currentFold: number;
  totalFolds: number;
  currentEpoch: number;
  maxEpochs: number;
  sampleCount: number;
  bestAccuracy: number | null;
  bestRocAuc: number | null;
  bestF1: number | null;
  bestRound: number | null;
  startedAtMs: number;
  elapsedSec: number;
  lastError: string | null;
  lastModel: MlModelRecord | null;
  lastRescoredCount: number;
}

export interface ScanJobRecord {
  id: string;
  config: ScanConfig;
  status: ScanStatus;
  lastSourceId: string;
  batchIndex: number;
  processedCount: number;
  anomaliesFound: number;
  knownMatches: number;
  failedCount: number;
  lastError: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface ScanStreamEvent {
  type: 'status' | 'batch_start' | 'star_processed' | 'checkpoint_saved' | 'error' | 'completed';
  jobId: string;
  timestamp: string;
  message: string;
  sourceId?: string;
  batchIndex?: number;
  processedCount?: number;
  anomaliesFound?: number;
  knownMatches?: number;
  lastSourceId?: string;
  candidateClass?: AnomalyClass;
  detectedCategories?: AnomalyClass[];
  multiplicityOrder?: number;
  combinedScore?: number;
}

export interface MlTrainingSampleRecord {
  id: number;
  sourceId: string;
  label: 'planet_or_exotic' | 'false_positive_or_quiet';
  subCategory: string;
  provenance: string;
  features: number[];
  createdAt: string;
}

export interface MlModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc?: number;
  cvFolds?: number;
  ensembleSize?: number;
  dropoutRate?: number;
  decisionThreshold?: number;
  trainingMode?: 'fresh' | 'continued';
  parentModelName?: string | null;
  generation?: number;
  trainingRounds?: number;
  bestRound?: number;
  evaluationMethod?: string;
  truePositives: number;
  falsePositives: number;
  trueNegatives: number;
  falseNegatives: number;
  lossHistory: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
  featureImportance: Array<{ name: string; weight: number }>;
}

export interface MlModelRecord {
  id: number;
  name: string;
  architecture: string;
  sampleCount: number;
  epochs: number;
  learningRate: number;
  metrics: MlModelMetrics;
  active: boolean;
  createdAt: string;
}

export interface BenchmarkTargetResult {
  sourceId: string;
  labelName: string;
  expectedCategory: 'known_transiting_planet' | 'known_rv_or_nss_orbit' | 'known_compact_binary' | 'ordinary_eclipsing_binary';
  publishedPeriodDays: number | null;
  publishedRadiusEarth: number | null;
  publishedCompanionMassSolar: number | null;
  recoveredClass: AnomalyClass;
  recoveredPeriodDays: number | null;
  recoveredRadiusEarth: number | null;
  recoveredCompanionMassSolar: number | null;
  periodErrorPercent: number | null;
  nasaMatched: boolean;
  nasaPlanetName: string | null;
  dspScore: number;
  mlScore: number | null;
  passed: boolean;
  diagnosticNote: string;
  candidateId: number | null;
}

export interface BenchmarkRunRecord {
  id: string;
  createdAt: string;
  totalTargets: number;
  passedCount: number;
  recoveryRatePercent: number;
  results: BenchmarkTargetResult[];
}

export type StolasEngine = 'gemini' | 'local_ollama';

export interface StolasMessage {
  id: number;
  threadId: string;
  role: 'user' | 'assistant';
  content: string;
  modelUsed: string | null;
  createdAt: string;
}

export interface StolasThreadSummary {
  id: string;
  title: string;
  candidateId: number | null;
  sourceId: string | null;
  engine: StolasEngine;
  messageCount: number;
  lastMessagePreview: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface StolasThreadDetail extends StolasThreadSummary {
  messages: StolasMessage[];
}

export interface LocalOllamaStatus {
  reachable: boolean;
  baseUrl: string;
  models: string[];
  recommendedModel: string | null;
  error?: string | null;
}

export interface ObservatoryCrossCheckResult {
  checkedAt: string;
  tessSectors: {
    checked: boolean;
    sectors: Array<{
      sector: number;
      camera: number;
      ccd: number;
      sectorName: string;
    }>;
    error?: string;
  };
  tic: {
    checked: boolean;
    matched: boolean;
    ticId?: string | null;
    separationArcsec?: number;
    tmag?: number | null;
    vmag?: number | null;
    bmag?: number | null;
    jmag?: number | null;
    hmag?: number | null;
    kmag?: number | null;
    teffK?: number | null;
    logg?: number | null;
    radiusSolar?: number | null;
    massSolar?: number | null;
    luminosityClass?: string | null;
    contaminationRatio?: number | null;
    kicId?: string | null;
    twomassId?: string | null;
    error?: string;
  };
  allWise: {
    checked: boolean;
    matched: boolean;
    designation?: string | null;
    separationArcsec?: number;
    w1?: number | null;
    w2?: number | null;
    w3?: number | null;
    w4?: number | null;
    w1Snr?: number | null;
    w2Snr?: number | null;
    w3Snr?: number | null;
    w4Snr?: number | null;
    phQual?: string | null;
    ccFlags?: string | null;
    w3Reliable?: boolean;
    w4Reliable?: boolean;
    w4UpperLimit?: boolean;
    w1MinusW2?: number | null;
    w1MinusW3?: number | null;
    w1MinusW4?: number | null;
    error?: string;
  };
  nasaMissions: {
    checked: boolean;
    records: Array<{
      mission: 'TESS TOI' | 'Kepler KOI' | 'K2';
      identifier: string;
      disposition: string;
      periodDays: number | null;
      radiusEarth: number | null;
      separationArcsec: number;
    }>;
  };
  multiWavelength: {
    checked: boolean;
    simbadMainId: string | null;
    literatureRefs: number;
    simbadRadialVelocityKmS: number | null;
    xrayCounterparts: string[];
    uvCounterparts: string[];
    spectroscopicSurveys: string[];
    radioCounterparts: string[];
  };
  findings: string[];
  links: {
    mastPortal: string;
    exofopTess: string;
    irsaFinder: string;
  };
}

