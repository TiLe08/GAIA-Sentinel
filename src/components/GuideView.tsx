import React, { useState } from 'react';
import {
  Terminal,
  RefreshCw,
  Compass,
  Orbit,
  FileText,
  Sparkles,
  ArrowRight,
  Database,
  KeyRound,
  Check,
  Copy,
  ShieldCheck,
  Cpu,
  Download,
  ExternalLink,
} from 'lucide-react';
import { api } from '../lib/api.ts';
import type { LocalOllamaStatus } from '../shared/types.ts';
import { SettingTip } from './InfoTooltip.tsx';

interface GuideViewProps {
  geminiConfigured: boolean;
  databasePath?: string;
  onNavigateScanner: () => void;
  onNavigateDiscoveries: () => void;
  onNavigateCalibration: () => void;
}

const LOCAL_QWEN_PRESETS = [
  {
    tag: 'qwen2.5:3b-instruct-q4_K_M',
    label: 'Qwen 2.5 3B Instruct (Q4 · ~2.0 GB)',
    note: 'Ultra-lightweight; fits easily on any laptop, higher risk of astrophysics oversimplification.',
  },
  {
    tag: 'qwen2.5:7b-instruct-q4_K_M',
    label: 'Qwen 2.5 7B Instruct (Q4 · ~4.7 GB)',
    note: 'Fits cleanly in 6–8 GB RTX 3060/3070 VRAM (Acer Nitro AN517-41). Fast local testing.',
  },
  {
    tag: 'qwen2.5:14b-instruct-q4_K_M',
    label: 'Qwen 2.5 14B Instruct (Q4 · ~9.0 GB)',
    note: 'Stronger reasoning; splits across VRAM + system RAM on 6–8 GB GPUs (slower, ~5–12 tok/s).',
  },
];

export const GuideView: React.FC<GuideViewProps> = ({
  geminiConfigured,
  databasePath,
  onNavigateScanner,
  onNavigateDiscoveries,
  onNavigateCalibration,
}) => {
  const [copiedEnv, setCopiedEnv] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<LocalOllamaStatus | null>(null);
  const [checkingOllama, setCheckingOllama] = useState(false);
  const [selectedQwenTag, setSelectedQwenTag] = useState(LOCAL_QWEN_PRESETS[1].tag);
  const [pulling, setPulling] = useState(false);
  const [pullStatus, setPullStatus] = useState<string | null>(null);
  const [pullPercent, setPullPercent] = useState<number | null>(null);
  const [pullError, setPullError] = useState<string | null>(null);

  const handleCopyEnvTemplate = async () => {
    try {
      await navigator.clipboard.writeText('GEMINI_API_KEY=paste_your_key_here\nPORT=3000\n');
      setCopiedEnv(true);
      setTimeout(() => setCopiedEnv(false), 3000);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleCheckOllama = async () => {
    setCheckingOllama(true);
    setPullError(null);
    try {
      const st = await api.getStolasLocalStatus();
      setOllamaStatus(st);
    } catch (err) {
      setPullError(err instanceof Error ? err.message : 'Unable to probe local Ollama.');
    } finally {
      setCheckingOllama(false);
    }
  };

  const handleManualPullQwen = async () => {
    setPulling(true);
    setPullError(null);
    setPullStatus(`Requesting ${selectedQwenTag} from local Ollama daemon...`);
    setPullPercent(null);
    try {
      await api.pullLocalOllamaModel(selectedQwenTag, (ev) => {
        setPullStatus(ev.status);
        if (ev.total && ev.total > 0 && ev.completed !== undefined) {
          setPullPercent(Math.min(100, Math.round((ev.completed / ev.total) * 100)));
        }
      });
      setPullStatus(`Installed ${selectedQwenTag} locally. You can now select Local Ollama in the STOLAS tab.`);
      setPullPercent(100);
      await handleCheckOllama();
    } catch (err) {
      setPullError(err instanceof Error ? err.message : 'Manual model download failed');
      setPullStatus(null);
    } finally {
      setPulling(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <h2 className="font-display text-xl font-bold text-slate-100">
              Gaia Sentinel — Configuration, API Setup &amp; Field Guide
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
              Configure your optional Gemini API key securely on the server, run local Windows sweeps against the live
              ESA Gaia DR4 &amp; DR3 archives, pull GitHub updates without wiping SQLite checkpoints, and export 3D
              astrophysical dossiers.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={onNavigateCalibration}
              className="inline-flex items-center gap-1.5 border border-emerald-500/60 bg-emerald-500/10 px-3.5 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
            >
              <span>Run Benchmark First</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={onNavigateScanner}
              className="inline-flex items-center gap-1.5 bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-500"
            >
              <span>Launch DR4 Sweep</span>
            </button>
          </div>
        </div>
      </section>

      {/* Prominent API Key & Observatory Configuration Card (Read-Only Status + Secure Setup Instructions) */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] pb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-amber-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              API Key &amp; Observatory Configuration
            </h3>
          </div>
          <div className="flex items-center gap-2 font-mono text-xs">
            <ShieldCheck className={`h-4 w-4 ${geminiConfigured ? 'text-emerald-400' : 'text-amber-400'}`} />
            <span className={geminiConfigured ? 'font-semibold text-emerald-400' : 'font-semibold text-amber-400'}>
              {geminiConfigured
                ? 'Gemini AI Key: Configured & Ready'
                : 'Gemini AI Key: Not Configured (Optional)'}
            </span>
          </div>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-300">
          All core scanning, Gaia DR4/DR3 queries, DSP transit/orbit detection, 3D orbital simulations, and WebGPU
          neural-net training work <strong>100% free with no API key required</strong>. A Gemini API key is only needed
          if you click <strong>Ask STOLAS for Prognosis</strong> or open a conversation in the <strong>STOLAS</strong>{' '}
          tab using Gemini. For security, API keys are read exclusively by the local Node.js server from environment
          secrets—never stored in browser local storage.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Option A: Local Windows / Mac / Linux .env */}
          <div className="border border-[#1C2633] bg-[#070B10] p-4">
            <div className="flex items-center justify-between">
              <p className="font-mono text-xs font-semibold text-emerald-400">
                LOCAL WINDOWS / DESKTOP SETUP (.env)
              </p>
              <button
                type="button"
                onClick={() => void handleCopyEnvTemplate()}
                className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 font-mono text-[10px] text-slate-200 hover:border-emerald-500/60"
              >
                {copiedEnv ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                <span>{copiedEnv ? 'Copied' : 'Copy .env Template'}</span>
              </button>
            </div>
            <ol className="mt-2.5 list-decimal space-y-1.5 pl-4 text-xs text-slate-300">
              <li>
                Open your Gaia Sentinel folder (the same folder as{' '}
                <code className="font-mono text-slate-100">start-windows.bat</code>).
              </li>
              <li>
                Create or open the file named <code className="font-mono text-emerald-300">.env</code> in Notepad and
                paste:
              </li>
            </ol>
            <div className="mt-2 border border-[#1C2633] bg-[#05070A] p-2.5 font-mono text-[11px] text-slate-200">
              <div>GEMINI_API_KEY=paste_your_key_here</div>
              <div className="text-slate-500">PORT=3000</div>
            </div>
            <p className="mt-2 text-[11px] text-slate-400">
              Save the file and restart <code className="font-mono text-slate-200">start-windows.bat</code>. Your{' '}
              <code className="font-mono text-slate-200">.env</code> file is preserved automatically on GitHub updates.
            </p>
          </div>

          {/* Option B: AI Studio Secrets */}
          <div className="border border-[#1C2633] bg-[#070B10] p-4">
            <p className="font-mono text-xs font-semibold text-amber-400">
              GOOGLE AI STUDIO PREVIEW SETUP (SECRETS)
            </p>
            <ol className="mt-2.5 list-decimal space-y-1.5 pl-4 text-xs text-slate-300">
              <li>
                In the AI Studio workspace bar at the top of the window, open <strong>Settings → Secrets</strong>.
              </li>
              <li>
                Add or update the secret named <code className="font-mono text-amber-300">GEMINI_API_KEY</code> with
                your key from Google AI Studio.
              </li>
              <li>
                Reload the preview — the status indicator above will switch to{' '}
                <span className="font-mono text-emerald-400">Configured &amp; Ready</span> immediately.
              </li>
            </ol>
            <div className="mt-3 border-t border-[#1C2633] pt-2.5 font-mono text-[11px] text-slate-400">
              <div>
                Active SQLite DB:{' '}
                <span className="text-slate-200">{databasePath ?? 'data/gaia-sentinel.db'}</span>
              </div>
              <div className="mt-1">
                Default Archive: <span className="text-emerald-400">ESA Gaia DR4 (5.5-year baseline, Live)</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Strictly Manual / Opt-In Local Qwen (Ollama) Setup — Zero Auto-Downloads */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] pb-3">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              Optional Local STOLAS Backend (Manual Qwen / Ollama Install)
            </h3>
          </div>
          <span className="font-mono text-[11px] text-emerald-400">
            Zero automatic downloads · 100% opt-in
          </span>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-300">
          Gaia Sentinel <strong>never</strong> downloads multi-GB model weights or installs background LLM daemons
          automatically. STOLAS defaults to Gemini for higher scientific reliability. If you are running Gaia Sentinel
          locally on your PC and explicitly want to experiment with a local Qwen model offline, use the manual controls
          below.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Step 1: Install & Detect Local Ollama */}
          <div className="border border-[#1C2633] bg-[#070B10] p-4">
            <p className="font-mono text-xs font-semibold text-slate-200">
              STEP 1 · INSTALL &amp; DETECT OLLAMA (LOCALHOST ONLY)
            </p>
            <p className="mt-1.5 text-xs text-slate-400">
              Ollama handles GPU offloading (CUDA/ROCm) and automatic RAM/SSD streaming when VRAM is tight. Install it
              manually on your machine, then probe <code className="font-mono text-slate-200">127.0.0.1:11434</code>:
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <a
                href="https://ollama.com/download"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500/60"
              >
                <ExternalLink className="h-3.5 w-3.5 text-cyan-400" />
                <span>Download Ollama Installer</span>
              </a>
              <SettingTip
                title="Probe Local Ollama Server"
                tip="Pings http://127.0.0.1:11434 on your machine to see if Ollama is running and lists any models already installed locally."
              >
                <button
                  type="button"
                  onClick={() => void handleCheckOllama()}
                  disabled={checkingOllama}
                  className="inline-flex items-center gap-1.5 border border-emerald-500/50 bg-emerald-500/10 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${checkingOllama ? 'animate-spin' : ''}`} />
                  <span>{checkingOllama ? 'Checking...' : 'Check Local Ollama Status'}</span>
                </button>
              </SettingTip>
            </div>

            {ollamaStatus && (
              <div className="mt-3 border border-[#1C2633] bg-[#05070A] p-2.5 font-mono text-[11px]">
                <div className={ollamaStatus.reachable ? 'text-emerald-400' : 'text-amber-400'}>
                  {ollamaStatus.reachable
                    ? `Connected to ${ollamaStatus.baseUrl} (${ollamaStatus.models.length} local model${ollamaStatus.models.length === 1 ? '' : 's'} installed)`
                    : ollamaStatus.error ?? 'Local Ollama daemon not reachable'}
                </div>
                {ollamaStatus.models.length > 0 && (
                  <div className="mt-1.5 text-slate-400">
                    Installed: <span className="text-slate-200">{ollamaStatus.models.join(', ')}</span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Step 2: Explicit Manual Qwen Model Download */}
          <div className="border border-[#1C2633] bg-[#070B10] p-4">
            <p className="font-mono text-xs font-semibold text-slate-200">
              STEP 2 · MANUALLY DOWNLOAD A QWEN MODEL (ONLY ON CLICK)
            </p>
            <div className="mt-2.5 space-y-2">
              <SettingTip
                block
                title="Quantized Local Qwen Model Size"
                tip="Choose a model size that fits your GPU VRAM: 3B (~2 GB) is fastest, 7B (~4.7 GB) balances speed and quality on 6–8 GB GPUs, and 14B (~9 GB) gives stronger astrophysics reasoning."
              >
                <select
                  value={selectedQwenTag}
                  onChange={(e) => setSelectedQwenTag(e.target.value)}
                  disabled={pulling}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
                >
                  {LOCAL_QWEN_PRESETS.map((p) => (
                    <option key={p.tag} value={p.tag}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </SettingTip>
              <p className="text-[11px] text-slate-400">
                {LOCAL_QWEN_PRESETS.find((p) => p.tag === selectedQwenTag)?.note}
              </p>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <SettingTip
                  title="Manual Local Download Only"
                  tip="Instructs your local Ollama daemon to download the selected Qwen weights to your own computer. Never runs automatically."
                >
                  <button
                    type="button"
                    onClick={() => void handleManualPullQwen()}
                    disabled={pulling}
                    className="inline-flex items-center gap-1.5 bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-500 disabled:opacity-50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>{pulling ? 'Downloading via Local Ollama...' : 'Download & Install Selected Qwen'}</span>
                  </button>
                </SettingTip>
              </div>

              {pullStatus && (
                <div className="mt-2 border border-cyan-500/40 bg-[#05070A] p-2.5 font-mono text-[11px] text-cyan-300">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate">{pullStatus}</span>
                    {pullPercent !== null && <span className="tabular-nums">{pullPercent}%</span>}
                  </div>
                  {pullPercent !== null && (
                    <div className="mt-1.5 h-1.5 w-full bg-[#141D28]">
                      <div className="h-full bg-cyan-500 transition-all" style={{ width: `${pullPercent}%` }} />
                    </div>
                  )}
                </div>
              )}

              {pullError && (
                <div className="mt-2 border border-rose-500/40 bg-rose-950/30 p-2.5 text-[11px] text-rose-300">
                  {pullError}
                </div>
              )}

              <p className="pt-1 font-mono text-[10px] text-slate-500">
                Terminal equivalent: <span className="text-slate-300">ollama pull {selectedQwenTag}</span>
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Two-Column Core Guide Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* 1. Windows Setup & Startup */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1C2633] pb-2.5">
            <Terminal className="h-4 w-4 text-emerald-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              1. Local Windows Setup (Node 22–26 Ready)
            </h3>
          </div>
          <div className="space-y-3 text-xs leading-relaxed text-slate-300">
            <p>
              Gaia Sentinel uses Node.js&apos;s built-in <code className="font-mono text-emerald-300">node:sqlite</code> engine,
              meaning <strong>zero C++ compilers or Visual Studio Build Tools</strong> are needed on Windows—even on
              brand-new Node v26 installs.
            </p>
            <div className="border border-[#1C2633] bg-[#05070A] p-3 font-mono text-[11px] text-slate-200">
              <p className="text-slate-500"># Option A (Recommended): Double-click launcher</p>
              <p className="text-emerald-400">start-windows.bat</p>
              <p className="mt-2 text-slate-500"># Option B: Command Prompt / PowerShell</p>
              <p>npm install</p>
              <p>npm run dev</p>
            </div>
            <p className="text-slate-400">
              Your local database, checkpoints, cached light curves, and discoveries are stored portably inside{' '}
              <code className="font-mono text-slate-200">.\data\gaia-sentinel.db</code>.
            </p>
          </div>
        </section>

        {/* 2. GitHub Auto-Updater */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1C2633] pb-2.5">
            <RefreshCw className="h-4 w-4 text-amber-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              2. Updating from GitHub Without Re-Downloading
            </h3>
          </div>
          <div className="space-y-3 text-xs leading-relaxed text-slate-300">
            <p>
              Run <code className="font-mono text-amber-300">update-windows.bat</code> (or{' '}
              <code className="font-mono text-amber-300">./update.sh</code> on macOS/Linux) anytime you want the latest code.
              It automatically detects how you installed the folder:
            </p>
            <ul className="list-disc space-y-1.5 pl-4 text-slate-300">
              <li>
                <strong>Git Clone</strong> (<code className="font-mono">.git</code> present): Executes{' '}
                <code className="font-mono text-slate-200">git pull --ff-only</code> and refreshes packages via{' '}
                <code className="font-mono text-slate-200">npm install</code>.
              </li>
              <li>
                <strong>GitHub ZIP Download</strong> (no <code className="font-mono">.git</code> folder): Prompts once
                for your <code className="font-mono text-slate-200">owner/repo</code> slug (saved to{' '}
                <code className="font-mono">.gaia-repo</code>), downloads the latest <code className="font-mono">main</code>{' '}
                snapshot via PowerShell, updates source files, and runs <code className="font-mono">npm install</code>.
              </li>
            </ul>
            <p className="text-emerald-300">
              Guaranteed safe: <code className="font-mono">.\data\</code> (SQLite checkpoints) and{' '}
              <code className="font-mono">.\.env</code> are strictly preserved on every update.
            </p>
          </div>
        </section>

        {/* 3. Simultaneous Multi-Target Sweeps & Gaia DR4 */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1C2633] pb-2.5">
            <Compass className="h-4 w-4 text-emerald-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              3. Live Gaia DR4 Sweeps &amp; Discovery Certainty
            </h3>
          </div>
          <div className="space-y-2.5 text-xs leading-relaxed text-slate-300">
            <p>
              Gaia Sentinel now defaults to <strong>ESA Gaia DR4</strong> (66-month baseline via ARI Heidelberg &amp; ESA
              TAP) with full DR3 compatibility, joining DR4&apos;s new exoplanet mass, multiplicity, and compact-companion
              catalogs alongside calibrated 0–100% Discovery Certainty:
            </p>
            <dl className="divide-y divide-[#161E29] text-xs">
              <div className="py-1.5">
                <dt className="font-semibold text-emerald-400">Transiting &amp; DR4 Astrometric Exoplanets</dt>
                <dd className="text-slate-400">
                  Sliding-median detrending + BLS periodograms, DR4 <code className="font-mono">nss_masses</code>{' '}
                  exoplanet probabilities (<code className="font-mono">m1/m2</code>), habitability insolation, and NASA{' '}
                  <code className="font-mono">pscomppars</code> cross-matching.
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Multiple-Star Systems (Triple up to Octuple+)</dt>
                <dd className="text-slate-400">
                  Combines DR4 <code className="font-mono">nss_multiplicity</code> pair counts with live co-moving
                  50,000 AU companion searches and unresolved inner subsystems.
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Compact Binaries (Black Holes / Neutron Stars)</dt>
                <dd className="text-slate-400">
                  Combines DR4 <code className="font-mono">vari_compact_companion</code> minimum mass ratios with
                  Thiele-Innes &amp; SB1 RV binary mass functions to spot massive dark companions (M₂ ≥ 1.35 M☉).
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Dust Dippers &amp; XP/RVS Spectral Anomalies</dt>
                <dd className="text-slate-400">
                  Detects deep asymmetric aperiodic dimming (exocomets / dust clouds) and &gt;4.2σ emission/absorption
                  spectral residuals plus near-IR continuum excesses.
                </dd>
              </div>
            </dl>
          </div>
        </section>

        {/* 4. 3D Simulation & Export Studio */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1C2633] pb-2.5">
            <Orbit className="h-4 w-4 text-emerald-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              4. 3D System Simulation &amp; Discovery Export Studio
            </h3>
          </div>
          <div className="space-y-3 text-xs leading-relaxed text-slate-300">
            <p>
              Open any target in the <strong>Inspector</strong> to inspect its Discovery Certainty, distance in
              light-years &amp; parsecs, 3D kinematics, external SIMBAD/Aladin/ExoFOP links, and real-time Three.js
              scientific simulation driven directly from Gaia physical telemetry.
            </p>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
                  <FileText className="h-3.5 w-3.5" />
                  <span>Target Dossier PDF</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Publication-style A4 follow-up brief with ICRS/Galactic astrometry, upcoming BJD/UTC ephemeris windows, RV/AO feasibility, plots, and reproducible ADQL.
                </p>
              </div>
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-amber-400">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Publication Figure PNG</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  1800×1120 white-ground journal figure sheet pairing phase-folded telemetry, periodogram/spectrum, 3D geometry &amp; follow-up table.
                </p>
              </div>
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-cyan-400">
                  <Database className="h-3.5 w-3.5" />
                  <span>VOTable &amp; Astropy ECSV</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  IVOA VOTable 1.4 (.vot) for TOPCAT/Aladin and Astropy ECSV 1.0 with full YAML metadata plus raw epoch photometry or spectra.
                </p>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Workflow Strip */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="mb-3 flex items-center gap-2">
          <Database className="h-4 w-4 text-emerald-400" />
          <h3 className="font-display text-sm font-semibold text-slate-100">
            Recommended First-Session Workflow
          </h3>
        </div>
        <div className="grid grid-cols-1 gap-4 text-xs md:grid-cols-4">
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-emerald-400">STEP 1 · VERIFY</p>
            <p className="mt-1 font-medium text-slate-100">Run Ground-Truth Benchmark</p>
            <p className="mt-1 text-slate-400">
              Go to Calibration and confirm WASP-19 b, HD 189733 b, HD 81040 b, and Gaia BH1 are recovered live.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-emerald-400">STEP 2 · TRAIN</p>
            <p className="mt-1 font-medium text-slate-100">Harvest Gaia DR4 &amp; Train GPU MLP</p>
            <p className="mt-1 text-slate-400">
              In Calibration → Neural ML Trainer, harvest up to 10,000+ Gaia DR4 stars and train via WebGPU.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-emerald-400">STEP 3 · SWEEP</p>
            <p className="mt-1 font-medium text-slate-100">Launch Gaia DR4 Multi-Target Scan</p>
            <p className="mt-1 text-slate-400">
              Start an All-in-One DR4 sweep in Scanner. Pause/resume across days with automatic SQLite checkpoints.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-amber-400">STEP 4 · INSPECT &amp; SHARE</p>
            <p className="mt-1 font-medium text-slate-100">Sort by Certainty, Inspect &amp; Export</p>
            <p className="mt-1 text-slate-400">
              Sort Discoveries by Certainty (%) or Nearest Distance (ly), inspect 3D telemetry, and export dossiers.
            </p>
          </div>
        </div>
        <div className="mt-4 flex flex-wrap gap-3">
          <button
            onClick={onNavigateDiscoveries}
            className="border border-[#1C2633] bg-[#111822] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/60"
          >
            Browse Curated Discoveries →
          </button>
        </div>
      </section>
    </div>
  );
};

