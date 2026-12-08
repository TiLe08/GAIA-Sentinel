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
} from 'lucide-react';

interface GuideViewProps {
  geminiConfigured: boolean;
  databasePath?: string;
  onNavigateScanner: () => void;
  onNavigateDiscoveries: () => void;
  onNavigateCalibration: () => void;
}

export const GuideView: React.FC<GuideViewProps> = ({
  geminiConfigured,
  databasePath,
  onNavigateScanner,
  onNavigateDiscoveries,
  onNavigateCalibration,
}) => {
  const [copiedEnv, setCopiedEnv] = useState(false);

  const handleCopyEnvTemplate = async () => {
    try {
      await navigator.clipboard.writeText('GEMINI_API_KEY=paste_your_key_here\nPORT=3000\n');
      setCopiedEnv(true);
      setTimeout(() => setCopiedEnv(false), 3000);
    } catch {
      // ignore clipboard errors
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
          if you click <strong>Analyze with Gemini</strong> in the Inspector to generate written astrophysical dossiers.
          For security, API keys are read exclusively by the local Node.js server from environment secrets—never stored
          in browser local storage.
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
                  <span>PDF Dossier</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Full A4 report with 3D render, light curve, parameters, vetting, companions &amp; Gemini review.
                </p>
              </div>
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-amber-400">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Twitter JPEG</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  1200×675 widescreen discovery card pairing the 3D render, light curve &amp; headline KPIs.
                </p>
              </div>
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
                  <Orbit className="h-3.5 w-3.5" />
                  <span>System GIF</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  32-frame animated orbital loop captured deterministically from your current 3D camera angle.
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

