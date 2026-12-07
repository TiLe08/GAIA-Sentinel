import React from 'react';
import {
  Terminal,
  RefreshCw,
  Compass,
  Orbit,
  FileText,
  Sparkles,
  ArrowRight,
  Database,
} from 'lucide-react';

interface GuideViewProps {
  onNavigateScanner: () => void;
  onNavigateDiscoveries: () => void;
  onNavigateCalibration: () => void;
}

export const GuideView: React.FC<GuideViewProps> = ({
  onNavigateScanner,
  onNavigateDiscoveries,
  onNavigateCalibration,
}) => {
  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <h2 className="font-display text-xl font-bold text-slate-100">
              Gaia Sentinel — System Handbook & Field Guide
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
              Everything you need to run local Windows sweeps against the live ESA Gaia Archive (DR3 & DR4),
              pull one-click GitHub updates without wiping your SQLite checkpoints, hunt simultaneously for
              exoplanets, octuple star systems, black holes, and spectral anomalies, and export 3D visual dossiers.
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
              <span>Launch Multi-Target Sweep</span>
            </button>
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

        {/* 3. Simultaneous Multi-Target Sweeps */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1C2633] pb-2.5">
            <Compass className="h-4 w-4 text-emerald-400" />
            <h3 className="font-display text-base font-semibold text-slate-100">
              3. Multi-Target Sweeps & Hierarchical Multiple Systems
            </h3>
          </div>
          <div className="space-y-2.5 text-xs leading-relaxed text-slate-300">
            <p>
              Choose <strong>All-in-One Multi-Target Sweep</strong> in the Scanner to run every astrophysics channel on
              every star in a single pass. A star can trigger multiple categories simultaneously (e.g., a transiting
              planet inside a quadruple star system):
            </p>
            <dl className="divide-y divide-[#161E29] text-xs">
              <div className="py-1.5">
                <dt className="font-semibold text-emerald-400">Transiting & RV / Astrometric Planets</dt>
                <dd className="text-slate-400">
                  Sliding-median detrending + Box Least Squares (BLS), U/V-shape & odd/even vetting, plus Gaia NSS
                  two-body orbital mass solutions & NASA <code className="font-mono">pscomppars</code> cross-matching.
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Multiple-Star Systems (Triple up to Octuple+!)</dt>
                <dd className="text-slate-400">
                  Live ESA Gaia TAP co-moving, co-distant search within 50,000 AU combined with unresolved inner NSS,
                  RUWE, or eclipsing subsystems. Reaching 8+ stars triggers a Champagne Alert.
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Compact Binaries (Black Holes / Neutron Stars)</dt>
                <dd className="text-slate-400">
                  Solves Thiele-Innes & SB1 RV binary mass functions to spot massive dark companions (M₂ ≥ 1.35 M☉)
                  without luminous optical excess.
                </dd>
              </div>
              <div className="py-1.5">
                <dt className="font-semibold text-amber-400">Dust Dippers & XP/RVS Spectral Anomalies</dt>
                <dd className="text-slate-400">
                  Detects deep asymmetric aperiodic dimming (exocomets / circumstellar dust clouds) and &gt;3.6σ
                  emission/absorption spectral residuals plus near-IR continuum excesses.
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
              4. 3D System Simulation & Discovery Export Studio
            </h3>
          </div>
          <div className="space-y-3 text-xs leading-relaxed text-slate-300">
            <p>
              Open any target in the <strong>Inspector</strong> to launch its real-time Three.js simulation derived
              directly from Gaia measurements: star temperatures map to blackbody photospheres & coronas, planet sizes
              and equilibrium temperatures drive procedural atmospheres/rings, compact binaries render warped accretion
              disks & relativistic jets, and multiple systems animate every resolved companion star.
            </p>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
                  <FileText className="h-3.5 w-3.5" />
                  <span>PDF Dossier</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Full A4 report with 3D render, light curve, parameters, vetting, companions & Gemini review.
                </p>
              </div>
              <div className="border border-[#1C2633] bg-[#070B10] p-2.5">
                <div className="flex items-center gap-1.5 font-semibold text-amber-400">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Twitter JPEG</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  1200×675 widescreen discovery card pairing the 3D render, light curve & headline KPIs.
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
              Go to Calibration and confirm WASP-19 b, TrES-1 b, HD 189733 b, HD 81040 b, and Gaia BH1 are recovered live.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-emerald-400">STEP 2 · TRAIN</p>
            <p className="mt-1 font-medium text-slate-100">Seed & Train Neural MLP</p>
            <p className="mt-1 text-slate-400">
              In Calibration → Neural ML Trainer, seed real Gaia DR3 stars and train the 24-feature classifier.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-emerald-400">STEP 3 · SWEEP</p>
            <p className="mt-1 font-medium text-slate-100">Launch Multi-Target Scan</p>
            <p className="mt-1 text-slate-400">
              Set loose an All-in-One sweep in Scanner. Pause/resume across days via automatic SQLite checkpoints.
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#070B10] p-3">
            <p className="font-mono text-[11px] text-amber-400">STEP 4 · INSPECT & SHARE</p>
            <p className="mt-1 font-medium text-slate-100">Sort, Simulate & Export</p>
            <p className="mt-1 text-slate-400">
              Sort Discoveries by Planets or Highest Multiplicity, preview in 3D, run Gemini review, and export PDF/JPEG/GIF.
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
