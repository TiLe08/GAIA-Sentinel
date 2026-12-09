import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  MessageSquare,
  Plus,
  Send,
  Trash2,
  ExternalLink,
  RefreshCw,
  Cpu,
  Sparkles,
} from 'lucide-react';
import { api, classToneText, fmt, formatClassLabel, formatNoveltyLabel } from '../lib/api.ts';
import { SOLAR_TO_JUPITER_MASS } from '../shared/astro.ts';
import type {
  CandidateDetail,
  CandidateSummary,
  LocalOllamaStatus,
  StolasEngine,
  StolasThreadDetail,
  StolasThreadSummary,
} from '../shared/types.ts';
import { SettingTip } from './InfoTooltip.tsx';

interface StolasViewProps {
  initialCandidateId?: number | null;
  onConsumedInitialCandidate?: () => void;
  onInspectCandidate: (id: number) => void;
}

const TARGET_QUICK_PROMPTS = [
  'Give me a full astrophysical prognosis and confidence assessment for this target.',
  'Explain the spectral features we are seeing (such as Mg b / MgH, TiO, or Balmer dips) and whether any are genuinely unusual.',
  'How likely is this to be an eclipsing or blended binary false positive, and what rules it in or out?',
  'What concrete follow-up observation or archive check should I run next?',
];

const GENERAL_QUICK_PROMPTS = [
  'Why do so many cool Gaia XP stars show a strong absorption trough around 517 nm (Mg b)?',
  'How do I distinguish a brown dwarf (13-80 M_Jup) from a low-mass M-dwarf or giant planet in Gaia NSS orbits?',
  'What Gaia BP/RP prism calibration artifacts should I watch out for in XP spectra?',
];

function renderMessageContent(text: string): React.ReactNode {
  const lines = text.split('\n');
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;
        const isBullet = /^[-*•]\s+/.test(trimmed);
        const cleaned = isBullet ? trimmed.replace(/^[-*•]\s+/, '') : trimmed;
        // Render **bold** spans safely without raw HTML injection
        const segments = cleaned.split(/(\*\*[^*]+\*\*)/g);
        const rendered = segments.map((seg, sIdx) => {
          if (seg.startsWith('**') && seg.endsWith('**') && seg.length > 4) {
            return (
              <strong key={sIdx} className="font-semibold text-slate-100">
                {seg.slice(2, -2)}
              </strong>
            );
          }
          return <React.Fragment key={sIdx}>{seg}</React.Fragment>;
        });

        if (isBullet) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-2">
              <span className="mt-1.5 h-1 w-1 shrink-0 bg-emerald-400" />
              <span>{rendered}</span>
            </div>
          );
        }
        return <p key={idx}>{rendered}</p>;
      })}
    </div>
  );
}

export const StolasView: React.FC<StolasViewProps> = ({
  initialCandidateId,
  onConsumedInitialCandidate,
  onInspectCandidate,
}) => {
  const [threads, setThreads] = useState<StolasThreadSummary[]>([]);
  const [activeThread, setActiveThread] = useState<StolasThreadDetail | null>(null);
  const [linkedCandidate, setLinkedCandidate] = useState<CandidateDetail | null>(null);
  const [candidatesList, setCandidatesList] = useState<CandidateSummary[]>([]);
  const [selectedNewCandidateId, setSelectedNewCandidateId] = useState<string>('');

  const [engine, setEngine] = useState<StolasEngine>('gemini');
  const [localStatus, setLocalStatus] = useState<LocalOllamaStatus | null>(null);
  const [probingLocal, setProbingLocal] = useState(false);
  const [localModel, setLocalModel] = useState('qwen2.5:7b');

  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const loadThreads = useCallback(async () => {
    try {
      const { threads: list } = await api.listStolasThreads();
      setThreads(list);
      return list;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load STOLAS conversations');
      return [];
    }
  }, []);

  const openThread = useCallback(async (threadId: string) => {
    setError(null);
    try {
      const { thread, candidate } = await api.getStolasThread(threadId);
      setActiveThread(thread);
      setLinkedCandidate(candidate);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load conversation');
    }
  }, []);

  const probeLocal = useCallback(async () => {
    setProbingLocal(true);
    try {
      const st = await api.getStolasLocalStatus();
      setLocalStatus(st);
      if (st.recommendedModel) {
        setLocalModel(st.recommendedModel);
      }
    } catch {
      setLocalStatus({
        reachable: false,
        baseUrl: 'http://127.0.0.1:11434',
        models: [],
        recommendedModel: null,
        error: 'Unable to probe local Ollama daemon.',
      });
    } finally {
      setProbingLocal(false);
    }
  }, []);

  useEffect(() => {
    void api.listCandidates({ limit: 80, sortBy: 'confidence', sortDir: 'desc' }).then(({ candidates }) => {
      setCandidatesList(candidates);
    });
    void probeLocal();
  }, [probeLocal]);

  useEffect(() => {
    let active = true;
    const init = async () => {
      if (initialCandidateId) {
        try {
          const { thread, candidate } = await api.createOrOpenStolasThread({
            candidateId: initialCandidateId,
            reuseExisting: true,
            engine,
          });
          if (!active) return;
          setActiveThread(thread);
          setLinkedCandidate(candidate);
          await loadThreads();
          onConsumedInitialCandidate?.();
          return;
        } catch (err) {
          if (active) setError(err instanceof Error ? err.message : 'Failed to open target thread');
        }
      }
      const list = await loadThreads();
      if (active && !activeThread && list.length > 0) {
        await openThread(list[0].id);
      }
    };
    void init();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialCandidateId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeThread?.messages.length, sending]);

  const handleCreateThread = async (candidateId: number | null) => {
    setError(null);
    try {
      const { thread, candidate } = await api.createOrOpenStolasThread({
        candidateId,
        reuseExisting: false,
        engine,
      });
      setActiveThread(thread);
      setLinkedCandidate(candidate);
      setSelectedNewCandidateId('');
      await loadThreads();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create STOLAS conversation');
    }
  };

  const handleDeleteThread = async (threadId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.deleteStolasThread(threadId);
      const list = await loadThreads();
      if (activeThread?.id === threadId) {
        if (list.length > 0) {
          await openThread(list[0].id);
        } else {
          setActiveThread(null);
          setLinkedCandidate(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete conversation');
    }
  };

  const handleSend = async (overrideText?: string) => {
    const content = (overrideText ?? draft).trim();
    if (!content || sending) return;
    setSending(true);
    setError(null);

    try {
      let targetThread = activeThread;
      if (!targetThread) {
        const created = await api.createOrOpenStolasThread({
          candidateId: selectedNewCandidateId ? Number(selectedNewCandidateId) : null,
          reuseExisting: false,
          engine,
        });
        targetThread = created.thread;
        setActiveThread(created.thread);
        setLinkedCandidate(created.candidate);
      }

      if (!overrideText) setDraft('');
      // Optimistically render the user's message immediately
      const tempUserMsg = {
        id: Date.now(),
        threadId: targetThread.id,
        role: 'user' as const,
        content,
        modelUsed: null,
        createdAt: new Date().toISOString(),
      };
      setActiveThread((prev) =>
        prev ? { ...prev, messages: [...prev.messages, tempUserMsg] } : targetThread
      );

      const { thread } = await api.sendStolasMessage(targetThread.id, {
        content,
        engine,
        localModel: engine === 'local_ollama' ? localModel : undefined,
      });
      setActiveThread(thread);
      await loadThreads();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'STOLAS failed to respond');
      if (activeThread) {
        await openThread(activeThread.id);
      }
    } finally {
      setSending(false);
    }
  };

  const m2Solar = linkedCandidate?.dsp.physicalEstimates.companionMinMassSolar ?? null;
  const m2Label =
    m2Solar !== null && Number.isFinite(m2Solar)
      ? m2Solar < 0.08
        ? `${(m2Solar * SOLAR_TO_JUPITER_MASS).toFixed(1)} M_Jup`
        : `${m2Solar.toFixed(2)} M☉`
      : null;

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-[320px_1fr]">
      {/* Left Sidebar: Saved STOLAS Threads & Target Launcher */}
      <aside className="flex flex-col border border-[#1C2633] bg-[#0B1016]">
        <div className="flex items-center justify-between border-b border-[#1C2633] p-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-100">STOLAS Archive</h2>
            <p className="text-[11px] text-slate-400">Saved target consultations &amp; prognoses</p>
          </div>
          <button
            onClick={() => void handleCreateThread(null)}
            className="inline-flex items-center gap-1 border border-emerald-500/60 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20 whitespace-nowrap shrink-0"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>New Chat</span>
          </button>
        </div>

        {/* Start a target-linked consultation */}
        <div className="border-b border-[#1C2633] bg-[#070B10] p-3">
          <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Consult STOLAS on a Discovery
          </label>
          <div className="mt-1.5 flex items-center gap-1.5">
            <select
              value={selectedNewCandidateId}
              onChange={(e) => setSelectedNewCandidateId(e.target.value)}
              className="min-w-0 flex-1 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-[11px] text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              <option value="">Select a scanned star...</option>
              {candidatesList.map((c) => (
                <option key={c.id} value={String(c.id)}>
                  {c.sourceId} · {formatClassLabel(c.primaryClass)} ({c.confidencePercent}%)
                </option>
              ))}
            </select>
            <button
              onClick={() => {
                if (selectedNewCandidateId) void handleCreateThread(Number(selectedNewCandidateId));
              }}
              disabled={!selectedNewCandidateId}
              className="border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-emerald-500/60 disabled:opacity-40 whitespace-nowrap shrink-0"
            >
              Open
            </button>
          </div>
        </div>

        {/* Saved Thread List */}
        <div className="max-h-[620px] flex-1 divide-y divide-[#151E29] overflow-y-auto">
          {threads.length === 0 ? (
            <div className="p-5 text-xs text-slate-500">
              No saved STOLAS chats yet. Click <strong>New Chat</strong> or click{' '}
              <strong>Talk to STOLAS</strong> from any star in the Inspector.
            </div>
          ) : (
            threads.map((t) => {
              const isSelected = activeThread?.id === t.id;
              return (
                <div
                  key={t.id}
                  onClick={() => void openThread(t.id)}
                  className={`group flex cursor-pointer items-start justify-between gap-2 p-3 transition-colors ${
                    isSelected ? 'bg-[#111924]' : 'hover:bg-[#0D141D]'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <MessageSquare
                        className={`h-3.5 w-3.5 shrink-0 ${
                          isSelected ? 'text-emerald-400' : 'text-slate-500'
                        }`}
                      />
                      <span className="truncate text-xs font-medium text-slate-100">{t.title}</span>
                    </div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-[10px] tabular-nums text-slate-500">
                      <span>{t.messageCount} msgs</span>
                      <span aria-hidden="true">·</span>
                      <span>{t.engine === 'local_ollama' ? 'Local Ollama' : 'Gemini'}</span>
                      <span aria-hidden="true">·</span>
                      <span>{t.updatedAt.slice(5, 16).replace('T', ' ')}</span>
                    </div>
                    {t.lastMessagePreview && (
                      <p className="mt-1 truncate text-[11px] text-slate-400">{t.lastMessagePreview}</p>
                    )}
                  </div>
                  <button
                    onClick={(e) => void handleDeleteThread(t.id, e)}
                    title="Delete conversation"
                    className="p-1 text-slate-600 opacity-0 transition-opacity hover:text-rose-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main STOLAS Chat Console */}
      <section className="flex min-h-[700px] flex-col border border-[#1C2633] bg-[#0B1016]">
        {/* Consultation Header & Engine Switch */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] px-5 py-3.5">
          <div className="min-w-0">
            <h3 className="font-display text-base font-semibold text-slate-100">
              {activeThread ? activeThread.title : 'STOLAS Astrophysical Advisor'}
            </h3>
            <p className="mt-0.5 text-xs text-slate-400">
              Telemetry-grounded prognosis, spectral line diagnostics, false-positive vetting, and follow-up planning.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex border border-[#1C2633] bg-[#05070A] p-0.5">
              <SettingTip
                title="Gemini Cloud Engine"
                tip="Uses Gemini via your server-side API key for deep astrophysical vetting, binary false-positive analysis, and follow-up observing plans."
              >
                <button
                  onClick={() => setEngine('gemini')}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    engine === 'gemini'
                      ? 'bg-emerald-600 font-semibold text-slate-950'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  <Sparkles className="h-3 w-3" />
                  <span>Gemini (Recommended)</span>
                </button>
              </SettingTip>
              <SettingTip
                title="Local Ollama Offline Engine"
                tip="Routes STOLAS conversations to a local LLM (like Qwen 2.5) running on your own PC via Ollama at 127.0.0.1:11434 with zero API key needed."
              >
                <button
                  onClick={() => setEngine('local_ollama')}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    engine === 'local_ollama'
                      ? 'bg-amber-500 font-semibold text-slate-950'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  <Cpu className="h-3 w-3" />
                  <span>Local Ollama</span>
                </button>
              </SettingTip>
            </div>
          </div>
        </div>

        {/* Optional Local Ollama Configuration Strip (only shown when Local Ollama selected) */}
        {engine === 'local_ollama' && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] bg-[#070B10] px-5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="font-mono text-[11px] text-slate-400">
                Local Daemon ({localStatus?.baseUrl ?? 'http://127.0.0.1:11434'}):
              </span>
              <span
                className={`font-mono text-[11px] font-medium ${
                  localStatus?.reachable ? 'text-emerald-400' : 'text-amber-400'
                }`}
              >
                {localStatus?.reachable
                  ? `Connected (${localStatus.models.length} model${localStatus.models.length === 1 ? '' : 's'})`
                  : 'Not detected locally'}
              </span>
              {localStatus?.reachable && localStatus.models.length > 0 ? (
                <SettingTip
                  title="Local Ollama Model Tag"
                  tip="Select which model installed in your local Ollama server will answer STOLAS astrophysics questions."
                >
                  <select
                    value={localModel}
                    onChange={(e) => setLocalModel(e.target.value)}
                    className="border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-[11px] text-slate-200"
                  >
                    {localStatus.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </SettingTip>
              ) : (
                <SettingTip
                  title="Ollama Model Tag"
                  tip="Enter the tag of a locally pulled Ollama model (for example qwen2.5:7b) once Ollama is running on your computer."
                >
                  <input
                    type="text"
                    value={localModel}
                    onChange={(e) => setLocalModel(e.target.value)}
                    placeholder="qwen2.5:7b"
                    className="w-36 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-[11px] text-slate-200"
                  />
                </SettingTip>
              )}
              <SettingTip
                title="Re-Scan Local Ollama Daemon"
                tip="Checks whether Ollama is running on localhost:11434 and refreshes the list of installed local models."
              >
                <button
                  onClick={() => void probeLocal()}
                  disabled={probingLocal}
                  className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 text-[11px] text-slate-300 hover:border-slate-500"
                >
                  <RefreshCw className={`h-3 w-3 ${probingLocal ? 'animate-spin' : ''}`} />
                  <span>Probe</span>
                </button>
              </SettingTip>
            </div>
            <p className="text-[11px] text-slate-500">
              Note: 7B-14B local Qwen models work when running locally via Ollama, but Gemini is recommended for rigorous astrophysics vetting.
            </p>
          </div>
        )}

        {/* Linked Gaia Target Context Strip */}
        {linkedCandidate && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1C2633] bg-[#070B10] px-5 py-2.5 font-mono text-[11px] tabular-nums text-slate-300">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-slate-100">
                Gaia {linkedCandidate.release.toUpperCase()} {linkedCandidate.sourceId}
              </span>
              <span aria-hidden="true">·</span>
              <span className={classToneText(linkedCandidate.primaryClass)}>
                {formatClassLabel(linkedCandidate.primaryClass)}
              </span>
              <span aria-hidden="true">·</span>
              <span>{formatNoveltyLabel(linkedCandidate.noveltyStatus)}</span>
              <span aria-hidden="true">·</span>
              <span>Teff {fmt(linkedCandidate.star.teffK, 0, ' K')}</span>
              <span aria-hidden="true">·</span>
              <span>G {fmt(linkedCandidate.star.photGMeanMag, 2)}</span>
              {linkedCandidate.orbitalPeriodDays && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>P {linkedCandidate.orbitalPeriodDays.toFixed(3)} d</span>
                </>
              )}
              {m2Label && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>M2 {m2Label}</span>
                </>
              )}
            </div>
            <button
              onClick={() => onInspectCandidate(linkedCandidate.id)}
              className="inline-flex items-center gap-1 text-emerald-400 hover:text-emerald-300 whitespace-nowrap shrink-0"
            >
              <span>Open in Inspector</span>
              <ExternalLink className="h-3 w-3" />
            </button>
          </div>
        )}

        {/* Conversation Transcript */}
        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-5">
          {(!activeThread || activeThread.messages.length === 0) && (
            <div className="mx-auto max-w-2xl space-y-4 py-6">
              <div>
                <h4 className="font-display text-base font-semibold text-slate-100">
                  {linkedCandidate
                    ? `STOLAS has loaded full telemetry for Gaia ${linkedCandidate.sourceId}`
                    : 'Consult STOLAS on Gaia targets, spectral features, or follow-up planning'}
                </h4>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">
                  {linkedCandidate
                    ? 'Every reply in this thread is grounded in this star’s astrometry, light curve, NSS orbit, spectral residuals, binary vetting metrics, and NASA/TESS/Kepler/SIMBAD cross-matches.'
                    : 'Select a discovered star on the left to load its full telemetry, or ask a general observational astrophysics question below.'}
                </p>
              </div>

              <div className="grid grid-cols-1 gap-2">
                {(linkedCandidate ? TARGET_QUICK_PROMPTS : GENERAL_QUICK_PROMPTS).map((prompt) => (
                  <button
                    key={prompt}
                    onClick={() => void handleSend(prompt)}
                    disabled={sending}
                    className="border border-[#1C2633] bg-[#070B10] px-3.5 py-2.5 text-left text-xs text-slate-300 transition-colors hover:border-emerald-500/50 hover:text-slate-100 disabled:opacity-50"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}

          {activeThread?.messages.map((msg) => (
            <div
              key={msg.id}
              className={`border p-4 ${
                msg.role === 'user'
                  ? 'ml-8 border-[#243245] bg-[#0F1722]'
                  : 'mr-4 border-[#1C2633] bg-[#070B10]'
              }`}
            >
              <div className="mb-2 flex items-center justify-between gap-2 font-mono text-[11px] text-slate-400">
                <span className={msg.role === 'user' ? 'font-semibold text-slate-200' : 'font-semibold text-emerald-400'}>
                  {msg.role === 'user' ? 'Observer' : 'STOLAS'}
                </span>
                <span>
                  {msg.modelUsed ? `${msg.modelUsed} · ` : ''}
                  {msg.createdAt.slice(11, 16)} UTC
                </span>
              </div>
              {renderMessageContent(msg.content)}
            </div>
          ))}

          {sending && (
            <div className="mr-4 border border-[#1C2633] bg-[#070B10] p-4 font-mono text-xs text-slate-400">
              STOLAS is analyzing telemetry and formulating prognosis...
            </div>
          )}

          {error && (
            <div className="border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">{error}</div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Message Composer */}
        <div className="border-t border-[#1C2633] bg-[#070B10] p-4">
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              placeholder={
                linkedCandidate
                  ? `Ask STOLAS about Gaia ${linkedCandidate.sourceId} (e.g., spectral dip, orbit, false-positive risk, follow-up)...`
                  : 'Ask STOLAS an observational astrophysics question...'
              }
              className="flex-1 resize-none border border-[#1C2633] bg-[#05070A] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <button
              onClick={() => void handleSend()}
              disabled={sending || !draft.trim()}
              className="inline-flex h-[60px] items-center gap-1.5 bg-emerald-600 px-4 text-xs font-semibold text-slate-950 transition-colors hover:bg-emerald-500 disabled:opacity-40 whitespace-nowrap shrink-0"
            >
              <Send className="h-3.5 w-3.5" />
              <span>Send</span>
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
