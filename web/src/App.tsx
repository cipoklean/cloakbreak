import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiUrl, getJson, postForm, postJson } from "./api";
import { AttentionHeatmap } from "./components/AttentionHeatmap";
import { Faceoff } from "./components/Faceoff";
import { HonestLimits } from "./components/HonestLimits";
import { LiveMicPanel } from "./components/LiveMicPanel";
import { SamplesPanel } from "./components/SamplesPanel";
import { Tabs, type TabId } from "./components/Tabs";
import { Timeline, type TimelineWindowItem } from "./components/Timeline";
import { UploadLinkPanel } from "./components/UploadLinkPanel";
import { useAudioPlayer } from "./hooks";
import type {
  AnalysisResult,
  Condition,
  FactsResponse,
  HealthResponse,
  JobKind,
  JobProgress,
  JobView,
  LiveSnapshot,
  ResultContext,
  SampleInfo,
} from "./types";
import {
  errorText,
  formatDbfs,
  formatMeasuredNumber,
  formatScore,
  formatThreshold,
  peakWindowIndex,
  percentFromFraction,
  sampleDisplayName,
} from "./utils";

const initialLiveSnapshot: LiveSnapshot = {
  status: "idle",
  running: false,
  notice: "Start mic to stream audio",
  error: null,
  freshness: null,
  verdict: null,
  windows: [],
  latestScored: null,
  voiceActivity: null,
  inputLevelDbfs: null,
  gate: { inputDbfs: null, noiseFloorDbfs: null, speechGateDbfs: null },
  micSettings: null,
  contextRate: null,
  resamplerMode: null,
  droppedWindows: 0,
  threshold: null,
};

interface AnalysisErrorState {
  kind: JobKind;
  message: string;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function settingText(settings: Record<string, unknown> | null, key: string): string {
  if (!settings || settings[key] == null) return "n/a";
  return String(settings[key]);
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [facts, setFacts] = useState<FactsResponse | null>(null);
  const [backendReachable, setBackendReachable] = useState<boolean | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("samples");
  const [condition, setCondition] = useState<Condition>("clean");
  const [currentResult, setCurrentResult] = useState<ResultContext | null>(null);
  const [displayMode, setDisplayMode] = useState<"analysis" | "live">("analysis");
  const [selectedWindowKey, setSelectedWindowKey] = useState<string | null>(null);
  const [inFlight, setInFlight] = useState(false);
  const [jobProgress, setJobProgress] = useState<JobProgress | null>(null);
  const [analysisError, setAnalysisError] = useState<AnalysisErrorState | null>(null);
  const [sampleResults, setSampleResults] = useState<Record<string, AnalysisResult>>({});
  const [liveSnapshot, setLiveSnapshot] = useState<LiveSnapshot>(initialLiveSnapshot);
  const inFlightRef = useRef(false);
  const audioPlayer = useAudioPlayer();

  useEffect(() => {
    let cancelled = false;
    getJson<HealthResponse>("/api/health", "backend unreachable")
      .then((body) => {
        if (cancelled) return;
        setHealth(body);
        setBackendReachable(true);
      })
      .catch(() => {
        if (!cancelled) setBackendReachable(false);
      });
    getJson<FactsResponse>("/api/facts", "facts unavailable")
      .then((body) => {
        if (!cancelled) setFacts(body);
      })
      .catch(() => {
        if (!cancelled) setFacts(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const submitAnalysis = useCallback(
    async (args: {
      kind: JobKind;
      label: string;
      sourceId?: string;
      submit: () => Promise<{ job_id: string }>;
      buildContext: (result: AnalysisResult) => ResultContext;
      onDone?: (result: AnalysisResult) => void;
    }) => {
      if (inFlightRef.current) return;
      inFlightRef.current = true;
      setInFlight(true);
      setDisplayMode("analysis");
      setCurrentResult(null);
      setSelectedWindowKey(null);
      setAnalysisError(null);
      setJobProgress({ jobId: null, kind: args.kind, label: args.label, sourceId: args.sourceId, status: "submitting" });
      try {
        const submitted = await args.submit();
        setJobProgress({ jobId: submitted.job_id, kind: args.kind, label: args.label, sourceId: args.sourceId, status: "queued", position: 1 });
        let view: JobView | null = null;
        for (;;) {
          view = await getJson<JobView>(`/api/jobs/${encodeURIComponent(submitted.job_id)}`, "Could not read the analysis job");
          if (view.status === "done" || view.status === "error") break;
          setJobProgress({
            jobId: submitted.job_id,
            kind: args.kind,
            label: args.label,
            sourceId: args.sourceId,
            status: view.status === "running" ? "running" : "queued",
            position: view.position,
          });
          await sleep(800);
        }
        if (view.status === "error") {
          throw new Error(view.error || "Analysis failed");
        }
        if (!view.result) throw new Error("Analysis finished without a result");
        const context = args.buildContext(view.result);
        setCurrentResult(context);
        const peak = peakWindowIndex(view.result.windows);
        setSelectedWindowKey(peak != null ? `analysis-${peak}` : null);
        setDisplayMode("analysis");
        args.onDone?.(view.result);
      } catch (err) {
        setAnalysisError({ kind: args.kind, message: errorText(err, "Analysis failed") });
      } finally {
        inFlightRef.current = false;
        setInFlight(false);
        setJobProgress(null);
      }
    },
    [],
  );

  const analyzeSample = useCallback(
    (sample: SampleInfo) => {
      void submitAnalysis({
        kind: "sample",
        label: sampleDisplayName(sample.id),
        sourceId: sample.id,
        submit: () =>
          postJson<{ job_id: string }>(
            `/api/analyze/sample/${encodeURIComponent(sample.id)}`,
            { condition },
            "Could not start the sample analysis",
          ),
        buildContext: (result) => ({
          result,
          inputType: "sample",
          sourceLabel: sampleDisplayName(sample.id),
          sampleId: sample.id,
          audioUrl: apiUrl(`/api/samples/${encodeURIComponent(sample.id)}/audio`),
        }),
        onDone: (result) => {
          setSampleResults((prev) => ({ ...prev, [sample.id]: result }));
        },
      });
    },
    [condition, submitAnalysis],
  );

  const analyzeUpload = useCallback(
    (file: File, objectUrl: string) => {
      void submitAnalysis({
        kind: "upload",
        label: file.name,
        submit: () => {
          const form = new FormData();
          form.append("file", file);
          form.append("condition", condition);
          return postForm<{ job_id: string }>("/api/analyze/upload", form, "Could not start the upload analysis");
        },
        buildContext: (result) => ({
          result,
          inputType: "upload",
          sourceLabel: file.name,
          audioUrl: objectUrl,
        }),
      });
    },
    [condition, submitAnalysis],
  );

  const analyzeLink = useCallback(
    (url: string) => {
      void submitAnalysis({
        kind: "url",
        label: url,
        submit: () => postJson<{ job_id: string }>("/api/analyze-url", { url, condition }, "Could not start the link analysis"),
        buildContext: (result) => ({
          result,
          inputType: "url",
          sourceLabel: url,
          audioUrl: null,
        }),
      });
    },
    [condition, submitAnalysis],
  );

  const threshold = liveSnapshot.threshold ?? currentResult?.result.threshold ?? health?.threshold ?? 0.5;

  const analysisItems: TimelineWindowItem[] = useMemo(() => {
    if (!currentResult) return [];
    return currentResult.result.windows.map((window, index) => ({
      key: `analysis-${index}`,
      rowIndex: index,
      start: window.start,
      end: window.end,
      isSpeech: window.is_speech,
      spoofProb: window.spoof_prob,
      baselineProb: window.baseline_prob,
      attentionFocus: window.attention_focus,
    }));
  }, [currentResult]);

  const liveItems: TimelineWindowItem[] = useMemo(
    () =>
      liveSnapshot.windows.map((window) => ({
        key: `live-${window.id}`,
        rowIndex: window.id,
        start: window.start,
        end: window.end,
        isSpeech: window.isSpeech,
        spoofProb: window.spoofProb,
        baselineProb: window.baselineProb,
        attentionFocus: window.attentionFocus,
      })),
    [liveSnapshot.windows],
  );

  const showingLive = displayMode === "live";
  const timelineItems = showingLive ? liveItems : analysisItems;

  const peakIndex = useMemo(
    () => (currentResult ? peakWindowIndex(currentResult.result.windows) : null),
    [currentResult],
  );
  const peakAnalysisWindow = peakIndex != null && currentResult ? currentResult.result.windows[peakIndex] : null;


  const selectedItem = timelineItems.find((item) => item.key === selectedWindowKey) ?? null;
  const attentionFocus = showingLive
    ? selectedItem?.attentionFocus ?? liveSnapshot.latestScored?.attentionFocus ?? null
    : selectedItem?.attentionFocus ?? null;
  const attentionScore = showingLive
    ? selectedItem?.spoofProb ?? liveSnapshot.latestScored?.spoofProb ?? null
    : selectedItem?.spoofProb ?? null;
  const attentionLabel = selectedItem ? `${selectedItem.start.toFixed(1)}–${selectedItem.end.toFixed(1)} s` : null;

  const detectorCloakScore = showingLive ? liveSnapshot.latestScored?.spoofProb ?? null : peakAnalysisWindow?.spoof_prob ?? null;
  const detectorLegacyScore = showingLive ? liveSnapshot.latestScored?.baselineProb ?? null : peakAnalysisWindow?.baseline_prob ?? null;

  const result = currentResult?.result ?? null;
  const freshness = showingLive && liveSnapshot.status === "streaming" ? liveSnapshot.freshness : null;
  const cloakVerdict = showingLive
    ? liveSnapshot.latestScored && liveSnapshot.verdict
      ? liveSnapshot.verdict === "spoof"
        ? "clone"
        : "real"
      : null
    : result
      ? result.verdict === "spoof"
        ? "clone"
        : "real"
      : null;
  const faceoffMode = inFlight ? "analyzing" : showingLive ? "live" : result ? "analysis" : "idle";
  const analysisSummary = result
    ? result.n_speech > 0 && result.max_spoof_prob != null
      ? `${result.n_over_threshold} of ${result.n_speech} speech ${result.n_speech === 1 ? "window" : "windows"} over the threshold (max ${formatScore(result.max_spoof_prob)})`
      : "No speech window was scored"
    : null;
  const faceoffSummary = showingLive ? liveSnapshot.error ?? liveSnapshot.notice : analysisSummary;
  const faceoffRevealKey = showingLive
    ? liveSnapshot.latestScored
      ? "live-scored"
      : "live-idle"
    : result
      ? `${currentResult?.inputType ?? "analysis"}:${currentResult?.sourceLabel ?? "result"}:${result.latency_ms}`
      : inFlight
        ? "analyzing"
        : "idle";
  const faceoffPlayKey = !showingLive && currentResult?.audioUrl
    ? `faceoff-${currentResult.inputType}-${currentResult.sampleId ?? currentResult.sourceLabel}`
    : null;
  const playFaceoff = useCallback(() => {
    if (!currentResult?.audioUrl || !faceoffPlayKey) return;
    void audioPlayer.playSegment({ key: faceoffPlayKey, src: currentResult.audioUrl, start: 0 });
  }, [audioPlayer, currentResult?.audioUrl, faceoffPlayKey]);

  const liveWarning = useMemo(() => {
    // The caveat belongs to the live-mic input only. In particular, it must
    // not appear to qualify a sample/upload/link verdict merely because the
    // user opened the live tab while that analysis result is still displayed.
    if (activeTab !== "live" || inFlight || (displayMode === "analysis" && currentResult != null)) return null;
    const base = "Live mic can false-alarm on voices and mics unlike the training data";
    if (facts && typeof facts.livemic_frac_all === "number" && typeof facts.livemic_frac_gated === "number") {
      return `${base} (${percentFromFraction(facts.livemic_frac_all)} of all windows, ${percentFromFraction(facts.livemic_frac_gated)} of scored windows on the builder's own headset).`;
    }
    return `${base}.`;
  }, [activeTab, currentResult, displayMode, facts, inFlight]);

  const onSelectTimelineWindow = useCallback(
    (item: TimelineWindowItem) => {
      setSelectedWindowKey(item.key);
      if (showingLive) return;
      const audioUrlValue = currentResult?.audioUrl;
      if (!audioUrlValue) return;
      void audioPlayer.playSegment({
        key: `window-${item.key}`,
        src: audioUrlValue,
        start: item.start,
        end: item.end,
      });
    },
    [audioPlayer, currentResult?.audioUrl, showingLive],
  );

  const headline = useMemo(() => {
    if (!facts || typeof facts.headline_cb_eer !== "number" || typeof facts.headline_baseline_eer !== "number") return null;
    return `Real speech vs unseen Kokoro clones over Opus 16 kbps: ${formatMeasuredNumber(facts.headline_cb_eer)}% error vs ${formatMeasuredNumber(facts.headline_baseline_eer)}% for a legacy detector.`;
  }, [facts]);

  const backendChip = backendReachable === false ? "backend unreachable" : health?.backend ? health.backend : "backend connecting";
  const micSettingsLine = useMemo(() => {
    if (!liveSnapshot.micSettings && liveSnapshot.contextRate == null && !liveSnapshot.resamplerMode) return null;
    const settings = liveSnapshot.micSettings;
    const deviceRate = settings?.sampleRate != null ? `${String(settings.sampleRate)} Hz` : "n/a";
    return (
      `Mic: echoCancellation=${settingText(settings, "echoCancellation")} · noiseSuppression=${settingText(settings, "noiseSuppression")}` +
      ` · autoGainControl=${settingText(settings, "autoGainControl")} · device rate ${deviceRate}` +
      ` · context ${liveSnapshot.contextRate ?? "n/a"} Hz · resampler: ${liveSnapshot.resamplerMode ?? "n/a"}` +
      (health?.debug_capture ? " · Debug capture ON — saving received audio to results/live_capture/" : "")
    );
  }, [health?.debug_capture, liveSnapshot.contextRate, liveSnapshot.micSettings, liveSnapshot.resamplerMode]);
  const inputFooterLine = micSettingsLine
    ? `Input ${formatDbfs(liveSnapshot.inputLevelDbfs)} dBFS · speech gate ${liveSnapshot.gate.speechGateDbfs != null ? `${formatDbfs(liveSnapshot.gate.speechGateDbfs)} dBFS` : "--"}${liveSnapshot.gate.noiseFloorDbfs != null ? ` (floor ${formatDbfs(liveSnapshot.gate.noiseFloorDbfs)})` : ""}`
    : null;

  const timelineMeta = !showingLive && result
    ? `${currentResult?.sourceLabel ?? "Analysis"} · overall verdict ${result.verdict === "spoof" ? "Clone" : "Real"} · rule: ${result.verdict_rule}`
    : showingLive && liveSnapshot.windows.length
      ? `Live stream · ${liveSnapshot.windows.length} recent windows · ${liveSnapshot.droppedWindows} stale windows dropped`
      : null;

  const sampleError = analysisError?.kind === "sample" ? analysisError.message : null;
  const uploadError = analysisError?.kind === "upload" ? analysisError.message : null;
  const linkError = analysisError?.kind === "url" ? analysisError.message : null;

  return (
    <>
      <header className="nav">
        <div className="wrap nav__bar">
          <a className="skip-link" href="#analyze">Skip to content</a>
          <a className="nav__logo" href="#top" aria-label="CloakBreak home">
            <span className="mark" data-mark="stack" aria-hidden="true"><i /></span>CloakBreak
          </a>
          <nav className="nav__links" aria-label="Main">
            <div className="nav__item">
              <a className="nav__link" href="#analyze">
                Product <svg className="chev" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 4.5l3 3 3-3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/></svg>
              </a>
              <div className="nav__menu">
                <div className="wrap grid">
                  <a className="menu-card span-4" href="#analyze">
                    <div className="panel"><div className="menu-visual"><span /><span /><span /></div></div>
                    <span className="t-card">Analyze audio</span>
                    <span className="t-small muted">Samples, files, links and live mic</span>
                  </a>
                  <a className="menu-card span-4" href="#faceoff">
                    <div className="panel"><div className="menu-visual"><span /><span style={{ width: "38%" }} /><span /></div></div>
                    <span className="t-card">Compare detectors</span>
                    <span className="t-small muted">CloakBreak beside the legacy baseline</span>
                  </a>
                  <a className="menu-card span-4" href="#evidence">
                    <div className="panel"><div className="menu-visual menu-visual--bars" aria-hidden="true"><i style={{ height: "22%" }} /><i style={{ height: "48%" }} /><i style={{ height: "80%" }} /><i style={{ height: "36%" }} /><i style={{ height: "64%" }} /></div></div>
                    <span className="t-card">Inspect evidence</span>
                    <span className="t-small muted">Windows, waveform and attention</span>
                  </a>
                </div>
              </div>
            </div>
            <div className="nav__item"><a className="nav__link" href="#evidence">Evidence</a></div>
            <div className="nav__item"><a className="nav__link" href="#limits">Limits</a></div>
          </nav>
          <div className="nav__actions">
            <a className="btn btn--primary" href="#analyze">Analyze clip</a>
          </div>
          <button className="nav__toggle" type="button" aria-expanded="false" aria-label="Menu">
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M2 5h14M2 13h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round"/></svg>
          </button>
        </div>
      </header>

      <main id="top">
        <section className="hero hero--triptych" data-enter aria-labelledby="hero-h">
          <div className="wrap">
            <div className="hero-text grid hero__grid">
              <div className="span-3 hero__copy">
                <p className="hero-notice" data-testid="backend-chip">Backend {backendChip} · threshold {formatThreshold(result?.threshold ?? health?.threshold ?? liveSnapshot.threshold)}</p>
                <h1 id="hero-h">Voice deepfake detection for calls</h1>
                <p className="hero__lead">Spots cloned voices, even after Opus call compression.</p>
                {headline ? <p className="hero-fact">{headline}</p> : null}
              </div>
              <div className="ly-collage span-6 start-4" role="img" aria-label="CloakBreak detector panels, a scored waveform, attention bins and sample clips">
                <div className="ly-collage__set is-on">
                  <div className="ly-piece cb-piece" style={{ left: "4%", top: "5%", width: "54%", height: "48%" }}>
                    <small>CloakBreak · threshold 0.9526</small>
                    <strong className="clone">CLONE</strong>
                    <span className="score">1.000</span>
                    <span className="cb-meter"><i style={{ width: "100%", background: "var(--color-cb-clone)" }} /></span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "62%", top: "8%", width: "34%", height: "38%" }}>
                    <small>Window scores</small>
                    <span className="cb-wave" aria-hidden="true">{[22, 58, 42, 78, 92, 50, 70, 34, 82, 62, 44, 88].map((h) => <i key={h} style={{ height: `${h}%` }} />)}</span>
                    <span className="cb-minirow"><b>0.0 s</b><span>7.5 s</span></span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "8%", top: "56%", width: "38%", height: "38%" }}>
                    <small>Attention · 2.5 s window</small>
                    <span className="cb-bars" aria-hidden="true">{[90, 28, 12, 18, 10, 30, 16, 12, 8, 20].map((h) => <i key={h} style={{ height: `${h}%` }} />)}</span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "50%", top: "54%", width: "46%", height: "42%" }}>
                    <small>Clip results</small>
                    <span className="cb-minirow"><b>Kokoro clip 00483</b><span className="clone">Clone</span></span>
                    <span className="cb-minirow"><b>LibriSpeech 8463</b><span className="real">Real</span></span>
                    <span className="cb-minirow"><b>Opus 16 kbps</b><span>2.5 s windows</span></span>
                  </div>
                </div>
                <div className="ly-collage__set" aria-hidden="true">
                  <div className="ly-piece cb-piece" style={{ left: "4%", top: "5%", width: "58%", height: "42%" }}>
                    <small>Scored waveform</small>
                    <span className="cb-wave" aria-hidden="true">{[12, 34, 66, 44, 90, 76, 52, 84, 38, 70, 96, 48, 26, 60].map((h) => <i key={h} style={{ height: `${h}%` }} />)}</span>
                    <span className="cb-minirow"><b>3 of 3 windows</b><span>max 1.000</span></span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "66%", top: "8%", width: "30%", height: "40%" }}>
                    <small>Legacy detector</small>
                    <strong className="real">REAL</strong>
                    <span className="score">0.080</span>
                    <span className="cb-meter"><i style={{ width: "8%", background: "var(--color-cb-real)" }} /></span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "4%", top: "52%", width: "40%", height: "42%" }}>
                    <small>Input</small>
                    <span className="cb-minirow"><b>Try samples</b><span>6 clips</span></span>
                    <span className="cb-minirow"><b>Upload</b><span>60 s max</span></span>
                    <span className="cb-minirow"><b>Live mic</b><span>16 kHz</span></span>
                  </div>
                  <div className="ly-piece cb-piece" style={{ left: "48%", top: "54%", width: "48%", height: "42%" }}>
                    <small>Measured on Opus 16 kbps</small>
                    <strong>5.67%</strong>
                    <span>CloakBreak error</span>
                    <span className="cb-minirow"><b>legacy detector</b><span>58.17%</span></span>
                  </div>
                </div>
              </div>
              <div className="span-3 start-10 hero__cta">
                <a className="btn btn--primary" href="#analyze">Analyze clip<svg className="m-arrow" viewBox="0 0 12 12" aria-hidden="true"><path className="m-arrow__stem" d="M1 6h8"/><path className="m-arrow__head" d="M4.5 2.5 8 6l-3.5 3.5"/></svg></a>
              </div>
            </div>
          </div>
        </section>

        <section className="section g2 g2m" id="analyze" aria-labelledby="analyze-h">
          <div className="wrap">
            <div className="group">
              <div className="section-head section-head--row">
                <div>
                  <p className="section-kicker">Console</p>
                  <h2 id="analyze-h">Choose the audio. CloakBreak scores every speech window.</h2>
                  <p>Audio files, links and the live mic all use the same detector and threshold.</p>
                </div>
              </div>
              <div className="console-controls" data-testid="input-card" aria-label="Input controls">
                <Tabs activeTab={activeTab} onChange={setActiveTab} />
                <div className="condition-control">
                  <label htmlFor="condition-select">Simulate call channel</label>
                  <select
                    id="condition-select"
                    value={condition}
                    data-testid="condition-select"
                    className="cb-input px-3 py-2 text-sm"
                    onChange={(event) => setCondition(event.target.value as Condition)}
                  >
                    <option value="clean">Clean</option>
                    <option value="opus_16k">Opus 16 kbps (WhatsApp-like)</option>
                    <option value="phone_8k">Phone 8 kHz</option>
                  </select>
                </div>
              </div>
              <div className="input-stage" aria-label="Input details">
                <div role="tabpanel" id="panel-samples" aria-labelledby="tab-samples" hidden={activeTab !== "samples"}>
                  <SamplesPanel
                    inFlight={inFlight}
                    jobProgress={jobProgress}
                    analysisError={sampleError}
                    sampleResults={sampleResults}
                    currentSampleId={!showingLive ? currentResult?.sampleId : undefined}
                    onAnalyze={analyzeSample}
                  />
                </div>
                <div role="tabpanel" id="panel-upload" aria-labelledby="tab-upload" hidden={activeTab !== "upload"}>
                  <UploadLinkPanel
                    inFlight={inFlight}
                    jobProgress={jobProgress}
                    uploadError={uploadError}
                    linkError={linkError}
                    onAnalyzeUpload={analyzeUpload}
                    onAnalyzeLink={analyzeLink}
                  />
                </div>
                <div role="tabpanel" id="panel-live" aria-labelledby="tab-live" hidden={activeTab !== "live"}>
                  <LiveMicPanel
                    condition={condition}
                    snapshot={liveSnapshot}
                    setSnapshot={setLiveSnapshot}
                    debugCapture={health?.debug_capture === true}
                    onLiveStart={() => {
                      setDisplayMode("live");
                      setCurrentResult(null);
                      setSelectedWindowKey(null);
                      setAnalysisError(null);
                    }}
                    onLiveScored={(windowKey) => setSelectedWindowKey(windowKey)}
                  />
                </div>
              </div>
            </div>

            <div className="group faceoff-wrap" id="faceoff">
              <Faceoff
                mode={faceoffMode}
                cloakVerdict={cloakVerdict}
                cloakScore={detectorCloakScore}
                legacyScore={detectorLegacyScore}
                threshold={result?.threshold ?? health?.threshold ?? liveSnapshot.threshold ?? 0.5}
                baselineLoaded={health?.baseline_loaded === true}
                summaryLine={faceoffSummary}
                freshness={freshness}
                liveWarning={liveWarning}
                jobProgress={inFlight ? jobProgress : null}
                canPlay={!showingLive && Boolean(currentResult?.audioUrl)}
                playKey={faceoffPlayKey}
                playingKey={audioPlayer.playingKey}
                onPlay={playFaceoff}
                revealKey={faceoffRevealKey}
              />
            </div>
          </div>
        </section>

        <section className="section" id="evidence" aria-labelledby="evidence-h">
          <div className="wrap">
            <div className="section-head section-head--row">
              <div>
                <p className="section-kicker">Evidence</p>
                <h2 id="evidence-h">CloakBreak keeps every scored window and attention value.</h2>
                <p>Select a scored window to hear its audio and inspect where the model attended.</p>
              </div>
            </div>
            <div className="evidence-grid">
              <div className="timeline-cell">
                <Timeline
                  items={timelineItems}
                  threshold={threshold}
                  selectedKey={selectedWindowKey}
                  onSelect={onSelectTimelineWindow}
                  canPlayAudio={!showingLive && Boolean(currentResult?.audioUrl)}
                  audioUrl={!showingLive ? currentResult?.audioUrl ?? null : null}
                  metaText={timelineMeta}
                  emptyText={showingLive ? "Start mic to fill the live window timeline." : "Nothing analyzed yet. Scored windows will appear here."}
                />
              </div>
              <div className="attention-cell">
                <AttentionHeatmap focus={attentionFocus} score={attentionScore} threshold={threshold} windowLabel={attentionLabel} />
              </div>
            </div>
          </div>
        </section>

        <section className="section ground-inverse" id="limits" aria-labelledby="limits-h" data-moment="line-carries-colour" data-moment-opts='{"from":"base"}'>
          <div className="wrap">
            <div className="section-head">
              <p className="section-kicker">Limits</p>
              <h2 id="limits-h">The measured limits stay beside the result.</h2>
              <p>Noise, short clips, unfamiliar microphones and unseen cloners are stated before the verdict is trusted.</p>
            </div>
            <div className="limits-shell">
              <HonestLimits facts={facts} />
            </div>
          </div>
        </section>
      </main>

      <footer className="footer closing footer--statement" aria-labelledby="close-h" data-testid="footer">
        <div className="wrap">
          <div className="closing__cta close--type">
            <div className="section-head">
              <h2 id="close-h">Check the next suspicious call.</h2>
              <p className="t-small muted">Analysis covers at most the first 60 seconds.</p>
            </div>
            <a className="btn btn--primary btn--xl btn--wide" href="#analyze">Analyze clip<svg className="m-arrow" viewBox="0 0 12 12" aria-hidden="true"><path className="m-arrow__stem" d="M1 6h8"/><path className="m-arrow__head" d="M4.5 2.5 8 6l-3.5 3.5"/></svg></a>
          </div>
          <div className="closing__links">
            <div className="grid">
              <div className="span-4 stack-5">
                <a className="nav__logo" href="#top"><span className="mark" data-mark="stack" aria-hidden="true"><i /></span>CloakBreak</a>
                <p className="footer__lede">Voice deepfake detection for call audio.</p>
                <div className="footer-status">
                  <p>
                    Backend {health?.backend ?? (backendReachable === false ? "unreachable" : "connecting")} · threshold {formatThreshold(result?.threshold ?? health?.threshold ?? liveSnapshot.threshold)} · source {health?.threshold_source ?? "unknown"}
                  </p>
                  {micSettingsLine ? <p data-testid="mic-settings-line">{micSettingsLine}</p> : null}
                  {inputFooterLine ? <p data-testid="mic-input-footer">{inputFooterLine}</p> : null}
                </div>
              </div>
              <div className="span-2 start-7 footer__col"><h3>Product</h3><ul><li><a href="#analyze">Analyze</a></li><li><a href="#faceoff">Face-off</a></li><li><a href="#evidence">Evidence</a></li></ul></div>
              <div className="span-2 footer__col"><h3>Method</h3><ul><li><a href="#limits">Limits</a></li><li><a href="#evidence">Window scores</a></li><li><a href="#evidence">Attention</a></li></ul></div>
              <div className="span-2 footer__col"><h3>Inputs</h3><ul><li><a href="#analyze">Test clips</a></li><li><a href="#analyze">Upload</a></li><li><a href="#analyze">Live mic</a></li></ul></div>
            </div>
            <div className="footer__legal">
              <span>© 2025 CloakBreak</span>
              <span>Local demo. No audio leaves the configured backend.</span>
            </div>
          </div>
        </div>
      </footer>
      <audio ref={audioPlayer.audioRef} className="hidden" aria-hidden="true" />
    </>
  );
}
