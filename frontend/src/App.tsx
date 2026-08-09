import { useEffect, useMemo, useState } from "react";
import {
  analyzeImage,
  bootstrapModels,
  comparePipelines,
  deleteExperiment,
  diffExperiments,
  exportExperiment,
  fetchAlgorithms,
  fetchGoals,
  fetchHistoryDashboard,
  fileToBase64,
  getExperiment,
  importExperiment,
  listExperiments,
  parseGoalText,
  patchExperiment,
  runOptimizationStream,
  runPipeline,
  uploadImage,
} from "./api";
import { AIInsightPanel } from "./components/AIInsightPanel";
import { ComparisonView } from "./components/ComparisonView";
import { ExperimentHistory } from "./components/ExperimentHistory";
import { HistoryDashboard } from "./components/HistoryDashboard";
import { ImageUpload } from "./components/ImageUpload";
import { IntermediateCompare } from "./components/IntermediateCompare";
import { MetricsPanel } from "./components/MetricsPanel";
import { OnboardingGuide } from "./components/OnboardingGuide";
import { OptimizationPanel } from "./components/OptimizationPanel";
import { PipelineBuilder } from "./components/PipelineBuilder";
import { VisionPanel } from "./components/VisionPanel";
import type {
  AIAnalysis,
  AIOptimizationSuggestion,
  Algorithm,
  CandidateDraft,
  CompareResponse,
  ExperimentDetail,
  ExperimentDiff,
  ExperimentSummary,
  GoalDefinition,
  HistoryDashboard as HistoryDashboardData,
  ImageInfo,
  OptimizeProgressEvent,
  OptimizeResponse,
  ParsedGoal,
  PipelineRunResponse,
  PipelineStep,
} from "./types";
import { createStep } from "./utils/pipeline";

type Mode = "manual" | "optimize" | "experiments" | "vision";

export default function App() {
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [goals, setGoals] = useState<GoalDefinition[]>([]);
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageInfo, setImageInfo] = useState<ImageInfo | null>(null);
  const [steps, setSteps] = useState<PipelineStep[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [runResult, setRunResult] = useState<PipelineRunResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [optimizeResult, setOptimizeResult] = useState<OptimizeResponse | null>(null);
  const [candidates, setCandidates] = useState<CandidateDraft[]>([
    { name: "Candidate A", steps: [] },
    { name: "Candidate B", steps: [] },
    { name: "Candidate C", steps: [] },
  ]);
  const [mode, setMode] = useState<Mode>("manual");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [goalId, setGoalId] = useState("edge_detection");
  const [strategy, setStrategy] = useState<"grid" | "random" | "bayesian">("random");
  const [weights, setWeights] = useState<Record<string, number>>({});
  const [maxTrials, setMaxTrials] = useState(4);
  const [naturalLanguageGoal, setNaturalLanguageGoal] = useState(
    "写真のザラザラしたノイズを減らして、輪郭はなるべく残したい",
  );
  const [parsedGoal, setParsedGoal] = useState<ParsedGoal | null>(null);
  const [liveAnalysis, setLiveAnalysis] = useState<AIAnalysis | null>(null);
  const [liveSuggestion, setLiveSuggestion] = useState<AIOptimizationSuggestion | null>(null);

  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExperiment, setSelectedExperiment] = useState<ExperimentDetail | null>(null);
  const [experimentDiff, setExperimentDiff] = useState<ExperimentDiff | null>(null);
  const [previewMaxSide, setPreviewMaxSide] = useState(512);
  const [fullResRefine, setFullResRefine] = useState(true);
  const [groundTruthMask, setGroundTruthMask] = useState<string | null>(null);
  const [experimentTags, setExperimentTags] = useState("");
  const [experimentNotes, setExperimentNotes] = useState("");
  const [optimizeProgress, setOptimizeProgress] = useState<OptimizeProgressEvent | null>(null);
  const [intermediateCompare, setIntermediateCompare] = useState<CompareResponse | null>(null);
  const [historyDashboard, setHistoryDashboard] = useState<HistoryDashboardData | null>(null);
  const [filterTag, setFilterTag] = useState("");
  const [filterQuery, setFilterQuery] = useState("");
  const [guideDismissed, setGuideDismissed] = useState(
    () => localStorage.getItem("ailab-guide-dismissed") === "1",
  );

  useEffect(() => {
    Promise.all([fetchAlgorithms(), fetchGoals()])
      .then(([algos, goalList]) => {
        setAlgorithms(algos);
        setGoals(goalList);
        const initial = goalList.find((g) => g.id === "edge_detection") ?? goalList[0];
        if (initial) {
          setGoalId(initial.id);
          setWeights({ ...initial.default_weights });
        }
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const algoById = useMemo(
    () => Object.fromEntries(algorithms.map((a) => [a.id, a])),
    [algorithms],
  );

  function handleGoalChange(nextId: string) {
    setGoalId(nextId);
    const goal = goals.find((g) => g.id === nextId);
    if (goal) setWeights({ ...goal.default_weights });
  }

  function handleWeightChange(key: string, value: number) {
    setWeights((prev) => ({ ...prev, [key]: value }));
  }

  async function handleUpload(file: File) {
    setBusy(true);
    setError(null);
    try {
      const result = await uploadImage(file);
      // Unlock actions before committing preview state. If JPEG preview render
      // were ever to throw, busy must not stay latched from the upload path.
      setBusy(false);
      // Interactive lab uses server preview JPEG (downscaled). Full bytes stay
      // in the API image store under image_id; do not POST the original file
      // base64 here — that ballooned JSON and broke Run Pipeline on Windows.
      setImageBase64(result.preview_base64);
      setImageInfo(result.info);
      setRunResult(null);
      setCompareResult(null);
      setOptimizeResult(null);
    } catch (err) {
      setBusy(false);
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleRun() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    if (steps.length === 0) {
      setError("Pipeline に少なくとも1つの処理を追加してください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await runPipeline(imageBase64, steps);
      setRunResult(result);
      setCompareResult(null);
      setMode("manual");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function assignCurrentToCandidate(index: number) {
    setCandidates((prev) =>
      prev.map((c, i) =>
        i === index
          ? {
              ...c,
              steps: steps.map((s) => ({
                ...s,
                step_id: crypto.randomUUID(),
                parameters: { ...s.parameters },
              })),
            }
          : c,
      ),
    );
  }

  function seedDefaultCandidates() {
    const gray = algoById.grayscale;
    const gaussian = algoById.gaussian;
    const median = algoById.median;
    const canny = algoById.canny;
    const clahe = algoById.clahe;
    if (!gray || !gaussian || !median || !canny || !clahe) return;

    setCandidates([
      {
        name: "Candidate A",
        steps: [createStep(gray), createStep(gaussian), createStep(canny)],
      },
      {
        name: "Candidate B",
        steps: [
          createStep(gray),
          createStep(median),
          createStep(clahe),
          createStep(canny),
        ],
      },
      {
        name: "Candidate C",
        steps: [createStep(gray), createStep(median), createStep(canny)],
      },
    ]);
  }

  async function handleCompare() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    const active = candidates.filter((c) => c.steps.length > 0);
    if (active.length === 0) {
      setError("比較する Candidate に Pipeline を割り当ててください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await comparePipelines(imageBase64, active, true);
      setCompareResult(result);
      setMode("manual");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleOptimize() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    setBusy(true);
    setError(null);
    setOptimizeProgress(null);
    setIntermediateCompare(null);
    try {
      const tags = experimentTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      const result = await runOptimizationStream(
        {
          image_base64: imageBase64,
          goal_id: goalId,
          strategy,
          max_candidates: 8,
          max_trials_per_template: maxTrials,
          weights,
          seed: 42,
          save_experiment: true,
          experiment_name: `${goalId}-${strategy}`,
          tags,
          notes: experimentNotes.trim() || null,
          include_ai: true,
          natural_language_goal: naturalLanguageGoal.trim() || null,
          preview_max_side: previewMaxSide,
          full_res_refine: fullResRefine,
          ground_truth_mask_base64: groundTruthMask,
          supervised_blend: groundTruthMask ? 0.45 : 0,
        },
        (event) => setOptimizeProgress(event),
      );
      setOptimizeResult(result);
      setOptimizeProgress((prev) =>
        prev
          ? {
              ...prev,
              event: "completed",
              best_score: result.candidates[0]?.weighted_score ?? prev.best_score,
              best_name: result.best_by_weighted_score,
              budget_history: result.budget_history ?? prev.budget_history,
            }
          : prev,
      );
      if (result.parsed_goal) {
        setParsedGoal(result.parsed_goal);
        setGoalId(result.parsed_goal.goal_id);
        setWeights({ ...result.parsed_goal.suggested_weights });
        if (result.parsed_goal.suggested_strategy) {
          setStrategy(result.parsed_goal.suggested_strategy as "grid" | "random" | "bayesian");
        }
      }
      if (result.ai_analysis) setLiveAnalysis(result.ai_analysis);
      if (result.ai_optimization_suggestion) {
        setLiveSuggestion(result.ai_optimization_suggestion);
      }
      setMode("optimize");
      await refreshExperiments();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleParseGoal() {
    if (!naturalLanguageGoal.trim()) {
      setError("自然言語の目的を入力してください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await parseGoalText(naturalLanguageGoal, imageBase64);
      setParsedGoal(result.parsed);
      setGoalId(result.parsed.goal_id);
      setWeights({ ...result.parsed.suggested_weights });
      setStrategy(result.parsed.suggested_strategy as "grid" | "random" | "bayesian");
      if (result.optimization_suggestion) {
        setLiveSuggestion(result.optimization_suggestion);
        setMaxTrials(result.optimization_suggestion.max_trials_per_template);
      }
      setMode("optimize");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleAnalyzeImage() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await analyzeImage(imageBase64);
      setLiveAnalysis(result);
      setMode("optimize");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function handleApplySuggestion() {
    if (!liveSuggestion) {
      setError("先に Parse Goal または Optimize を実行してください。");
      return;
    }
    setGoalId(liveSuggestion.goal_id);
    setStrategy(liveSuggestion.strategy as "grid" | "random" | "bayesian");
    setMaxTrials(liveSuggestion.max_trials_per_template);
    setWeights({ ...liveSuggestion.weights });
  }

  function applyOptimizedSteps(rawSteps: OptimizeResponse["candidates"][number]["steps"]) {
    const next = rawSteps.map((s) => ({
      step_id: s.step_id || crypto.randomUUID(),
      algorithm_id: s.algorithm_id,
      parameters: { ...s.parameters },
      enabled: s.enabled ?? true,
    }));
    setSteps(next);
    setSelectedIndex(next.length ? 0 : null);
    setMode("manual");
  }

  async function refreshExperiments() {
    const items = await listExperiments({
      tag: filterTag.trim() || undefined,
      q: filterQuery.trim() || undefined,
    });
    setExperiments(items);
  }

  async function refreshDashboard() {
    const data = await fetchHistoryDashboard();
    setHistoryDashboard(data);
  }

  async function handleSelectExperiment(id: string) {
    setBusy(true);
    setError(null);
    try {
      const detail = await getExperiment(id);
      setSelectedExperiment(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteExperiment(id: string) {
    setBusy(true);
    setError(null);
    try {
      await deleteExperiment(id);
      if (selectedExperiment?.id === id) setSelectedExperiment(null);
      await refreshExperiments();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function handleLoadBestExperiment(detail: ExperimentDetail) {
    const bestName = detail.best_by_weighted_score;
    const best =
      detail.candidates.find((c) => c.name === bestName) ?? detail.candidates[0];
    if (!best) return;
    if (detail.image_base64) {
      setImageBase64(detail.image_base64);
    }
    applyOptimizedSteps(best.steps);
    if (detail.goal_id) {
      setGoalId(detail.goal_id);
      if (detail.weights) setWeights({ ...detail.weights });
    }
  }

  useEffect(() => {
    if (mode === "experiments") {
      refreshExperiments().catch((err: Error) => setError(err.message));
      refreshDashboard().catch(() => undefined);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, filterTag, filterQuery]);

  const evaluation =
    mode === "optimize"
      ? (optimizeResult?.candidates[0]?.evaluation ?? null)
      : compareResult
        ? compareResult.candidates[0]?.evaluation
        : runResult?.evaluation;

  const elapsedMs =
    mode === "optimize"
      ? optimizeResult?.candidates[0]?.total_elapsed_ms
      : compareResult
        ? compareResult.candidates[0]?.total_elapsed_ms
        : runResult?.total_elapsed_ms;

  return (
    <div className="app">
      <header className="hero">
        <div>
          <p className="eyebrow">Phase 4</p>
          <h1>AI Image Processing Lab</h1>
          <p className="lede">
            OCR・検出・セグメンテーション・復元・Plugin まで。最適性は定量評価が決め、AI は解釈のみです。
          </p>
        </div>
        <div className="hero__actions">
          <button
            type="button"
            className={mode === "manual" ? "primary" : undefined}
            onClick={() => setMode("manual")}
          >
            Manual
          </button>
          <button
            type="button"
            className={mode === "optimize" ? "primary" : undefined}
            onClick={() => setMode("optimize")}
          >
            Optimize
          </button>
          <button
            type="button"
            className={mode === "vision" ? "primary" : undefined}
            onClick={() => setMode("vision")}
          >
            Vision
          </button>
          <button
            type="button"
            className={mode === "experiments" ? "primary" : undefined}
            onClick={() => setMode("experiments")}
          >
            Experiments
          </button>
        </div>
      </header>

      {error && <div className="banner banner--error">{error}</div>}

      <OnboardingGuide
        dismissed={guideDismissed}
        onDismiss={() => {
          localStorage.setItem("ailab-guide-dismissed", "1");
          setGuideDismissed(true);
        }}
        onOpenVision={() => setMode("vision")}
        onBootstrapModels={() => {
          setBusy(true);
          bootstrapModels()
            .then(() => setMode("vision"))
            .catch((err: Error) => setError(err.message))
            .finally(() => setBusy(false));
        }}
        onStartOptimize={({ naturalLanguage, goalId: nextGoal }) => {
          setNaturalLanguageGoal(naturalLanguage);
          handleGoalChange(nextGoal);
          setMode("optimize");
        }}
      />

      <div className="layout">
        <ImageUpload
          previewBase64={imageBase64}
          info={imageInfo}
          onUpload={handleUpload}
          busy={busy}
        />
        <MetricsPanel
          evaluation={evaluation ?? null}
          elapsedMs={elapsedMs}
          title={mode === "optimize" ? "Best Candidate Metrics" : "Evaluation"}
        />
      </div>

      {mode === "manual" && (
        <>
          <div className="hero__actions" style={{ marginBottom: "1rem" }}>
            <button type="button" className="primary" disabled={busy} onClick={handleRun}>
              {busy ? "Running…" : "Run Pipeline"}
            </button>
            <button type="button" disabled={busy} onClick={handleCompare}>
              Compare A/B/C
            </button>
          </div>

          <PipelineBuilder
            algorithms={algorithms}
            steps={steps}
            selectedIndex={selectedIndex}
            onChange={setSteps}
            onSelect={setSelectedIndex}
          />

          <section className="panel panel--wide">
            <header className="panel__header">
              <h2>Comparison Slots</h2>
              <p>現在の Pipeline を Candidate に保存して比較できます</p>
            </header>
            <div className="candidate-actions">
              <button type="button" onClick={seedDefaultCandidates}>
                Seed Default Candidates
              </button>
              {candidates.map((candidate, index) => (
                <button
                  key={candidate.name}
                  type="button"
                  onClick={() => assignCurrentToCandidate(index)}
                >
                  Save current → {candidate.name} ({candidate.steps.length} steps)
                </button>
              ))}
            </div>
          </section>

          <ComparisonView
            originalBase64={imageBase64}
            runResult={runResult}
            compareResult={compareResult}
            optimizeResult={optimizeResult}
          />
        </>
      )}

      {mode === "optimize" && (
        <>
          <OptimizationPanel
            goals={goals}
            goalId={goalId}
            strategy={strategy}
            weights={weights}
            maxTrials={maxTrials}
            naturalLanguageGoal={naturalLanguageGoal}
            previewMaxSide={previewMaxSide}
            fullResRefine={fullResRefine}
            groundTruthPreview={groundTruthMask}
            tagsText={experimentTags}
            notes={experimentNotes}
            busy={busy}
            progress={optimizeProgress}
            result={optimizeResult}
            onGoalChange={handleGoalChange}
            onStrategyChange={setStrategy}
            onWeightChange={handleWeightChange}
            onMaxTrialsChange={setMaxTrials}
            onNaturalLanguageChange={setNaturalLanguageGoal}
            onPreviewMaxSideChange={setPreviewMaxSide}
            onFullResRefineChange={setFullResRefine}
            onGroundTruthFile={(file) => {
              if (!file) {
                setGroundTruthMask(null);
                return;
              }
              fileToBase64(file)
                .then(setGroundTruthMask)
                .catch((err: Error) => setError(err.message));
            }}
            onTagsChange={setExperimentTags}
            onNotesChange={setExperimentNotes}
            onParseGoal={handleParseGoal}
            onAnalyze={handleAnalyzeImage}
            onApplySuggestion={handleApplySuggestion}
            onRun={handleOptimize}
            onApplyPipeline={applyOptimizedSteps}
          />
          {optimizeResult && (
            <IntermediateCompare
              imageBase64={imageBase64}
              candidates={optimizeResult.candidates}
              busy={busy}
              compare={intermediateCompare}
              onCompare={async (leftName, rightName) => {
                if (!imageBase64) return;
                const left = optimizeResult.candidates.find((c) => c.name === leftName);
                const right = optimizeResult.candidates.find((c) => c.name === rightName);
                if (!left || !right) return;
                setBusy(true);
                setError(null);
                try {
                  const result = await comparePipelines(
                    imageBase64,
                    [
                      { name: left.name, steps: left.steps },
                      { name: right.name, steps: right.steps },
                    ],
                    true,
                  );
                  setIntermediateCompare(result);
                } catch (err) {
                  setError(err instanceof Error ? err.message : String(err));
                } finally {
                  setBusy(false);
                }
              }}
            />
          )}
          {!optimizeResult && (liveAnalysis || parsedGoal || liveSuggestion) && (
            <AIInsightPanel
              analysis={liveAnalysis}
              parsedGoal={parsedGoal}
              suggestion={liveSuggestion}
              aiMode={liveAnalysis?.mode}
            />
          )}
          <ComparisonView
            originalBase64={imageBase64}
            runResult={runResult}
            compareResult={compareResult}
            optimizeResult={optimizeResult}
          />
        </>
      )}

      {mode === "vision" && (
        <>
          <PipelineBuilder
            algorithms={algorithms}
            steps={steps}
            selectedIndex={selectedIndex}
            onChange={setSteps}
            onSelect={setSelectedIndex}
          />
          <VisionPanel
            imageBase64={imageBase64}
            steps={steps}
            busy={busy}
            onBusy={setBusy}
            onError={setError}
            onAlgorithmsChanged={() => {
              fetchAlgorithms()
                .then(setAlgorithms)
                .catch((err: Error) => setError(err.message));
            }}
          />
        </>
      )}

      {mode === "experiments" && (
        <>
          <HistoryDashboard
            data={historyDashboard}
            busy={busy}
            onRefresh={() => {
              refreshDashboard().catch((err: Error) => setError(err.message));
            }}
          />
          <ExperimentHistory
          items={experiments}
          selected={selectedExperiment}
          busy={busy}
          diff={experimentDiff}
          filterTag={filterTag}
          filterQuery={filterQuery}
          onFilterTagChange={setFilterTag}
          onFilterQueryChange={setFilterQuery}
          onRefresh={() => {
            refreshExperiments().catch((err: Error) => setError(err.message));
          }}
          onSelect={(id) => {
            setExperimentDiff(null);
            handleSelectExperiment(id).then(() => {
              getExperiment(id)
                .then((detail) => {
                  setExperimentTags((detail.tags ?? []).join(", "));
                })
                .catch(() => undefined);
            });
          }}
          onDelete={handleDeleteExperiment}
          onLoadBest={handleLoadBestExperiment}
          onExport={async (id) => {
            try {
              const blob = await exportExperiment(id);
              const url = URL.createObjectURL(blob);
              const a = document.createElement("a");
              a.href = url;
              a.download = `experiment-${id}.zip`;
              a.click();
              URL.revokeObjectURL(url);
            } catch (err) {
              setError(err instanceof Error ? err.message : String(err));
            }
          }}
          onImport={async (file) => {
            setBusy(true);
            try {
              const imported = await importExperiment(file);
              await refreshExperiments();
              await refreshDashboard();
              await handleSelectExperiment(imported.id);
            } catch (err) {
              setError(err instanceof Error ? err.message : String(err));
            } finally {
              setBusy(false);
            }
          }}
          onSaveMeta={async (id, tags, notes) => {
            setBusy(true);
            try {
              await patchExperiment(id, { tags, notes });
              await refreshExperiments();
              await refreshDashboard();
              await handleSelectExperiment(id);
            } catch (err) {
              setError(err instanceof Error ? err.message : String(err));
            } finally {
              setBusy(false);
            }
          }}
          onDiff={async (leftId, rightId) => {
            setBusy(true);
            try {
              const result = await diffExperiments(leftId, rightId);
              setExperimentDiff(result);
            } catch (err) {
              setError(err instanceof Error ? err.message : String(err));
            } finally {
              setBusy(false);
            }
          }}
        />
        </>
      )}
    </div>
  );
}
