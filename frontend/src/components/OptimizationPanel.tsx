import { useMemo } from "react";
import type {
  GoalDefinition,
  OptimizeProgressEvent,
  OptimizeResponse,
} from "../types";
import { AIInsightPanel } from "./AIInsightPanel";
import { BudgetChart } from "./BudgetChart";
import { ParetoChart } from "./ParetoChart";
import { toDataUrl } from "../api";

interface Props {
  goals: GoalDefinition[];
  goalId: string;
  strategy: "grid" | "random" | "bayesian";
  weights: Record<string, number>;
  maxTrials: number;
  naturalLanguageGoal: string;
  previewMaxSide: number;
  fullResRefine: boolean;
  groundTruthPreview: string | null;
  tagsText: string;
  notes: string;
  busy: boolean;
  progress: OptimizeProgressEvent | null;
  result: OptimizeResponse | null;
  onGoalChange: (goalId: string) => void;
  onStrategyChange: (strategy: "grid" | "random" | "bayesian") => void;
  onWeightChange: (key: string, value: number) => void;
  onMaxTrialsChange: (value: number) => void;
  onNaturalLanguageChange: (value: string) => void;
  onPreviewMaxSideChange: (value: number) => void;
  onFullResRefineChange: (value: boolean) => void;
  onGroundTruthFile: (file: File | null) => void;
  onTagsChange: (value: string) => void;
  onNotesChange: (value: string) => void;
  onParseGoal: () => void;
  onAnalyze: () => void;
  onApplySuggestion: () => void;
  onRun: () => void;
  onApplyPipeline: (steps: OptimizeResponse["candidates"][number]["steps"]) => void;
}

export function OptimizationPanel({
  goals,
  goalId,
  strategy,
  weights,
  maxTrials,
  naturalLanguageGoal,
  previewMaxSide,
  fullResRefine,
  groundTruthPreview,
  tagsText,
  notes,
  busy,
  progress,
  result,
  onGoalChange,
  onStrategyChange,
  onWeightChange,
  onMaxTrialsChange,
  onNaturalLanguageChange,
  onPreviewMaxSideChange,
  onFullResRefineChange,
  onGroundTruthFile,
  onTagsChange,
  onNotesChange,
  onParseGoal,
  onAnalyze,
  onApplySuggestion,
  onRun,
  onApplyPipeline,
}: Props) {
  const goal = goals.find((g) => g.id === goalId) ?? null;
  const objectives = goal?.objectives ?? [];

  const paretoAxes = useMemo(() => {
    if (objectives.length >= 2) {
      return {
        xKey: objectives[0].id,
        yKey: objectives[1].id,
        xLabel: objectives[0].label,
        yLabel: objectives[1].label,
      };
    }
    return null;
  }, [objectives]);

  const groupedGoals = useMemo(() => {
    return goals.reduce<Record<string, GoalDefinition[]>>((acc, g) => {
      (acc[g.category] ??= []).push(g);
      return acc;
    }, {});
  }, [goals]);

  const budgetHistory = result?.budget_history ?? progress?.budget_history ?? [];

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>AI Optimization Mode</h2>
        <p>
          自然言語で目的を指定 → 探索・定量評価 → AI が結果を解釈。最適性はスコアが決めます。
        </p>
      </header>

      <div className="optimize-grid">
        <div className="optimize-controls">
          <label className="field">
            Natural Language Goal
            <textarea
              rows={3}
              value={naturalLanguageGoal}
              placeholder="例: 写真のザラザラしたノイズを減らして、輪郭はなるべく残したい"
              onChange={(e) => onNaturalLanguageChange(e.target.value)}
            />
          </label>
          <div className="candidate-actions">
            <button type="button" disabled={busy} onClick={onParseGoal}>
              Parse Goal
            </button>
            <button type="button" disabled={busy} onClick={onAnalyze}>
              Analyze Image
            </button>
            <button type="button" disabled={busy} onClick={onApplySuggestion}>
              Apply AI Suggestion
            </button>
          </div>

          <label className="field">
            Goal
            <select value={goalId} onChange={(e) => onGoalChange(e.target.value)}>
              {Object.entries(groupedGoals).map(([category, items]) => (
                <optgroup key={category} label={category}>
                  {items.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.name}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>

          {goal && (
            <p className="muted">
              {goal.description}
              {goal.profile ? ` / profile: ${goal.profile}` : ""}
            </p>
          )}

          <label className="field">
            Search Strategy
            <select
              value={strategy}
              onChange={(e) =>
                onStrategyChange(e.target.value as "grid" | "random" | "bayesian")
              }
            >
              <option value="random">Random Search</option>
              <option value="grid">Grid Search</option>
              <option value="bayesian">Bayesian (scikit-optimize)</option>
            </select>
          </label>

          <label className="field">
            Trials / Template
            <input
              type="number"
              min={1}
              max={20}
              value={maxTrials}
              onChange={(e) => onMaxTrialsChange(Number(e.target.value))}
            />
          </label>

          <label className="field">
            Preview Max Side (fast search)
            <input
              type="number"
              min={128}
              max={2048}
              step={64}
              value={previewMaxSide}
              onChange={(e) => onPreviewMaxSideChange(Number(e.target.value))}
            />
          </label>

          <label className="field field--check">
            <input
              type="checkbox"
              checked={fullResRefine}
              onChange={(e) => onFullResRefineChange(e.target.checked)}
            />
            Full-res refine top candidates
          </label>

          <label className="field">
            Experiment Tags
            <input
              value={tagsText}
              placeholder="noise, ocr, defect"
              onChange={(e) => onTagsChange(e.target.value)}
            />
          </label>
          <label className="field">
            Memo / Notes
            <textarea
              rows={2}
              value={notes}
              placeholder="実験メモ（何を試したか）"
              onChange={(e) => onNotesChange(e.target.value)}
            />
          </label>

          <label className="field">
            Ground Truth Mask (optional)
            <input
              type="file"
              accept="image/png,image/jpeg,image/bmp,image/webp"
              onChange={(e) => onGroundTruthFile(e.target.files?.[0] ?? null)}
            />
          </label>
          {groundTruthPreview && (
            <div className="preview">
              <img src={toDataUrl(groundTruthPreview)} alt="ground truth mask" />
            </div>
          )}
          <p className="muted">
            正解マスクがあると Precision / Recall / F1 / IoU / Dice をスコアに反映します。
          </p>

          <div className="weights">
            <h3>Objective Weights</h3>
            {objectives.map((obj) => (
              <label key={obj.id} className="field">
                {obj.label} <span className="muted mono">({obj.metric})</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round((weights[obj.id] ?? 0) * 100)}
                  onChange={(e) => onWeightChange(obj.id, Number(e.target.value) / 100)}
                />
                <span className="muted mono">
                  {((weights[obj.id] ?? 0) * 100).toFixed(0)}%
                </span>
              </label>
            ))}
          </div>

          <button type="button" className="primary" disabled={busy} onClick={onRun}>
            {busy ? "Searching…" : "Run Optimization"}
          </button>
        </div>

        <div className="optimize-results">
          {(busy || budgetHistory.length > 0) && (
            <BudgetChart history={budgetHistory} progress={progress} />
          )}

          {!result && !busy && (
            <p className="muted">最適化を実行すると候補と Pareto Front が表示されます。</p>
          )}
          {result && (
            <>
              <div className="optimize-summary">
                <div>
                  <dt>{result.candidates[0]?.candidate_label === "Heuristic Candidate" || (result.candidates[0]?.scoring?.profile === "heuristic") ? "Heuristic Candidate" : "Top Candidate"}</dt>
                  <dd>{result.best_by_weighted_score ?? "-"}</dd>
                </div>
                <div>
                  <dt>Evaluated</dt>
                  <dd>{result.trials_evaluated}</dd>
                </div>
                <div>
                  <dt>Backend</dt>
                  <dd className="mono">{result.search_backend ?? "-"}</dd>
                </div>
                <div>
                  <dt>Budget</dt>
                  <dd>
                    {result.total_budget ?? "-"} / {(result.elapsed_ms ?? 0).toFixed(0)} ms
                  </dd>
                </div>
              </div>

              {paretoAxes && result.candidates.length > 0 && (
                <ParetoChart
                  candidates={result.candidates}
                  xKey={paretoAxes.xKey}
                  yKey={paretoAxes.yKey}
                  xLabel={paretoAxes.xLabel}
                  yLabel={paretoAxes.yLabel}
                />
              )}

              <div className="score-list">
                {result.candidates.map((c) => (
                  <article
                    key={c.name}
                    className={
                      c.name === result.ai_recommendation?.recommended_candidate
                        ? "score-card score-card--recommended"
                        : c.is_pareto_optimal
                          ? "score-card score-card--pareto"
                          : "score-card"
                    }
                  >
                    <header>
                      <h3>
                        {c.candidate_label ? `${c.candidate_label} · ` : ""}
                        {c.name}
                        {c.is_pareto_optimal ? " · Pareto" : ""}
                        {c.name === result.ai_recommendation?.recommended_candidate
                          ? " · AI推奨"
                          : ""}
                      </h3>
                      <strong>{c.weighted_score.toFixed(1)}</strong>
                    </header>
                    <p className="muted mono">{c.template.join(" → ")}</p>
                    {c.output_base64 && (
                      <img src={toDataUrl(c.output_base64)} alt={c.name} />
                    )}
                    <ul className="obj-scores">
                      {Object.entries(c.objective_scores).map(([key, value]) => (
                        <li key={key}>
                          <span>{key}</span>
                          <div className="bar">
                            <span style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
                          </div>
                          <strong>{value.toFixed(1)}</strong>
                        </li>
                      ))}
                    </ul>
                    <p className="muted mono">{c.total_elapsed_ms.toFixed(1)} ms</p>
                    <button type="button" onClick={() => onApplyPipeline(c.steps)}>
                      Apply to Pipeline Builder
                    </button>
                  </article>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      <AIInsightPanel
        aiMode={result?.ai_mode}
        analysis={result?.ai_analysis}
        recommendation={result?.ai_recommendation}
        explanation={result?.ai_explanation}
        suggestion={result?.ai_optimization_suggestion}
        parsedGoal={result?.parsed_goal}
      />
    </section>
  );
}
