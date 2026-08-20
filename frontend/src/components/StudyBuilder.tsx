import type { EvaluationDomain, GoalDefinition, SplitPolicy, StudyDetail } from "../types";
import { EVALUATION_DOMAINS } from "../types";
import { isStudyEditLocked, lifecycleLabel } from "../utils/studyLifecycle";

interface Props {
  goals: GoalDefinition[];
  selectedStudy: StudyDetail | null;
  selectedDatasetId: string;
  goalId: string;
  strategy: "grid" | "random" | "bayesian";
  profile: string;
  evaluationDomain: string;
  splitPolicy: SplitPolicy;
  maxTrials: number;
  busy: boolean;
  onGoalChange: (value: string) => void;
  onStrategyChange: (value: "grid" | "random" | "bayesian") => void;
  onProfileChange: (value: string) => void;
  onEvaluationDomainChange: (value: string) => void;
  onMaxTrialsChange: (value: number) => void;
  onCreate: () => void;
}

export function StudyBuilder({
  goals,
  selectedStudy,
  selectedDatasetId,
  goalId,
  strategy,
  profile,
  evaluationDomain,
  splitPolicy,
  maxTrials,
  busy,
  onGoalChange,
  onStrategyChange,
  onProfileChange,
  onEvaluationDomainChange,
  onMaxTrialsChange,
  onCreate,
}: Props) {
  const selectedLocked = isStudyEditLocked(selectedStudy);
  const lifecycle = selectedStudy?.lifecycle_state ?? selectedStudy?.status;
  const goalDefault = goals.find((g) => g.id === goalId)?.evaluation_domain;

  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Study Builder</h2>
        <p>dataset と goal から reproducible study を定義</p>
      </header>
      <p className="muted mono">dataset={selectedDatasetId || "none selected"}</p>
      {selectedStudy && (
        <p className="lifecycle-badge" title={lifecycle ?? undefined}>
          {lifecycleLabel(lifecycle)}
        </p>
      )}
      <label className="field">
        Profile
        <select value={profile} onChange={(e) => onProfileChange(e.target.value)}>
          <option value="research_exact">research_exact (default)</option>
          <option value="realtime">realtime (explicit)</option>
        </select>
      </label>
      <p className="muted">
        research_exact = full-res, processing_speed not in score, research_strict
      </p>
      <label className="field">
        Goal
        <select value={goalId} onChange={(e) => onGoalChange(e.target.value)}>
          {goals.map((goal) => (
            <option key={goal.id} value={goal.id}>
              {goal.name}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        Evaluation domain
        <select
          value={evaluationDomain}
          onChange={(e) => onEvaluationDomainChange(e.target.value)}
        >
          {EVALUATION_DOMAINS.map((domain: EvaluationDomain) => (
            <option key={domain} value={domain}>
              {domain}
              {goalDefault === domain ? " (goal default)" : ""}
            </option>
          ))}
        </select>
      </label>
      <p className="muted">
        COCOeval / detection_eval は domain=detection のときのみ。その他は対応メトリクスのみ。
      </p>
      <label className="field">
        Strategy
        <select value={strategy} onChange={(e) => onStrategyChange(e.target.value as "grid" | "random" | "bayesian")}>
          <option value="random">Random</option>
          <option value="grid">Grid</option>
          <option value="bayesian">Bayesian</option>
        </select>
      </label>
      <label className="field">
        Trials / Template
        <input type="number" min={1} max={20} value={maxTrials} onChange={(e) => onMaxTrialsChange(Number(e.target.value))} />
      </label>
      <p className="muted mono">
        split search={splitPolicy.search_ratio} / val={splitPolicy.validation_ratio} / test=
        {splitPolicy.test_ratio}
      </p>
      {selectedLocked && (
        <p className="muted">
          Selected study is locked ({lifecycleLabel(lifecycle)}). Use New Study Version in Runner to
          fork, or Create Study below for a fresh study.
        </p>
      )}
      <button type="button" disabled={busy || !selectedDatasetId} onClick={onCreate}>
        Create Study
      </button>
      {selectedStudy && (
        <p className="muted mono" style={{ marginTop: "0.75rem" }}>
          current study: {selectedStudy.name} · v{selectedStudy.version ?? 1} ·{" "}
          {selectedStudy.profile ?? "research_exact"} · domain=
          {selectedStudy.evaluation_domain ?? "—"} ({selectedStudy.status})
        </p>
      )}
    </section>
  );
}
