import type { GoalDefinition, SplitPolicy, StudyDetail } from "../types";

interface Props {
  goals: GoalDefinition[];
  selectedStudy: StudyDetail | null;
  selectedDatasetId: string;
  goalId: string;
  strategy: "grid" | "random" | "bayesian";
  splitPolicy: SplitPolicy;
  maxTrials: number;
  busy: boolean;
  onGoalChange: (value: string) => void;
  onStrategyChange: (value: "grid" | "random" | "bayesian") => void;
  onMaxTrialsChange: (value: number) => void;
  onCreate: () => void;
}

export function StudyBuilder({
  goals,
  selectedStudy,
  selectedDatasetId,
  goalId,
  strategy,
  splitPolicy,
  maxTrials,
  busy,
  onGoalChange,
  onStrategyChange,
  onMaxTrialsChange,
  onCreate,
}: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Study Builder</h2>
        <p>dataset と goal から reproducible study を定義</p>
      </header>
      <p className="muted mono">dataset={selectedDatasetId || "none selected"}</p>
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
      <button type="button" disabled={busy || !selectedDatasetId} onClick={onCreate}>
        Create Study
      </button>
      {selectedStudy && (
        <p className="muted mono" style={{ marginTop: "0.75rem" }}>
          current study: {selectedStudy.name} ({selectedStudy.status})
        </p>
      )}
    </section>
  );
}
