import type { RunSummary, StudyComparison } from "../types";
import { StatSummaryPanel } from "./StatSummaryPanel";

interface Props {
  runs: RunSummary[];
  leftRunId: string;
  rightRunId: string;
  comparisons: StudyComparison[];
  busy: boolean;
  onLeftChange: (value: string) => void;
  onRightChange: (value: string) => void;
  onCompare: () => void;
}

export function StudyComparisonView({
  runs,
  leftRunId,
  rightRunId,
  comparisons,
  busy,
  onLeftChange,
  onRightChange,
  onCompare,
}: Props) {
  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Study Comparison</h2>
        <p>paired comparison on saved raw run results</p>
      </header>
      <div className="candidate-actions">
        <label className="field">
          Left Run
          <select value={leftRunId} onChange={(e) => onLeftChange(e.target.value)}>
            <option value="">Select…</option>
            {runs.map((run) => (
              <option key={run.id} value={run.id}>
                {run.id.slice(0, 8)} / seed {run.seed}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Right Run
          <select value={rightRunId} onChange={(e) => onRightChange(e.target.value)}>
            <option value="">Select…</option>
            {runs.map((run) => (
              <option key={run.id} value={run.id}>
                {run.id.slice(0, 8)} / seed {run.seed}
              </option>
            ))}
          </select>
        </label>
        <button type="button" disabled={busy || !leftRunId || !rightRunId} onClick={onCompare}>
          Compare Runs
        </button>
      </div>
      <StatSummaryPanel comparisons={comparisons} />
    </section>
  );
}
