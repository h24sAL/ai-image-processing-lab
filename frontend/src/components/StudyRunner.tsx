import type { RunDetail, StudyDetail } from "../types";

interface Props {
  study: StudyDetail | null;
  latestRuns: RunDetail[];
  busy: boolean;
  onRun: () => void;
}

export function StudyRunner({ study, latestRuns, busy, onRun }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Study Runner</h2>
        <p>search split で候補集計し、validation/test に replay</p>
      </header>
      {!study ? (
        <p className="muted">先に Study を作成してください。</p>
      ) : (
        <>
          <p className="muted mono">
            study={study.name} · seeds={study.seeds.join(", ")}
          </p>
          <button type="button" className="primary" disabled={busy} onClick={onRun}>
            {busy ? "Running…" : "Run Study"}
          </button>
          {latestRuns.length > 0 && (
            <ul className="dash-list" style={{ marginTop: "0.75rem" }}>
              {latestRuns.map((run) => (
                <li key={run.id}>
                  <span>seed {run.seed}</span>
                  <strong>{run.selected_pipeline_label || "pipeline selected"}</strong>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
