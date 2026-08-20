import type { RunDetail, RunRecord } from "../types";
import { formatMetric } from "../utils/pipeline";

interface Props {
  run: RunDetail | null;
}

function collectUnavailableReasons(records: RunRecord[]): string[] {
  const reasons = new Set<string>();
  for (const rec of records) {
    const details = rec.evaluation?.metric_details;
    if (!details) continue;
    for (const detail of Object.values(details)) {
      if (detail.status === "unavailable" || detail.status === "error") {
        const note = detail.note || detail.status;
        reasons.add(`${detail.id || detail.label}: ${note}`);
      }
    }
  }
  return [...reasons].slice(0, 12);
}

export function StudyResultsView({ run }: Props) {
  const unavailableReasons = run ? collectUnavailableReasons(run.raw_records) : [];
  const repro = run?.reproducibility_comparison;

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Study Results</h2>
        <p>split ごとの aggregate metrics</p>
      </header>
      {!run ? (
        <p className="muted">Run を選択すると集計結果が表示されます。</p>
      ) : (
        <>
          {run.run_kind && (
            <p className="muted mono">
              run_kind={run.run_kind}
              {run.rerun_of ? ` · rerun_of=${run.rerun_of}` : ""}
            </p>
          )}
          {(run as { dataset_metrics?: Record<string, unknown> }).dataset_metrics && (
            <div className="dashboard-card" style={{ marginBottom: "0.75rem" }}>
              <h3>Dataset-level COCOeval (official)</h3>
              <p className="muted">
                Primary research detection metric uses pycocotools once per split.
                Per-image AP averages are diagnostic / proxy only — not COCO mAP.
              </p>
              <pre className="mono" style={{ whiteSpace: "pre-wrap", fontSize: "0.75rem" }}>
                {JSON.stringify((run as { dataset_metrics?: unknown }).dataset_metrics, null, 2)}
              </pre>
            </div>
          )}
          <p className="muted">
            Warning: metrics labeled proxy / in-house / per-image mean must not be reported as
            official COCO AP in research conclusions.
          </p>
          {repro && (
            <div className="dashboard-card" style={{ marginBottom: "0.75rem" }}>
              <h3>Reproducibility comparison</h3>
              <p className="muted mono">
                artifact matches={String(repro.exact_artifact_hash_matches ?? "—")} · mismatches=
                {String(repro.artifact_hash_mismatches ?? "—")} · within_tolerance=
                {String(repro.within_tolerance ?? "—")}
              </p>
            </div>
          )}
          {unavailableReasons.length > 0 && (
            <div style={{ marginBottom: "0.75rem" }}>
              <p className="muted">Unavailable metric reasons (from metric_details):</p>
              <ul className="dash-list dash-list--wide">
                {unavailableReasons.map((reason) => (
                  <li key={reason}>
                    <span className="mono">{reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="dashboard-grid">
            {run.split_aggregates.map((aggregate) => (
              <div key={aggregate.split} className="dashboard-card">
                <h3>{aggregate.split}</h3>
                {aggregate.coverage && (
                  <p className="muted mono" style={{ marginBottom: "0.5rem" }}>
                    coverage total_records=
                    {String((aggregate.coverage as { total_records?: number }).total_records ?? "—")}
                  </p>
                )}
                <ul className="dash-list dash-list--wide">
                  {Object.entries(aggregate.metrics).map(([metric, stat]) => (
                    <li key={metric}>
                      <span>{metric}</span>
                      <strong>{formatMetric(stat.mean ?? undefined)}</strong>
                      <span className="muted mono">
                        median {formatMetric(stat.median ?? undefined)} · CI [
                        {formatMetric(stat.ci95_low ?? undefined)},{" "}
                        {formatMetric(stat.ci95_high ?? undefined)}]
                        {stat.valid_count != null || stat.unavailable_count != null
                          ? ` · valid=${stat.valid_count ?? "—"} unavail=${stat.unavailable_count ?? "—"}`
                          : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
