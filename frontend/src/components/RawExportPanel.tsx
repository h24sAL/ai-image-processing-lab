interface Props {
  runId: string | null;
  busy: boolean;
  onExport: (format: "json" | "csv" | "parquet") => void;
}

export function RawExportPanel({ runId, busy, onExport }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Raw Export</h2>
        <p>run raw results を export</p>
      </header>
      {!runId ? (
        <p className="muted">Run を選択してください。</p>
      ) : (
        <div className="candidate-actions">
          <button type="button" disabled={busy} onClick={() => onExport("json")}>
            Export JSON
          </button>
          <button type="button" disabled={busy} onClick={() => onExport("csv")}>
            Export CSV
          </button>
          <button type="button" disabled={busy} onClick={() => onExport("parquet")}>
            Export Parquet
          </button>
        </div>
      )}
    </section>
  );
}
