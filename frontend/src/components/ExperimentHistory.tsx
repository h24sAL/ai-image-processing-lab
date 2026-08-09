import { useState } from "react";
import type { ExperimentDetail, ExperimentDiff, ExperimentSummary } from "../types";
import { experimentReportUrl, toDataUrl } from "../api";

interface Props {
  items: ExperimentSummary[];
  selected: ExperimentDetail | null;
  busy: boolean;
  diff: ExperimentDiff | null;
  filterTag: string;
  filterQuery: string;
  onFilterTagChange: (value: string) => void;
  onFilterQueryChange: (value: string) => void;
  onRefresh: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onLoadBest: (detail: ExperimentDetail) => void;
  onExport: (id: string) => void;
  onImport: (file: File) => void;
  onDiff: (leftId: string, rightId: string) => void;
  onSaveMeta: (id: string, tags: string[], notes: string) => void;
}

export function ExperimentHistory({
  items,
  selected,
  busy,
  diff,
  filterTag,
  filterQuery,
  onFilterTagChange,
  onFilterQueryChange,
  onRefresh,
  onSelect,
  onDelete,
  onLoadBest,
  onExport,
  onImport,
  onDiff,
  onSaveMeta,
}: Props) {
  const [compareId, setCompareId] = useState("");
  const [editTags, setEditTags] = useState("");
  const [editNotes, setEditNotes] = useState("");

  function selectAndSync(id: string) {
    onSelect(id);
  }

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Experiment History</h2>
        <p>タグ / メモ / 差分 / ZIP / HTMLレポート</p>
      </header>

      <div className="history-filters">
        <label className="field">
          Tag filter
          <input
            value={filterTag}
            placeholder="noise"
            onChange={(e) => onFilterTagChange(e.target.value)}
          />
        </label>
        <label className="field">
          Search
          <input
            value={filterQuery}
            placeholder="memo / goal / name"
            onChange={(e) => onFilterQueryChange(e.target.value)}
          />
        </label>
        <button type="button" disabled={busy} onClick={onRefresh}>
          Refresh
        </button>
        <label className="upload-inline">
          Import ZIP
          <input
            type="file"
            accept=".zip,application/zip"
            disabled={busy}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onImport(file);
              e.currentTarget.value = "";
            }}
          />
        </label>
      </div>

      <div className="history-layout">
        <ul className="history-list">
          {items.length === 0 && <li className="muted">保存された実験はまだありません。</li>}
          {items.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                className={
                  selected?.id === item.id ? "history-item history-item--active" : "history-item"
                }
                onClick={() => {
                  setEditTags((item.tags ?? []).join(", "));
                  setEditNotes(item.notes ?? "");
                  selectAndSync(item.id);
                }}
              >
                <strong>{item.name ?? item.id.slice(0, 8)}</strong>
                <span className="muted mono">
                  {item.goal_id} · {item.strategy} · score{" "}
                  {item.best_weighted_score?.toFixed(1) ?? "-"}
                </span>
                {(item.tags ?? []).length > 0 && (
                  <span className="tag-row">
                    {item.tags!.map((t) => (
                      <span key={t} className="tag">
                        {t}
                      </span>
                    ))}
                  </span>
                )}
                <span className="muted">{item.created_at}</span>
              </button>
            </li>
          ))}
        </ul>

        <div className="history-detail">
          {!selected && <p className="muted">左の実験を選択してください。</p>}
          {selected && (
            <>
              <h3>{selected.name ?? selected.id}</h3>
              <p className="muted mono">
                goal={selected.goal_id} / strategy={selected.strategy} / best=
                {selected.best_by_weighted_score}
              </p>
              {selected.image_hash && (
                <p className="muted mono">image_hash={selected.image_hash}</p>
              )}
              {selected.image_base64 && (
                <div className="preview">
                  <img src={toDataUrl(selected.image_base64)} alt="experiment input" />
                </div>
              )}

              <label className="field">
                Tags
                <input
                  value={editTags}
                  onChange={(e) => setEditTags(e.target.value)}
                  placeholder="noise, ocr"
                />
              </label>
              <label className="field">
                Notes
                <textarea
                  rows={3}
                  value={editNotes}
                  onChange={(e) => setEditNotes(e.target.value)}
                />
              </label>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  onSaveMeta(
                    selected.id,
                    editTags
                      .split(",")
                      .map((t) => t.trim())
                      .filter(Boolean),
                    editNotes,
                  )
                }
              >
                Save Tags / Notes
              </button>

              <div className="candidate-actions">
                <button type="button" onClick={() => onLoadBest(selected)}>
                  Load best into Builder
                </button>
                <button type="button" onClick={() => onExport(selected.id)}>
                  Export ZIP
                </button>
                <a
                  className="button-link"
                  href={experimentReportUrl(selected.id)}
                  target="_blank"
                  rel="noreferrer"
                >
                  Open HTML Report
                </a>
                <button type="button" className="danger" onClick={() => onDelete(selected.id)}>
                  Delete
                </button>
              </div>

              <div className="diff-box">
                <label className="field">
                  Diff against
                  <select value={compareId} onChange={(e) => setCompareId(e.target.value)}>
                    <option value="">Select experiment…</option>
                    {items
                      .filter((i) => i.id !== selected.id)
                      .map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.name ?? item.id.slice(0, 8)} (
                          {item.best_weighted_score?.toFixed(1)})
                        </option>
                      ))}
                  </select>
                </label>
                <button
                  type="button"
                  disabled={!compareId || busy}
                  onClick={() => onDiff(selected.id, compareId)}
                >
                  Compare Diff
                </button>
              </div>

              {diff && (
                <div className="ai-card">
                  <h3>Diff Result</h3>
                  <p className="mono">
                    score Δ {diff.score_delta.delta?.toFixed(2) ?? "-"} · same image:{" "}
                    {String(diff.same_input_image)} · same goal: {String(diff.same_goal)}
                  </p>
                  <ul className="note-list">
                    {Object.entries(diff.metric_delta)
                      .slice(0, 8)
                      .map(([key, value]) => (
                        <li key={key}>
                          {key}: {value.left ?? "-"} → {value.right ?? "-"} (Δ{" "}
                          {value.delta?.toFixed?.(3) ?? value.delta ?? "-"})
                        </li>
                      ))}
                  </ul>
                </div>
              )}

              <div className="compare-grid compare-grid--compact">
                {selected.candidates.slice(0, 6).map((c) => (
                  <article key={c.name} className="compare-card">
                    <h3>
                      {c.name} {c.is_pareto_optimal ? "★" : ""}
                    </h3>
                    {c.output_base64 && (
                      <img src={toDataUrl(c.output_base64)} alt={c.name} />
                    )}
                    <p>score {c.weighted_score.toFixed(1)}</p>
                  </article>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
