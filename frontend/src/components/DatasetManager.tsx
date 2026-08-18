import type { DatasetDetail, DatasetSummary } from "../types";

interface Props {
  items: DatasetSummary[];
  selected: DatasetDetail | null;
  busy: boolean;
  draftName: string;
  draftDescription: string;
  onDraftNameChange: (value: string) => void;
  onDraftDescriptionChange: (value: string) => void;
  onSelect: (id: string) => void;
  onCreateFromCurrent: () => void;
  onRefresh: () => void;
}

export function DatasetManager({
  items,
  selected,
  busy,
  draftName,
  draftDescription,
  onDraftNameChange,
  onDraftDescriptionChange,
  onSelect,
  onCreateFromCurrent,
  onRefresh,
}: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Dataset Manager</h2>
        <p>current image から dataset item を作成</p>
      </header>
      <label className="field">
        Dataset Name
        <input value={draftName} onChange={(e) => onDraftNameChange(e.target.value)} />
      </label>
      <label className="field">
        Description
        <textarea rows={2} value={draftDescription} onChange={(e) => onDraftDescriptionChange(e.target.value)} />
      </label>
      <div className="candidate-actions">
        <button type="button" disabled={busy} onClick={onCreateFromCurrent}>
          Add Dataset From Current Image
        </button>
        <button type="button" disabled={busy} onClick={onRefresh}>
          Refresh
        </button>
      </div>
      <ul className="history-list">
        {items.map((item) => (
          <li key={item.id}>
            <button
              type="button"
              className={selected?.id === item.id ? "history-item history-item--active" : "history-item"}
              onClick={() => onSelect(item.id)}
            >
              <strong>{item.name}</strong>
              <span className="muted mono">
                {item.image_count} images · groups {item.group_count} · v{item.version}
              </span>
            </button>
          </li>
        ))}
        {items.length === 0 && <li className="muted">Dataset はまだありません。</li>}
      </ul>
    </section>
  );
}
