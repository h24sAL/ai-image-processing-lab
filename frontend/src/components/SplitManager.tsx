import type { SplitPolicy, SplitPreview } from "../types";

interface Props {
  policy: SplitPolicy;
  preview: SplitPreview | null;
  busy: boolean;
  onPolicyChange: (patch: Partial<SplitPolicy>) => void;
  onPreview: () => void;
}

export function SplitManager({ policy, preview, busy, onPolicyChange, onPreview }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Split Manager</h2>
        <p>search / validation / test を backend で固定</p>
      </header>
      <label className="field">
        Search Ratio
        <input
          type="number"
          min={0}
          max={1}
          step={0.05}
          value={policy.search_ratio}
          onChange={(e) => onPolicyChange({ search_ratio: Number(e.target.value) })}
        />
      </label>
      <label className="field">
        Validation Ratio
        <input
          type="number"
          min={0}
          max={1}
          step={0.05}
          value={policy.validation_ratio}
          onChange={(e) => onPolicyChange({ validation_ratio: Number(e.target.value) })}
        />
      </label>
      <label className="field">
        Test Ratio
        <input
          type="number"
          min={0}
          max={1}
          step={0.05}
          value={policy.test_ratio}
          onChange={(e) => onPolicyChange({ test_ratio: Number(e.target.value) })}
        />
      </label>
      <label className="field">
        Seed
        <input
          type="number"
          value={policy.seed}
          onChange={(e) => onPolicyChange({ seed: Number(e.target.value) })}
        />
      </label>
      <button type="button" disabled={busy} onClick={onPreview}>
        Preview Split
      </button>
      {preview && (
        <div className="dashboard-card">
          <p className="muted mono">
            search={preview.counts.search ?? 0} · validation={preview.counts.validation ?? 0} ·
            test={preview.counts.test ?? 0}
          </p>
          <p className={preview.group_leakage ? "danger" : "muted"}>
            {preview.group_leakage ? "Group leakage detected" : "No group leakage"}
          </p>
        </div>
      )}
    </section>
  );
}
