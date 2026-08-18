import type { RunDetail } from "../types";

interface Props {
  run: RunDetail | null;
}

export function RunManifestPanel({ run }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Run Manifest</h2>
        <p>rerun に必要な環境・依存・seed 情報</p>
      </header>
      {!run ? (
        <p className="muted">Run を選択してください。</p>
      ) : (
        <div className="dash-list dash-list--wide">
          <div>git: {run.manifest.git_commit ?? "unknown"} / dirty={String(run.manifest.git_dirty)}</div>
          <div>dataset_hash: {run.manifest.dataset_hash}</div>
          <div>seed: {run.manifest.random_seed}</div>
          <div>
            pipeline:{" "}
            {run.manifest.selected_pipeline.map((step) => step.algorithm_id).join(" -> ") || "none"}
          </div>
          <div>python: {String(run.manifest.dependencies.python)}</div>
          <div>opencv: {String(run.manifest.dependencies.opencv)}</div>
        </div>
      )}
    </section>
  );
}
