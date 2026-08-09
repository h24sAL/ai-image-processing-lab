import type { Algorithm, PipelineStep } from "../types";
import { ParameterForm } from "./ParameterForm";
import { createStep, moveStep } from "../utils/pipeline";

interface Props {
  algorithms: Algorithm[];
  steps: PipelineStep[];
  selectedIndex: number | null;
  onChange: (steps: PipelineStep[]) => void;
  onSelect: (index: number | null) => void;
}

export function PipelineBuilder({
  algorithms,
  steps,
  selectedIndex,
  onChange,
  onSelect,
}: Props) {
  const byId = Object.fromEntries(algorithms.map((a) => [a.id, a]));
  const selected = selectedIndex !== null ? steps[selectedIndex] : null;
  const selectedAlgo = selected ? byId[selected.algorithm_id] : undefined;
  const grouped = algorithms.reduce<Record<string, Algorithm[]>>((acc, algo) => {
    (acc[algo.category] ??= []).push(algo);
    return acc;
  }, {});

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Pipeline Builder</h2>
        <p>処理の追加・削除・並び替え・パラメータ編集</p>
      </header>

      <div className="pipeline-layout">
        <div className="algo-palette">
          <h3>Algorithms</h3>
          {Object.entries(grouped).map(([category, items]) => (
            <div key={category} className="algo-group">
              <h4>{category}</h4>
              <div className="algo-list">
                {items.map((algo) => (
                  <button
                    key={algo.id}
                    type="button"
                    className="chip"
                    title={algo.description}
                    onClick={() => {
                      const next = [...steps, createStep(algo)];
                      onChange(next);
                      onSelect(next.length - 1);
                    }}
                  >
                    {algo.name}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>

        <div className="pipeline-steps">
          <h3>Steps</h3>
          {steps.length === 0 && <p className="muted">左から処理を追加してください。</p>}
          <ol>
            {steps.map((step, index) => {
              const algo = byId[step.algorithm_id];
              return (
                <li
                  key={step.step_id ?? `${step.algorithm_id}-${index}`}
                  className={
                    index === selectedIndex
                      ? "step step--active"
                      : step.enabled
                        ? "step"
                        : "step step--disabled"
                  }
                >
                  <button
                    type="button"
                    className="step__select"
                    onClick={() => onSelect(index)}
                  >
                    <strong>{algo?.name ?? step.algorithm_id}</strong>
                    <span>{step.enabled ? "enabled" : "disabled"}</span>
                  </button>
                  <div className="step__actions">
                    <button type="button" onClick={() => onChange(moveStep(steps, index, -1))}>
                      ↑
                    </button>
                    <button type="button" onClick={() => onChange(moveStep(steps, index, 1))}>
                      ↓
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const next = steps.map((s, i) =>
                          i === index ? { ...s, enabled: !s.enabled } : s,
                        );
                        onChange(next);
                      }}
                    >
                      {step.enabled ? "Disable" : "Enable"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const clone = {
                          ...step,
                          step_id: crypto.randomUUID(),
                          parameters: { ...step.parameters },
                        };
                        const next = [...steps];
                        next.splice(index + 1, 0, clone);
                        onChange(next);
                        onSelect(index + 1);
                      }}
                    >
                      Duplicate
                    </button>
                    <button
                      type="button"
                      className="danger"
                      onClick={() => {
                        const next = steps.filter((_, i) => i !== index);
                        onChange(next);
                        onSelect(null);
                      }}
                    >
                      Delete
                    </button>
                  </div>
                </li>
              );
            })}
          </ol>
        </div>

        <div className="pipeline-params">
          <h3>Parameters</h3>
          {selected && selectedAlgo ? (
            <ParameterForm
              algorithm={selectedAlgo}
              values={selected.parameters}
              onChange={(name, value) => {
                if (selectedIndex === null) return;
                const next = steps.map((step, i) =>
                  i === selectedIndex
                    ? { ...step, parameters: { ...step.parameters, [name]: value } }
                    : step,
                );
                onChange(next);
              }}
            />
          ) : (
            <p className="muted">ステップを選択するとパラメータを編集できます。</p>
          )}
        </div>
      </div>
    </section>
  );
}
