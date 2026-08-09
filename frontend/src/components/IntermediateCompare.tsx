import { useMemo, useState } from "react";
import type { CompareResponse, OptimizeCandidate } from "../types";
import { toDataUrl } from "../api";

interface Props {
  imageBase64: string | null;
  candidates: OptimizeCandidate[];
  busy: boolean;
  compare: CompareResponse | null;
  onCompare: (leftName: string, rightName: string) => void;
}

export function IntermediateCompare({
  imageBase64,
  candidates,
  busy,
  compare,
  onCompare,
}: Props) {
  const [left, setLeft] = useState(candidates[0]?.name ?? "");
  const [right, setRight] = useState(candidates[1]?.name ?? candidates[0]?.name ?? "");
  const [step, setStep] = useState(0);

  const leftCand = compare?.candidates.find((c) => c.name === left) ?? null;
  const rightCand = compare?.candidates.find((c) => c.name === right) ?? null;

  const maxSteps = useMemo(() => {
    const a = leftCand?.steps?.length ?? 0;
    const b = rightCand?.steps?.length ?? 0;
    return Math.max(a, b, 0);
  }, [leftCand, rightCand]);

  const leftImg =
    step === 0
      ? imageBase64
      : leftCand?.steps?.[step - 1]?.image_base64 ?? leftCand?.output_base64 ?? null;
  const rightImg =
    step === 0
      ? imageBase64
      : rightCand?.steps?.[step - 1]?.image_base64 ?? rightCand?.output_base64 ?? null;

  const leftLabel =
    step === 0 ? "Input" : leftCand?.steps?.[step - 1]?.algorithm_id ?? `Step ${step}`;
  const rightLabel =
    step === 0 ? "Input" : rightCand?.steps?.[step - 1]?.algorithm_id ?? `Step ${step}`;

  if (candidates.length < 2) return null;

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Intermediate A/B</h2>
        <p>中間結果をステップごとに並べて比較（ノイズ除去 / OCR / 傷検出 共通）</p>
      </header>

      <div className="ab-controls">
        <label className="field">
          A
          <select value={left} onChange={(e) => setLeft(e.target.value)}>
            {candidates.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.weighted_score.toFixed(1)})
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          B
          <select value={right} onChange={(e) => setRight(e.target.value)}>
            {candidates.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.weighted_score.toFixed(1)})
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="primary"
          disabled={busy || !imageBase64 || left === right}
          onClick={() => onCompare(left, right)}
        >
          Compare Steps
        </button>
      </div>

      {compare && leftCand && rightCand && (
        <>
          <label className="field">
            Step {step}/{maxSteps}
            <input
              type="range"
              min={0}
              max={maxSteps}
              value={step}
              onChange={(e) => setStep(Number(e.target.value))}
            />
          </label>
          <div className="ab-grid">
            <article className="compare-card">
              <h3>
                A · {left} · {leftLabel}
              </h3>
              {leftImg ? (
                <img src={toDataUrl(leftImg)} alt="A intermediate" />
              ) : (
                <div className="placeholder">No image</div>
              )}
            </article>
            <article className="compare-card">
              <h3>
                B · {right} · {rightLabel}
              </h3>
              {rightImg ? (
                <img src={toDataUrl(rightImg)} alt="B intermediate" />
              ) : (
                <div className="placeholder">No image</div>
              )}
            </article>
          </div>
        </>
      )}
    </section>
  );
}
