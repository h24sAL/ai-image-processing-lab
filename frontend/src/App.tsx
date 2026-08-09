import { useEffect, useMemo, useState } from "react";
import {
  comparePipelines,
  fetchAlgorithms,
  runPipeline,
  uploadImage,
} from "./api";
import { ComparisonView } from "./components/ComparisonView";
import { ImageUpload } from "./components/ImageUpload";
import { MetricsPanel } from "./components/MetricsPanel";
import { PipelineBuilder } from "./components/PipelineBuilder";
import type {
  Algorithm,
  CandidateDraft,
  CompareResponse,
  ImageInfo,
  PipelineRunResponse,
  PipelineStep,
} from "./types";
import { createStep } from "./utils/pipeline";

type Mode = "manual" | "compare";

export default function App() {
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageInfo, setImageInfo] = useState<ImageInfo | null>(null);
  const [steps, setSteps] = useState<PipelineStep[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [runResult, setRunResult] = useState<PipelineRunResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [candidates, setCandidates] = useState<CandidateDraft[]>([
    { name: "Candidate A", steps: [] },
    { name: "Candidate B", steps: [] },
    { name: "Candidate C", steps: [] },
  ]);
  const [mode, setMode] = useState<Mode>("manual");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetchAlgorithms()
      .then(setAlgorithms)
      .catch((err: Error) => setError(err.message));
  }, []);

  const algoById = useMemo(
    () => Object.fromEntries(algorithms.map((a) => [a.id, a])),
    [algorithms],
  );

  async function handleUpload(file: File) {
    setBusy(true);
    setError(null);
    try {
      const result = await uploadImage(file);
      setImageBase64(result.preview_base64);
      setImageInfo(result.info);
      setRunResult(null);
      setCompareResult(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleRun() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    if (steps.length === 0) {
      setError("Pipeline に少なくとも1つの処理を追加してください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await runPipeline(imageBase64, steps);
      setRunResult(result);
      setCompareResult(null);
      setMode("manual");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function assignCurrentToCandidate(index: number) {
    setCandidates((prev) =>
      prev.map((c, i) =>
        i === index
          ? {
              ...c,
              steps: steps.map((s) => ({
                ...s,
                step_id: crypto.randomUUID(),
                parameters: { ...s.parameters },
              })),
            }
          : c,
      ),
    );
  }

  function seedDefaultCandidates() {
    const gray = algoById.grayscale;
    const gaussian = algoById.gaussian;
    const median = algoById.median;
    const canny = algoById.canny;
    const clahe = algoById.clahe;
    if (!gray || !gaussian || !median || !canny || !clahe) return;

    setCandidates([
      {
        name: "Candidate A",
        steps: [createStep(gray), createStep(gaussian), createStep(canny)],
      },
      {
        name: "Candidate B",
        steps: [
          createStep(gray),
          createStep(median),
          createStep(clahe),
          createStep(canny),
        ],
      },
      {
        name: "Candidate C",
        steps: [createStep(gray), createStep(median), createStep(canny)],
      },
    ]);
  }

  async function handleCompare() {
    if (!imageBase64) {
      setError("先に画像をアップロードしてください。");
      return;
    }
    const active = candidates.filter((c) => c.steps.length > 0);
    if (active.length === 0) {
      setError("比較する Candidate に Pipeline を割り当ててください。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await comparePipelines(imageBase64, active);
      setCompareResult(result);
      setMode("compare");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app">
      <header className="hero">
        <div>
          <p className="eyebrow">Phase 1 MVP</p>
          <h1>AI Image Processing Lab</h1>
          <p className="lede">
            目的に対して最適な画像処理を、定量評価で探索する実験プラットフォーム。
          </p>
        </div>
        <div className="hero__actions">
          <button type="button" className="primary" disabled={busy} onClick={handleRun}>
            Run Pipeline
          </button>
          <button type="button" disabled={busy} onClick={handleCompare}>
            Compare A/B/C
          </button>
        </div>
      </header>

      {error && <div className="banner banner--error">{error}</div>}

      <div className="layout">
        <ImageUpload
          previewBase64={imageBase64}
          info={imageInfo}
          onUpload={handleUpload}
          busy={busy}
        />
        <MetricsPanel
          evaluation={
            mode === "compare"
              ? (compareResult?.candidates[0]?.evaluation ?? null)
              : (runResult?.evaluation ?? null)
          }
          elapsedMs={
            mode === "compare"
              ? compareResult?.candidates[0]?.total_elapsed_ms
              : runResult?.total_elapsed_ms
          }
          title={mode === "compare" ? "Top Candidate Metrics" : "Evaluation"}
        />
      </div>

      <PipelineBuilder
        algorithms={algorithms}
        steps={steps}
        selectedIndex={selectedIndex}
        onChange={setSteps}
        onSelect={setSelectedIndex}
      />

      <section className="panel panel--wide">
        <header className="panel__header">
          <h2>Comparison Slots</h2>
          <p>現在の Pipeline を Candidate に保存して比較できます</p>
        </header>
        <div className="candidate-actions">
          <button type="button" onClick={seedDefaultCandidates}>
            Seed Default Candidates
          </button>
          {candidates.map((candidate, index) => (
            <button key={candidate.name} type="button" onClick={() => assignCurrentToCandidate(index)}>
              Save current → {candidate.name} ({candidate.steps.length} steps)
            </button>
          ))}
        </div>
      </section>

      <ComparisonView
        originalBase64={imageBase64}
        runResult={runResult}
        compareResult={compareResult}
      />
    </div>
  );
}
