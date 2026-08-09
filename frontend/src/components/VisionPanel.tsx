import { useEffect, useState } from "react";
import {
  bootstrapModels,
  fetchModelStatus,
  fetchPluginStatus,
  fetchVisionCapabilities,
  reloadPlugins,
  runDetection,
  runOcr,
  toDataUrl,
  uploadPluginZip,
} from "../api";
import type { Algorithm, PipelineStep } from "../types";

interface Props {
  imageBase64: string | null;
  steps: PipelineStep[];
  busy: boolean;
  onBusy: (busy: boolean) => void;
  onError: (message: string | null) => void;
  onAlgorithmsChanged: () => void;
}

export function VisionPanel({
  imageBase64,
  steps,
  busy,
  onBusy,
  onError,
  onAlgorithmsChanged,
}: Props) {
  const [capabilities, setCapabilities] = useState<{
    ocr_engines: string[];
    detection_engines: string[];
    note: string;
  } | null>(null);
  const [ocrEngine, setOcrEngine] = useState("auto");
  const [groundTruth, setGroundTruth] = useState("");
  const [ocrResult, setOcrResult] = useState<Record<string, unknown> | null>(null);
  const [detectResult, setDetectResult] = useState<Record<string, unknown> | null>(null);
  const [plugins, setPlugins] = useState<Algorithm[]>([]);
  const [pluginDir, setPluginDir] = useState("");
  const [modelStatus, setModelStatus] = useState<string>("");

  useEffect(() => {
    fetchVisionCapabilities()
      .then((caps) => {
        setCapabilities(caps);
        setOcrEngine("auto");
      })
      .catch((err: Error) => onError(err.message));
    refreshPlugins().catch(() => undefined);
    fetchModelStatus()
      .then((status) => {
        const caps = (status.capabilities as { id: string; status: string }[]) ?? [];
        setModelStatus(caps.map((c) => `${c.id}:${c.status}`).join(" · "));
      })
      .catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function refreshPlugins() {
    try {
      const status = await fetchPluginStatus();
      setPlugins(status.plugin_algorithms);
      setPluginDir(status.plugin_dir);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleOcr() {
    if (!imageBase64) {
      onError("先に画像をアップロードしてください。");
      return;
    }
    onBusy(true);
    onError(null);
    try {
      const result = await runOcr({
        image_base64: imageBase64,
        engine: ocrEngine,
        preprocess_steps: steps,
        ground_truth: groundTruth.trim() || undefined,
      });
      setOcrResult(result);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      onBusy(false);
    }
  }

  async function handleDetect() {
    if (!imageBase64) {
      onError("先に画像をアップロードしてください。");
      return;
    }
    onBusy(true);
    onError(null);
    try {
      const result = await runDetection({
        image_base64: imageBase64,
        engine: "contour",
        min_area: 80,
        preprocess_steps: steps,
      });
      setDetectResult(result);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      onBusy(false);
    }
  }

  async function handleReloadPlugins() {
    onBusy(true);
    onError(null);
    try {
      await reloadPlugins();
      await refreshPlugins();
      onAlgorithmsChanged();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      onBusy(false);
    }
  }

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Vision Lab (Phase 4)</h2>
        <p>
          OCR / Object Detection / Plugin。Pipeline Builder の現在ステップを前処理として使えます。
        </p>
      </header>

      {capabilities && <p className="muted">{capabilities.note}</p>}

      <div className="vision-grid">
        <div className="ai-card">
          <h3>OCR</h3>
          <label className="field">
            Engine
            <select value={ocrEngine} onChange={(e) => setOcrEngine(e.target.value)}>
              <option value="auto">auto</option>
              {(capabilities?.ocr_engines ?? []).map((engine) => (
                <option key={engine} value={engine}>
                  {engine}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Ground Truth (optional)
            <input
              value={groundTruth}
              onChange={(e) => setGroundTruth(e.target.value)}
              placeholder="正解文字列（Character Accuracy 用）"
            />
          </label>
          <button type="button" className="primary" disabled={busy} onClick={handleOcr}>
            Run OCR
          </button>
          {ocrResult && (
            <div className="vision-result">
              <p className="mono">engine: {String(ocrResult.engine)}</p>
              <p className="mono">
                chars: {String(ocrResult.char_count)} · words: {String(ocrResult.word_count)}
              </p>
              {"character_accuracy" in ocrResult && (
                <p className="mono">
                  char accuracy: {Number(ocrResult.character_accuracy).toFixed(3)} · CER:{" "}
                  {Number(ocrResult.character_error_rate).toFixed(3)}
                </p>
              )}
              <pre className="ocr-text">{String(ocrResult.text || "(no text)")}</pre>
              {typeof ocrResult.processed_base64 === "string" && (
                <img src={toDataUrl(ocrResult.processed_base64)} alt="ocr processed" />
              )}
              {Array.isArray(ocrResult.notes) && (
                <ul className="note-list">
                  {ocrResult.notes.map((n) => (
                    <li key={String(n)}>{String(n)}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        <div className="ai-card">
          <h3>Object Detection</h3>
          <p className="muted">Contour detector（ONNX/YOLO は model_path / plugin で拡張）</p>
          <button type="button" className="primary" disabled={busy} onClick={handleDetect}>
            Run Detection
          </button>
          {detectResult && (
            <div className="vision-result">
              <p className="mono">
                engine: {String(detectResult.engine)} · count: {String(detectResult.count)}
              </p>
              {typeof detectResult.annotated_base64 === "string" && (
                <img src={toDataUrl(detectResult.annotated_base64)} alt="detections" />
              )}
            </div>
          )}
        </div>

        <div className="ai-card">
          <h3>Model Pack / Plugins</h3>
          <p className="muted mono">{pluginDir || "loading..."}</p>
          {modelStatus && <p className="muted mono">{modelStatus}</p>}
          <div className="candidate-actions">
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                onBusy(true);
                onError(null);
                try {
                  const report = await bootstrapModels();
                  const actions = (report.actions as string[]) ?? [];
                  setModelStatus(actions.join(" / "));
                  onAlgorithmsChanged();
                } catch (err) {
                  onError(err instanceof Error ? err.message : String(err));
                } finally {
                  onBusy(false);
                }
              }}
            >
              One-click Model Pack
            </button>
            <button type="button" disabled={busy} onClick={handleReloadPlugins}>
              Reload Plugins
            </button>
            <label className="upload-inline">
              Upload Plugin ZIP
              <input
                type="file"
                accept=".zip,application/zip"
                disabled={busy}
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.currentTarget.value = "";
                  if (!file) return;
                  onBusy(true);
                  onError(null);
                  try {
                    const report = await uploadPluginZip(file);
                    await refreshPlugins();
                    onAlgorithmsChanged();
                    const installed = report.installed_files?.join(", ") ?? "";
                    setModelStatus(
                      `plugins: ${installed || report.loaded_files.join(", ")} · ids: ${report.registered_algorithm_ids.join(", ")}`,
                    );
                  } catch (err) {
                    onError(err instanceof Error ? err.message : String(err));
                  } finally {
                    onBusy(false);
                  }
                }}
              />
            </label>
          </div>
          <ul className="note-list">
            {plugins.length === 0 && <li>プラグインアルゴリズムは未登録です。</li>}
            {plugins.map((algo) => (
              <li key={algo.id}>
                {algo.name} <span className="mono">({algo.id})</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
