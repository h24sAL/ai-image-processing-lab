interface Props {
  onStartOptimize: (preset: {
    naturalLanguage: string;
    goalId: string;
  }) => void;
  onOpenVision: () => void;
  onBootstrapModels: () => void;
  dismissed: boolean;
  onDismiss: () => void;
}

const PRESETS = [
  {
    title: "ノイズを減らして輪郭を残す",
    naturalLanguage: "写真のザラザラしたノイズを減らして、輪郭はなるべく残したい",
    goalId: "noise_reduction",
  },
  {
    title: "輪郭を正確に抜く",
    naturalLanguage: "画像内の物体の輪郭をできるだけ正確に抽出したい",
    goalId: "edge_detection",
  },
  {
    title: "OCRしやすくする",
    naturalLanguage: "文字を読みやすくするOCR前処理をしたい",
    goalId: "ocr_preprocess",
  },
  {
    title: "傷・欠陥を見つけやすく",
    naturalLanguage: "傷や異物などの欠陥をできるだけ正確に検出したい",
    goalId: "defect_detection",
  },
  {
    title: "血管を抽出・強調",
    naturalLanguage: "眼底や造影画像から血管などの管状構造を抽出したい",
    goalId: "vessel_extraction",
  },
];

export function OnboardingGuide({
  onStartOptimize,
  onOpenVision,
  onBootstrapModels,
  dismissed,
  onDismiss,
}: Props) {
  if (dismissed) return null;

  return (
    <section className="panel panel--wide onboarding">
      <header className="panel__header">
        <h2>はじめての流れ</h2>
        <p>最適解は AI ではなく定量評価で決まります。まずは用途を選んで Optimize へ。</p>
      </header>

      <ol className="onboarding__steps">
        <li>画像をアップロード</li>
        <li>用途プリセットを選ぶ（または自然言語で目的を書く）</li>
        <li>必要なら正解マスクを付けて Precision/Recall/F1 を有効化</li>
        <li>Run Optimization → Best を Pipeline に適用</li>
      </ol>

      <div className="preset-grid">
        {PRESETS.map((preset) => (
          <button
            key={preset.goalId}
            type="button"
            className="preset-card"
            onClick={() =>
              onStartOptimize({
                naturalLanguage: preset.naturalLanguage,
                goalId: preset.goalId,
              })
            }
          >
            <strong>{preset.title}</strong>
            <span className="muted">{preset.naturalLanguage}</span>
          </button>
        ))}
      </div>

      <div className="candidate-actions">
        <button type="button" onClick={onBootstrapModels}>
          One-click Model Pack
        </button>
        <button type="button" onClick={onOpenVision}>
          Vision (OCR / Detection) を開く
        </button>
        <button type="button" onClick={onDismiss}>
          ガイドを閉じる
        </button>
      </div>
    </section>
  );
}
