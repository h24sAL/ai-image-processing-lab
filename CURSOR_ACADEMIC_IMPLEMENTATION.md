# Cursor Implementation Instructions — Academic Image Processing Lab

## 1. 目的

本プロジェクトを、単なる画像加工デモではなく、画像処理アルゴリズムを再現可能に比較・評価できる学術研究プラットフォームとして開発する。

基本フローは次に固定する。

```text
Dataset / Input
  → Pipeline candidate generation
  → Parameter search
  → Actual image processing
  → Valid quantitative evaluation
  → Statistical comparison
  → Human decision / AI interpretation
```

AI は自然言語解釈と結果説明を担当する。AI の文章だけで最適性を決めてはならない。

## 2. 実装時の必須手順

各変更で次を守る。

1. 変更対象の数式・入力・出力・前提条件を実装前に説明する。
2. 既存 Experiment の評価意味が変わる場合は metric / goal / schema version を上げる。
3. UI、API、処理、評価、最適化を直接結合しない。
4. raw metric と normalized score を分離する。
5. synthetic image で期待値を検証する unit test を作る。
6. 実画像向け regression test を追加する。
7. 全テストと frontend build を通してから完了とする。
8. 既存の未コミット変更を上書き・削除しない。

## 3. 最優先 Stage 1 — Measurement Validity

新アルゴリズムの大量追加より先に、この Stage を完了する。

### 3.1 評価入力の分離

現在の `reference` という曖昧な引数を廃止し、次を明示的に扱う。

```python
EvaluationContext(
    source_image=...,       # 実際に処理した劣化入力
    clean_reference=...,    # PSNR/SSIM等に使う理想画像（任意）
    mask_ground_truth=...,  # 二値化・セグ・edge GT（任意）
    bbox_ground_truth=...,  # detection GT（任意）
    metadata=...,
)
```

要件:

- clean reference が無い場合、PSNR / SSIM / MSE は unavailable とする。
- source image を clean reference の代わりに使わない。
- unavailable metric は 0 点ではなく欠測として扱う。
- resize、color conversion、threshold polarity を記録する。

### 3.2 Metric Registry

評価指標を文字列 if-chain ではなく統一レジストリへ移す。

各 metric は最低限次を持つ。

```text
id
label
kind: full_reference | no_reference | supervised | diagnostic | performance
direction: maximize | minimize | target
unit / nominal range
required references
valid goals
implementation version
citation or implementation note
```

### 3.3 既存 proxy の是正

- `edge_density` は edge accuracy ではない。UIでは Edge Density と表示する。
- `detection_density` は detection accuracy ではない。Diagnostic Detection Coverage 等へ改名する。
- `region_count` は segmentation quality ではない。
- `text_region_density` は OCR accuracy ではない。
- これらをランキングに使う場合は heuristic / proxy mode と明示し、学術的結論には使わない。

### 3.4 標準評価の追加

優先順位:

1. Edge: tolerance付き Boundary Precision / Recall / F1、Pratt FOM
2. Binarization / Segmentation: macro/micro IoU、Dice、MCC、Boundary IoU、Hausdorff、ASSD
3. Detection: AP@0.5、per-class AP、COCO mAP@[.50:.95]、PR curve
4. OCR: Unicode正規化方針付き CER / WER
5. Vessel: ROC-AUC、PR-AUC、clDice、centerline recall、connectivity
6. Denoising: clean GT PSNR / SSIM / MS-SSIM。LPIPS、NIQE、BRISQUEは任意依存として追加

現在の単一クラス・単一IoU閾値の `map` は `ap50` または `AP@configured-IoU` に改名する。

### 3.5 Goal v2

Goal 定義を versioned configuration にする。

- Goal は valid metrics と required references を宣言する。
- clean GT / mask GT / bbox GT の有無で評価 profile を切り替える。
- 固定 `ref_low/ref_high` だけに依存しない。
- raw metric、normalization method、weight、final score をすべて保存する。
- proxy-only profile では「最適」ではなく「候補」または「heuristic best」と表示する。

### Stage 1 完了条件

- clean reference と source image が型・API・UIで分離されている。
- GT無しで PSNR/SSIM を改善指標として表示しない。
- proxy metric が Accuracy と表示されない。
- AP@0.5 と COCO mAP が区別される。
- metric metadata と version が Experiment に保存される。
-旧 Experiment の表示互換性が保たれる。

## 4. Stage 2 — Reproducible Studies

### 4.1 Dataset / Study / Run

次の3層を導入する。

- Dataset: images、annotations、dataset hash/version
- Study: goal、search space、split policy、metrics、seeds
- Run: 1回のpipeline実行結果、環境、所要時間、artifact

データ分割:

- train/search: 探索に使用
- validation: pipeline / parameter 選択
- test: 最終報告のみ
- 同一患者・同一製品・同一シーンは group split で跨がせない。

### 4.2 統計比較

- 複数画像・複数seedで評価する。
- mean だけでなく median、SD/IQR、95% bootstrap CI を出す。
- 対応あり比較は paired permutation または Wilcoxon を選択可能にする。
- 効果量と多重比較補正を追加する。
- 平均順位、失敗数、処理時間も報告する。

### 4.3 Run Manifest

Experiment に次を保存する。

```text
Git commit / dirty flag
Python, OpenCV, NumPy, scikit-image versions
dependency lock hash
OS / CPU / thread count
random seeds
dataset and annotation version
pipeline and parameters
metric and goal versions
decode / process / encode times
```

### Stage 2 完了条件

- held-out test set を探索に使用できない。
-同じ manifest から run を再生成できる。
- 2手法の差を信頼区間・効果量付きで比較できる。
- CSV / JSON / Parquet へ raw result を出力できる。

## 5. Stage 3 — Method Coverage

研究テーマに合わせて次の順で追加する。

### 基礎メソッド

- Threshold: manual binary、adaptive mean/Gaussian、Triangle、Sauvola、Niblack
- Denoise: mean/box、Wiener、wavelet threshold、TV、anisotropic diffusion、BM3D
- Restoration: Wiener / Richardson–Lucy deconvolution、motion blur model
- Frequency: FFT spectrum、Gaussian/Butterworth LP/HP/BP、notch、homomorphic filtering
- Edge/Feature: Prewitt、Scharr、Laplacian、LoG/DoG、Gabor、Hough、ORB/SIFT
- Morphology: skeletonize/thinning、reconstruction、distance transform、connected components
- Color: HSV/Lab、channel extraction、gamma/log、histogram matching、white balance
- Geometry: resize、rotate、crop、perspective、registration、ECC/feature alignment
- Segmentation: SLIC、region growing、GrabCut、active contour、random walker

### 各アルゴリズムの必須情報

- 原著または公式実装への参照
- 想定する画像dtype / channel / color space
- パラメータ範囲と制約
- 計算量・メモリ特性
- 典型用途と失敗例
- deterministicか、seedが必要か
- unit test と visual regression fixture

## 6. Stage 4 — Models and Publication

- ONNX は session load だけでなく、モデル仕様別 decoder adapter を実装する。
- decoder未対応時に contour fallback を「ONNX結果」と表示しない。
- classical baseline と deep model を同じ dataset/split/metric で比較する。
- cross-dataset validation と ablation study を実行可能にする。
- 論文用の表、PR/ROC、Pareto、parameter sensitivity、failure cases を生成する。
- HTMLに加え LaTeX / CSV / Parquet export を追加する。

## 7. 探索・最適化

- Grid / Random / Bayesian の探索予算を公平に揃える。
- Bayesian は Optuna TPE + pruning を優先候補とし、条件付きパラメータを扱う。
- 複数seedで optimizer 自体のばらつきを測る。
- preview探索後のfull-resolution順位反転を記録する。
- weighted score だけでなく Pareto front と raw metric table を主表示する。
- weight / normalization に対する ranking sensitivity を表示する。

## 8. Performance Measurement

- 事前warm-upを行う。
- 複数回反復し median / p95 を保存する。
- decode、pipeline processing、metric evaluation、encode、transfer を分離する。
- CPU thread数、peak RSS、画像サイズ、dtypeを記録する。
- GPU導入時は同期を明示し、CPU結果と別系列で保存する。

## 9. Security / Public Mode

- public mode では Plugin ZIP upload / reload を既定で無効化する。
- Plugin は信頼済みallowlist、署名、別process/containerのいずれかで隔離する。
- upload size、image dimensions、trial budget、timeout、concurrency を制限する。
-共有パスワードは研究デモ用であり、本番認証とは表現しない。

## 10. Cursorへの禁止事項

- PhaseやStageを飛ばして便利機能だけを追加しない。
- proxy metric を精度・正解率・mAP として表示しない。
- clean GT がないのに PSNR/SSIM で「改善した」と結論しない。
- test set を探索・重み調整・閾値選択に使わない。
- AI explanation で定量結果にない理由や数値を捏造しない。
-既存データschemaの意味をversionなしで変更しない。
- public endpointから任意Pythonコードを直接実行させない。
- テストなしで新metricやalgorithmを登録しない。

## 11. 最初にCursorへ依頼する作業

次のプロンプトから開始する。

```text
CURSOR_ACADEMIC_IMPLEMENTATION.md の Stage 1 のみを対象にしてください。
まず既存の EvaluationEngine / GoalDefinition / OptimizationEngine / schemas / UI を調査し、
後方互換性を保つ移行計画、変更ファイル、schema version、テストケースを提示してください。
実装前に、PSNR/SSIMのreference分離、metric registry、proxy名称是正、AP@0.5改名の設計を説明してください。
Stage 2以降や新アルゴリズム追加はまだ実装しないでください。
```

