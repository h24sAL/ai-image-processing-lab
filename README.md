# AI Image Processing Lab

画像処理アルゴリズムを探索・評価するための実験プラットフォームです。  
**「AIが最適と言ったから最適」ではなく、実際の処理結果を定量評価したうえで比較・解釈します。**

## 現在（Phase 4 + Lab Hardening）

- Ground Truth: マスク / BBox → Precision / Recall / F1 / IoU / Dice / mAP
- 実験保存: 画像は SHA256 アセット参照（base64 埋め込みを廃止）
- 実験 Diff / ZIP Export・Import
- Optimize: プレビュー縮小探索 → Top候補のフル解像度 refine
- Model Pack: One-click bootstrap（OpenCV 4.x Haar/HOG + contour 常時）
- 初回オンボーディング導線

## セットアップ

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
# OpenCV は 4.x を推奨（Haar/HOG 同梱）
uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Optional:

```bash
pip install -r requirements-phase4.txt  # pytesseract, onnxruntime
```

## 使い方（最短）

1. 画像アップロード
2. オンボーディングの用途プリセットを選ぶ
3. 必要なら正解マスクを添付
4. Optimize → Best を Pipeline に適用
5. Experiments で Diff / Export

## 設計方針

処理 → 定量評価 → 比較 → AI解釈。AI はランキングを上書きしません。
