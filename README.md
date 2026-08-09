# AI Image Processing Lab

画像処理アルゴリズムを探索・評価するための実験プラットフォームです。  
**「AIが最適と言ったから最適」ではなく、実際の処理結果を定量評価したうえで比較・解釈します。**

## Phase 1（現在）

- 画像入力（PNG / JPEG / BMP / WebP）と基本メタデータ表示
- 処理: Grayscale, Gaussian, Median, Bilateral, Sobel, Canny, Otsu, CLAHE
- Pipeline Builder（追加 / 削除 / 並び替え / パラメータ変更 / 有効無効）
- 評価: MSE, PSNR, SSIM, Edge Density, Processing Time
- Original / Candidate A–C の比較表示

## 技術構成

| Layer | Stack |
| --- | --- |
| Frontend | React + TypeScript |
| Backend | FastAPI |
| Processing | OpenCV / NumPy / scikit-image |
| Evaluation | 独立した Evaluation Engine |

## セットアップ

### Backend

```bash
cd backend
python -m venv .venv
# Windows
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173  
API docs: http://localhost:8000/docs

### Tests

```bash
cd backend
pytest -q
```

## 設計方針（抜粋）

1. Phase 1 完了前に Phase 2 以降を実装しない
2. アルゴリズム / Pipeline / Evaluation / AI を分離する
3. パラメータ定義は統一スキーマで管理し、UI を動的生成する
4. AI サービスは Phase 3 用に独立スタブのみ用意（評価エンジンとは非結合）
