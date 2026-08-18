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
- Public mode: Cloudflare / ngrok tunnel + shared password gate

## セットアップ

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
# OpenCV は 4.x を推奨（Haar/HOG 同梱）
```

```bash
cd frontend
npm install
```

Optional:

```bash
pip install -r requirements-phase4.txt  # pytesseract, onnxruntime
```

## 起動（単一サーバー / 推奨）

本番ビルドの UI を FastAPI が同じオリジンで配信します。ブラウザは **1 URL** だけ開けば足ります。

```bash
# Windows: ダブルクリック、または
.\Start-Lab.exe
# または
.\start-lab.bat
# または
.\start-lab.ps1
```

手動の場合:

```bash
cd frontend
npm run build

cd ../backend
.\.venv\Scripts\activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Lab UI: http://127.0.0.1:8000/
- API health: http://127.0.0.1:8000/api/health
- OpenAPI docs: http://127.0.0.1:8000/docs

`frontend/dist` が無い場合でも `/api` と `/docs` は動きます（ログにビルド案内が出ます）。

## インターネット公開（トンネル / 推奨）

ルーターのポート開放なしで、HTTPS の公開 URL を発行します。Lab 本体は **127.0.0.1 のみ** にバインドし、トンネルが転送します。

```bash
.\start-lab-public.bat
# または
.\start-lab-public.ps1
```

要件:

1. **cloudflared**（推奨）または **ngrok** が PATH にあること  
   - `winget install --id Cloudflare.cloudflared`  
   - または [Cloudflare downloads](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
2. 共有パスワード（必須）  
   - 環境変数 `AILAB_ACCESS_PASSWORD` を設定するか、未設定ならスクリプトがランダム生成して **一度だけ表示**します  
   - UI 起動時に Unlock ダイアログが出ます。入力値は `localStorage` に保存され、以降の `/api` 呼び出しに `X-AILab-Password` ヘッダが付きます  
   - `/api/health` だけはパスワード不要（`auth_required` を返します）

### セキュリティ警告（必読）

- **デモ / ラボ用途のみ。** 本番認証・監査・多ユーザー分離ではありません。
- パスワードなしで公開しないでください（公開スクリプトは必ずパスワードを設定します）。
- **プラグイン ZIP のアップロードや画像処理はあなたの PC 上で実行**されます。リンクとパスワードを渡す相手を限定してください。
- 使い終わったら **トンネルを止める**（公開スクリプトで Ctrl+C）。Quick Tunnel の URL は一時的です。
- LAN 向けに `0.0.0.0` でバインドするだけではインターネット公開ではありません（下記）。

## LAN のみ（同一 Wi‑Fi / 社内ネット）

```bash
.\start-lab-lan.bat
# または
.\start-lab.ps1 -Lan
```

`0.0.0.0:8000` にバインドし、検出した LAN IP を表示します。フルインターネット公開ではないので、外から使う場合はトンネル（上記）を使ってください。LAN でも共有したい場合は `AILAB_ACCESS_PASSWORD` を設定することを推奨します。

## 開発モード（任意）

Vite と API を分けて動かす場合:

```bash
cd backend
.\.venv\Scripts\activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

```bash
cd frontend
npm run dev
```

- UI: http://127.0.0.1:5173/（`.env.development` で API を `http://127.0.0.1:8000/api` に直打ち）
- 本番ビルドは `.env.production` の `VITE_API_BASE=/api`（同一オリジン）

## 使い方（最短）

1. 画像アップロード
2. オンボーディングの用途プリセットを選ぶ
3. 必要なら正解マスクを添付
4. Optimize → Best を Pipeline に適用
5. Experiments で Diff / Export

## 設計方針

処理 → 定量評価 → 比較 → AI解釈。AI はランキングを上書きしません。
