# AI データ分析エージェント

AutoGen 0.5.1、Azure OpenAI、E2B Code Interpreter を利用した、Web参照対応のマルチエージェント型データ分析アプリです。Streamlit の画面から CSV / Excel ファイルと分析タスクを指定すると、エージェントが調査・分析・検証を行い、グラフ付きの Markdown レポートを生成します。

## 主な機能

- CSV / Excel（`.csv` / `.xlsx`）のアップロードとデータプレビュー
- 複数ファイルの縦結合、またはキー列と結合方法を指定した段階的な結合
- 参照URLを使ったWeb調査と、業種・顧客層・KPIなどのビジネスコンテキストを踏まえた分析
- E2B クラウドサンドボックス上での pandas 分析コードの実行
- Plotly / Matplotlib のグラフ表示
- 分析レポートの画面表示と Markdown ダウンロード
- 生成されたレポートに対する追加質問

## エージェントの流れ

1. **Planner** が分析目的・仮説・調査および分析方針を作成
2. **Researcher** が指定URLや関連するWebページを調査
3. **DataAnalyst** がアップロードデータを分析し、必要に応じて可視化
4. **Verifier** が分析コードの実行結果を確認し、問題があれば分析を差し戻し
5. **ActionAdvisor** がビジネスコンテキストに基づく施策を検討
6. **Reporter** が分析結果を Markdown レポートにまとめる

## 必要なもの

- Python 3.10 以上
- Azure OpenAI の API キー、エンドポイント、デプロイメント
- E2B Code Interpreter の API キー

## セットアップ

リポジトリのルートで以下を実行します。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
```

Windows の場合、仮想環境の有効化は次のコマンドです。

```powershell
.venv\Scripts\Activate.ps1
```

リポジトリのルートに `.env` ファイルを作成し、各サービスの値を設定してください。

```dotenv
AZURE_OPENAI_API_KEY=your-azure-openai-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-02-01
E2B_API_KEY=your-e2b-api-key
```

`AZURE_OPENAI_DEPLOYMENT` には Azure OpenAI 上のデプロイ名を指定します。`.env` は秘密情報を含むため、Git にコミットしないでください。

## 起動方法

リポジトリのルートで実行します。

```bash
streamlit run app/app.py
```

表示されたローカルURLをブラウザーで開き、サイドバーからデータや参照URL、ビジネスコンテキストを設定して分析タスクを実行します。

## データの取り扱い

アップロードしたデータは分析のため E2B のクラウドサンドボックスに送信され、分析タスクやビジネスコンテキストは Azure OpenAI を利用するエージェントに渡されます。利用前に、各サービスの利用条件とデータ取り扱い方針を確認してください。

## ディレクトリ構成

```text
.
├── app/
│   ├── analyst.py       # エージェント、Web調査、E2Bでのデータ分析
│   ├── app.py           # Streamlit アプリケーション
│   ├── report.py        # Markdown レポート生成
│   └── requirements.txt # Python 依存パッケージ
└── docs/
    └── architecture.md  # アーキテクチャと実装詳細
```

## 技術スタック

- [Streamlit](https://streamlit.io/) — Web UI
- [AutoGen AgentChat](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/index.html) — マルチエージェント実行
- Azure OpenAI — エージェントのモデル
- [E2B Code Interpreter](https://e2b.dev/docs) — 分析コードのクラウド実行環境
- pandas、Plotly、Matplotlib — データ処理と可視化

詳しい設計や実装の説明は [`docs/architecture.md`](docs/architecture.md) を参照してください。
