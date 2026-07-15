# AI データ分析エージェント — アーキテクチャ仕様書

## 概要

AutoGen 0.5.1 (AgentChat API) と Azure OpenAI を使ったマルチエージェント型データ分析アプリ。  
コード実行は E2B クラウドサンドボックスで行い、環境依存なく動作する。

---

## ファイル構成

```
analysis_agent/
├── app/
│   ├── analyst.py   # エージェント定義・E2B サンドボックス・データ処理
│   ├── app.py       # Streamlit フロントエンド
│   └── report.py    # レポート生成ユーティリティ
├── .env             # API キー（Git 管理外）
└── docs/
    └── architecture.md
```

---

## 環境変数（.env）

| キー | 説明 |
|---|---|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI の API キー |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI のエンドポイント URL |
| `AZURE_OPENAI_DEPLOYMENT` | デプロイ名（モデル名と同一） |
| `AZURE_OPENAI_API_VERSION` | API バージョン（例: `2024-02-01`） |
| `E2B_API_KEY` | E2B サンドボックスの API キー（`e2b_` で始まる形式） |

---

## エージェント構成

```
RoundRobinGroupChat
├── Planner       — ユーザー依頼とデータ概要から分析計画・仮説を立案（ツールなし）
├── Researcher    — fetch_webpage ツールで URL の内容を取得・要約
├── DataAnalyst   — analyze_dataframe ツールで E2B 内のコードを実行・分析
└── Reporter      — 各エージェントの結果を統合して Markdown レポートを生成
```

### 終了条件

- `TERMINATE` をメッセージに含む → 終了
- メッセージ数が 40 を超える → 終了

---

## analyst.py — 主要コンポーネント

### SSL 設定（社内プロキシ対応）

```python
import truststore
truststore.inject_into_ssl()
```

Python の `ssl` モジュール全体にパッチを当て、Windows 証明書ストアを全 HTTP クライアントに適用する。  
これにより httpx・E2B SDK・AutoGen の全通信が社内プロキシの証明書を信頼する。

### fetch_webpage

```python
def fetch_webpage(url: str) -> str:
```

- `inject_into_ssl()` 適用後の httpx クライアントで URL を取得
- `<nav>` `<footer>` `<script>` `<style>` タグを除去してテキストを抽出
- 3000 文字を上限として返す

### analyze_dataframe

```python
def analyze_dataframe(code: str) -> str:
```

- `_shared_state["sandbox"]` に保持した E2B サンドボックスでコードを実行
- stdout / stderr を文字列として返す
- plotly の `fig.show()` → JSON としてキャプチャ → `_shared_state["charts"]` に保存
- matplotlib の PNG 出力 → base64 → `_shared_state["charts"]` に保存

### 自動キー検出・マージ（detect_join_key / auto_merge）

```python
def detect_join_key(left, right) -> str | None:
def auto_merge(dfs, names) -> tuple[DataFrame, list[str]]:
```

- 共通列名の中で値の重複率が最も高い列をキーとして選択（閾値 10%）
- 複数ファイルを順次 `outer` マージ
- 共通キーがない場合は横連結（`pd.concat`）

### E2B サンドボックスのライフサイクル

```
run_analysis_stream() 開始
    ↓
Sandbox.create(api_key=...) でサンドボックス起動
    ↓
DataFrame を CSV で /home/user/data.csv にアップロード
    ↓
サンドボックス内で pandas / plotly をロード
    ↓
エージェント実行（analyze_dataframe が都度コードを送信）
    ↓
finally: sandbox.kill() でサンドボックス破棄
```

---

## app.py — フロントエンド

### ファイルアップロード

- 複数ファイル（CSV / Excel）に対応
- CSV の文字コードを `utf-8` → `cp932` → `utf-8-sig` の順で自動判定
- 複数ファイルの場合は `auto_merge()` でサイドバーにプレビュー表示

### 可視化表示

```python
# plotly
st.plotly_chart(pio.from_json(chart["json"]), use_container_width=True)

# matplotlib
st.image(base64.b64decode(chart["b64"]), use_container_width=True)
```

- 分析完了後に `_shared_state["charts"]` を読み取って表示
- `st.rerun()` 後もセッションステートに保持して再表示

---

## SSL エラーの修正履歴

### エラー 1：fetch_webpage の証明書エラー

**原因:** httpx のデフォルト CA バンドル（certifi）に社内ルート CA が含まれない  
**修正:** `truststore.SSLContext` → 後に `inject_into_ssl()` に統一

### エラー 2：E2B SDK の `unable to get local issuer certificate`

**原因:** E2B SDK 内部の httpx クライアントに truststore が適用されていなかった  
**試みた対応:** Windows 証明書ストアを PEM ファイルにエクスポートし `SSL_CERT_FILE` で指定

### エラー 3：E2B SDK の `Basic Constraints of CA cert not marked critical`

**原因:** Windows 証明書ストアの一部 CA 証明書が古い形式で Python の厳格な検証を通過しなかった  
**最終解決:** `truststore.inject_into_ssl()` に切り替え

```python
# この 2 行で全ての SSL エラーが解消
import truststore
truststore.inject_into_ssl()
```

`inject_into_ssl()` は `ssl.SSLContext` の生成をフックするため、後から作られる全 HTTP クライアントに自動適用される。PEM 変換を経由しないため証明書の形式問題も発生しない。

---

## E2B サンドボックス API の変更点（v2）

| v1（旧） | v2（現在） |
|---|---|
| `Sandbox(api_key=...)` | `Sandbox.create(api_key=...)` |
| `Sandbox()` でコンストラクタ起動 | コンストラクタは既存 Sandbox への接続用 |

---

## 主要パッケージ

| パッケージ | 用途 |
|---|---|
| `autogen-agentchat` | マルチエージェントフレームワーク |
| `autogen-ext` | Azure OpenAI クライアント |
| `e2b-code-interpreter` | クラウドサンドボックスでのコード実行 |
| `truststore` | Windows 証明書ストアを Python SSL に統合 |
| `streamlit` | Web UI |
| `plotly` | インタラクティブグラフ |
| `python-dotenv` | .env ファイルの読み込み |
