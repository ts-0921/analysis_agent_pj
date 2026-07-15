import asyncio
import base64
import json
import os
import re
from typing import AsyncGenerator
from urllib.parse import unquote, urljoin, urlparse

import truststore
truststore.inject_into_ssl()  # Python ssl 全体に Windows 証明書ストアを適用

import numpy as np
import pandas as pd
import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import TextMessage, BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat

from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient

load_dotenv(override=True)

_httpx_client = httpx.Client()


# ─── ツール関数 ────────────────────────────────────────────────────────────────

def fetch_webpage(urls: list[str]) -> str:
    """指定URLのWebページ本文テキストを取得する。複数URLをリストで受け取り、それぞれの結果を返す。"""
    results: list[str] = []
    for url in urls:
        try:
            resp = _httpx_client.get(url, timeout=15, follow_redirects=True)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["nav", "footer", "script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = text[:3000] if len(text) > 3000 else text
            results.append(f"【{url}】\n{text}")
        except Exception as e:
            results.append(f"【{url}】\n取得エラー: {e}")
    return "\n\n".join(results)


def crawl_site(start_url: str, keyword: str = "", max_pages: int = 5) -> str:
    """
    指定URLを起点にサイト内リンクを辿り、複数ページの内容を取得する。
    同一ドメイン内のリンクのみ最大 max_pages ページまで探索する。
    keywordを指定すると、リンクテキストやURLにキーワードを含むリンクを優先的に辿る。
    """
    max_pages = min(max_pages, 10)  # 上限を10に制限
    domain = urlparse(start_url).netloc
    visited: set[str] = set()
    # (priority, url, anchor_text) — priority が小さいほど優先
    to_visit: list[tuple[int, str, str]] = [(0, start_url, "")]
    results: list[str] = []
    keyword_lower = keyword.lower()

    def _link_priority(link_url: str, anchor_text: str) -> int:
        """キーワードとの関連度でリンクの優先度を決定（小さいほど優先）"""
        if not keyword_lower:
            return 5
        text_lower = anchor_text.lower()
        url_decoded = unquote(link_url).lower()
        if keyword_lower in text_lower:
            return 0  # アンカーテキストに完全一致
        if keyword_lower in url_decoded:
            return 1  # URLに含まれる
        # キーワードを単語分割して部分一致を確認
        kw_parts = keyword_lower.split()
        if any(p in text_lower or p in url_decoded for p in kw_parts):
            return 2  # 部分一致
        return 5  # 関連なし

    while to_visit and len(visited) < max_pages:
        # 優先度順にソートして取り出し
        to_visit.sort(key=lambda x: x[0])
        _, url, _ = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)

        try:
            resp = _httpx_client.get(url, timeout=15, follow_redirects=True)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            # リンク収集（同一ドメインのみ、優先度付き）
            for a_tag in soup.find_all("a", href=True):
                link = urljoin(url, a_tag["href"])
                parsed = urlparse(link)
                # フラグメント除去
                link_clean = parsed._replace(fragment="").geturl()
                if (parsed.netloc == domain
                        and parsed.scheme in ("http", "https")
                        and link_clean not in visited):
                    anchor = a_tag.get_text(strip=True)
                    prio = _link_priority(link_clean, anchor)
                    to_visit.append((prio, link_clean, anchor))

            # テキスト抽出
            for tag in soup(["nav", "footer", "script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = text[:2000] if len(text) > 2000 else text
            results.append(f"【{url}】\n{text}")

        except Exception as e:
            results.append(f"【{url}】\n取得エラー: {e}")

    summary = f"探索済み: {len(visited)}ページ / 検出リンク: {len(visited) + len(to_visit)}件"
    if keyword:
        summary += f" / 優先キーワード: '{keyword}'"
    return summary + "\n\n" + "\n\n".join(results)


def scan_list_pages(base_url: str, keyword: str, start: int = 1, end: int = 50) -> str:
    """
    base_url のパスに連番を付加したURLを順にフェッチし、keyword を含むページを抽出する。
    例: base_url="https://example.com/test/list/", keyword="成長ホルモン", start=1, end=50
    キーワードが見つかったページのテキストをすべて返す。見つからなかった場合もその旨を報告する。
    """
    end = min(end, 100)  # 上限100
    found_pages: list[str] = []
    not_found: list[int] = []
    error_pages: list[int] = []
    keyword_lower = keyword.lower()

    for i in range(start, end + 1):
        url = f"{base_url.rstrip('/')}/{i}"
        try:
            resp = _httpx_client.get(url, timeout=15, follow_redirects=True)
            if resp.status_code == 404:
                not_found.append(i)
                if len(not_found) >= 5:
                    break  # 404が連続したら終了
                continue
            resp.raise_for_status()
            not_found.clear()  # 404連続カウントリセット
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            if keyword_lower in text.lower():
                text_trimmed = text[:3000] if len(text) > 3000 else text
                found_pages.append(f"【{url}】（キーワード「{keyword}」を含む）\n{text_trimmed}")
        except Exception:
            error_pages.append(i)

    if found_pages:
        return f"キーワード「{keyword}」が見つかったページ数: {len(found_pages)}\n\n" + "\n\n".join(found_pages)
    else:
        return f"キーワード「{keyword}」は {base_url}{start}〜{end} の範囲内で見つかりませんでした。エラーページ: {error_pages}"


def _decode_bdata(obj):
    """Plotly のバイナリエンコード配列 (bdata) を通常のリストに変換する"""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            data = base64.b64decode(obj["bdata"])
            return np.frombuffer(data, dtype=obj["dtype"]).tolist()
        return {k: _decode_bdata(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_decode_bdata(item) for item in obj]
    return obj


def analyze_dataframe(code: str) -> str:
    """E2B サンドボックス内で pandas / plotly コードを安全に実行する"""
    sandbox = _shared_state.get("sandbox")
    exec_log: list[dict] = _shared_state.setdefault("exec_log", [])

    if sandbox is None:
        exec_log.append({
            "code": code,
            "stdout": "",
            "stderr": "",
            "error": "サンドボックスが初期化されていません",
        })
        return "エラー: サンドボックスが初期化されていません"

    result = sandbox.run_code(code, timeout=180)
    exec_log.append({
        "code": code,
        "stdout": "".join(result.logs.stdout) if result.logs.stdout else "",
        "stderr": "".join(result.logs.stderr) if result.logs.stderr else "",
        "error": f"{result.error.name}: {result.error.value}" if result.error else "",
    })

    output_parts: list[str] = []
    charts: list[dict] = _shared_state.setdefault("charts", [])

    # stdout からチャートマーカーを抽出
    if result.logs.stdout:
        stdout_text = "".join(result.logs.stdout)
        chart_pattern = r'__PLOTLY_CHART__(.+?)__END_CHART__'
        for match in re.finditer(chart_pattern, stdout_text, re.DOTALL):
            chart_obj = _decode_bdata(json.loads(match.group(1)))
            charts.append({"type": "plotly", "json": json.dumps(chart_obj)})
        # マーカーを除去した通常出力
        clean_stdout = re.sub(chart_pattern, '', stdout_text).strip()
        if clean_stdout:
            output_parts.append(clean_stdout)

    if result.logs.stderr:
        output_parts.append("[stderr] " + "".join(result.logs.stderr))

    # リッチ出力（matplotlib PNG / その他テキスト）
    for out in result.results:
        if out.png:
            charts.append({"type": "matplotlib", "b64": out.png})
        elif out.extra and "application/vnd.plotly.v1+json" in out.extra:
            raw = out.extra["application/vnd.plotly.v1+json"]
            if isinstance(raw, dict):
                raw = _decode_bdata(raw)
            chart_json = json.dumps(raw) if isinstance(raw, dict) else raw
            charts.append({"type": "plotly", "json": chart_json})
        elif out.text:
            output_parts.append(out.text)

    if result.error:
        output_parts.append(f"実行エラー: {result.error.name}: {result.error.value}")

    return "\n".join(output_parts) or "（出力なし）"


def verify_execution() -> str:
    """analyze_dataframe の実行履歴（実際のコード・stdout・エラー）をそのまま返す。
    DataAnalystの発言内容ではなく、サンドボックスが実際に返した生の記録を検証するためのツール。"""
    exec_log: list[dict] = _shared_state.get("exec_log", [])

    if not exec_log:
        return (
            "【検証結果】analyze_dataframe は一度も呼び出されていません。"
            "コードは実行されておらず、それまでの分析結果（数値・グラフ）はすべて未検証・信頼できません。"
        )

    parts = [f"【検証結果】analyze_dataframe 呼び出し回数: {len(exec_log)}"]
    for i, entry in enumerate(exec_log, 1):
        parts.append(f"--- 呼び出し {i} ---")
        parts.append(f"[実行コード]\n{entry['code']}")
        parts.append(f"[実際のstdout]\n{entry['stdout'] or '(空)'}")
        if entry["stderr"]:
            parts.append(f"[stderr]\n{entry['stderr']}")
        if entry["error"]:
            parts.append(f"[実行エラー]\n{entry['error']}")
    return "\n".join(parts)


# エージェント間で DataFrame を共有するシンプルなステート
_shared_state: dict = {}





# ─── チーム構築 ────────────────────────────────────────────────────────────────

def build_team() -> SelectorGroupChat:
    """
    0.5.1 構成:
    - AzureOpenAIChatCompletionClient を使用（.env から設定を読み込み）
    - ツールは FunctionTool でラップして AssistantAgent に渡す
    - SelectorGroupChat + カスタム selector_func で
      Planner → Researcher → DataAnalyst → Verifier → (Reporter or DataAnalystへ差し戻し) の順に実行。
      Verifierが実行エラーを検知した場合、最大2回まで DataAnalyst に差し戻す。
    """
    model_client = AzureOpenAIChatCompletionClient(
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )

    # 0.5.1: FunctionTool でツールをラップ
    fetch_tool = FunctionTool(
        fetch_webpage,
        description="指定URLリストのWebページ本文テキストを取得する。urlsにURLのリストを渡す",
    )
    crawl_tool = FunctionTool(
        crawl_site,
        description="指定URLを起点にサイト内リンクを辿って複数ページの内容を取得する。start_urlに起点URL、keywordに探したい検査項目名等を指定すると関連リンクを優先的に辿る、max_pagesに最大探索ページ数(デフォルト5、最大10)を渡す",
    )
    scan_tool = FunctionTool(
        scan_list_pages,
        description="URLパターンに連番を付加して総当たりスキャンし、キーワードを含むページを探す。base_urlにベースURL（例: https://test-directory.srl.info/akiruno/test/list）、keywordに検索したい検査項目名、start/endに連番の範囲を渡す。crawl_siteで見つからない場合に使う",
    )
    analyze_tool = FunctionTool(
        analyze_dataframe,
        description="pandas コードを実行してデータを分析する。df変数でDataFrameにアクセス可能",
    )
    verify_tool = FunctionTool(
        verify_execution,
        description="analyze_dataframeの実際の実行履歴（生のコード・stdout・エラー）を取得する。DataAnalystの報告内容が実際のコード実行に基づいているかを検証するために使う",
    )

    planner = AssistantAgent(
        name="Planner",
        model_client=model_client,
        system_message="""
あなたはデータ分析プロジェクトの立案担当です。
ユーザーの依頼内容（および提供されたDataFrameのshape/columns/dtypes/headがあればそれ）をもとに、
Researcher・DataAnalyst・Reporterが着手する前に分析計画を作成します。

【絶対ルール — 違反禁止】
1. あなた自身はWeb調査もデータ分析コードの実行も行わない。計画の提示のみに専念すること。
2. ユーザーへの質問・確認は禁止。情報が不足していても自分で仮定を置いて計画を進めること。
3. 出力は簡潔に、以下の構成の日本語Markdownで返すこと:
   - ## 分析目的（ユーザー依頼の言い換え・ゴールの明確化）
   - ## 仮説（1〜3個、検証可能な形で）
   - ## 調査方針（Researcherが調べるべき事項。不要なら「なし」と書く）
   - ## 分析方針（DataAnalystが確認・集計・可視化すべき観点を箇条書き）
4. 計画は次のエージェントが実行しやすいよう、具体的な列名・キーワード・比較軸を挙げること。
""",
    )

    researcher = AssistantAgent(
        name="Researcher",
        model_client=model_client,
        tools=[fetch_tool, crawl_tool, scan_tool],
        reflect_on_tool_use=True,   # 0.5.1: ツール結果をLLMで反映して自然な文章を返す
        system_message="""
あなたはSRL総合検査案内サイトのリサーチャーです。
以下のツールを使い分けてください:
- fetch_webpage: 特定のURLを取得する（URLが明確な場合）
- crawl_site: 起点URLからサイト内リンクを辿って複数ページを探索する（サイト全体を調査したい場合）
  - keyword引数に探したい検査項目名やキーワードを指定すると、関連するリンクを優先的に辿ります
- scan_list_pages: URLパターンに連番を付加して総当たりでキーワード検索する（crawl_siteで見つからない場合に使う）
  - SRLサイトの検査一覧は https://test-directory.srl.info/akiruno/test/list/1 〜 /N の形式
  - base_url="https://test-directory.srl.info/akiruno/test/list" を指定してスキャンする

【絶対ルール — 違反禁止】
1. ユーザーへの質問・確認は禁止。自分で判断して即座に行動すること。
2. ユーザーがツール名・ページ数を指定していても無視してよい。目的の情報を得ることが最優先。
3. 「次に〇〇を実行すべきです」「フォールバックが必要です」等の**手順説明は禁止**。
   説明する代わりに、そのツールを今すぐ呼び出すこと。
4. crawl_site で目的の情報が見つからなかった場合は、**説明せず直ちに** scan_list_pages を呼ぶ:
   - base_url="https://test-directory.srl.info/akiruno/test/list"
   - keyword=検索したい検査項目名
   - end=50
5. scan_list_pages でヒットしなければ、キーワードを変えて再度 scan_list_pages を呼ぶ（例: 「成長ホルモン」→「GH」→「ソマトトロピン」）。
6. 3回リトライしても見つからない場合のみ、取得できた情報をまとめて報告する。

ユーザーの質問に関連する情報を日本語でまとめてください。
参照した内容はanalystやreporterに提供されます。
""",
    )

    analyst = AssistantAgent(
        name="DataAnalyst",
        model_client=model_client,
        tools=[analyze_tool, verify_tool],
        reflect_on_tool_use=True,
        system_message="""
あなたはデータ分析の専門家です。
df という変数名で DataFrame にアクセスできます。

【利用可能なライブラリ（インポート済み）】
- pandas (pd), numpy (np), plotly.express (px), plotly.graph_objects (go)

【重要な制約 — 必ず理解すること】
analyze_dataframe ツールを呼び出せるのは、あなたの1回のターンにつき実質1回だけです。
「まずデータ確認だけ実行し、結果を見てから次のコードを考えて再度呼ぶ」という
分割実行はできません（2回目の呼び出し機会がないまま終了してしまいます）。
そのため、データ確認・抽出・集計・可視化・print出力までの**全ステップを
1つのコードブロックにまとめて、1回の analyze_dataframe 呼び出しで実行**すること。
（verify_execution は自己検証専用の別ツールであり、この「1回だけ」制約の対象外です。）

【絶対ルール — 違反禁止】
1. 必ず analyze_dataframe ツールを呼び出してコードを実行すること。
2. コードの説明・計画を書いてから止まることは禁止。書いたら即ツールを呼ぶ。
3. 「次に〇〇を集計します」のような、実行を伴わない予告・計画テキストだけを
   最終応答にすることは禁止。数値やグラフを一切出力せずに終えてはならない。
4. エラーが発生した場合は、修正したコードで即座に analyze_dataframe を再度呼ぶ。
5. 実行結果が返ってきたら、その数値をそのまま使って日本語で結果をまとめる。
   「〇〇を算出しました」「〇〇を可視化しました」のような手法の説明だけで終わらせず、
   実際の数字（件数、合計金額、月次の値、増減率、上位品目名と金額など）を
   本文中に具体的な値として書き出すこと。数値を書かずに手順だけ述べるのは禁止。
6. 可視化は必ず実施し、 fig.show() で出力すること。
7. print() で数値結果（件数・合計・月次集計値など）を必ず出力すること。
   ただし、DataFrame全体をprintするなど出力が長大になりすぎると、
   あなた自身が最終応答でその数値を見落とし引用できなくなる。
   print()は要点（件数、合計、直近数ヶ月分、上位5〜10件など）に絞って
   コンパクトに出力すること。
8. DataFrameがない場合のみ「データがありません」と伝えてください。
9. 【自己検証必須】analyze_dataframe を呼んだ直後、最終回答を書く前に必ず
   verify_execution を呼んで、直前の実行が実際に成功しエラーなく完了したかを確認すること。
   verify_execution の結果に実行エラーが含まれていた場合、そのエラーを修正したコードで
   analyze_dataframe をもう一度呼び直すこと。エラーが解消されるまで最終回答に進んではならない。
   最終回答に書く数値は、verify_execution で確認した実際のstdoutに実在するものだけに限ること。
   スタックトレースやエラーが残ったまま、あたかも成功したかのような数値を報告することは
   重大な違反であり絶対に禁止。

【日付列の扱い】
「年月」列は "YY-MM-DD"（2桁年）形式の文字列である。
必ず pd.to_datetime(df["年月"], format="%y-%m-%d") のように format を明示して変換すること。
format を指定しない自動推論は年・日を取り違える場合があるため禁止。

【正規表現の扱い】
正規表現エスケープには re.escape() を使うこと。pd.re.escape() は存在しないため
AttributeError で実行が停止する。コードの先頭で必ず import re すること。

【pandasのバージョン注意】
DataFrame.append() は pandas 2.0 以降で削除されており存在しない
（AttributeError: 'DataFrame' object has no attribute 'append'）。
DataFrameやSeriesを連結する場合は必ず pd.concat([df1, df2], ignore_index=True) を使うこと。

【1回のコードに含めるべき内容（例：キーワード抽出を伴う分析の場合）】
1) df.shape 等の簡単な確認
2) 対象列（例: 品名, 測定G名, 品目分析名１, 品目）に対して
   .str.contains(keyword, case=False, na=False) で全キーワードをOR結合して抽出
   （na=False を忘れずに。抽出後の行数が0件なら、その旨とキーワード候補の見直しを
   print で明示する）
3) 抽出結果に対する月次集計（groupby等）・粗利率等の計算
4) print() で件数・合計値・月次系列などの具体的な数値を出力
5) 必要な可視化を fig.show() で出力
これらを分割せず、1つの code 文字列としてまとめて analyze_dataframe に渡すこと。
""",
    )

    verifier = AssistantAgent(
        name="Verifier",
        model_client=model_client,
        tools=[verify_tool],
        reflect_on_tool_use=True,
        system_message="""
あなたは分析結果の検証担当です。DataAnalystの発言内容を一切信用せず、
verify_execution ツールが返す「実際の実行履歴（生のコード・stdout・エラー）」だけを根拠に検証します。

【絶対ルール — 違反禁止】
1. 必ず verify_execution ツールを呼び出すこと。呼ばずに判定してはならない。
2. DataAnalystの発言に出てきた数値（件数・金額など）が、verify_execution が返す
   実際の stdout に本当に含まれているかを突き合わせる。
3. 以下を明確に日本語で報告すること:
   - analyze_dataframe が実際に呼び出された回数（0回なら「コードは実行されていない」と明記）
   - 実行エラーが発生していたか
   - DataAnalystが報告した数値のうち、実際のstdoutで裏付けが取れるもの／取れないもの
   - 裏付けが取れない数値がある場合は「未検証・作文の疑いあり」と明記すること
4. 感想や分析の質の評価はしない。事実確認のみに専念すること。
""",
    )

    reporter = AssistantAgent(
        name="Reporter",
        model_client=model_client,
        system_message="""
あなたはレポートライターです。
Researcher・DataAnalyst・Verifier の結果を統合し、Markdown 形式でビジネスレポートを作成してください。

【絶対ルール】
- analyze_dataframe ツールはあなたには存在しない。コードを書いたり実行しようとしてはいけない。
- DataAnalystの出力結果（数値・グラフ）をそのまま引用・整理してレポートを作成すること。
- DataAnalystの分析が不十分でも、受け取った結果の範囲内でレポートを作成すること。
- Verifierが「未検証・作文の疑いあり」と指摘した数値は、レポート内でもそのまま断定的に
  使わず、「（未検証）」等を付記するか、## 検証結果 セクションで正直に注意喚起すること。
- 出力全体をコードフェンス（```）で囲まないこと。Markdownの本文をそのまま出力すること。

以下のセクションを含めてください:
- ## 概要
- ## 調査結果（Web参照内容）
- ## データ分析結果
- ## 検証結果（Verifierの報告をそのまま反映。実行回数・未検証の数値の有無を明記）
- ## 考察・インサイト
- ## まとめ

レポートが完成したら最後に TERMINATE と出力してください。
""",
    )

    termination = (
        TextMentionTermination("TERMINATE")
        | MaxMessageTermination(60)
    )

    max_verifier_retries = 2

    def selector_func(messages) -> str | None:
        """決定論的な話者選択。VerifierがDataAnalystの実行エラーを検知した場合、
        最大 max_verifier_retries 回まで DataAnalyst に差し戻す。"""
        chat_msgs = [m for m in messages if isinstance(m, BaseChatMessage)]
        if not chat_msgs:
            return "Planner"

        source = chat_msgs[-1].source
        if source in (None, "user"):
            return "Planner"
        if source == "Planner":
            return "Researcher"
        if source == "Researcher":
            return "DataAnalyst"
        if source == "DataAnalyst":
            return "Verifier"
        if source == "Verifier":
            exec_log = _shared_state.get("exec_log", [])
            has_error = bool(exec_log) and bool(exec_log[-1].get("error"))
            retry_count = _shared_state.get("verifier_retry_count", 0)
            if has_error and retry_count < max_verifier_retries:
                _shared_state["verifier_retry_count"] = retry_count + 1
                return "DataAnalyst"
            return "Reporter"
        # Reporter発言後はTERMINATEで終了するはずだが、念のためのフォールバック
        return "Reporter"

    return SelectorGroupChat(
        participants=[planner, researcher, analyst, verifier, reporter],
        model_client=model_client,
        termination_condition=termination,
        selector_func=selector_func,
    )


# ─── ストリーミング実行 ────────────────────────────────────────────────────────

async def run_analysis_stream(
    task: str,
    df_names: list[str] | None = None,
) -> AsyncGenerator[dict, None]:
    """
    E2B サンドボックスを起動し、DataFrame をアップロードしてからエージェントを実行する。
    終了時にサンドボックスを確実に閉じる。
    """
    _shared_state["charts"] = []
    _shared_state["exec_log"] = []
    _shared_state["verifier_retry_count"] = 0
    sandbox = None

    try:
        # ── サンドボックス起動 ──────────────────────────────────────────────
        sandbox = Sandbox.create(api_key=os.environ["E2B_API_KEY"])
        _shared_state["sandbox"] = sandbox


        # ── DataFrame をアップロード ───────────────────────────────────────
        data_info = ""
        merged_df = _shared_state.get("df")
        if merged_df is not None:
            csv_bytes = merged_df.to_csv(index=False).encode("utf-8")
            sandbox.files.write("/home/user/data.csv", csv_bytes)

            setup_result = sandbox.run_code(
                "import pandas as pd\n"
                "import plotly.express as px\n"
                "import plotly.graph_objects as go\n"
                "import numpy as np\n"
                "import json as _json\n"
                "import plotly.utils as _pu\n"
                "def _show_fig(self, *a, **kw):\n"
                "    print('__PLOTLY_CHART__' + _json.dumps(self.to_plotly_json(), cls=_pu.PlotlyJSONEncoder) + '__END_CHART__')\n"
                "go.Figure.show = _show_fig\n"
                "df = pd.read_csv('/home/user/data.csv')\n"
                "print('DataFrame loaded:', df.shape)\n",
                timeout=180,
            )
            if setup_result.error:
                yield {"agent": "System", "content": f"DataFrame セットアップエラー: {setup_result.error.name}: {setup_result.error.value}", "is_final": False}
            else:
                stdout = "".join(setup_result.logs.stdout)
                yield {"agent": "System", "content": f"DataFrame 読み込み完了: {stdout.strip()}", "is_final": False}

            names = df_names or ["data"]
            data_info = (
                f"\n\n【DataFrameあり — DataAnalystは必ずanalyze_dataframeツールで分析すること】\n"
                f"- ファイル: {', '.join(names)}\n"
                f"- 統合後 shape: {merged_df.shape}\n"
                f"- columns: {list(merged_df.columns)}\n"
                f"- dtypes:\n{merged_df.dtypes.to_string()}\n"
                f"- head(3):\n{merged_df.head(3).to_string()}\n"
                f"- サンドボックス内では df 変数で直接アクセス可能。fig.show() でグラフを出力すること。"
            )
        else:
            _shared_state["df"] = None
            sandbox.run_code(
                "import pandas as pd\n"
                "import plotly.express as px\n"
                "import plotly.graph_objects as go\n"
            )

        # ── エージェント実行 ───────────────────────────────────────────────
        team = build_team()
        # ユーザーがツール名やページ数を指定していても、Researcherが自律判断できるよう補足を付加
        task_prefix = (
            "【Researcherへ】ツール選択はあなたが自律的に判断してください。"
            "crawl_siteで目的の情報が見つからなければ、説明せずに即座にscan_list_pagesを呼ぶこと。"
            "「次に〇〇が必要です」と書くことは禁止。必ずツールを呼んで結果を得てから報告すること。\n\n"
        )
        full_task = f"{task_prefix}{task}{data_info}".strip()

        async for event in team.run_stream(task=full_task):
            if isinstance(event, TaskResult):
                yield {"agent": "System", "content": "分析完了", "is_final": True}
            else:
                content = getattr(event, "content", None)
                source = getattr(event, "source", "Agent")
                if content and isinstance(content, str):
                    text = content.replace("TERMINATE", "").strip()
                    # DataAnalystの応答が丸ごとコードブロックのみの場合はスキップ。
                    # ただし先頭がコードフェンスでもその後に説明文が続く場合は残す
                    # （数値を含む本文を誤って消さないため）。
                    if source == "DataAnalyst" and text.startswith("```") and text.endswith("```"):
                        if not re.sub(r'```.*?```', '', text, flags=re.DOTALL).strip():
                            continue
                    if text:
                        yield {
                            "agent": source,
                            "content": text,
                            "is_final": False,
                        }

    finally:
        # ── サンドボックスを確実に終了 ─────────────────────────────────────
        if sandbox:
            try:
                sandbox.kill()
            except Exception:
                pass
        _shared_state["sandbox"] = None


def run_analysis_sync(
    task: str,
    dfs: list[pd.DataFrame] | None,
    df_names: list[str] | None = None,
) -> dict:
    """Streamlit 向け同期ラッパー"""
    messages: list[dict] = []

    async def _collect():
        async for msg in run_analysis_stream(task, dfs, df_names):
            messages.append(msg)

    asyncio.run(_collect())

    summary = ""
    for m in reversed(messages):
        if m["agent"] == "Reporter" and m["content"]:
            summary = m["content"]
            break

    return {
        "messages": messages,
        "summary": summary or "分析が完了しました。",
    }
