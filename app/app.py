"""
AutoGen 0.4 データ分析エージェント — Streamlit フロントエンド
"""
import asyncio
import base64
import io as _io
import json
import os

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from analyst import run_analysis_stream, run_followup_stream, close_sandbox, _shared_state
from report import build_report

st.set_page_config(
    page_title="AI データ分析エージェント",
    page_icon="🤖",
    layout="wide",
)

# ─── スタイル ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.msg-box {
    background: #fafafa;
    border-left: 3px solid #ddd;
    padding: 10px 14px;
    border-radius: 0 8px 8px 0;
    margin-bottom: 12px;
    font-size: 0.88rem;
}
.report-box {
    background: #fff;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 24px;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)


# ─── サイドバー ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.divider()
    st.header("🏢 ビジネスコンテキスト")
    biz_description = st.text_area(
        "ビジネス概要（業種・事業モデル・顧客層・KPIなど）",
        value="",
        height=100,
        placeholder="例: BtoB臨床検査受託事業。主要顧客は病院・クリニック。KPIは受注件数・粗利率。",
        help="分析結果から具体的なビジネスアクションを提案する際に活用します",
    )

    st.divider()
    st.header("🌐 Web参照URL")
    web_urls_text = st.text_area(
        "参照するURL（1行に1つ、空欄でスキップ）",
        value="https://www.hugp.com/\nhttps://test-directory.srl.info/akiruno/",
        height=100,
        help="エージェントがこれらのURLの内容を取得して分析に活用します。1行目は会社URLとしてビジネス理解にも使われます。",
    )
    web_urls = [u.strip() for u in web_urls_text.splitlines() if u.strip()]
    biz_url = web_urls[0] if web_urls else ""
    _shared_state["business_context"] = {
        "url": biz_url,
        "description": biz_description.strip(),
    }

    st.divider()
    st.header("📂 データアップロード")
    uploaded_files = st.file_uploader(
        "CSV / Excel（複数可）", type=["csv", "xlsx"], accept_multiple_files=True
    )

    def _load(f) -> pd.DataFrame:
        if f.name.endswith(".csv"):
            raw = f.read()
            for enc in ("utf-8", "cp932", "utf-8-sig"):
                try:
                    return pd.read_csv(_io.BytesIO(raw), encoding=enc)
                except UnicodeDecodeError:
                    continue
            return pd.read_csv(_io.BytesIO(raw), encoding="cp932", encoding_errors="replace")
        return pd.read_excel(f)

    dfs, df_names = [], []
    if uploaded_files:
        for f in uploaded_files:
            loaded = _load(f)
            dfs.append(loaded)
            df_names.append(f.name)
            st.markdown(f"**{f.name}** — {loaded.shape[0]} 行 × {loaded.shape[1]} 列")
            st.dataframe(loaded.head(3), use_container_width=True)

        if len(dfs) == 1:
            _shared_state["df"] = dfs[0]
        else:
            # ファイル構成が変わったらリセット
            current_names = tuple(df_names)
            if st.session_state.get("_upload_key") != current_names:
                st.session_state["_upload_key"] = current_names
                st.session_state["base_dfs"] = list(zip(df_names, dfs))
                st.session_state["merged_df"] = dfs[0]
                st.session_state["join_steps"] = [{}]
                st.session_state["step_results"] = {}

            st.divider()
            st.markdown("**🔗 結合ステップ**")

            # 全ファイル縦結合（同一スキーマのファイルを concat する）
            if st.button("⬇ 全ファイルを縦に結合（同一スキーマ用）"):
                try:
                    all_dfs = [df for _, df in st.session_state["base_dfs"]]
                    concated = pd.concat(all_dfs, ignore_index=True)
                    st.session_state["merged_df"] = concated
                    st.session_state["step_results"] = {}
                    _shared_state["df"] = concated
                    st.success(f"縦結合完了: {concated.shape[0]} 行 × {concated.shape[1]} 列（{len(all_dfs)} ファイル）")
                    st.rerun()
                except Exception as e:
                    st.error(f"縦結合エラー: {e}")

            # ステップ状態の初期化
            if "join_steps" not in st.session_state:
                st.session_state["join_steps"] = [{}]
            if "step_results" not in st.session_state:
                st.session_state["step_results"] = {}

            base_dict = dict(st.session_state["base_dfs"])

            def _table_options(step_idx):
                opts = list(base_dict.keys())
                for j in range(step_idx):
                    if j in st.session_state["step_results"]:
                        opts = [f"ステップ {j+1} の結果"] + opts
                return opts

            def _get_df(name, step_idx):
                for j in range(step_idx):
                    if name == f"ステップ {j+1} の結果" and j in st.session_state["step_results"]:
                        return st.session_state["step_results"][j]
                return base_dict.get(name)

            for idx in range(len(st.session_state["join_steps"])):
                st.markdown(f"###### ステップ {idx + 1}")
                col1, col2 = st.columns(2)
                with col1:
                    l_name = st.selectbox("左テーブル", _table_options(idx), key=f"lt_{idx}")
                    l_df = _get_df(l_name, idx)
                    l_key = st.selectbox("左キー列", list(l_df.columns) if l_df is not None else [], key=f"lk_{idx}")
                with col2:
                    r_name = st.selectbox("右テーブル", _table_options(idx), key=f"rt_{idx}")
                    r_df = _get_df(r_name, idx)
                    r_key = st.selectbox("右キー列", list(r_df.columns) if r_df is not None else [], key=f"rk_{idx}")

                how = st.radio("結合種別", ["left", "inner", "outer"], horizontal=True, key=f"how_{idx}")

                if st.button("▶ このステップを実行", key=f"exec_{idx}"):
                    try:
                        rename_map = {
                            c: f"{c}_{r_name}" for c in r_df.columns
                            if c != r_key and c in set(l_df.columns)
                        }
                        rdf = r_df.rename(columns=rename_map).drop_duplicates(subset=[r_key])
                        joined = pd.merge(l_df, rdf, left_on=l_key, right_on=r_key, how=how)
                        joined = joined.loc[:, ~joined.columns.duplicated()].drop_duplicates()
                        st.session_state["step_results"][idx] = joined
                        st.session_state["merged_df"] = joined
                        _shared_state["df"] = joined
                        st.rerun()
                    except Exception as e:
                        st.error(f"結合エラー: {e}")

                if idx in st.session_state["step_results"]:
                    r = st.session_state["step_results"][idx]
                    st.success(f"結果: {r.shape[0]} 行 × {r.shape[1]} 列")
                    st.dataframe(r.head(3), use_container_width=True)

                st.divider()

            if st.button("＋ ステップを追加"):
                st.session_state["join_steps"].append({})
                st.rerun()

            current = st.session_state["merged_df"]
            _shared_state["df"] = current
            st.success(f"現在の統合テーブル: {current.shape[0]:,} 行 × {current.shape[1]} 列")
            with st.expander("統合テーブルのプレビュー（先頭5行）", expanded=True):
                st.dataframe(current.head(5), use_container_width=True)

    st.divider()
    st.caption("AutoGen **0.5.1** (AgentChat API)")


# ─── セッション初期化 ──────────────────────────────────────────────────────────
for key, default in [
    ("agent_messages", []),
    ("report_md", None),
    ("last_task", ""),
    ("charts", []),
    ("followup_messages", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─── メイン ───────────────────────────────────────────────────────────────────
st.title("🤖 AI データ分析エージェント")
st.caption("Web参照 × データ分析 × レポート生成 | AutoGen 0.5.1 AgentChat")

# 入力エリア
task_input = st.text_area(
    "分析タスクを入力",
    placeholder="例: 売上データを分析して、売上の傾向や課題をレポートにまとめてください。",
    height=90,
)

col1, col2, col3 = st.columns([2, 2, 5])
with col1:
    run_btn = st.button("▶ 分析開始", type="primary", use_container_width=True)
with col2:
    clear_btn = st.button("🗑 クリア", use_container_width=True)
with col3:
    if st.session_state["report_md"]:
        st.download_button(
            "⬇️ レポートをダウンロード (.md)",
            data=st.session_state["report_md"],
            file_name="analysis_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

if clear_btn:
    close_sandbox()
    st.session_state["agent_messages"] = []
    st.session_state["report_md"] = None
    st.session_state["charts"] = []
    st.session_state["followup_messages"] = []
    st.rerun()


# ─── 分析実行（ストリーミング）─────────────────────────────────────────────────
def _render_log_message(msg: dict, container=None) -> None:
    """1エージェント分のログを折りたたみ表示する"""
    preview = msg["content"].splitlines()[0][:60] if msg["content"] else "(内容なし)"
    target = container if container is not None else st
    with target.expander(f"{msg['agent']} — {preview}", expanded=False):
        st.markdown(
            f'<div class="msg-box">{msg["content"]}</div>',
            unsafe_allow_html=True,
        )

if run_btn and task_input:

    # URLをタスクに組み込む
    full_task = task_input
    if web_urls:
        urls_str = "\n".join(web_urls)
        full_task = f"{task_input}\n\n参照URL:\n{urls_str}"

    st.session_state["last_task"] = full_task
    st.session_state["agent_messages"] = []
    st.session_state["report_md"] = None
    st.session_state["followup_messages"] = []

    st.divider()
    st.subheader("💬 エージェントの対話")

    # ストリーミング表示用コンテナ
    stream_container = st.container()

    # 0.4系: run_stream を asyncio で回してリアルタイム表示
    async def stream_to_ui():
        async for msg in run_analysis_stream(
            task=full_task,
            df_names=df_names or None,
            keep_sandbox=True,
        ):
            st.session_state["agent_messages"].append(msg)
            _render_log_message(msg, container=stream_container)

    _shared_state["charts"] = []  # チャートリストをリセット

    with st.spinner("エージェントが分析中..."):
        asyncio.run(stream_to_ui())

    # グラフ表示
    charts = _shared_state.get("charts", [])
    if charts:
        st.subheader("📊 可視化結果")
        for i, chart in enumerate(charts):
            if chart["type"] == "plotly":
                try:
                    chart_data = json.loads(chart["json"]) if isinstance(chart["json"], str) else chart["json"]
                    fig = go.Figure(data=chart_data.get("data", []), layout=chart_data.get("layout", {}))
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"グラフ {i+1} の描画に失敗しました: {e}")
            elif chart["type"] == "plotly_html":
                st.components.v1.html(chart["html"], height=500, scrolling=True)
            elif chart["type"] == "matplotlib":
                try:
                    st.image(base64.b64decode(chart["b64"]), use_container_width=True)
                except Exception as e:
                    st.warning(f"グラフ {i+1} の描画に失敗しました: {e}")
        st.session_state["charts"] = charts
    else:
        st.session_state["charts"] = []

    # レポート自動生成
    report = build_report(
        messages=st.session_state["agent_messages"],
        task=task_input,
    )
    st.session_state["report_md"] = report
    st.rerun()


# ─── 過去の会話ログ表示（再実行後）──────────────────────────────────────────────
if st.session_state["agent_messages"] and not run_btn:
    st.divider()
    st.subheader("💬 エージェントの対話")
    for msg in st.session_state["agent_messages"]:
        _render_log_message(msg)
    if st.session_state.get("charts"):
        st.subheader("📊 可視化結果")
        for i, chart in enumerate(st.session_state["charts"]):
            if chart["type"] == "plotly":
                try:
                    chart_data = json.loads(chart["json"]) if isinstance(chart["json"], str) else chart["json"]
                    fig = go.Figure(data=chart_data.get("data", []), layout=chart_data.get("layout", {}))
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"グラフ {i+1} の描画に失敗: {e}")
            elif chart["type"] == "plotly_html":
                st.components.v1.html(chart["html"], height=500, scrolling=True)
            elif chart["type"] == "matplotlib":
                try:
                    st.image(base64.b64decode(chart["b64"]), use_container_width=True)
                except Exception as e:
                    st.warning(f"グラフ {i+1} の描画に失敗: {e}")


# ─── レポート表示 ──────────────────────────────────────────────────────────────
if st.session_state["report_md"]:
    st.divider()
    st.subheader("📄 生成レポート")
    with st.container():
        st.markdown(st.session_state["report_md"])


# ─── フォローアップ会話 ─────────────────────────────────────────────────────────
def _render_followup_charts(charts: list[dict]) -> None:
    for i, chart in enumerate(charts):
        if chart["type"] == "plotly":
            try:
                chart_data = json.loads(chart["json"]) if isinstance(chart["json"], str) else chart["json"]
                fig = go.Figure(data=chart_data.get("data", []), layout=chart_data.get("layout", {}))
                st.plotly_chart(fig, use_container_width=True, key=f"followup_chart_{id(charts)}_{i}")
            except Exception as e:
                st.warning(f"グラフの描画に失敗しました: {e}")
        elif chart["type"] == "plotly_html":
            st.components.v1.html(chart["html"], height=500, scrolling=True)
        elif chart["type"] == "matplotlib":
            try:
                st.image(base64.b64decode(chart["b64"]), use_container_width=True)
            except Exception as e:
                st.warning(f"グラフの描画に失敗しました: {e}")


if st.session_state["report_md"]:
    st.divider()
    st.subheader("💬 レポートについて質問する")

    for turn in st.session_state["followup_messages"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("charts"):
                _render_followup_charts(turn["charts"])

    followup_question = st.chat_input("レポートについて追加で質問する")
    if followup_question:
        st.session_state["followup_messages"].append({"role": "user", "content": followup_question})

        async def stream_followup():
            answer_parts = []
            new_charts = []
            async for msg in run_followup_stream(
                question=followup_question,
                report_md=st.session_state["report_md"],
                chat_history=st.session_state["followup_messages"][:-1],
                business_context=_shared_state.get("business_context"),
            ):
                if msg.get("is_final"):
                    new_charts.extend(msg.get("new_charts", []))
                elif msg.get("content"):
                    answer_parts.append(msg["content"])
            return answer_parts, new_charts

        with st.spinner("回答を生成中..."):
            answer_parts, new_charts = asyncio.run(stream_followup())

        answer_text = "\n\n".join(answer_parts) if answer_parts else "回答を生成できませんでした。"
        st.session_state["followup_messages"].append(
            {"role": "assistant", "content": answer_text, "charts": new_charts}
        )
        st.rerun()
