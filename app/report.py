"""
Markdown レポート生成ユーティリティ
"""
from datetime import datetime


def build_report(messages: list[dict], task: str) -> str:
    """
    エージェントの会話ログからMarkdownレポートを組み立てる。
    Reporterの出力がメインコンテンツになる。
    """
    now = datetime.now().strftime("%Y年%m月%d日 %H:%M")

    # Reporterの出力を抽出
    reporter_output = ""
    for m in reversed(messages):
        if m.get("agent") == "Reporter" and m.get("content"):
            reporter_output = m["content"]
            break

    lines = []
    lines.append("# 📊 AI分析レポート")
    lines.append(f"\n**作成日時:** {now}  ")
    lines.append(f"**分析タスク:** {task}\n")
    lines.append("---\n")

    if reporter_output:
        # Reporterが生成したMarkdownをそのまま使用
        lines.append(reporter_output)
    else:
        # フォールバック: 全エージェントの発言をまとめる
        lines.append("## エージェント分析結果\n")
        for m in messages:
            if m.get("content") and not m.get("is_final"):
                lines.append(f"### 🤖 {m['agent']}\n")
                lines.append(m["content"])
                lines.append("")

    # 会話ログ（折りたたみ）
    lines.append("\n\n---\n")
    lines.append("<details><summary>📋 詳細な会話ログ</summary>\n")
    for m in messages:
        if m.get("content") and not m.get("is_final"):
            agent_icon = {
                "Researcher": "🔍",
                "DataAnalyst": "📊",
                "Verifier": "✅",
                "Reporter": "📝",
            }.get(m["agent"], "🤖")
            lines.append(f"**{agent_icon} {m['agent']}**\n")
            lines.append(m["content"])
            lines.append("\n---")
    lines.append("\n</details>")

    return "\n".join(lines)
