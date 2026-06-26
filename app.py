"""
PromptBench — LLM Prompt Değerlendirme Platformu
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Full-stack evaluation system: Python backend + Streamlit frontend
"""

import json
import logging
import os
import csv
import io
import statistics
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from src.config import TASKS_PATH, MODEL_NAME, DB_PATH
from src.storage import init_db, save_run, get_all_runs, get_run_details
from src.llm_client import AnthropicClient
from src.runner import run_evaluation

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PromptBench",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #667eea20;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        margin-top: 0.3rem;
    }
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.6rem 1rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .stTextArea textarea {
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
    }
    div[data-testid="stDataFrame"] {
        font-size: 0.85rem;
    }
    @media (prefers-color-scheme: dark) {
        .sub-header { color: #aaa; }
        .metric-label { color: #999; }
    }
</style>
""", unsafe_allow_html=True)

# ── Initialize ───────────────────────────────────────────────────────────
init_db()

if "run_result" not in st.session_state:
    st.session_state.run_result = None

if "anthropic_client" not in st.session_state:
    st.session_state.anthropic_client = AnthropicClient()

if "theme" not in st.session_state:
    st.session_state.theme = "light"

if "history_filter" not in st.session_state:
    st.session_state.history_filter = ""

client = st.session_state.anthropic_client

# ── Load tasks ───────────────────────────────────────────────────────────
with open(TASKS_PATH, "r", encoding="utf-8") as f:
    tasks_data = json.load(f)

task_names = [t["name"] for t in tasks_data]
task_map = {t["name"]: t for t in tasks_data}

DEFAULT_PROMPTS = {
    "summarization": "Aşağıdaki metni kısa ve öz bir şekilde özetle:\n\n{input}",
    "sentiment": "Aşağıdaki ürün yorumunun duygu durumunu değerlendir. Sadece 'pozitif' veya 'negatif' yanıtını ver:\n\n{input}",
    "qa": "{input}",
}

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='main-header'>🎯 PromptBench</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>LLM Prompt Değerlendirme</div>", unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Yapılandırma")

    model_options = {
        "claude-sonnet-4-6": "Claude Sonnet 4 (Önerilen)",
        "claude-3-5-sonnet-20241022": "Claude 3.5 Sonnet",
        "claude-3-haiku-20240307": "Claude 3 Haiku (Hızlı)",
    }
    selected_model = st.selectbox(
        "Model",
        list(model_options.keys()),
        format_func=lambda x: model_options[x],
        index=0,
    )

    max_tokens = st.slider("Maksimum Token", 256, 4096, 1024, step=128)

    st.divider()
    st.markdown("### ℹ️ Bilgi")
    st.markdown(
        f"""
        - **Veritabanı:** `{DB_PATH}`
        - **Görevler:** `{TASKS_PATH}`
        - **Toplam test:** {sum(len(t['test_cases']) for t in tasks_data)}
        """
    )

    st.divider()
    st.markdown("### 📤 Dışa Aktar")
    if st.session_state.run_result is not None:
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("📥 CSV", use_container_width=True):
                res = st.session_state.run_result
                csv_buffer = io.StringIO()
                writer = csv.writer(csv_buffer)
                writer.writerow(["Girdi", "Beklenen", "Çıktı", "ROUGE-L",
                                 "Judge", "Gecikme(ms)", "Giriş Token", "Çıkış Token"])
                for r in res["results"]:
                    writer.writerow([
                        r["input"][:50], r["expected"], r["output"][:80],
                        f"{r['rouge_l']:.3f}", r["judge_score"],
                        f"{r['latency_ms']:.3f}", r["input_tokens"],
                        r["output_tokens"],
                    ])
                st.download_button(
                    "İndir",
                    data=csv_buffer.getvalue(),
                    file_name=f"promptbench_{res['task_name']}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                )
        with col_b:
            if st.button("📋 JSON", use_container_width=True):
                res = st.session_state.run_result
                json_str = json.dumps(res, ensure_ascii=False, indent=2, default=str)
                st.download_button(
                    "İndir",
                    data=json_str,
                    file_name=f"promptbench_{res['task_name']}_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                )

# ── Main Content ─────────────────────────────────────────────────────────
st.markdown("<div class='main-header'>🎯 PromptBench</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>LLM prompt'larınızı değerlendirin, karşılaştırın ve optimize edin.</div>",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🆕 Yeni Değerlendirme", "📊 Karşılaştırma", "📜 Geçmiş"])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Yeni Değerlendirme
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 2])

    with col_left:
        selected_task = st.selectbox("🎯 Görev Seçin", task_names, key="tab1_task")
        task = task_map[selected_task]

        st.caption(f"📝 **{len(task['test_cases'])}** test senaryosu")

        with st.expander("🔍 Test senaryolarını önizle", expanded=False):
            for i, tc in enumerate(task["test_cases"], 1):
                st.markdown(f"**{i}.** `{tc['input'][:80]}...`")
                st.caption(f"Beklenen: _{tc['expected'][:80]}_")
                if i < len(task["test_cases"]):
                    st.divider()

    with col_right:
        default_prompt = DEFAULT_PROMPTS.get(selected_task, "{input}")
        prompt_template = st.text_area(
            "✏️ Prompt Şablonu",
            value=default_prompt,
            height=180,
            help="Metnin içinde {input} placeholder'ını kullanın. LLM her test girdisi için burayı dolduracaktır.",
            placeholder="Örn: Aşağıdaki metni özetle:\n\n{input}",
        )

        st.caption("💡 İpucu: `{input}` yerine her test senaryosundaki girdi otomatik yerleştirilir.")

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        eval_button = st.button("🚀 Değerlendirmeyi Başlat", use_container_width=True)

    if eval_button:
        st.session_state.run_result = None
        progress_bar = st.progress(0, text="⏳ Hazırlanıyor...")
        status_text = st.empty()

        test_cases = task["test_cases"]
        n = len(test_cases)

        st.session_state.anthropic_client = AnthropicClient(
            model=selected_model,
            max_tokens=max_tokens,
        )
        client = st.session_state.anthropic_client

        eval_result = run_evaluation(prompt_template, task, client)

        run_id = save_run(selected_task, prompt_template, eval_result["results"])

        st.session_state.run_result = {
            "task_name": eval_result["task_name"],
            "prompt_template": eval_result["prompt_template"],
            "results": eval_result["results"],
            "avg_rouge": eval_result["avg_rouge"],
            "avg_judge": eval_result["avg_judge"],
            "avg_latency_ms": eval_result["avg_latency_ms"],
            "avg_tokens": eval_result["avg_tokens"],
            "run_id": run_id,
            "model": selected_model,
            "max_tokens": max_tokens,
            "created_at": datetime.now().isoformat(),
        }

        status_text.success("✅ Değerlendirme tamamlandı!")
        progress_bar.progress(1.0, text="✅ Tamamlandı")

    # Sonuç gösterimi
    if st.session_state.run_result is not None:
        res = st.session_state.run_result
        st.divider()
        st.markdown("### 📊 Değerlendirme Sonuçları")

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)

        avg_rouge = res["avg_rouge"]
        avg_judge = res["avg_judge"]
        avg_lat = res["avg_latency_ms"]
        avg_tok = res["avg_tokens"]

        col_m1.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{avg_rouge:.3f}</div>"
            f"<div class='metric-label'>📐 Ortalama ROUGE-L</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        col_m2.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{avg_judge:.2f}</div>"
            f"<div class='metric-label'>⭐ Ortalama Judge Skoru</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        col_m3.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{avg_lat:.1f}</div>"
            f"<div class='metric-label'>⚡ Ortalama Gecikme (ms)</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        col_m4.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{int(avg_tok)}</div>"
            f"<div class='metric-label'>📦 Ortalama Token</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Detaylı sonuç tablosu
        st.divider()
        st.markdown("### 📋 Test Bazında Detaylar")

        df = pd.DataFrame(
            [
                {
                    "#": i + 1,
                    "Girdi": r["input"][:50] + ("..." if len(r["input"]) > 50 else ""),
                    "Beklenen": r["expected"],
                    "Çıktı": r["output"][:80] + ("..." if len(r["output"]) > 80 else ""),
                    "ROUGE-L": f"{r['rouge_l']:.3f}",
                    "Judge": r["judge_score"],
                    "Gecikme(ms)": f"{r['latency_ms']:.1f}",
                    "Giriş Token": r["input_tokens"],
                    "Çıkış Token": r["output_tokens"],
                }
                for i, r in enumerate(res["results"])
            ]
        )

        st.dataframe(df, width="stretch", hide_index=True)

        # Görselleştirmeler
        st.divider()
        st.markdown("### 📈 Görsel Analiz")

        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=[f"Test {i+1}" for i in range(len(res["results"]))],
                y=[r["rouge_l"] for r in res["results"]],
                name="ROUGE-L",
                marker_color="#667eea",
                text=[f"{r['rouge_l']:.3f}" for r in res["results"]],
                textposition="outside",
            ))
            fig_bar.add_trace(go.Bar(
                x=[f"Test {i+1}" for i in range(len(res["results"]))],
                y=[r["judge_score"] / 10.0 for r in res["results"]],
                name="Judge (norm)",
                marker_color="#764ba2",
                text=[f"{r['judge_score']}" for r in res["results"]],
                textposition="outside",
            ))
            fig_bar.update_layout(
                title="Test Bazında Metrikler",
                barmode="group",
                height=400,
                yaxis=dict(range=[0, 1.15], title="Skor"),
                xaxis=dict(title="Test Senaryosu"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(t=60),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with viz_col2:
            fig_latency = go.Figure()
            fig_latency.add_trace(go.Scatter(
                x=[f"Test {i+1}" for i in range(len(res["results"]))],
                y=[r["latency_ms"] for r in res["results"]],
                mode="lines+markers+text",
                name="Gecikme (ms)",
                line=dict(color="#e17055", width=2),
                marker=dict(size=8, color="#e17055"),
                text=[f"{r['latency_ms']:.0f}ms" for r in res["results"]],
                textposition="top center",
            ))
            fig_latency.update_layout(
                title="Gecikme Süreleri",
                height=400,
                yaxis=dict(title="ms"),
                xaxis=dict(title="Test Senaryosu"),
                margin=dict(t=60),
            )
            st.plotly_chart(fig_latency, use_container_width=True)

        # Token dağılımı
        st.divider()
        token_fig = go.Figure()
        for i, r in enumerate(res["results"]):
            token_fig.add_trace(go.Bar(
                name=f"Test {i+1}",
                x=["Giriş Token", "Çıkış Token"],
                y=[r["input_tokens"], r["output_tokens"]],
                text=[str(r["input_tokens"]), str(r["output_tokens"])],
                textposition="inside",
            ))
        token_fig.update_layout(
            title="Token Kullanımı",
            barmode="group",
            height=350,
            yaxis=dict(title="Token Sayısı"),
            margin=dict(t=60),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(token_fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Karşılaştırma
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    all_runs = get_all_runs()

    if not all_runs:
        st.info("📭 Henüz hiç değerlendirme yapılmamış. Önce 'Yeni Değerlendirme' sekmesinden bir koşu gerçekleştirin.")
    else:
        run_options = {}
        for r in all_runs:
            created = str(r["created_at"])[:19] if r["created_at"] else "bilinmiyor"
            label = f"#{r['id']} | {r['task_name']} | {created} | ROUGE={r['avg_rouge']:.3f}"
            run_options[label] = r["id"]

        st.markdown("### 🎯 Radar Karşılaştırması")
        selected_labels = st.multiselect(
            "Karşılaştırılacak koşuları seçin (en fazla 6)",
            list(run_options.keys()),
            max_selections=6,
            default=list(run_options.keys())[:2] if len(run_options) >= 2 else list(run_options.keys()),
        )

        if selected_labels:
            selected_ids = [run_options[lab] for lab in selected_labels]

            radar_data = []
            agg_dfs = []
            for rid in selected_ids:
                run_info = next(r for r in all_runs if r["id"] == rid)
                radar_data.append({
                    "label": f"{run_info['task_name']} (#{rid})",
                    "rouge": run_info["avg_rouge"],
                    "judge": run_info["avg_judge"] / 10.0,
                    "speed": 1 - min(run_info["avg_latency_ms"] / 10000.0, 1.0),
                    "token_eff": 1 - min(run_info["avg_tokens"] / 4000.0, 1.0),
                })
                agg_dfs.append({
                    "ID": rid,
                    "Görev": run_info["task_name"],
                    "ROUGE-L": f"{run_info['avg_rouge']:.3f}",
                    "Judge": f"{run_info['avg_judge']:.2f}",
                    "Gecikme(ms)": f"{run_info['avg_latency_ms']:.1f}",
                    "Token": f"{int(run_info['avg_tokens'])}",
                    "Tarih": str(run_info["created_at"])[:19] if run_info["created_at"] else "-",
                })

            categories = ["ROUGE-L", "Judge Skoru", "Hız", "Token Verimliliği"]
            colors = px.colors.qualitative.Set2[:len(radar_data)]

            fig_radar = go.Figure()
            for idx, rd in enumerate(radar_data):
                values = [rd["rouge"], rd["judge"], rd["speed"], rd["token_eff"]]
                values += values[:1]
                theta = categories + categories[:1]
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=theta,
                    fill="toself",
                    name=rd["label"],
                    line=dict(color=colors[idx], width=2),
                    opacity=0.7,
                ))

            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1],
                                    tickvals=[0, 0.25, 0.5, 0.75, 1],
                                    ticktext=["0", "0.25", "0.50", "0.75", "1"]),
                ),
                title="Radar Karşılaştırması",
                height=550,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                margin=dict(t=80, b=80),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            # Metrik karşılaştırma
            st.divider()
            st.markdown("### 📊 Özet Karşılaştırma Tablosu")

            # Renklendirme için ısı haritası stili
            agg_df = pd.DataFrame(agg_dfs)
            st.dataframe(agg_df, width="stretch", hide_index=True,
                         column_config={
                             "ROUGE-L": st.column_config.NumberColumn("ROUGE-L", format="%.3f"),
                             "Judge": st.column_config.NumberColumn("Judge", format="%.2f"),
                             "Gecikme(ms)": st.column_config.NumberColumn("Gecikme(ms)", format="%.1f"),
                         })

            # Bar chart karşılaştırması
            st.divider()
            st.markdown("### 📈 Metrik Karşılaştırması")

            metric_cols = ["ROUGE-L", "Judge", "Gecikme(ms)", "Token"]
            selected_metric = st.selectbox("Metrik Seçin", metric_cols, key="compare_metric")

            metric_map = {
                "ROUGE-L": [r["avg_rouge"] for r in all_runs if r["id"] in selected_ids],
                "Judge": [r["avg_judge"] for r in all_runs if r["id"] in selected_ids],
                "Gecikme(ms)": [r["avg_latency_ms"] for r in all_runs if r["id"] in selected_ids],
                "Token": [r["avg_tokens"] for r in all_runs if r["id"] in selected_ids],
            }

            selected_runs = [r for r in all_runs if r["id"] in selected_ids]
            fig_compare = go.Figure()
            fig_compare.add_trace(go.Bar(
                x=[f"#{r['id']} {r['task_name']}" for r in selected_runs],
                y=metric_map[selected_metric],
                marker_color=colors[:len(selected_runs)],
                text=[f"{v:.3f}" if isinstance(v, float) else str(v) for v in metric_map[selected_metric]],
                textposition="outside",
            ))
            fig_compare.update_layout(
                title=f"{selected_metric} Karşılaştırması",
                height=400,
                yaxis=dict(title=selected_metric),
                margin=dict(t=60),
            )
            st.plotly_chart(fig_compare, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Geçmiş
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    all_runs = get_all_runs()

    if not all_runs:
        st.info("📭 Henüz hiç değerlendirme kaydı bulunmuyor.")
    else:
        st.markdown("### 📜 Tüm Değerlendirme Geçmişi")

        # Filtreleme
        search_term = st.text_input("🔍 Görev adına göre filtrele", placeholder="summarization, sentiment, ...")
        filtered_runs = all_runs
        if search_term:
            filtered_runs = [r for r in all_runs if search_term.lower() in r["task_name"].lower()]

        if not filtered_runs:
            st.warning("Filtreye uygun kayıt bulunamadı.")
        else:
            history_df = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Görev": r["task_name"],
                        "ROUGE-L": f"{r['avg_rouge']:.3f}",
                        "Judge": f"{r['avg_judge']:.2f}",
                        "Gecikme(ms)": f"{r['avg_latency_ms']:.1f}",
                        "Token": int(r["avg_tokens"]),
                        "Tarih": str(r["created_at"])[:19] if r["created_at"] else "-",
                    }
                    for r in filtered_runs
                ]
            )
            st.dataframe(history_df, width="stretch", hide_index=True)

            # Seçili koşunun detayları
            st.divider()
            st.markdown("### 🔍 Detay İnceleme")

            run_ids = [r["id"] for r in filtered_runs]
            selected_history_id = st.selectbox(
                "Detayını görmek için bir koşu seçin",
                run_ids,
                format_func=lambda x: f"#{x} - {next(r['task_name'] for r in filtered_runs if r['id'] == x)}",
            )

            if selected_history_id:
                details = get_run_details(selected_history_id)
                if details:
                    run_info = next(r for r in filtered_runs if r["id"] == selected_history_id)

                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("ROUGE-L", f"{run_info['avg_rouge']:.3f}")
                    col_m2.metric("Judge", f"{run_info['avg_judge']:.2f}")
                    col_m3.metric("Gecikme", f"{run_info['avg_latency_ms']:.1f}ms")
                    col_m4.metric("Token", f"{int(run_info['avg_tokens'])}")

                    detail_df = pd.DataFrame(
                        [
                            {
                                "Girdi": d["input"][:50] + ("..." if len(d["input"]) > 50 else ""),
                                "Beklenen": d["expected"],
                                "Çıktı": d["output"][:80] + ("..." if len(d["output"]) > 80 else ""),
                                "ROUGE-L": f"{d['rouge_l']:.3f}",
                                "Judge": d["judge_score"],
                                "Gecikme(ms)": f"{d['latency_ms']:.1f}",
                                "Giriş Token": d["input_tokens"],
                                "Çıkış Token": d["output_tokens"],
                            }
                            for d in details
                        ]
                    )
                    st.dataframe(detail_df, width="stretch", hide_index=True)