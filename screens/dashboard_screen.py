# -*- coding: utf-8 -*-
"""
Dashboard Screen — prompt-driven, chart-first experience.

Flow:
  1. User types a natural-language query in the bottom chat input.
  2. SQL is generated via generate_sql_query (LLM).
  3. SQL is executed → result DataFrame.
  4. LLM picks the best chart type for that DataFrame.
  5. Chart is rendered and pinned to the dashboard grid.

Each widget card has an inline ⋮ action strip:
  - 🔄 Regenerate  ↑ Move Up  ↓ Move Down  🗑 Delete  📊 Change Type
"""

import streamlit as st
import pandas as pd
import uuid
import logging
from typing import Optional

import plotly.graph_objects as go
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from core.database import fifa_db
from tools.sql_generator import generate_sql_query
from tools.charts import (
    create_bar_chart,
    create_scatter_chart,
    create_histogram,
    create_radar_chart,
    create_heatmap,
    create_box_plot,
    create_violin_plot,
    create_pie_chart,
)

logger = logging.getLogger(__name__)

CHART_TYPES = ["bar", "scatter", "histogram", "pie", "box", "heatmap", "radar", "violin"]

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────

DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

/* App background */
[data-testid="stAppViewContainer"] { background: #111111 !important; }
[data-testid="stHeader"] {
    background: rgba(17,17,17,0.85) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(234,252,38,0.08);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111111 !important;
    border-right: 1px solid rgba(234,252,38,0.12) !important;
}
[data-testid="stSidebar"] h2 {
    color: #F5F5F7 !important;
    font-weight: 700 !important;
    border-bottom: 2px solid #EAFC26 !important;
    padding-bottom: 6px !important;
}

/* Title gradient */
h1 {
    font-weight: 800 !important;
    background: linear-gradient(135deg, #F5F5F7 55%, #EAFC26 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    letter-spacing: -0.03em !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: #2C2C2E !important;
    border: 1px solid rgba(234,252,38,0.12) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    transition: all 0.25s ease !important;
}
[data-testid="metric-container"]:hover {
    border-color: rgba(234,252,38,0.35) !important;
    box-shadow: 0 4px 16px rgba(234,252,38,0.08) !important;
    transform: translateY(-2px) !important;
}
[data-testid="stMetricValue"]  { color: #EAFC26 !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"]  { color: #8E8E93 !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.05em; }

/* Buttons */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #EAFC26 0%, #c8d820 100%) !important;
    color: #111111 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    transition: opacity 0.15s ease, transform 0.1s ease !important;
}
[data-testid="baseButton-primary"]:hover { opacity: 0.9; transform: translateY(-1px); }
[data-testid="baseButton-secondary"] {
    color: #EAFC26 !important;
    border: 1px solid rgba(234,252,38,0.3) !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}
[data-testid="baseButton-secondary"]:hover {
    border-color: #EAFC26 !important;
    background: rgba(234,252,38,0.07) !important;
}

/* Widget card */
.widget-card {
    background: #1E1E20;
    border: 1px solid rgba(234,252,38,0.14);
    border-radius: 16px;
    padding: 16px;
    margin-bottom: 12px;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.widget-card:hover {
    border-color: rgba(234,252,38,0.32);
    box-shadow: 0 4px 20px rgba(234,252,38,0.07);
}
.widget-title {
    color: #EAFC26;
    font-size: 15px;
    font-weight: 600;
    margin: 0 0 12px 0;
}
.action-strip {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid rgba(255,255,255,0.06);
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    background: #1E1E20 !important;
    border: 1px solid rgba(234,252,38,0.25) !important;
    border-radius: 12px !important;
    color: #F5F5F7 !important;
    font-family: 'Outfit', sans-serif !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #EAFC26 !important;
    box-shadow: 0 0 0 2px rgba(234,252,38,0.15) !important;
}

/* Dividers / scrollbar */
hr { border-color: rgba(255,255,255,0.08) !important; }
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #111111; }
::-webkit-scrollbar-thumb { background: #2C2C2E; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #EAFC26; }

/* Expander */
[data-testid="stExpander"] {
    background: #1E1E20 !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 10px !important;
}

/* Spinner */
[data-testid="stSpinner"] > div { border-top-color: #EAFC26 !important; }
</style>
"""

# ─────────────────────────────────────────────
# Helper: load data
# ─────────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_dataframe() -> pd.DataFrame:
    if fifa_db:
        return fifa_db.execute_query("SELECT * FROM players")
    return pd.DataFrame()


# ─────────────────────────────────────────────
# Helper: detect SQL query type from keywords
# (mirrors the chat agent's tool-selection logic)
# ─────────────────────────────────────────────

AGG_KEYWORDS = [
    "average", "avg", "count", "total", "sum", "group",
    "by team", "by position", "by nation", "by league",
    "per team", "per position", "how many",
    "top teams", "best teams", "ranking", "distribution",
]
CMP_KEYWORDS = [
    "but", "with high", "with low", "above", "below",
    "more than", "less than", "better than", "worse than",
    "young and", "fast and", "compare", " vs ", "versus",
    "both", "combined", "high pace", "low shooting",
]


def _detect_query_type(query: str) -> str:
    """Pick the right SQL_PROMPTS key based on query keywords."""
    q = query.lower()
    if any(kw in q for kw in AGG_KEYWORDS):
        return "aggregation_query"
    if any(kw in q for kw in CMP_KEYWORDS):
        return "comparison_query"
    return "basic_query"


# ─────────────────────────────────────────────
# Helper: run natural-language query → DataFrame
# Same pipeline as chat_screen's create_sql_chart
# ─────────────────────────────────────────────

def _run_query(natural_query: str) -> tuple[Optional[pd.DataFrame], str]:
    """Detect query type → generate SQL → execute. Returns (df, sql)."""
    try:
        # Step 1 — pick the right prompt template
        query_type = _detect_query_type(natural_query)
        logger.info(f"Dashboard query_type='{query_type}' for: '{natural_query}'")

        # Step 2 — generate SQL (same call as chat_screen's create_sql_chart)
        sql = generate_sql_query.invoke({
            "natural_query": natural_query,
            "query_type": query_type,
        })

        # Guard: don't execute error strings (mirrors execute_sql_query's guard)
        if not sql or sql.startswith("Error") or sql.startswith("SQL generation failed"):
            logger.error(f"SQL generation returned error: {sql}")
            return None, sql

        logger.info(f"Dashboard SQL [{query_type}]: {sql}")

        # Step 3 — execute directly on the DB (same as create_sql_chart)
        if not fifa_db:
            return None, sql
        result_df = fifa_db.execute_query(sql)
        return result_df, sql

    except Exception as e:
        logger.error(f"_run_query failed: {e}")
        return None, ""


# ─────────────────────────────────────────────
# Helper: LLM picks best chart type
# ─────────────────────────────────────────────

def _llm_pick_chart_type(result_df: pd.DataFrame, query: str) -> str:
    """Ask Gemini to choose the best chart type for the given DataFrame + query."""
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0,
        )
        schema_info = (
            f"Columns: {list(result_df.columns)}\n"
            f"Dtypes: {result_df.dtypes.to_dict()}\n"
            f"Row count: {len(result_df)}\n"
            f"Sample (first 3 rows):\n{result_df.head(3).to_string(index=False)}"
        )
        prompt = f"""You are a data visualization expert.
Given this DataFrame schema and the user's query, pick the BEST chart type.

User query: {query}

DataFrame info:
{schema_info}

Choose ONE from: bar, scatter, histogram, pie, box, heatmap, radar, violin

Rules:
- bar: categorical x-axis + one numeric y (comparisons, rankings)
- scatter: two numeric columns, relationships
- histogram: single numeric column distribution
- pie: few categories with numeric values (≤ 10 categories)
- box: categorical x + numeric y, distribution per group
- heatmap: two categoricals + one numeric value
- radar: single player / entity, 5-8 numeric attributes
- violin: categorical x + numeric y, density shape

Reply with ONLY the chart type word, nothing else."""

        response = llm.invoke([HumanMessage(content=prompt)])
        chosen = response.content.strip().lower().split()[0]
        if chosen in CHART_TYPES:
            logger.info(f"LLM chose chart type: {chosen}")
            return chosen
        return "bar"
    except Exception as e:
        logger.warning(f"LLM chart picker failed ({e}), defaulting to bar")
        return "bar"


# ─────────────────────────────────────────────
# Helper: build Plotly figure from DataFrame
# ─────────────────────────────────────────────

def _build_chart(result_df: pd.DataFrame, chart_type: str, title: str) -> Optional[go.Figure]:
    """Auto-select columns by dtype and create a Plotly figure."""
    try:
        numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
        cat_cols     = result_df.select_dtypes(exclude="number").columns.tolist()

        def _cat(idx=0):
            return cat_cols[idx] if len(cat_cols) > idx else result_df.columns[0]

        def _num(idx=0):
            return numeric_cols[idx] if len(numeric_cols) > idx else result_df.columns[-1]

        if chart_type == "bar":
            cat_col = _cat()
            num_col = _num()
            if cat_col == num_col and len(numeric_cols) > 1:
                num_col = numeric_cols[1]
            return create_bar_chart(result_df, cat_col, num_col, title=title, top_n=15)

        elif chart_type == "scatter":
            x = _num(0); y = _num(1) if len(numeric_cols) > 1 else _num(0)
            color = cat_cols[0] if cat_cols else "Position"
            return create_scatter_chart(result_df, x, y, color, title=title)

        elif chart_type == "histogram":
            return create_histogram(result_df, _num(), cat_cols[0] if cat_cols else "", title=title)

        elif chart_type == "pie":
            return create_pie_chart(result_df, _cat(), _num(), title=title, top_n=12)

        elif chart_type == "box":
            return create_box_plot(result_df, _cat(), _num(), title=title)

        elif chart_type == "heatmap":
            x = _cat(0); y = _cat(1) if len(cat_cols) > 1 else result_df.columns[1]
            return create_heatmap(result_df, x, y, _num(), title=title)

        elif chart_type == "violin":
            return create_violin_plot(result_df, _cat(), _num(), title=title)

        elif chart_type == "radar":
            name_col = cat_cols[0] if cat_cols else result_df.columns[0]
            attrs = numeric_cols[:8] if numeric_cols else list(result_df.columns[-6:])
            player_names = result_df[name_col].unique().tolist() if len(result_df) > 0 else ["Player"]
            return create_radar_chart(result_df, player_names, attrs, title=title)

        return create_bar_chart(result_df, _cat(), _num(), title=title, top_n=15)

    except Exception as e:
        logger.error(f"_build_chart failed (type={chart_type}): {e}")
        return None


# ─────────────────────────────────────────────
# Helper: create a full widget dict
# ─────────────────────────────────────────────

def _create_widget(natural_query: str, user_chart_type: Optional[str] = None) -> Optional[dict]:
    """Run the full pipeline and return a widget dict, or None on failure."""
    result_df, sql = _run_query(natural_query)
    if result_df is None or result_df.empty:
        return None

    chart_type = user_chart_type or _llm_pick_chart_type(result_df, natural_query)
    fig = _build_chart(result_df, chart_type, title=natural_query)
    if fig is None:
        return None

    return {
        "id": str(uuid.uuid4()),
        "title": natural_query,
        "sql": sql,
        "chart_type": chart_type,
        "fig": fig,
        "result_df": result_df,
    }


# ─────────────────────────────────────────────
# Helper: re-render chart with a new type
# ─────────────────────────────────────────────

def _rerender_widget(w: dict, new_chart_type: str) -> dict:
    """Rebuild the figure for an existing widget using a different chart type."""
    fig = _build_chart(w["result_df"], new_chart_type, title=w["title"])
    return {**w, "chart_type": new_chart_type, "fig": fig}


# ─────────────────────────────────────────────
# Widget card renderer
# ─────────────────────────────────────────────

def _render_widget_card(w: dict, idx: int, total: int):
    """Render one widget card with chart + inline action strip."""
    wid = w["id"]

    # Card wrapper (pure HTML for styling)
    st.markdown(
        f'<div class="widget-card"><p class="widget-title">📊 {w["title"]}</p></div>',
        unsafe_allow_html=True,
    )

    # Chart
    if w.get("fig"):
        st.plotly_chart(w["fig"], use_container_width=True, key=f"fig_{wid}", theme=None)
    else:
        st.warning("Chart could not be rendered.")

    # ⋮ Action strip
    with st.expander("⋮  Options", expanded=False):
        # Row 1 — move / delete / regenerate
        c1, c2, c3, c4 = st.columns(4)

        if c1.button("⬆ Up", key=f"up_{wid}", disabled=(idx == 0), use_container_width=True):
            widgets = st.session_state.dash_widgets
            widgets[idx - 1], widgets[idx] = widgets[idx], widgets[idx - 1]
            st.rerun()

        if c2.button("⬇ Down", key=f"dn_{wid}", disabled=(idx == total - 1), use_container_width=True):
            widgets = st.session_state.dash_widgets
            widgets[idx + 1], widgets[idx] = widgets[idx], widgets[idx + 1]
            st.rerun()

        if c3.button("🗑 Delete", key=f"del_{wid}", use_container_width=True):
            st.session_state.dash_widgets = [
                x for x in st.session_state.dash_widgets if x["id"] != wid
            ]
            st.rerun()

        if c4.button("🔄 Regen", key=f"regen_{wid}", use_container_width=True):
            with st.spinner("Regenerating…"):
                new_w = _create_widget(w["title"], user_chart_type=w["chart_type"])
            if new_w:
                new_w["id"] = wid          # keep same id to preserve position
                st.session_state.dash_widgets[idx] = new_w
                st.rerun()

        # Row 2 — manual chart type change
        st.markdown("**Change chart type:**")
        new_type = st.selectbox(
            "Chart type",
            CHART_TYPES,
            index=CHART_TYPES.index(w["chart_type"]) if w["chart_type"] in CHART_TYPES else 0,
            key=f"ct_{wid}",
            label_visibility="collapsed",
        )
        if st.button("Apply Type", key=f"apply_{wid}", use_container_width=True, type="primary"):
            with st.spinner("Changing chart type…"):
                updated = _rerender_widget(w, new_type)
            st.session_state.dash_widgets[idx] = updated
            st.rerun()

        # Show SQL
        with st.expander("🔍 SQL", expanded=False):
            st.code(w.get("sql", ""), language="sql")


# ─────────────────────────────────────────────
# Main render
# ─────────────────────────────────────────────

def render_dashboard_screen():
    logger.info("Rendering dashboard screen")
    st.html(DASHBOARD_CSS)
    st.title("FIFA Data Dashboard")

    # ── Session state init ──
    if "dash_widgets" not in st.session_state:
        st.session_state.dash_widgets = []
    if "dash_df" not in st.session_state:
        with st.spinner("Loading data…"):
            st.session_state.dash_df = _load_dataframe()

    df: pd.DataFrame = st.session_state.dash_df
    widgets: list = st.session_state.dash_widgets

    # ── Sidebar ──
    with st.sidebar:
        st.header("Dashboard Controls")

        # ── 1. Data summary ──
        st.subheader("📈 Data Summary")
        if not df.empty:
            c1, c2 = st.columns(2)
            c1.metric("Players", f"{len(df):,}")
            c2.metric("Teams",   df["Team"].nunique() if "Team" in df.columns else "—")
            c3, c4 = st.columns(2)
            c3.metric("Nations",   df["Nation"].nunique()   if "Nation"   in df.columns else "—")
            c4.metric("Positions", df["Position"].nunique() if "Position" in df.columns else "—")

        st.divider()

        # ── 2. Widget list ──
        st.subheader("🗂 Widgets")
        if not widgets:
            st.caption("No widgets yet — type a query below to add one.")
        else:
            for i, w in enumerate(widgets):
                col_lbl, col_up, col_dn, col_del = st.columns([5, 1, 1, 1])
                col_lbl.markdown(
                    f"<span style='color:#F5F5F7;font-size:13px'>{i+1}. {w['title'][:28]}…</span>"
                    if len(w["title"]) > 28
                    else f"<span style='color:#F5F5F7;font-size:13px'>{i+1}. {w['title']}</span>",
                    unsafe_allow_html=True,
                )
                if col_up.button("↑", key=f"sb_up_{w['id']}", disabled=(i == 0)):
                    widgets[i - 1], widgets[i] = widgets[i], widgets[i - 1]
                    st.rerun()
                if col_dn.button("↓", key=f"sb_dn_{w['id']}", disabled=(i == len(widgets) - 1)):
                    widgets[i + 1], widgets[i] = widgets[i], widgets[i + 1]
                    st.rerun()
                if col_del.button("✕", key=f"sb_del_{w['id']}"):
                    st.session_state.dash_widgets = [x for x in widgets if x["id"] != w["id"]]
                    st.rerun()

        st.divider()

        # ── 3. Global chart-type override for a selected widget ──
        st.subheader("📊 Change Chart Type")
        if widgets:
            widget_titles = [f"{i+1}. {w['title'][:30]}" for i, w in enumerate(widgets)]
            selected_idx  = st.selectbox("Widget", range(len(widgets)), format_func=lambda i: widget_titles[i], key="sb_sel_widget")
            override_type = st.selectbox("New chart type", CHART_TYPES, key="sb_override_type")
            if st.button("Apply", key="sb_apply_override", type="primary", use_container_width=True):
                with st.spinner("Applying…"):
                    updated = _rerender_widget(widgets[selected_idx], override_type)
                st.session_state.dash_widgets[selected_idx] = updated
                st.rerun()
        else:
            st.caption("Add widgets first.")

        st.divider()

        # ── 4. Clear all ──
        if st.button("🗑 Clear All Widgets", type="primary", use_container_width=True):
            st.session_state.dash_widgets = []
            st.rerun()

    # ── Main grid ──
    if not widgets:
        st.markdown(
            """
            <div style="
                text-align:center;
                padding: 80px 24px;
                border: 2px dashed rgba(234,252,38,0.18);
                border-radius: 20px;
                margin: 40px 0;
            ">
                <div style="font-size:48px;margin-bottom:16px">📊</div>
                <h3 style="color:#EAFC26;margin:0 0 8px">Your dashboard is empty</h3>
                <p style="color:#8E8E93;margin:0">Type a query in the input below to add your first chart.</p>
                <p style="color:#8E8E93;font-size:13px;margin-top:8px">
                  Examples: <em>"top 10 teams by average OVR"</em>, 
                  <em>"age distribution of players"</em>, 
                  <em>"fastest players by position"</em>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # Render in 2-column grid
        total = len(widgets)
        for row_start in range(0, total, 2):
            row_widgets = widgets[row_start: row_start + 2]
            cols = st.columns(len(row_widgets))
            for col, (idx, w) in zip(cols, [(row_start + j, row_widgets[j]) for j in range(len(row_widgets))]):
                with col:
                    _render_widget_card(w, idx, total)

    # ── Bottom chat input ──
    st.divider()
    if query := st.chat_input("Ask anything to add a new chart… e.g. 'top 10 teams by average OVR'"):
        with st.status(f"🤖 Processing: *{query}*", expanded=True) as status:
            st.write("Generating SQL query…")
            result_df, sql = _run_query(query)

            if result_df is None or result_df.empty:
                status.update(label="❌ No results found", state="error")
                st.error(f"No results found for: **{query}**")
            else:
                st.write(f"Query returned **{len(result_df):,} rows** — picking best chart type…")
                chart_type = _llm_pick_chart_type(result_df, query)
                st.write(f"Building **{chart_type}** chart…")
                fig = _build_chart(result_df, chart_type, title=query)

                if fig is None:
                    status.update(label="❌ Chart failed", state="error")
                    st.error("Could not generate chart for this query.")
                else:
                    widget = {
                        "id": str(uuid.uuid4()),
                        "title": query,
                        "sql": sql,
                        "chart_type": chart_type,
                        "fig": fig,
                        "result_df": result_df,
                    }
                    st.session_state.dash_widgets.append(widget)
                    status.update(label=f"✅ Added **{chart_type}** chart", state="complete")
                    st.rerun()


if __name__ == "__main__":
    render_dashboard_screen()