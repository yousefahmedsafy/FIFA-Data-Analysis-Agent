from langgraph.constants import END
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition
import streamlit as st
import pandas as pd
import os
import json
import re
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_agent
from langchain_community.utilities import SQLDatabase

from core.config import settings
from tools.charts import create_bar_chart, create_scatter_chart, create_histogram, create_radar_chart, create_heatmap, create_box_plot, create_violin_plot, create_pie_chart, create_chart
from tools.sql_generator import generate_sql_query, execute_sql_query, get_available_columns, COLUMN_DESCRIPTIONS
from sqlite3 import connect
from sqlalchemy import create_engine, text

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "EAFC26-Men.csv")

logger = logging.getLogger(__name__)

def load_data() -> pd.DataFrame:
    """Load data from SQLite database"""
    try:
        from core.database import fifa_db
        if fifa_db:
            df = fifa_db.execute_query("SELECT * FROM players")
            logger.info(f"Loaded {len(df)} players from SQLite")
            return df
        else:
            logger.warning("SQLite not available, falling back to CSV")
            return pd.read_csv(DATA_PATH)
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return pd.read_csv(DATA_PATH)


def _get_df_info(df: pd.DataFrame) -> str:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    lines = [f"Shape: {df.shape[0]:,} players, {df.shape[1]} columns"]
    lines.append(f"Numeric: {', '.join(numeric_cols[:20])}")
    if len(numeric_cols) > 20:
        lines[-1] += f" (+{len(numeric_cols)-20} more)"
    lines.append(f"Categorical: {', '.join(cat_cols)}")
    return "\n".join(lines)


@st.cache_resource
def build_agent():
    df = load_data()
    logger.info("Building agent with Gemini...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0.3,
    )
    df_info = _get_df_info(df)

    @tool
    def query_data(query_string: str, limit: int = 15) -> str:
        """Filter the dataframe using a pandas query. Examples:
        'OVR > 85', 'Age < 25 and OVR > 80', 'Team == "Real Madrid"',
        'Nation == "France" and Position == "ST"', 'PAC > 90 and DRI > 85'"""
        try:
            result = df.query(query_string)
            if len(result) == 0:
                return "No results found."
            cols = [c for c in ["Name", "OVR", "Position", "Team", "Age"] if c in df.columns]
            display_cols = cols + [c for c in result.columns if c not in cols][:5]
            return result[display_cols].head(limit).to_string(index=False)
        except Exception as e:
            return f"Query error: {e}"

    @tool
    def get_top_players(column: str = "OVR", n: int = 10) -> str:
        """Get top N players by a numeric column. Common: OVR, PAC, SHO, PAS, DRI, DEF, PHY, Acceleration, Finishing, Age."""
        if column not in df.columns:
            return f"Column '{column}' not found."
        cols = [c for c in ["Name", "Team", "Position", "Age", column] if c in df.columns]
        return df[cols].sort_values(column, ascending=False).head(n).to_string(index=False)

    @tool
    def describe_data(column: str = "") -> str:
        """Get summary statistics for one column, or all numeric columns if left empty."""
        if column:
            if column not in df.columns:
                return f"Column '{column}' not found."
            col = df[column]
            if col.dtype == "O":
                return f"Top values:\n{col.value_counts().head(10).to_string()}"
            return str(col.describe())
        return str(df.describe())

    @tool
    def filter_by(value: str, column: str = "Team") -> str:
        """Find players where a column equals a value. Use for Team, League, Nation, Position, Preferred foot."""
        if column not in df.columns:
            return f"Column '{column}' not found."
        result = df[df[column].astype(str).str.lower() == value.lower()]
        if len(result) == 0:
            result = df[df[column].astype(str).str.contains(value, case=False, na=False)]
        if len(result) == 0:
            return f"No players found with {column} = '{value}'."
        cols = [c for c in ["Name", "OVR", "Position", "Team", "Age"] if c in df.columns]
        return result[cols].head(20).to_string(index=False)

    @tool
    def create_bar_chart_tool(category_col: str, value_col: str, title: str = "", top_n: int = 10) -> str:
        """Create a bar chart. Groups by category_col and averages value_col, showing the top_n categories."""
        try:
            fig = create_bar_chart(df, category_col, value_col, title, top_n)
            fig_json = fig.to_json()
            return f"CHART_JSON|bar|{fig_json}"
        except Exception as e:
            return f"Chart error: {e}"

    @tool
    def create_scatter_chart_tool(x_col: str, y_col: str, color_col: str = "Position", title: str = "") -> str:
        """Create a scatter plot of x_col vs y_col, colored by color_col. Good for seeing relationships."""
        try:
            fig = create_scatter_chart(df, x_col, y_col, color_col, title)
            fig_json = fig.to_json()
            return f"CHART_JSON|scatter|{fig_json}"
        except Exception as e:
            return f"Chart error: {e}"

    @tool
    def create_histogram_tool(column: str, color_col: str = "", title: str = "") -> str:
        """Create a histogram showing the distribution of a numeric column."""
        try:
            fig = create_histogram(df, column, color_col, title)
            fig_json = fig.to_json()
            return f"CHART_JSON|histogram|{fig_json}"
        except Exception as e:
            return f"Chart error: {e}"

    @tool
    def find_players(search_term: str) -> str:
        """Search for players by name (partial match, case-insensitive)."""
        result = df[df["Name"].str.contains(search_term, case=False, na=False)]
        if len(result) == 0:
            return f"No players found matching '{search_term}'."
        cols = [c for c in ["Name", "OVR", "Position", "Team", "Age"] if c in df.columns]
        return result[cols].head(10).to_string(index=False)

    @tool
    def create_dashboard_widget(natural_query: str, chart_type: str = "bar") -> str:
        """Create a dashboard widget from natural language query."""
        try:
            # Generate SQL query
            sql_query = generate_sql_query(natural_query)
            
            # Execute query to get sample data
            result = execute_sql_query(sql_query)
            
            # For response, return the widget configuration
            widget_config = {
                "type": "sql_query",
                "title": f"Query: {natural_query}",
                "query": sql_query,
                "data_preview": result[:200] + "..." if len(result) > 200 else result
            }
            
            return f"Dashboard widget created! Query: {sql_query}\nPreview: {widget_config['data_preview']}"
            
        except Exception as e:
            return f"Error creating dashboard widget: {e}"

    @tool
    def get_database_info() -> str:
        """Get information about the database structure."""
        try:
            from core.database import fifa_db
            if fifa_db:
                table_info = fifa_db.get_table_info()
                summary = fifa_db.get_data_summary()
                
                info = f"Database Information:\n"
                info += f"Tables: {list(table_info.keys())}\n"
                info += f"Total Players: {summary.get('total_players', 0)}\n"
                info += f"Unique Teams: {summary.get('unique_teams', 0)}\n"
                info += f"Unique Positions: {summary.get('unique_positions', 0)}\n"
                info += f"Unique Nations: {summary.get('unique_nations', 0)}\n"
                
                # Show some columns
                if 'players' in table_info:
                    columns = table_info['players']['columns']
                    info += f"\nAvailable columns (first 20): {', '.join(columns[:20])}"
                    if len(columns) > 20:
                        info += f" (+{len(columns)-20} more)"
                
                return info
            else:
                return "Database not initialized"
        except Exception as e:
            return f"Error getting database info: {e}"

    @tool
    def create_sql_chart(natural_query: str, chart_type: str = "auto") -> str:
        """Execute a natural language query and return the result as a chart. Supports: auto, bar, scatter, histogram, pie, box, heatmap, radar, violin."""
        try:
            logger.info(f"create_sql_chart: query='{natural_query}', type='{chart_type}'")
            from core.database import fifa_db
            
            # Generate SQL query
            sql_query = generate_sql_query(natural_query)
            
            # Execute query directly to get a DataFrame
            result_df = fifa_db.execute_query(sql_query)
            
            if len(result_df) == 0:
                return f"No results found for: {natural_query}"
            
            # Auto-detect chart type if set to auto
            if chart_type == "auto":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                
                if len(result_df.columns) <= 2 and len(numeric_cols) == 1 and len(cat_cols) >= 1:
                    chart_type = "bar"
                elif len(numeric_cols) >= 2 and len(result_df) > 5:
                    chart_type = "scatter"
                elif len(numeric_cols) == 1 and len(result_df) > 5:
                    chart_type = "histogram"
                elif len(cat_cols) >= 1 and len(numeric_cols) >= 1:
                    chart_type = "bar"
                else:
                    chart_type = "bar"
            
            # Create chart
            if chart_type == "bar":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                x_col = cat_cols[0] if cat_cols else result_df.columns[0]
                y_col = numeric_cols[0] if numeric_cols else result_df.columns[-1]
                fig = create_bar_chart(result_df, x_col, y_col, title=f"Query: {natural_query}", top_n=15)
            elif chart_type == "scatter":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                x_col = numeric_cols[0] if numeric_cols else result_df.columns[0]
                y_col = numeric_cols[1] if len(numeric_cols) > 1 else result_df.columns[-1]
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                color_col = cat_cols[0] if cat_cols else "Position"
                fig = create_scatter_chart(result_df, x_col, y_col, color_col, title=f"Query: {natural_query}")
            elif chart_type == "histogram":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                col = numeric_cols[0] if numeric_cols else result_df.columns[0]
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                color_col = cat_cols[0] if cat_cols else ""
                fig = create_histogram(result_df, col, color_col, title=f"Distribution: {natural_query}")
            elif chart_type == "pie":
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                c = cat_cols[0] if cat_cols else result_df.columns[0]
                v = numeric_cols[0] if numeric_cols else result_df.columns[-1]
                fig = create_pie_chart(result_df, c, v, title=f"Query: {natural_query}", top_n=15)
            elif chart_type == "box":
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                x = cat_cols[0] if cat_cols else result_df.columns[0]
                y = numeric_cols[0] if numeric_cols else result_df.columns[-1]
                fig = create_box_plot(result_df, x, y, title=f"Query: {natural_query}")
            elif chart_type == "heatmap":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                x = cat_cols[0] if cat_cols else result_df.columns[0]
                y = cat_cols[1] if len(cat_cols) > 1 else result_df.columns[1]
                v = numeric_cols[0] if numeric_cols else result_df.columns[-1]
                fig = create_heatmap(result_df, x, y, v, title=f"Query: {natural_query}")
            elif chart_type == "violin":
                cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                x = cat_cols[0] if cat_cols else result_df.columns[0]
                y = numeric_cols[0] if numeric_cols else result_df.columns[-1]
                fig = create_violin_plot(result_df, x, y, title=f"Query: {natural_query}")
            elif chart_type == "radar":
                numeric_cols = [c for c in result_df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
                name_cols = result_df.select_dtypes(exclude="number").columns.tolist()
                name_col = name_cols[0] if name_cols else result_df.columns[0]
                player_names = result_df[name_col].unique().tolist() if len(result_df) > 0 else ["Player"]
                fig = create_radar_chart(result_df, player_names, numeric_cols[:6], title=f"Query: {natural_query}")
            else:
                return f"Unsupported chart type: {chart_type}"
            
            fig_json = fig.to_json()
            logger.info(f"SQL chart created: type={chart_type}, rows={len(result_df)}")
            return f"CHART_JSON|{chart_type}|{fig_json}"
            
        except Exception as e:
            logger.error(f"create_sql_chart failed: {e}")
            return f"Error creating SQL chart: {e}"

    tools = [query_data, get_top_players, describe_data, filter_by,
             create_bar_chart_tool, create_scatter_chart_tool, create_histogram_tool, 
             find_players, create_dashboard_widget, get_database_info, create_sql_chart]

    system_message = SystemMessage(
        content=f"""You are a FIFA data analysis assistant for EA FC 26.
Help users explore player data conversationally using both pandas queries and SQL.

{df_info}

Available Tools:
- query_data: Filter data using pandas queries
- get_top_players: Get top N players by any column
- describe_data: Get summary statistics
- filter_by: Find players by specific values
- create_bar_chart_tool: Create bar charts (category vs value)
- create_scatter_chart_tool: Create scatter plots (two numeric columns)
- create_histogram_tool: Create histograms (distribution of a column)
- find_players: Search players by name
- create_dashboard_widget: Create dashboard widgets from natural language
- get_database_info: Get database structure information
- create_sql_chart: Create ANY chart from natural language. Supports chart_type: bar, scatter, histogram, pie, box, heatmap, radar, violin, or auto

Rules:
- Use tools to answer questions about the data. ALWAYS show data in your response.
- When the user asks for a chart, use create_sql_chart with the appropriate chart_type OR use the specific chart tool
- For simple charts: create_bar_chart_tool, create_scatter_chart_tool, create_histogram_tool
- For complex or custom queries: create_sql_chart (it generates SQL automatically)
- Chart type suggestions: comparison -> bar, relationship -> scatter, distribution -> histogram, proportion -> pie, position analysis -> radar, team comparison -> bar
- When you request a chart, describe what it shows after it's created
- Keep responses concise but informative"""
    )

    llm_with_tools = llm.bind_tools(tools)

    def call_model(state):
        messages = [system_message] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    graph.set_entry_point("agent")

    return graph.compile(), df


def _extract_chart_from_tool(content: str):
    match = re.match(r"CHART_JSON\|(\w+)\|(.+)", content, re.DOTALL)
    if match:
        fig_json = match.group(2)
        try:
            import plotly.graph_objects as go
            fig = go.Figure(json.loads(fig_json))
            return fig
        except Exception:
            return None
    return None


def _render_fig(fig, key: str):
    with st.container():
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None)


def _preview_data(df: pd.DataFrame):
    with st.expander("Data Preview", expanded=False):
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Showing 100 of {len(df):,} rows — {len(df.columns)} columns")


CSS_STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: rgba(44, 44, 46, 0.7);
    border: 1px solid rgba(234, 252, 38, 0.08);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 8px;
    backdrop-filter: blur(8px);
    transition: border-color 0.2s ease;
}
[data-testid="stChatMessage"]:hover {
    border-color: rgba(234, 252, 38, 0.22);
}

/* ── User bubble accent ── */
[data-testid="stChatMessage"][data-testid*="user"] {
    border-left: 3px solid #EAFC26;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background: #2C2C2E !important;
    border: 1px solid rgba(234, 252, 38, 0.25) !important;
    border-radius: 12px !important;
    color: #F5F5F7 !important;
    font-family: 'Outfit', sans-serif !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #EAFC26 !important;
    box-shadow: 0 0 0 2px rgba(234, 252, 38, 0.15) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #1C1C1E !important;
    border-right: 1px solid rgba(234, 252, 38, 0.1);
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(44, 44, 46, 0.8);
    border: 1px solid rgba(234, 252, 38, 0.12);
    border-radius: 10px;
    padding: 8px 12px;
}
[data-testid="stMetricValue"] { color: #EAFC26 !important; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #8E8E93 !important; font-size: 0.75rem; }

/* ── Primary buttons ── */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #EAFC26 0%, #c8d820 100%) !important;
    color: #1C1C1E !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    letter-spacing: 0.03em;
    transition: opacity 0.15s ease, transform 0.1s ease;
}
[data-testid="baseButton-primary"]:hover {
    opacity: 0.9;
    transform: translateY(-1px);
}

/* ── Dividers ── */
hr { border-color: rgba(234, 252, 38, 0.1) !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(44, 44, 46, 0.5) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 10px !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: #EAFC26 !important; }
</style>
"""


def render_chat_screen():
    logger.info("Rendering chat screen")
    st.html(CSS_STYLES)
    st.title("Chat with FIFA Data")

    if not settings.GOOGLE_API_KEY:
        st.error("GOOGLE_API_KEY not set in .env")
        st.info("Get a key at https://makersuite.google.com/app/apikey")
        return

    if "chart_store" not in st.session_state:
        st.session_state.chart_store = {}

    if "pending_chart" not in st.session_state:
        st.session_state.pending_chart = None

    if "agent" not in st.session_state:
        with st.spinner("Loading data and initializing AI..."):
            agent, df = build_agent()
            st.session_state.agent = agent
            st.session_state.df = df

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant",
             "content": "Hi! I can analyze EA FC 26 player data. Ask about top players, compare teams, find hidden gems, or request charts!"}
        ]

    df = st.session_state.df

    with st.sidebar:
        st.header("Dataset")
        col1, col2 = st.columns(2)
        col1.metric("Players", f"{len(df):,}")
        col2.metric("Teams", df["Team"].nunique())

        col3, col4 = st.columns(2)
        if "League" in df.columns:
            col3.metric("Leagues", df["League"].nunique())
        if "Nation" in df.columns:
            col4.metric("Nations", df["Nation"].nunique())

        st.divider()
        
        # Chart Builder
        st.header("Chart Builder")
        st.caption("Manually configure a chart and send to chat")
        
        col_types = [c for c in df.select_dtypes(include="number").columns.tolist() if c.lower() not in ("id", "rank")]
        cat_types = df.select_dtypes(exclude="number").columns.tolist()
        
        chart_type = st.selectbox(
            "Chart Type",
            ["bar", "scatter", "histogram", "pie", "box", "heatmap", "radar", "violin"],
            key="chart_type_chooser"
        )
        
        if chart_type == "histogram":
            x_col = st.selectbox("Column (numeric)", col_types, key="chart_x")
            chart_query = f"Show histogram of {x_col}"
        elif chart_type == "radar":
            x_col = st.selectbox("Player Name", cat_types[:10] if len(cat_types) > 10 else cat_types, key="chart_x")
            chart_query = f"Show radar chart of {x_col}"
        elif chart_type in ("scatter", "box", "violin"):
            x_col = st.selectbox("X Column / Category", cat_types if cat_types else col_types, key="chart_x")
            y_col = st.selectbox("Y Column (numeric)", col_types, key="chart_y")
            chart_query = f"Show {chart_type} chart of {x_col} vs {y_col}"
        elif chart_type == "heatmap":
            x_col = st.selectbox("X Category", cat_types if cat_types else col_types, key="chart_x")
            y_col = st.selectbox("Y Category", cat_types if len(cat_types) > 1 else col_types, key="chart_y")
            chart_query = f"Show heatmap of {x_col} by {y_col}"
        elif chart_type == "pie":
            x_col = st.selectbox("Category", cat_types if cat_types else col_types, key="chart_x")
            y_col = st.selectbox("Value (numeric)", col_types, key="chart_y")
            chart_query = f"Show pie chart of {y_col} by {x_col}"
        else:  # bar
            x_col = st.selectbox("Category", cat_types if cat_types else col_types, key="chart_x")
            y_col = st.selectbox("Value (numeric)", col_types, key="chart_y")
            chart_query = f"Show bar chart of {x_col} vs {y_col}"
        
        # Natural language override
        st.caption("Or type your own query:")
        custom_query = st.text_input(
            "Query",
            placeholder="e.g. top 10 teams by average OVR",
            key="chart_query_override",
            label_visibility="collapsed"
        )
        
        if custom_query:
            chart_query = custom_query
        
        if st.button("Create Chart", use_container_width=True, type="primary"):
            st.session_state.pending_chart = {
                "chart_type": chart_type,
                "query": chart_query
            }
            logger.info(f"Chart queued: type={chart_type}, query='{chart_query}'")
            st.rerun()
        
        _preview_data(df)
        st.divider()
        if st.button("Clear Chat", use_container_width=True, type="primary"):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for cid in msg.get("charts", []):
                if cid in st.session_state.chart_store:
                    _render_fig(st.session_state.chart_store[cid], cid)

    if prompt := st.chat_input("Ask about the data..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        _process_prompt(prompt)
    
    elif st.session_state.pending_chart:
        pc = st.session_state.pending_chart
        st.session_state.pending_chart = None
        prompt = f"Create a {pc['chart_type']} chart: {pc['query']}"
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        _process_prompt(prompt)


def _process_prompt(prompt: str):
    """Process a user prompt through the agent and render the response"""
    logger.info(f"Processing prompt: '{prompt[:80]}...'")
    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                messages_for_agent = []
                for m in st.session_state.messages:
                    if m["role"] == "user":
                        messages_for_agent.append(HumanMessage(content=m["content"]))
                    elif m["role"] == "assistant":
                        messages_for_agent.append(AIMessage(content=m["content"]))

                result = st.session_state.agent.invoke(
                    {"messages": messages_for_agent}
                )

                response_text = ""
                chart_figs = []

                input_len = len(messages_for_agent)
                new_messages = result["messages"][input_len:]

                for m in new_messages:
                    if isinstance(m, ToolMessage):
                        fig = _extract_chart_from_tool(m.content)
                        if fig is not None:
                            chart_figs.append(fig)
                    elif isinstance(m, AIMessage) and m.content:
                        if isinstance(m.content, list):
                            text_parts = []
                            for part in m.content:
                                if isinstance(part, str):
                                    text_parts.append(part)
                                elif isinstance(part, dict) and part.get("type") == "text":
                                    text_parts.append(part.get("text", ""))
                            response_text = "".join(text_parts)
                        else:
                            response_text = m.content

                st.markdown(response_text)

                chart_ids = []
                for i, fig in enumerate(chart_figs):
                    cid = f"chart_{id(fig)}"
                    st.session_state.chart_store[cid] = fig
                    chart_ids.append(cid)
                    _render_fig(fig, cid)

                logger.info(f"Response: {len(response_text)} chars, {len(chart_figs)} charts")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "charts": chart_ids,
                })

            except Exception as e:
                err_msg = f"Sorry, I hit an error: {e}"
                logger.error(f"Agent error: {e}")
                st.error(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                })
