import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

CHART_COLORS = ["#EAFC26", "#00F0FF", "#FF007A", "#7000FF", "#FFB800", "#00FF66", "#FF6B6B", "#4ECDC4"]

def apply_plotly_theme(fig: go.Figure):
    """Apply custom dark theme to Plotly figures"""
    fig.update_layout(
        paper_bgcolor="#2C2C2E",
        plot_bgcolor="#2C2C2E",
        font=dict(color="#F5F5F7", family="Outfit"),
        title_font=dict(size=16, color="#F5F5F7", family="Outfit"),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            showgrid=True,
            linecolor="rgba(255,255,255,0.1)",
            zerolinecolor="rgba(255,255,255,0.1)",
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            showgrid=True,
            linecolor="rgba(255,255,255,0.1)",
            zerolinecolor="rgba(255,255,255,0.1)",
        ),
        margin=dict(t=50, b=50, l=50, r=30),
    )
    # Update colorbar fonts
    if fig.data and hasattr(fig.data[0], "colorbar") and fig.data[0].colorbar:
        fig.data[0].colorbar.tickfont = dict(color="#F5F5F7", family="Outfit")
        fig.data[0].colorbar.title.font = dict(color="#F5F5F7", family="Outfit")

def create_bar_chart(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str = "",
    top_n: int = 10,
) -> go.Figure:
    """Create a bar chart with custom styling"""
    logger.info(f"Creating bar chart: {category_col} vs {value_col}, top {top_n}")
    avg_df = (
        df.groupby(category_col)[value_col]
        .mean()
        .reset_index()
        .sort_values(value_col, ascending=False)
        .head(top_n)
    )
    fig = px.bar(
        avg_df,
        x=category_col,
        y=value_col,
        title=title or f"Top {top_n} {category_col} by avg {value_col}",
        color=value_col,
        color_continuous_scale=["#3D3D3D", "#EAFC26"],
        text_auto=".1f",
    )
    apply_plotly_theme(fig)
    fig.update_layout(xaxis_tickangle=-45, height=450, margin=dict(t=50, b=80))
    return fig

def create_scatter_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str = "Position",
    title: str = "",
) -> go.Figure:
    """Create a scatter plot with custom styling"""
    logger.info(f"Creating scatter chart: {x_col} vs {y_col}, colored by {color_col}")
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        title=title or f"{x_col} vs {y_col}",
        color_discrete_sequence=CHART_COLORS,
        hover_data=["Name", "Team"],
        opacity=0.6,
        marginal_x="histogram",
        marginal_y="histogram",
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=500)
    for annotation in fig.layout.annotations:
        annotation.font.color = "#F5F5F7"
        annotation.font.family = "Outfit"
    return fig

def create_histogram(
    df: pd.DataFrame,
    column: str,
    color_col: str = "",
    title: str = "",
) -> go.Figure:
    """Create a histogram with custom styling"""
    logger.info(f"Creating histogram: {column}{f' grouped by {color_col}' if color_col else ''}")
    fig = px.histogram(
        df,
        x=column,
        color=color_col if color_col else None,
        title=title or f"Distribution of {column}",
        color_discrete_sequence=CHART_COLORS,
        marginal="box",
        nbins=40,
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=450)
    return fig

def create_radar_chart(
    df: pd.DataFrame,
    player_names: list[str],
    attributes: list[str] = None,
    title: str = "",
) -> go.Figure:
    """Create a radar chart for player attributes"""
    if attributes is None:
        attributes = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]

    # Get player data
    player_data = df[df["Name"].isin(player_names)]

    # Create radar chart
    fig = go.Figure()
    for _, player in player_data.iterrows():
        values = [player[attr] for attr in attributes]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=attributes,
            fill='toself',
            name=player.get("Name", "Player"),
            line_color=CHART_COLORS[len(fig.data) % len(CHART_COLORS)]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        title=title or f"Player Radar Chart - {', '.join(player_names)}",
        showlegend=True,
        height=500
    )
    apply_plotly_theme(fig)
    return fig

def create_heatmap(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    value_col: str,
    title: str = "",
) -> go.Figure:
    """Create a heatmap showing correlations or relationships"""
    pivot_df = df.pivot_table(values=value_col, index=y_col, columns=x_col, aggfunc='mean')
    
    fig = px.imshow(
        pivot_df,
        title=title or f"{value_col} by {x_col} and {y_col}",
        color_continuous_scale=["#3D3D3D", "#EAFC26", "#FFB800"],
        aspect="auto"
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=500)
    return fig

def create_box_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
) -> go.Figure:
    """Create a box plot showing distribution"""
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        title=title or f"Distribution of {y_col} by {x_col}",
        color_discrete_sequence=CHART_COLORS,
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=450)
    return fig

def create_violin_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
) -> go.Figure:
    """Create a violin plot showing distribution"""
    fig = px.violin(
        df,
        x=x_col,
        y=y_col,
        title=title or f"Distribution of {y_col} by {x_col}",
        color_discrete_sequence=CHART_COLORS,
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=450)
    return fig

def create_pie_chart(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str = "",
    top_n: int = 10,
) -> go.Figure:
    """Create a pie chart showing proportions"""
    pie_df = (
        df.groupby(category_col)[value_col]
        .sum()
        .reset_index()
        .sort_values(value_col, ascending=False)
        .head(top_n)
    )
    
    fig = px.pie(
        pie_df,
        values=value_col,
        names=category_col,
        title=title or f"Distribution of {value_col} by {category_col}",
        color_discrete_sequence=CHART_COLORS[:len(pie_df)]
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=450)
    return fig

# Chart factory for creating charts based on type
def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: str = None,
    title: str = "",
    **kwargs
) -> go.Figure:
    """Factory function to create different types of charts"""
    chart_functions = {
        'bar': create_bar_chart,
        'scatter': create_scatter_chart,
        'histogram': create_histogram,
        'radar': create_radar_chart,
        'heatmap': create_heatmap,
        'box': create_box_plot,
        'violin': create_violin_plot,
        'pie': create_pie_chart,
    }
    
    if chart_type not in chart_functions:
        raise ValueError(f"Unsupported chart type: {chart_type}")
    
    if chart_type == 'radar':
        players = x_col if isinstance(x_col, list) else [n.strip() for n in x_col.split(",") if n.strip()]
        return chart_functions[chart_type](
            df, players, kwargs.get('attributes'), title
        )
    elif chart_type in ['heatmap', 'box', 'violin']:
        return chart_functions[chart_type](df, x_col, y_col, title)
    elif chart_type == 'pie':
        return chart_functions[chart_type](df, x_col, y_col, title, kwargs.get('top_n', 10))
    else:
        return chart_functions[chart_type](df, x_col, y_col, title, kwargs.get('top_n', 10))