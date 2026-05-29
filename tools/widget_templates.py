import streamlit as st
import pandas as pd
import io
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

from tools.charts import create_chart
from tools.sql_generator import generate_sql_query, execute_sql_query
from core.database import fifa_db

# Widget templates for common FIFA queries
WIDGET_TEMPLATES = {
    "fastest_players_by_position": {
        "name": "Fastest Players by Position",
        "description": "Show the fastest players in each position",
        "natural_query": "fastest players by position",
        "chart_type": "scatter",
        "x_col": "Position",
        "y_col": "PAC",
        "config": {"title": "Fastest Players by Position"}
    },
    
    "best_young_players": {
        "name": "Best Young Players",
        "description": "Top young players (under 23) with high overall rating",
        "natural_query": "best young players under 23 with high overall rating",
        "chart_type": "scatter",
        "x_col": "Age",
        "y_col": "OVR",
        "config": {"title": "Young Talent (OVR vs Age)"}
    },
    
    "team_comparison": {
        "name": "Team Rating Comparison",
        "description": "Average rating by team",
        "natural_query": "average rating by team",
        "chart_type": "bar",
        "x_col": "Team",
        "y_col": "OVR",
        "config": {"title": "Team Average Ratings", "top_n": 15}
    },
    
    "position_analysis": {
        "name": "Position Attributes Analysis",
        "description": "Key attributes by position",
        "natural_query": "key attributes by position",
        "chart_type": "heatmap",
        "x_col": "Position",
        "y_col": "OVR",
        "config": {"title": "Position Analysis"}
    },
    
    "age_distribution": {
        "name": "Player Age Distribution",
        "description": "Distribution of player ages",
        "natural_query": "player age distribution",
        "chart_type": "histogram",
        "x_col": "Age",
        "config": {"title": "Player Age Distribution"}
    },
    
    "rating_vs_potential": {
        "name": "Rating vs Potential Analysis",
        "description": "Relationship between current rating and age",
        "natural_query": "current rating vs age relationship",
        "chart_type": "scatter",
        "x_col": "Age",
        "y_col": "OVR",
        "config": {"title": "Rating vs Age Analysis"}
    },
    
    "skill_comparison": {
        "name": "Skill Comparison",
        "description": "Compare key skills across positions",
        "natural_query": "skill comparison across positions",
        "chart_type": "radar",
        "x_col": "Position",
        "config": {"title": "Skill Comparison by Position"}
    },
    
    "defensive_analysis": {
        "name": "Defensive Analysis",
        "description": "Defensive attributes by position",
        "natural_query": "defensive attributes by position",
        "chart_type": "box",
        "x_col": "Position",
        "y_col": "DEF",
        "config": {"title": "Defensive Analysis by Position"}
    }
}

class TemplateWidgetManager:
    """Manager for template-based widgets"""
    
    def __init__(self):
        self.templates = WIDGET_TEMPLATES
    
    def get_template(self, template_name: str) -> Dict:
        """Get template by name"""
        return self.templates.get(template_name, {})
    
    def get_all_templates(self) -> List[Dict]:
        """Get all available templates"""
        return [
            {
                "name": template["name"],
                "description": template["description"],
                "key": key
            }
            for key, template in self.templates.items()
        ]
    
    def create_widget_from_template(self, template_name: str, df: pd.DataFrame) -> Any:
        """Create widget from template"""
        template = self.get_template(template_name)
        if not template:
            return None
        
        try:
            if template["chart_type"] == "sql_query":
                # Handle SQL-based templates
                sql_query = generate_sql_query(template["natural_query"])
                result = execute_sql_query(sql_query)
                
                # Convert result to DataFrame
                if result.startswith("Found") or "No results found" in result:
                    lines = result.split('\n')
                    if len(lines) > 1:
                        headers = lines[0].split()
                        data = []
                        for line in lines[1:]:
                            if line.strip():
                                data.append(line.split())
                        if data:
                            widget_data = pd.DataFrame(data, columns=headers)
                        else:
                            widget_data = pd.DataFrame()
                    else:
                        widget_data = pd.DataFrame()
                else:
                    widget_data = pd.read_csv(io.StringIO(result))
            else:
                widget_data = df
            
            # Create chart
            chart = create_chart(
                widget_data,
                template["chart_type"],
                template["x_col"],
                template.get("y_col"),
                template["config"]["title"],
                **{k: v for k, v in template["config"].items() if k != "title"}
            )
            
            return {
                "chart": chart,
                "data": widget_data,
                "template": template_name,
                "title": template["config"]["title"]
            }
            
        except Exception as e:
            st.error(f"Error creating widget from template: {e}")
            return None

def render_template_selection():
    """Render template selection interface"""
    template_manager = TemplateWidgetManager()
    
    st.subheader("Widget Templates")
    
    # Get all templates
    templates = template_manager.get_all_templates()
    
    # Create columns for template display
    cols = st.columns(3)
    
    for i, template in enumerate(templates):
        col_idx = i % 3
        with cols[col_idx]:
            with st.container():
                st.markdown(f"""
                <div style="
                    border: 1px solid rgba(234, 252, 38, 0.2);
                    border-radius: 8px;
                    padding: 12px;
                    background: #2C2C2E;
                    cursor: pointer;
                    transition: all 0.2s ease;
                    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
                " onmouseover="this.style.borderColor='rgba(234, 252, 38, 0.4)'" 
                onmouseout="this.style.borderColor='rgba(234, 252, 38, 0.2)'"
                onclick="addWidgetFromTemplate('{template['key']}')">
                    <h4 style="color: #EAFC26; margin: 0 0 8px 0; font-family: 'Outfit', sans-serif;">{template['name']}</h4>
                    <p style="color: #F5F5F7; font-size: 12px; margin: 0; opacity: 0.8; font-family: 'Outfit', sans-serif;">{template['description']}</p>
                </div>
                """, unsafe_allow_html=True)
    
    return template_manager

def create_widget_from_natural_language(natural_query: str, df: pd.DataFrame) -> Any:
    """Create widget from natural language query"""
    try:
        import logging
        log = logging.getLogger(__name__)
        
        # Generate SQL query via tool
        sql_query = generate_sql_query.invoke({
            "natural_query": natural_query,
            "query_type": "basic"
        })
        log.info(f"Widget: generated SQL: {sql_query}")
        
        # Execute directly against database (bypass tool wrapper)
        from core.database import fifa_db
        if fifa_db is None:
            log.error("Database not available")
            return None
            
        result_df = fifa_db.execute_query(sql_query)
        log.info(f"Widget: query returned {len(result_df)} rows")
        
        if len(result_df) == 0:
            return None
        
        widget_data = result_df
        
        # Auto-detect chart type based on query
        if "age" in natural_query.lower():
            chart_type = "histogram"
        elif "team" in natural_query.lower():
            chart_type = "bar"
        elif "position" in natural_query.lower():
            chart_type = "scatter"
        else:
            chart_type = "bar"
        
        # Auto-detect columns
        numeric_cols = [c for c in widget_data.select_dtypes(include='number').columns.tolist() if c.lower() not in ("id", "rank")]
        if len(numeric_cols) > 0:
            x_col = numeric_cols[0]
            y_col = numeric_cols[1] if len(numeric_cols) > 1 else None
        else:
            x_col = widget_data.columns[0] if len(widget_data.columns) > 0 else "result"
            y_col = None
        
        # Create chart
        chart = create_chart(
            widget_data,
            chart_type,
            x_col,
            y_col,
            f"Query: {natural_query}"
        )
        
        return {
            "chart": chart,
            "data": widget_data,
            "query": natural_query,
            "sql_query": sql_query,
            "title": f"Query: {natural_query}"
        }
        
    except Exception as e:
        st.error(f"Error creating widget from natural language: {e}")
        return None

# CSS for template styling
TEMPLATE_CSS = """
<style>
.template-widget {
    border: 1px solid rgba(234, 252, 38, 0.2);
    border-radius: 8px;
    padding: 12px;
    background: #2C2C2E;
    cursor: pointer;
    transition: all 0.2s ease;
    margin-bottom: 8px;
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}

.template-widget:hover {
    border-color: rgba(234, 252, 38, 0.4);
    box-shadow: 0 2px 8px rgba(234, 252, 38, 0.1);
}

.template-title {
    color: #EAFC26;
    font-size: 14px;
    font-weight: 600;
    margin: 0 0 4px 0;
    font-family: 'Outfit', sans-serif;
}

.template-description {
    color: #F5F5F7;
    font-size: 12px;
    margin: 0;
    opacity: 0.8;
    font-family: 'Outfit', sans-serif;
}

div[data-testid="stSelectbox"] label {
    color: #F5F5F7 !important;
    font-family: 'Outfit', sans-serif !important;
}
div[data-testid="stTextInput"] label {
    color: #F5F5F7 !important;
    font-family: 'Outfit', sans-serif !important;
}
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: #2C2C2E !important;
    border-color: rgba(234, 252, 38, 0.2) !important;
}
div[data-testid="stTextInput"] input {
    background-color: #2C2C2E !important;
    color: #F5F5F7 !important;
    border-color: rgba(234, 252, 38, 0.2) !important;
}
</style>
"""