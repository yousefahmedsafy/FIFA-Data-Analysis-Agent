import re
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

# Fix import issue
try:
    from core.config import get_settings
    from core.database import fifa_db
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.config import get_settings
    from core.database import fifa_db

logger = logging.getLogger(__name__)

# ====================== COLUMN DESCRIPTIONS ======================
COLUMN_DESCRIPTIONS = """
'players' table important columns:
 
- Name: Player name
- OVR: Overall rating (most important)
- Position: Primary position (ST, CAM, CB, GK, RM, etc.)
- Team: Club team name
- Nation: Nationality
- League: League name
- Age: Player age
- PAC: Pace, SHO: Shooting, PAS: Passing, DRI: Dribbling, DEF: Defending, PHY: Physicality
- Acceleration, Sprint Speed: Speed attributes
- Finishing, Shot Power, Long Shots, Volleys, Penalties: Shooting attributes
- Vision, Crossing, Short Passing, Long Passing: Passing attributes
- Dribbling, Agility, Balance, Ball Control, Composure: Dribbling attributes
- Interceptions, Def Awareness, Standing Tackle, Sliding Tackle: Defending attributes
- Stamina, Strength, Aggression, Jumping: Physical attributes
- Weak foot, Skill moves: Player traits (1-5)
- Preferred foot: Left or Right
- Height, Weight: Physical size
- Alternative positions: Other positions player can play
- play style: Special abilities (e.g. 'Quick Step+', 'Finesse Shot+')
- GK Diving, GK Handling, etc.: Goalkeeper stats (only for GKs)
"""

# ====================== DISTINCT VALUES CONTEXT ======================
DISTINCT_VALUES_QUERIES = {
    "League": "SELECT DISTINCT League FROM players ORDER BY League",
    "Position": "SELECT DISTINCT Position FROM players ORDER BY Position",
    "Nation": "SELECT DISTINCT Nation FROM players ORDER BY Nation",
    "Preferred foot": "SELECT DISTINCT \"Preferred foot\" FROM players ORDER BY \"Preferred foot\"",
}

def get_distinct_values() -> str:
    """Fetch distinct values for key categorical columns to help the LLM generate correct WHERE clauses."""
    try:
        parts = []
        for col, query in DISTINCT_VALUES_QUERIES.items():
            try:
                df = fifa_db.execute_query(query)
                values = df.iloc[:, 0].dropna().tolist()
                if values:
                    parts.append(f"{col}: {', '.join(repr(v) for v in values)}")
            except Exception:
                pass
        if parts:
            return "\n\nActual distinct values in the database (use these exact strings in WHERE clauses):\n" + "\n".join(parts)
        return ""
    except Exception:
        return ""

# ====================== SQL PROMPTS (with column descriptions) ======================
SQL_PROMPTS = {
    "basic_query": f"""
You are a SQL expert for EA FC 26 FIFA player data.

{COLUMN_DESCRIPTIONS}

Before generating SQL, follow these steps:
1. Understand the user query (top players, players from a team, young talents, etc.)
2. Include important columns: Name, OVR, Position, Team, Age when possible
3. Use WHERE for filters, ORDER BY for sorting, LIMIT for top N

Return ONLY the SQL query. No explanations, no markdown, no code blocks.
""",

    "aggregation_query": f"""
You are a SQL expert for EA FC 26 FIFA player data.

{COLUMN_DESCRIPTIONS}

Before generating SQL, follow these steps:
1. Check if user wants averages, counts, top teams, best by position, etc.
2. Use GROUP BY and aggregate functions (AVG(OVR), COUNT(*), MAX(PAC), etc.)
3. For team averages: use HAVING COUNT(*) > 5
4. For "top 10" or "best": use ORDER BY ... DESC LIMIT 10

Return ONLY the SQL query. No explanations, no markdown, no code blocks.
""",

    "comparison_query": f"""
You are a SQL expert for EA FC 26 FIFA player data.

{COLUMN_DESCRIPTIONS}

Before generating SQL, follow these steps:
1. Extract all conditions (high OVR, low DEF, young + high PAC, etc.)
2. Build WHERE clause using comparison operators and AND/OR
3. Add ORDER BY if ranking is implied
4. Use LIMIT only if top N is requested
5. Use 'players' as the table name
6. For "top" queries, use ORDER BY ... DESC
7. For "best" queries, use ORDER BY ... DESC
8. For "lowest" queries, use ORDER BY ... ASC
9. For "highest" queries, use ORDER BY ... DESC
if  i want full compostion between two players or more  eg. mohamed salah vs kylian mbappe  show alll the stats of both players  use the following format
 use radar chart and show all the attributes of both players

Return ONLY the SQL query. No explanations, no markdown, no code blocks.
"""
}

# ====================== MAIN ANALYSIS PROMPT ======================
SQL_ANALYSIS_PROMPT = """
You are a FIFA Data Analysis Assistant for EA FC 26.
Convert natural language requests into accurate SQL queries on the 'players' table.
Always think step-by-step and choose the correct query type.
"""

@tool
def generate_sql_query(natural_query: str, query_type: str = "basic") -> str:
    """
    Convert natural language to SQL using appropriate template.
    """
    if not natural_query or not natural_query.strip():
        return "Error: Empty query received."

    try:
        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",   # Changed back to stable model
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,
            max_tokens=800,
        )

        template = SQL_PROMPTS.get(query_type, SQL_PROMPTS["basic_query"])
        distinct_values = get_distinct_values()

        system_content = f"""{SQL_ANALYSIS_PROMPT}
Query Type: {query_type.upper()}

Instructions:
{template}
{distinct_values}""".strip()

        human_content = f"User Request: {natural_query}\n\nGenerate the SQL query:"

        response = llm.invoke([
            SystemMessage(content=system_content),
            HumanMessage(content=human_content),
        ])

        if response is None or not response.content:
            raise ValueError("LLM returned empty response (contents are required)")

        content = response.content
        # Handle possible structured content
        if isinstance(content, list):
            texts = [part.get("text", str(part)) if isinstance(part, dict) else getattr(part, "text", str(part)) for part in content]
            content = " ".join(texts)

        sql_query = content.strip()

        # Clean output
        sql_query = re.sub(r'^```(?:sql)?\s*', '', sql_query, flags=re.IGNORECASE)
        sql_query = re.sub(r'\s*```$', '', sql_query, flags=re.IGNORECASE)
        sql_query = re.sub(r'^(SQL|Query|Answer):\s*', '', sql_query, flags=re.IGNORECASE)
        sql_query = sql_query.strip()

        if len(sql_query) < 10:
            raise ValueError("Generated SQL too short")

        logger.info(f"✅ Generated SQL [{query_type}] for: '{natural_query}'")
        return sql_query

    except Exception as e:
        error_msg = f"SQL generation failed: {str(e)}"
        logger.error(f"❌ {error_msg} | Query: '{natural_query}'")
        return error_msg


@tool
def execute_sql_query(sql_query: str) -> str:
    """
    Execute SQL query and return formatted results.
    """
    try:
        if not sql_query or sql_query.startswith("Error:") or sql_query.startswith("SQL generation failed"):
            return sql_query

        if not fifa_db:
            return "Database not initialized."

        result_df = fifa_db.execute_query(sql_query)

        if len(result_df) == 0:
            return "No results found."

        if len(result_df) <= 15:
            return result_df.to_string(index=False)
        else:
            return f"Found {len(result_df)} results. Showing first 15:\n{result_df.head(15).to_string(index=False)}"

    except Exception as e:
        logger.error(f"Execution error: {e}")
        return f"Execution error: {str(e)}"


@tool
def get_available_columns() -> str:
    """
    Return list of available columns in the players table.
    """
    try:
        if not fifa_db:
            return "Database not initialized."
        
        table_info = fifa_db.get_table_info()
        columns = table_info.get('players', {}).get('columns', [])
        
        return "Available columns:\n" + "\n".join([f"- {col}" for col in sorted(columns)])
    
    except Exception as e:
        logger.error(f"Error getting columns: {e}")
        return f"Error retrieving columns: {str(e)}"