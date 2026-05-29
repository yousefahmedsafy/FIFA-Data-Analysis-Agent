import sqlite3
import pandas as pd
import os
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.dialects.sqlite import DATETIME
from contextlib import contextmanager
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from .config import get_settings
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.config import get_settings

class SQLiteDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}")
    
        logger.info(f"SQLite database initialized at: {db_path}")
        
    def create_tables(self):
        """Create tables from CSV data with proper schema"""
        csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "EAFC26-Men.csv")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
            
        # Read CSV to understand the data
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} rows from CSV")
        
        # Create the table
        df.to_sql('players', self.engine, if_exists='replace', index=False)
        logger.info("Created 'players' table")
        
        # Create indexes for common query patterns
        self._create_indexes()
        logger.info("Created database indexes")
        
    def _create_indexes(self):
        """Create indexes for common query patterns"""
        indexes = [
            ('idx_name', 'Name'),
            ('idx_team', 'Team'),
            ('idx_position', 'Position'),
            ('idx_nation', 'Nation'),
            ('idx_age', 'Age'),
            ('idx_ovr', 'OVR'),
            ('idx_league', 'League'),
        ]
        
        for index_name, column_name in indexes:
            try:
                with self.engine.connect() as conn:
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS {index_name} ON players({column_name})"))
                    conn.commit()
                    logger.info(f"Created index: {index_name}")
            except Exception as e:
                logger.warning(f"Failed to create index {index_name}: {e}")
    
    @contextmanager
    def get_connection(self):
        """Get database connection context manager"""
        conn = self.engine.connect()
        try:
            yield conn
        finally:
            conn.close()
    
    def execute_query(self, query: str, params=None):
        """Execute a SQL query and return results as DataFrame"""
        with self.get_connection() as conn:
            result = conn.execute(text(query), params or {})
            return pd.DataFrame(result.fetchall(), columns=result.keys())
    
    def get_table_info(self) -> dict:
        """Get information about database tables and columns"""
        inspector = inspect(self.engine)
        tables = inspector.get_table_names()
        table_info = {}
        
        for table in tables:
            columns = inspector.get_columns(table)
            table_info[table] = {
                'columns': [col['name'] for col in columns],
                'column_types': {col['name']: str(col['type']) for col in columns}
            }
        
        return table_info
    
    def get_data_summary(self) -> dict:
        """Get summary statistics about the data"""
        try:
            with self.get_connection() as conn:
                # Get basic stats
                result = conn.execute(text("SELECT COUNT(*) as total_players FROM players"))
                total_players = result.fetchone()[0]
                
                # Get unique values
                unique_teams = conn.execute(text("SELECT COUNT(DISTINCT Team) FROM players")).fetchone()[0]
                unique_positions = conn.execute(text("SELECT COUNT(DISTINCT Position) FROM players")).fetchone()[0]
                unique_nations = conn.execute(text("SELECT COUNT(DISTINCT Nation) FROM players")).fetchone()[0]
                
                # Get rating ranges
                rating_ranges = conn.execute(text("""
                    SELECT 
                        MIN(OVR) as min_ovr,
                        MAX(OVR) as max_ovr,
                        MIN(PAC) as min_pac,
                        MAX(PAC) as max_pac,
                        MIN(Age) as min_age,
                        MAX(Age) as max_age
                    FROM players
                """)).fetchone()
                
                if rating_ranges:
                    return {
                        'total_players': total_players,
                        'unique_teams': unique_teams,
                        'unique_positions': unique_positions,
                        'unique_nations': unique_nations,
                        'rating_ranges': {
                            'min_ovr': rating_ranges[0],
                            'max_ovr': rating_ranges[1],
                            'min_pac': rating_ranges[2],
                            'max_pac': rating_ranges[3],
                            'min_age': rating_ranges[4],
                            'max_age': rating_ranges[5]
                        }
                    }
                else:
                    return {
                        'total_players': total_players,
                        'unique_teams': unique_teams,
                        'unique_positions': unique_positions,
                        'unique_nations': unique_nations,
                        'rating_ranges': {}
                    }
        except Exception as e:
            logger.error(f"Error getting data summary: {e}")
            return {}

# Initialize database
def initialize_database():
    """Initialize the SQLite database with CSV data"""
    settings = get_settings()
    db = SQLiteDatabase(settings.SQLITE_PATH)
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(settings.SQLITE_PATH), exist_ok=True)
    
    # Create tables if they don't exist
    if not os.path.exists(settings.SQLITE_PATH):
        db.create_tables()
        logger.info("Database created and populated")
    else:
        # Check if tables exist, if not create them
        try:
            table_info = db.get_table_info()
            if 'players' not in table_info:
                db.create_tables()
                logger.info("Database tables created and populated")
        except Exception as e:
            logger.warning(f"Database check failed, recreating: {e}")
            db.create_tables()
    
    return db

# Initialize database on module load
try:
    fifa_db = initialize_database()
except Exception as e:
    logger.error(f"Failed to initialize database: {e}")
    fifa_db = None