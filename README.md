# FIFA Data Analysis Agent with Dashboard

A comprehensive FIFA data analysis tool with natural language querying, interactive dashboards, and chart generation powered by AI.

## Features

### 🗄️ **Database Integration**
- **SQLite Database**: Migrated from PostgreSQL to SQLite for better performance
- **Automatic Schema Creation**: Tables and indexes created from CSV data
- **Optimized Queries**: Indexed columns for fast data retrieval

### 💬 **Natural Language Chat**
- **AI-Powered SQL Generation**: Convert natural language to SQL queries
- **Chat-Based Analysis**: Interactive conversation with FIFA data
- **Multiple Query Types**: Basic, aggregation, and comparison queries
- **Real-time Chart Generation**: Create charts directly from chat

### 📊 **Interactive Dashboard**
- **Drag & Drop Interface**: Reorder widgets with drag-and-drop
- **Multiple Chart Types**: Bar charts, scatter plots, histograms, radar charts, heatmaps
- **Widget Templates**: Pre-built templates for common FIFA analyses
- **Natural Language Widget Creation**: Create widgets from text descriptions
- **Real-time Updates**: Charts update automatically when data changes

### 🎯 **Specialized Widgets**
- **Fastest Players by Position**: Pace analysis across positions
- **Young Talent Analysis**: OVR vs Age relationships
- **Team Comparisons**: Average ratings by team
- **Position Analysis**: Key attributes by position
- **Skill Radar Charts**: Multi-dimensional player analysis

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
streamlit run app.py
```

### 3. Navigate
- **Chat Analysis**: Natural language data exploration
- **Dashboard**: Interactive dashboard with widgets

## Usage Examples

### Chat Commands
- "Show me the top 10 players by overall rating"
- "What's the average pace by position?"
- "Find young players under 23 with high potential"
- "Create a chart showing the fastest players by position"

### Dashboard Features
- **Template Widgets**: Click on template cards to add pre-configured widgets
- **Natural Language**: Type queries like "fastest players by position" to create widgets
- **Manual Creation**: Select chart types and columns manually
- **Widget Management**: Edit or delete widgets with context menus

## Database Schema

The SQLite database contains the `players` table with the following key columns:
- `Name`, `OVR`, `Position`, `Team`, `Age`, `Nation`, `League`
- Player attributes: `PAC`, `SHO`, `PAS`, `DRI`, `DEF`, `PHY`
- Additional skills: `Acceleration`, `Sprint Speed`, `Positioning`, etc.

## Configuration

### Environment Variables
Create a `.env` file with:
```
GOOGLE_API_KEY=your_google_api_key_here
```

### Database Configuration
The application automatically creates SQLite database at `data/fifa.db` from the CSV file.

## Architecture

### Core Components
- **`core/database.py`**: SQLite database management
- **`tools/sql_generator.py`**: Natural language to SQL conversion
- **`tools/charts.py`**: Chart generation with custom themes
- **`tools/widget_templates.py`**: Pre-built widget templates
- **`screens/chat_screen.py`**: Chat-based analysis interface
- **`screens/dashboard_screen.py`**: Interactive dashboard

### Data Flow
1. **CSV to SQLite**: Data is loaded from CSV and stored in SQLite
2. **Query Generation**: Natural language → SQL → Data
3. **Chart Creation**: Data → Plotly charts
4. **Dashboard Rendering**: Widgets displayed in interactive grid

## Advanced Features

### SQL Query Generation
The AI can generate complex SQL queries from natural language:
```python
# Natural language
"young players with high passing and dribbling skills"

# Generated SQL
"SELECT Name, Age, PAS, DRI, OVR FROM players WHERE Age < 25 AND PAS > 80 AND DRI > 80"
```

### Widget Templates
Pre-built templates include:
- **Fastest Players by Position**: Scatter plot of pace vs position
- **Best Young Players**: OVR vs age analysis
- **Team Rating Comparison**: Bar chart of team averages
- **Position Analysis**: Heatmap of attributes by position

### Interactive Features

- **Context Menus**: Right-click to edit widget properties
- **Real-time Updates**: Charts update when data changes
- **Template System**: Quick widget creation from templates

## API Endpoints

### Database Tools
- `execute_sql_query(query)`: Execute SQL queries
- `generate_sql_query(natural_query)`: Convert natural language to SQL
- `get_available_columns()`: List available database columns

### Chart Tools
- `create_bar_chart()`: Create bar charts
- `create_scatter_chart()`: Create scatter plots
- `create_histogram()`: Create histograms
- `create_radar_chart()`: Create radar charts
- `create_heatmap()`: Create heatmaps

## Troubleshooting

### Common Issues
1. **Database not initialized**: Ensure CSV file exists at `data/EAFC26-Men.csv`
2. **API key not set**: Add Google API key to `.env` file
3. **Charts not displaying**: Check data is loaded correctly

### Debug Mode
Enable debug logging by setting:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Future Enhancements

- **User Authentication**: Save user dashboards
- **Data Export**: Export charts and data
- **Advanced Filtering**: Complex filter systems
- **Real-time Data**: Live data updates
- **Mobile Responsive**: Mobile-optimized interface

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational and research purposes.

---

**Note**: This application requires a Google API key for AI-powered features. The FIFA data is from EA FC 26 and is used for demonstration purposes only.