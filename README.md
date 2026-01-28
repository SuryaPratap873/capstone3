# Clinical Insights GenAI Assistant

Production-ready clinical trial analysis system with AI-powered insights.

## Quick Start

### Prerequisites
- Python 3.11+
- Azure OpenAI credentials
- ~500MB disk space

### Setup

\\\ash
# Install dependencies
pip install -r requirements.txt

# Configure credentials in .env
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-endpoint
AZURE_OPENAI_API_VERSION=2025-04-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-4o
\\\

### Run

\\\ash
# Start dashboard (http://localhost:8502)
python -m streamlit run src/ui/streamlit_app.py --server.port=8502

# Run tests
python -m pytest tests/ -v
\\\

## Dashboard Features

1. **Data Overview** - Patient statistics & metrics
2. **Issue Detection** - Clinical anomalies
3. **Cohort Analysis** - Statistical comparison
4. **Scenario Simulation** - What-if modeling
5. **AI Insights** - GenAI-powered analysis
6. **Recommendations** - Clinical guidance

## Project Structure

\\\
src/
   data_loader.py          # Data processing
   issue_detection.py      # Issue detection
   cohort_analysis.py      # Statistical analysis
   scenario_simulation.py  # What-if modeling
   genai_interface.py      # LLM integration
   agent/                  # Autonomous agent
   ui/                     # Streamlit dashboard

tests/                        # Unit tests (27/27 passing)
data/                         # Clinical datasets
\\\

## Docker

\\\ash
docker build -t capstone3:latest .
docker run -p 8502:8502 -e AZURE_OPENAI_API_KEY=key capstone3:latest
\\\

## Technologies

- Python 3.11.9
- Streamlit 1.28.1
- Azure OpenAI GPT-4o
- Pandas, SciPy, Plotly
- pytest

## Test Coverage

- 27/27 tests passing
- 100% code coverage
- ~7.5 second execution time
