# Universal AI Data Analyst

A Streamlit application that profiles and analyzes user-uploaded CSV and Excel datasets without requiring a fixed schema. Upload a dataset to generate a dashboard from its actual columns and values.

## Features
- CSV, XLSX and XLS uploads; no local sample data is loaded automatically
- Automatic detection of numeric, categorical, date, boolean, text and empty columns
- Dataset-domain suggestions for e-commerce, HR, student, finance and marketing data
- Dynamic KPIs and interactive charts based on the detected fields
- Data explorer with search, filters, data types, unique counts and statistical summaries
- Missing-value, invalid-date, numeric-conversion and duplicate-row review
- Cleaning preview and CSV download; the original upload is preserved
- Evidence-based insights, correlation and IQR anomaly analysis
- Optional cloud-AI chatbot configured through environment variables
- Generic date-based forecasting with Scikit-learn when suitable columns are present

## Requirements
- Windows, macOS or Linux
- Python 3.10 or newer

## Installation (Windows PowerShell)
```powershell
cd d:\Ecommerce_AI_Data_Analysis_Project\Ecommerce_AI_Data_Analysis
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run locally
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open `http://localhost:8501`.

## Sample data
Sample files are available in `data\` for manual testing. Choose a file in the sidebar to analyze it. The app does not load `sales.csv` or any other bundled dataset automatically.

## Optional AI API configuration
No API key is required for rule-based insights or local analysis. To enable the chatbot, set only environment variables before starting the app:

```powershell
$env:GEMINI_API_KEY="your-gemini-key"
# Or:
$env:OPENAI_API_KEY="your-openai-key"
$env:OPENAI_MODEL="gpt-4o-mini"
python -m streamlit run app.py
```
Never commit API keys to source code.

## Dataset support
Column names are profiled dynamically. Common semantic variations can improve domain-specific KPI selection, but no particular column names or dataset structure are required. If a column is missing or incompatible, the related KPI, chart or analysis is omitted with a helpful message.

## Pages
- Dashboard
- Data Explorer
- Data Cleaning
- Visualization
- AI Insights
- Anomaly Detection
- Prediction
- Reports
