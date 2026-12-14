# Dengue Early-Warning Dashboard · Malaysia (UN SDG 3)

BIT34503 Data Science Project, *From Data to Decision*.

Forecasts whether national weekly dengue cases will exceed the endemic threshold (mean + 1 SD of the previous 52 weeks) **two weeks ahead**, from case history and case-weighted lagged weather, and turns the probability into a Green / Amber / Red action protocol.

## Components
- Executive KPI cards: region, cases this week, historical baseline, outbreak risk, alert level
- Filters: model selector, current-week simulation slider, fever-chart time horizon, alert-sensitivity cut-offs, weather-driver selector
- Fever chart with endemic threshold, plus model probability over time
- Early-warning risk gauge (Green / Amber / Red)
- Diagnostics: lagged correlation, correlation heatmap, scatter with OLS trendline
- Prescriptive alert banner and action protocol
- Model performance: ROC curve, confusion matrix, feature importance, ablation test

## Data
- Dengue: OpenDengue V1.3.1, compiled from MOH Malaysia (Clarke et al., *Scientific Data*, 2024)
- Weather: Open-Meteo Historical API (ERA5), daily, 15 state capitals

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
