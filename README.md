# 🌾 SmartFarm Kenya: Maize Yield Prediction Using Machine Learning

**SDG 2 – Zero Hunger | Supervised Learning | Regression**

## Project Overview

SmartFarm Kenya is a machine learning research project designed to predict maize crop yields across Kenya's 47 counties using agricultural and climatic indicators.

The project investigates how rainfall, temperature, fertilizer consumption and historical agricultural production data can support crop yield prediction and sustainable agricultural planning.

## Research Period
2010–2024

## Geographic Coverage
All 47 counties of Kenya.

## Machine Learning Algorithms
- Linear Regression
- Random Forest Regressor

## Dataset Variables
- County
- Year
- Maize production (tonnes)
- Area harvested (hectares)
- Maize yield (tonnes per hectare)
- Annual rainfall (mm)
- Mean temperature (°C)
- National fertilizer consumption indicator

## Data Sources
1. Kenya National Bureau of Statistics (KNBS)
2. Agriculture and Food Authority (AFA)
3. Kenya Ministry of Agriculture
4. NASA POWER
5. World Bank / FAO

## Project Objectives
1. Analyse historical maize production across Kenya.
2. Investigate the relationship between climatic conditions and maize yields.
3. Develop machine learning models for predicting maize yields.
4. Compare Linear Regression and Random Forest performance.
5. Support evidence-based agricultural planning and food security.

## Model Evaluation
The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/SmartFarm-Kenya-Maize-Yield-Prediction.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project notebooks using Jupyter:

```bash
jupyter notebook
```

## Data Quality and Limitations

The research period is 2010–2024. However, complete county-level production observations for every county and year must be verified against the original official records.

NASA POWER weather indicators are geographically derived estimates. National fertilizer consumption is a national indicator and should not be interpreted as county-level fertilizer application.

Missing observations must be documented rather than replaced with fabricated values.

Model performance should be reported only after successful training and testing on verified observations.

## Expected Outcomes

- Historical maize yield analysis
- County-level agricultural comparisons
- Actual versus predicted yield visualisations
- Machine learning performance comparison
- Feature importance analysis

## Sustainable Development Goal

This project contributes to **United Nations Sustainable Development Goal 2: Zero Hunger**, through the investigation of data-driven approaches to agricultural productivity and food security.

## Author

Add your name and academic institution here.

## License

MIT License (subject to the licensing conditions of the original datasets).
