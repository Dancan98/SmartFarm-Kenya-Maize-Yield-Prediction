# 🌾 SmartFarm Kenya: Maize Yield Prediction Using Machine Learning

**SDG 2 – Zero Hunger | Supervised Learning | Regression**

## Project Overview

SmartFarm Kenya is a machine learning research project designed to predict maize crop yields across Kenya's 47 counties using agricultural and climatic indicators.

The project investigates how rainfall, temperature, fertilizer consumption and historical agricultural production data can support crop yield prediction and sustainable agricultural planning.

## Research Period
2022–2023

## Geographic Coverage
All 47 counties of Kenya.

## Machine Learning Algorithms
- Linear Regression
- Random Forest Regressor
- Ridge Regression 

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

## Data validation
- 64 records, 32 counties, 13 columns.
- Missing values: 0.
- Duplicate county-year records: 0.
- Maximum difference between recorded yield and production / harvested area: 4.44e-16 t/ha (floating-point rounding).

## Experimental design
Train on 2022 (32 rows); test on 2023 (32 rows).
Target: `yield_tonnes_per_ha`. Predictors: `rainfall_mm, mean_temperature_c, fertilizer_consumption_kg_per_ha_arable_land`.
Production and harvested area are excluded to avoid target leakage in pre-harvest prediction.
Ridge: standardized predictors, alpha=1.0. Random Forest: 300 trees, random_state=42, min_samples_leaf=2.

## Reproduced metrics
               Model  MAE_t_ha  RMSE_t_ha        R2
Baseline (2022 mean)  0.661276   0.910327 -0.205737
   Linear Regression  0.566468   0.766100  0.146057
    Ridge Regression  0.559324   0.763639  0.151534
       Random Forest  0.653239   0.831602 -0.006210

## Interpretation and limitations
Ridge Regression is the strongest model in this run. Its R² is 0.152, indicating modest explanatory performance. The dataset spans only two years, with a small temporal training and test sample. Fertilizer consumption is national-level and repeated across counties; temperature is represented by a point per county. Soil, crop variety, planting dates, irrigation, pests and management factors are not included. This is an exploratory experiment, not proof of operational forecasting reliability.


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
git clone https://github.com/Dancan98/SmartFarm-Kenya-Maize-Yield-Prediction.git
```

Install dependencies:

```bash
`python -m pip install pandas numpy matplotlib scikit-learn`
```

Run the project using Python:  `python smartfarm_train.py --data smartfarm_final_dataset_2022_2023.csv --outdir smartfarm_outputs`


```bash
Python
```

## Data Quality and Limitations

The research period is 2010–2024. However, complete county-level production observations for every county and year must be verified against the original official records.

NASA POWER weather indicators are geographically derived estimates. National fertilizer consumption is a national indicator and should not be interpreted as county-level fertilizer application.

Missing observations must be documented rather than replaced with fabricated values.

Model performance should be reported only after successful training and testing on verified observations.

## Expected Outcomes
The script creates model metrics, county-level 2023 predictions and evaluation charts.

## Sustainable Development Goal

This project contributes to **United Nations Sustainable Development Goal 2: Zero Hunger**, through the investigation of data-driven approaches to agricultural productivity and food security.

## Author

Khayisie Dancan Mulupi.

## License

MIT License (subject to the licensing conditions of the original datasets).
