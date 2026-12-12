# Forest Fire Prevention: Predicting Burned Area in Montesinho Natural Park

Independent project applying regression, regularization and classification to the UCI Forest Fires dataset, following the CRISP-DM workflow.

## Objective
Use weather and fire-weather variables to understand what drives wildfire severity, test whether models can predict burned area and high-risk situations, and turn the results into recommendations for fire-risk mitigation.

## Dataset
- **Source:** [UCI Machine Learning Repository: Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires)
- **Size:** 517 fires, 13 columns (spatial grid, month, day, FFMC, DMC, DC, ISI, temperature, humidity, wind, rain, burned area)
- **Citation:** Cortez, P. and Morais, A. (2007). *A Data Mining Approach to Predict Forest Fires using Meteorological Data.* Proceedings of the 13th EPIA 2007, pp. 512-523.

## Methods
1. **EDA and data preparation:** duplicates removed, outliers winsorized, `log(area + 1)` target, rain converted to an indicator, season encoding, VIF check
2. **Linear regression:** baseline OLS plus quadratic, interaction and log terms
3. **Diagnostics:** residual plots, Q-Q plot, Cook's distance, Breusch-Pagan, Durbin-Watson
4. **Regularization:** Ridge and Lasso (fixed and cross-validated), coefficient and MSE comparison
5. **Classification:** logistic regression (accuracy, F1, confusion matrix, ROC AUC)

## Key Findings
- Weather on the day of the report explains very little of burned area (R² about 2-4%); models barely beat a naive mean predictor.
- A quadratic temperature term is the only extra term that clearly improves the regression; wind and medium-term dryness (DMC) are the most consistent predictors.
- Ridge and Lasso do not beat plain OLS on the test set; Lasso keeps 8 of 16 features.
- Logistic regression separates burned from non-burned fires modestly (accuracy 58% vs 52% baseline, AUC 0.67) but is weak at predicting large fires.
- About 69% of recorded fires occur in August and September, which is the strongest practical signal for resource planning.

## Files
| File | Description |
|---|---|
| `forest_fire_full.ipynb` | Full analysis notebook |
| `data/forestfires.csv` | Dataset |
| `data/forestfires.names` | Dataset documentation |

## How to Run
```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn jupyter
jupyter notebook forest_fire_full.ipynb
```
Keep the `data/` folder in the same directory as the notebook.

## Limitations
Small sample, a heavily skewed target with few very large fires, a single park and time period, and no vegetation, terrain or ignition-cause data. Results are exploratory, not suitable for automated decisions.

## Author
Emmanuel Nyakoe Omare
