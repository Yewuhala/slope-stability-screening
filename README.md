![Cover](docs/cover.png)

# Interpretable Machine Learning for Slope Stability Prediction and Safety Assessment in Mining and Geotechnical Engineering

**Yewuhalashet Fissha and Shahab Hosseini**

Code, results and graphical interface of the study.

[Quick start](#quick-start) · [Main result](#main-result) · [Contents](#contents) · [Limits](#limits) · [Citation](#citation)

## Quick start
Tested with Python 3.13.
```
pip install -r requirements.txt
streamlit run gui/app.py
```
The app opens in your browser. On Windows you can also double-click `gui/Start_app_Windows.bat`.

![Graphical interface](figures/png_900dpi/Fig17_screening_tool.png)

## Main result
Six models (logistic regression, SVM, random forest, Extra Trees, XGBoost, CatBoost) were compared on 133 cleaned case histories. The mean accuracy of the five nonlinear models falls from about 0.88 with random folds to 0.72 when related slopes are kept together. No model was significantly better than the others. The interface uses Extra Trees.

## Contents
| Item | Description |
|---|---|
| `Slope_Stability_Analysis_and_GUI.ipynb` | Everything in one notebook: data audit, models, validation, statistics, SHAP, figures and the interface |
| `gui/` | The interface, written by Section 17 of the notebook |
| `Slope_stability_data.xlsx` | 148 raw records (1 = stable, 0 = failed) |
| `submitted_params.json`, `best_model.json` | Earlier hyperparameters; retained model |
| `cache/` | Saved folds and predictions of the nested cross-validation |
| `results/`, `figures/` | Tables and figures |

## Full analysis
Open `Slope_Stability_Analysis_and_GUI.ipynb` and run all cells. This takes about 10 minutes with the saved `cache/`, or a few hours if you delete the files in that folder.

## Limits
The interface is a screening aid and does not replace stability analysis. Results for unit weights of 24.5 kN/m³ or more are not supported. Open `slope_model.joblib` only from a source you trust.

## Data source
Qi, C., Tang, X. (2018). Slope stability prediction using integrated metaheuristic and machine learning approaches: a comparative study. *Computers & Industrial Engineering*, 118, 112–122.

## Citation
Fissha, Y., Hosseini, S. *Interpretable Machine Learning for Slope Stability Prediction and Safety Assessment in Mining and Geotechnical Engineering*. Manuscript in revision.
