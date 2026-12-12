# Student Performance Prediction — Project Report

## Abstract
This project demonstrates a supervised machine-learning workflow for estimating student final scores from academic and contextual features. A Streamlit dashboard supports data upload, exploratory analysis, model evaluation, and individual predictions.

## Objectives
- Build a reproducible regression pipeline.
- Compare tree-based ensemble models.
- Visualize feature relationships and model errors.
- Provide a usable dashboard for demonstration.

## Methodology
The target variable is `final_score`. Input columns may be numeric or categorical. Missing numeric values are imputed with the median and missing categorical values with the most frequent category. Numeric inputs are standardized and categorical inputs are one-hot encoded. The dataset is split into training and holdout test subsets using a fixed random seed.

## Algorithms
- Random Forest Regressor: averages many randomized decision trees.
- Extra Trees Regressor: adds further split randomization to reduce variance.
- Histogram Gradient Boosting Regressor: sequentially improves predictions using gradient boosting.

## Evaluation
The dashboard reports:
- MAE: mean absolute error in score points.
- RMSE: square root of mean squared error; larger errors receive more weight.
- R²: proportion of target variance explained by the fitted model.

Do not report a fixed score here: metrics are computed from the currently loaded dataset and selected model.

## Results and discussion
Use the Model Lab tab to record the metrics obtained on your chosen real dataset. Discuss the gap between training and holdout performance if you extend the project to cross-validation. Review feature importance as an association within this fitted model, not proof of causation.

## Conclusion
The project provides a complete demonstration of data preprocessing, model training, evaluation, and deployment. Its next research step is validation on a real, ethically sourced student dataset and careful analysis of fairness and generalization.

## Future scope
- Add cross-validation and hyperparameter tuning.
- Add explainability using SHAP.
- Add fairness checks across relevant groups where lawful, ethical, and supported by consent.
- Track model versions and data drift.
