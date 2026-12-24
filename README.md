# Student Score Prediction

A machine learning project that predicts students' final grades (0–20) and looks at which factors matter most.

## Steps

1. **Data cleaning:** removes duplicates and missing rows, converts yes/no columns to 1/0, and drops 38 students whose final grade is 0. None of them has any recorded absence, so they most likely did not take the exam.
2. **Feature engineering:** average of previous grades, grade trend, parent education and weekly alcohol use.
3. **Model comparison:** a mean baseline, Linear Regression and Random Forest, compared with 5-fold cross-validation.
4. **Factor analysis:** permutation importance on the test set.

## Results

| Features | Selected model | Test MAE | Test R² |
|---|---|---|---|
| With previous grades | Linear Regression | 0.59 | 0.93 |
| Without previous grades | Linear Regression | 2.20 | 0.23 |

Previous grades explain most of the final grade. Without them the prediction is much weaker, and extra school support, going out and past failures have the largest effect. These are associations, not causes: students who are already struggling are more likely to receive school support.

![Feature importance with previous grades](charts/importance_with_grades.png)
![Feature importance without previous grades](charts/importance_without_grades.png)

## Run

```bash
pip install -r requirements.txt
python model.py
```

## Data

395 students from two Portuguese secondary schools (Mathematics course).
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0.
