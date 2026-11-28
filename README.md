# Salary vs Experience — Support Vector Regression

Support Vector Regression that estimates salary from position level, with feature scaling and a plot of the fitted curve.

## Dataset

`data/Position_Salaries.csv` — 10 rows: position title, level (1–10) and salary.

## What the script does

1. Load the data and take `Level` as the feature and `Salary` as the target.
2. Scale both feature and target with `StandardScaler`, which SVR needs to fit well.
3. Fit an RBF-kernel SVR.
4. Plot the original data and the fitted curve (`Truth (SVR).png`), then predict the salary for an intermediate level.

## Run it

```bash
pip install pandas numpy matplotlib scikit-learn
python SVR.py
```

## Stack

Python, pandas, NumPy, scikit-learn, matplotlib
