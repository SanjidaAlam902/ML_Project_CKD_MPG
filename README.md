# Machine Learning Assignment: CKD Classification and Auto MPG Regression

Course assignment (CSE425, Artificial Intelligence, Independent University, Bangladesh) covering two supervised learning tasks with scikit-learn:

| Part | Task | Data set | Models compared |
|---|---|---|---|
| **A** | Classify chronic kidney disease (CKD vs. non-CKD) | CKD patient records (400 rows, 24 predictors) | Random Forest, Decision Tree, Logistic Regression |
| **B** | Predict vehicle fuel economy (mpg) | UCI Auto MPG (398 rows, 7 predictors) | Linear Regression (OLS), MLP Regressor |

Author: Sanjida Alam

---

## Repository contents

| File | Description |
|---|---|
| `2420902_425_Assignment.ipynb` | The complete, executed notebook (Parts A and B, with outputs and figures) |
| `kidney_disease.csv` | CKD data, reconstructed from the PDF supplied with the assignment |
| `auto-mpg.data` | UCI Auto MPG data (whitespace-delimited; car name in quotes) |
| `2420902_425_Assignment.pdf` | Short report with the cover page |
| `README.md` | This file |

---

## How to run

### Locally (VS Code or Jupyter)
1. Keep `2420902_425_Assignment.ipynb`, `kidney_disease.csv` and `auto-mpg.data` **in the same folder**.
2. Install the requirements:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
   (scikit-learn 1.2 or newer is required.)
3. Open the notebook and choose **Run All**.

### Google Colab
1. Upload the notebook to Colab.
2. Upload `kidney_disease.csv` and `auto-mpg.data` (left sidebar, Files, Upload).
3. Choose **Runtime, Run all**.

The two grid searches take a few minutes. Uploaded Colab files are deleted when the runtime resets, so upload them again for a new session.

The reported results were produced with pandas 3.0.6, numpy 2.5.4 and scikit-learn 1.9.1. Other library versions can change the last decimals of the MLP and Random Forest figures.

---

## Method

All random operations use `random_state = 42`.

**Leakage control.** The data are split into 75% training / 25% test data before any fitting (stratified in Part A, shuffled in Part B). Mean imputation, standardisation and one-hot encoding sit inside scikit-learn `Pipeline` / `ColumnTransformer` objects, so they are fitted on training data only (and on the training part of each fold during cross-validation).

**Protocol.** One 10-fold splitter per part is shared by all baselines and by tuning. The baseline with the best mean validation score is tuned with `GridSearchCV` on the same folds, refitted on the full training set, and compared with its untuned version on the test set, which is used once.

### Part A: CKD classification
- Positive class: CKD = 1. Key metric: **recall** = TP / (TP + FN), because a missed patient is the costly error.
- Blanks and `?` are converted to NaN, text columns are cleaned, and the 14 numerical predictors are parsed.
- As the assignment requires, rows with a missing target or a missing categorical predictor are dropped: **167 of 400 rows removed (152 CKD, 15 non-CKD), leaving 233 rows (98 CKD, 135 non-CKD)**.
- Outliers: clinically real extremes are kept; three physiologically impossible training values (potassium 39 and 47 mEq/L, blood urea 1.5 mg/dL) are set to NaN using fixed medical limits and then mean-imputed.
- Baselines: `RandomForestClassifier(n_estimators=100)`, `DecisionTreeClassifier(max_depth=2)`, `LogisticRegression(max_iter=1500)`.

### Part B: Auto MPG regression
- Predictors: cylinders, displacement, horsepower, weight, acceleration, model_year, origin (`car_name` is excluded).
- `?` in horsepower (6 rows) is converted to NaN and mean-imputed from the training data; `origin` is one-hot encoded; numerical predictors are standardised.
- No rows have a missing `mpg`. Flagged outliers are real vehicles (large V8s, performance cars, small low-power cars) and are kept.
- Baselines: ordinary least squares and `MLPRegressor(hidden_layer_sizes=(32,), max_iter=1500, random_state=42)`.

---

## Results

### Part A (59 test records, 25 CKD)

| Model | Mean CV recall | SD | Test TP / FN / FP / TN | Test recall |
|---|---|---|---|---|
| Random Forest (baseline) | 0.9732 | 0.0537 | 25 / 0 / 0 / 34 | 1.0000 |
| Decision Tree (baseline) | 0.9339 | 0.0868 | 25 / 0 / 0 / 34 | 1.0000 |
| Logistic Regression (baseline) | 0.9571 | 0.1286 | 25 / 0 / 0 / 34 | 1.0000 |
| Random Forest (tuned: 400 trees) | 0.9857 | 0.0429 | 25 / 0 / 0 / 34 | 1.0000 |

Random Forest had the best cross-validated recall and was tuned. Tuning improved validation recall but did not change the (already perfect) test result. With only 25 CKD test cases, the 95% upper bound on the true miss rate is still about 12% (rule of three), so the perfect test score is limited evidence.

### Part B (100 test rows)

| Model | CV RMSE (mpg) | CV R² | Test RMSE (mpg) | Test R² |
|---|---|---|---|---|
| Linear Regression (OLS) | 3.4976 ± 0.4772 | 0.7900 ± 0.0440 | 2.9859 | 0.8430 |
| MLP Regressor (baseline) | 2.9860 ± 0.3427 | 0.8431 ± 0.0454 | 2.5133 | 0.8888 |
| MLP Regressor (tuned) | 2.7782 ± 0.5088 | n/a | **2.4770** | **0.8920** |

The MLP clearly outperformed OLS. The tuned MLP (one hidden layer of 64 units, ReLU, `alpha = 1e-4`, `learning_rate_init = 0.01`) improved the test RMSE by only 0.036 mpg, which is small compared with the fold-to-fold spread, so tuning gave a marginal gain.

---

## Limitations
- Both test sets are small (59 and 100 rows) and each result rests on a single train/test split.
- The grid searches are compact and use the same folds for selection and comparison (no nested cross-validation).
- The row-removal rule required for Part A discards 42% of the records and changes the class balance (CKD becomes the minority class).
- The Auto MPG data describe 1970 to 1982 vehicles and should not be applied to modern cars.

---

## Data sources
- Auto MPG: Quinlan, J. R. (1993), via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/9/auto+mpg).
- Chronic Kidney Disease: Rubini, L. J., Soundarapandian, P., and Eswaran, P. (2015), [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
- Library: Pedregosa et al. (2011), *Scikit-learn: Machine learning in Python*, JMLR 12, 2825 to 2830.

## Academic note
This repository contains coursework submitted for assessment. It is shared for reference; please do not submit it as your own work.
