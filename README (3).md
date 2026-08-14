# Concrete Compressive Strength Prediction

Predicting the compressive strength (MPa) of concrete from its mixture composition and age, using regression models trained on the UCI Concrete Compressive Strength dataset. The tuned model reaches **R² = 0.942** on a held-out test set.

## Overview

Concrete strength depends on eight quantities: the amounts of cement, blast furnace slag, fly ash, water, and superplasticizer in the mix, the amounts of coarse and fine aggregate, and the age of the concrete when tested (in days). This project builds a machine learning pipeline that predicts strength from these inputs, compares several regression models, tunes the best one, and evaluates it against a held-out test set.

Two notebooks are included:

| Notebook | Environment |
|---|---|
| `concrete_strength_prediction.ipynb` | Local / VS Code / Jupyter |
| `concrete_strength_prediction_colab.ipynb` | Google Colab (uses the file-upload widget) |

Both contain the same analysis and produce the same results — they only differ in how the dataset is loaded.

## Dataset

[UCI Machine Learning Repository — Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)

- 1,030 samples, 8 input features, 1 target (`strength`, in MPa)
- No missing values; 25 duplicate rows found and removed, leaving 1,005 unique samples
- Not included in this repo — download `Concrete_Data.xls` from the link above and place it in the project folder before running

| Feature | Description | Unit | Correlation with strength |
|---|---|---|---|
| Cement | Cement content | kg/m³ | +0.49 |
| Superplasticizer | Superplasticizer content | kg/m³ | +0.34 |
| Age | Age of the concrete at testing | days | +0.34 |
| Water | Water content | kg/m³ | −0.27 |
| Fine Aggregate | Fine aggregate content | kg/m³ | −0.19 |
| Coarse Aggregate | Coarse aggregate content | kg/m³ | −0.14 |
| Blast Furnace Slag | Slag content | kg/m³ | +0.10 |
| Fly Ash | Fly ash content | kg/m³ | −0.08 |
| **Strength** (target) | Compressive strength | MPa | — |

## Approach

1. **EDA** — checked for missing values (none found) and duplicate rows (25 found and removed), examined feature distributions and correlation with the target
2. **Feature engineering**
   - `water_cement_ratio` — a well-known driver of concrete strength
   - `age_log` — captures the diminishing-returns curing curve over time
3. **Model comparison** — Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting, compared with 5-fold cross-validation on the training set
4. **Hyperparameter tuning** — `RandomizedSearchCV` on Gradient Boosting, the strongest model from step 3
5. **Evaluation** — MAE, RMSE, R² on a held-out test set, plus residual and actual-vs-predicted plots
6. **Interpretation** — feature importance chart
7. **Deployment prep** — trained pipeline saved with `joblib`, and a `predict_strength()` helper for scoring new mixtures

## Results

**Model comparison (5-fold CV R² on training data):**

| Model | R² |
|---|---|
| Linear Regression | 0.816 ± 0.016 |
| Ridge | 0.816 ± 0.016 |
| Lasso | 0.816 ± 0.016 |
| Random Forest | 0.895 ± 0.015 |
| **Gradient Boosting** | **0.897 ± 0.013** |

Gradient Boosting was selected and tuned with `RandomizedSearchCV`, reaching a CV R² of **0.924** with `n_estimators=400`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.85`, `min_samples_leaf=8`.

**Final performance on the held-out test set (201 samples):**

| Metric | Value |
|---|---|
| R² | 0.942 |
| MAE | 2.610 MPa |
| RMSE | 4.169 MPa |

**Top features by importance:** `water_cement_ratio` (0.36) and `age_log` (0.26) dominate, together accounting for over 60% of the tuned model's decisions — confirming that the two engineered features capture most of what drives concrete strength.

**Example prediction** — for a mix of 350 kg/m³ cement, 175 kg/m³ water, 5 kg/m³ superplasticizer, 1000 kg/m³ coarse aggregate, 750 kg/m³ fine aggregate, 0 kg/m³ slag/fly ash, tested at 28 days: predicted strength **42.94 MPa**.

## Project structure

```
.
├── concrete_strength_prediction.ipynb         # local/VS Code version
├── concrete_strength_prediction_colab.ipynb   # Google Colab version
├── requirements.txt
└── README.md
```

Running the notebook also produces `concrete_strength_model.joblib` (the trained pipeline) — not tracked in this repo since it's a build artifact.

## Getting started

### Option A — Local / VS Code

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

1. Download `Concrete_Data.xls` from the [UCI dataset page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) and place it in the project folder.
2. Open `concrete_strength_prediction.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and run all cells.

### Option B — Google Colab

1. Open `concrete_strength_prediction_colab.ipynb` in Colab.
2. Run the "Load the data" cell and upload `Concrete_Data.xls` when prompted.
3. Run the remaining cells.

## Tech stack

- Python 3
- pandas, NumPy
- scikit-learn
- matplotlib, seaborn
- joblib

## Predicting on a new mixture

After running the notebook, use the included helper:

```python
predict_strength(
    cement=350, slag=0, fly_ash=0, water=175, superplasticizer=5,
    coarse_agg=1000, fine_agg=750, age=28,
)
# -> 42.94 MPa
```

## License

Add a license of your choice (e.g. MIT) if you intend for others to reuse this code.

## Acknowledgments

Dataset: I-Cheng Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," *Cement and Concrete Research*, 1998 — via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
