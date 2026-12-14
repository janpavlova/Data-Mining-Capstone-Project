# Telco Customer Churn — Data Mining Capstone (SGH)

Predicting customer churn for a telecom operator and turning the best model into an actionable customer scoring tool. Group capstone project for the Data Mining course at SGH Warsaw School of Economics.

**Stack:** Python · pandas · scikit-learn · XGBoost · LightGBM · TensorFlow/Keras · matplotlib/seaborn

## Approach

- Telco churn dataset (40 features after encoding, ~26.5% churn rate) split into train / validation / test sets (4225 / 1409 / 1409).
- Models compared: logistic regression, decision tree, random forest, XGBoost, LightGBM and feed-forward neural networks.
- Hyperparameter tuning with stratified cross-validation (`GridSearchCV`), class imbalance handled with class weights / `scale_pos_weight`.
- Decision threshold optimised with Youden's J statistic on the ROC curve, which matters more than accuracy when the goal is to catch churners.
- Final model used to score individual customers, assign a risk tier (low / elevated / high) and recommend a retention action.

## Results (validation set)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Decision tree (tuned) | 0.727 | 0.491 | 0.797 | 0.608 | 0.825 |
| Random forest (tuned) | 0.748 | 0.517 | 0.781 | 0.622 | 0.838 |
| XGBoost (tuned) | 0.746 | 0.514 | 0.778 | 0.619 | 0.839 |
| LightGBM (tuned threshold) | 0.750 | 0.520 | 0.757 | 0.617 | 0.826 |

**Logistic regression** was chosen for scoring because it is interpretable and performs on par with the ensembles: on the held-out **test set** it reaches **ROC AUC 0.843** and **recall 0.808** at the Youden threshold (0.24).

The strongest churn drivers across models were a month-to-month contract, fiber-optic internet, short tenure, and the absence of tech support / online security.

## Repository contents

| Notebook | Description |
|---|---|
| [`DM_regresja.ipynb`](DM_regresja.ipynb) | Logistic regression, AIC/BIC analysis, threshold optimisation, top-5 churn drivers by odds ratio |
| [`DM_drzewa.ipynb`](DM_drzewa.ipynb) | Decision tree, random forest and XGBoost: baseline vs tuned, feature importance, ROC comparison |
| [`DM_niest_lightgbm.ipynb`](DM_niest_lightgbm.ipynb) | LightGBM with Youden threshold optimisation and split-based feature usage |
| [`DM_siecineuronowe.ipynb`](DM_siecineuronowe.ipynb) | Neural networks: architecture comparison, early stopping, loss/accuracy curves |
| [`DM_scoring.ipynb`](DM_scoring.ipynb) | Customer scoring function, risk tiers and recommended retention actions |
| `Pawłowski_Słówko_Danis_Świderski.pdf` | Full project report (in Polish) |

Notebooks and the report are in Polish.

## Running

```bash
pip install -r requirements.txt
jupyter lab
```

The notebooks expect `telco_train.csv`, `telco_val.csv` and `telco_test.csv` (not included in the repository). Some notebooks still contain absolute paths to these files, so adjust them to point to your local copy.

## Authors

Pawłowski, Słówko, Danis, Świderski — SGH Warsaw School of Economics.

<details>
<summary>Opis notatników (PL)</summary>



Krótki opis każdego z notatników Jupyter znajdujących się w tym repozytorium.

### 1. `DM_drzewa.ipynb`
Kod zawiera implementację **Drzew decyzyjnych** (Decision Trees). Przeprowadzono w nim uczenie modelu bazowego, strojenie hiperparametrów za pomocą walidacji krzyżowej (GridSearchCV), ocenę wyników na zbiorze walidacyjnym (Accuracy, AUC, F1) oraz analizę ważności cech.

### 2. `DM_niest_lightgbm.ipynb`
Kod demonstruje wykorzystanie algorytmu **LightGBM**. Zawiera uczenie modelu, optymalizację punktu odcięcia (wyznaczanie wskaźnika Youdena na podstawie krzywej ROC), ewaluację modelu strojonego oraz podsumowanie zmiennych najczęściej używanych do rozszczepień.

### 3. `DM_regresja.ipynb`
Kod skupia się na **Regresji logistycznej**. Obejmuje trenowanie modelu, analizę kryteriów informacyjnych AIC i BIC, optymalizację progu odcięcia oraz identyfikację 5 cech o najsilniejszym wpływie na Churn (na podstawie ilorazu szans).

### 4. `DM_scoring.ipynb`
Kod ten jest poświęcony **scoringowi klientów** przy użyciu opracowanego modelu. Definiuje funkcję scoringową, pozwala na dekodowanie profili klientów i automatycznie przydziela im poziomy ryzyka (Niskie, Podwyższone, Wysokie) wraz z rekomendowanymi biznesowymi akcjami retencyjnymi.

### 5. `DM_siecineuronowe.ipynb`
Kod zawiera implementację **Sieci neuronowych**. Przedstawiono w nim budowę, uczenie oraz ewaluację dwóch różnych architektur sztucznych sieci neuronowych, z uwzględnieniem śledzenia wartości straty i dokładności (loss & accuracy) w kolejnych epokach oraz wyznaczania miar F1-Score i ROC AUC.

</details>
