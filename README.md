# T1D glucose prediction with random forest

Code and results for the article:

> F. Torres-Velazco, P. J. Campos, C. Hurtado-Sánchez, E. Inzunza-González, and J. R. Cárdenas-Valdez,
> "An End-to-End Telemedicine System for Predictive Glucose Analytics and RF Telemetry Monitoring
> in Type 1 Diabetes for Internet-Limited Settings," *Sensors* (MDPI), 2026.

The CGM data are **not included**. They belong to the University of Michigan, and their terms of use do
not permit redistribution. Step 2 explains how to obtain them, and Step 5 rebuilds the exact sessions
used in the article.

## Files

| File | Purpose |
|---|---|
| `build_dataset.py` | Builds `combined_data.xlsx` from the original data file |
| `cross_validation_forecasting.py` | Patient-grouped five-fold cross-validation (Tables 2-5 of the article) |
| `fig10_prediction_segments.py` | Figure 10: real vs. predicted glucose |
| `fig11_confusion_matrix.py` | Figure 11: confusion matrix at 45 min |
| `mdpi_figure_style.py` | Figure style used by the two figure scripts |
| `requirements.txt` | Python packages |
| `*.csv` | Results reported in the article |

## Step 1. Install Python

Install Python 3.14 from <https://www.python.org/downloads/> or Anaconda from <https://www.anaconda.com/download>.
On Windows, select **"Add Python to PATH"** during installation.

## Step 2. Download the code and the data

1. Click **Code → Download ZIP** at the top of this page and extract the ZIP file.
2. Download `data/unprocessed_cgm_data.xlsx` from the repository of Fox et al. (2018),
   <https://github.com/igfox/multi-output-glucose-forecasting>, after reading its terms of use.
3. Copy `unprocessed_cgm_data.xlsx` into the extracted folder, next to the scripts.

## Step 3. Open a terminal in that folder

- **Windows:** open the folder, click the address bar, type `cmd`, and press Enter.
- **macOS / Linux:** open a terminal and use `cd` to go to the folder.

## Step 4. Install the packages

```
python -m pip install -r requirements.txt
```

## Step 5. Build the CGM sessions

```
python build_dataset.py
```

This reads `unprocessed_cgm_data.xlsx` and writes `combined_data.xlsx`:

- One session per patient and visit (13 visits, 41 patients, 488 sessions), with up to 1014 consecutive
  readings each, every 5 min.
- Readings that differ by more than 40 mg/dL from the previous reading are treated as artifacts.
- Gaps of up to 30 min are filled by linear interpolation; longer gaps are left missing.
- The sheet `Interpolated` marks the interpolated readings, and the sheet `Sessions` summarizes each
  session.

The script should print `Patients: 41  Sessions: 488` and `Valid readings: 463085`.

## Step 6. Run the evaluation (Tables 2-5)

```
python cross_validation_forecasting.py
```

The script evaluates persistence, random forest, and XGBoost at 15, 30, 45, and 60 min with five-fold
cross-validation grouped by patient and a nested hyperparameter search (random seed 42). It discards
windows with missing values and windows whose last input reading or target is interpolated. The full run
takes about 2 to 3 hours on a 12-thread desktop CPU.

The results are written to a new folder, `cv_results`, with the same files included in this repository:

| File | Content | Article |
|---|---|---|
| `pliegues_tamanos.csv` | Patients and windows per fold | Table 2 |
| `tabla_A_regresion.csv` | RMSE, MAE, MARD (mean ± SD over folds) | Table 3 |
| `tabla_B_clases.csv` | Precision, recall, F1 per class | Table 4 |
| `tabla_C_hipoglucemia.csv` | Hypoglycemia sensitivity, specificity, precision, F1, AUC-PR | Table 5 |
| `pruebas_pareadas.csv` | Wilcoxon and McNemar tests | Section 4 |
| `matrices_confusion.csv` | Confusion matrices | Figure 11 |
| `resumen_media_de.csv`, `metricas_por_pliegue.csv` | All metrics, averaged and per fold | — |
| `hiperparametros_elegidos.csv` | Hyperparameters selected in each fold | Section 3.3 |
| `tiempos.csv` | Training time and latency | Section 3.3 |

For a quick check (about 20 minutes, random forest without the hyperparameter search):

```
python cross_validation_forecasting.py --solo RF-delta
```

## Step 7. Generate Figures 10 and 11

```
python fig10_prediction_segments.py
python fig11_confusion_matrix.py
```

Figure 10 trains the random forest on fold 1 and plots six 24-hour segments of test patients in the
folder `fig10_segments`. Figure 11 reads `cv_results/matrices_confusion.csv` and saves
`fig11_confusion_45min.pdf` and `.png`.

## Running from Spyder

Open each script in Spyder and press **F5**, in the order of Steps 5 to 7. `unprocessed_cgm_data.xlsx`
must be in the same folder as the scripts.
