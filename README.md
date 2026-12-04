# FinVantage SME Credit Default Risk — ML Submission

**Validation Score (5-Fold StratifiedKFold OOF):**
- **OOF Macro F1:** `0.83012` (at probability threshold `0.4040`)
- **OOF ROC-AUC:** `0.92678`

**Final Pipeline Summary:**
- **Dataset:** 8,000 training records, 2,000 test records.
- **Feature Engineering & Preprocessing:** 7 domain SME financial ratios, V2 liquidity/installment ratios, missingness indicator flags (`*_isna`), and fold-safe smoothed target encoding.
- **Final Ensemble:** Multi-seed (`42`, `100`, `2026`) weighted blend of `0.02 LightGBM + 0.33 XGBoost + 0.55 CatBoost + 0.10 LogisticRegression`.
- **Test Predictions (`submission.csv`):** 2,000 rows (`id`, `default_risk`), 0 missing values, predicted default rate `0.1235` (1,753 class `0`, 247 class `1`).

**Submission Deliverables:**
- `starter_notebook.ipynb` — Reproducible end-to-end training, validation, and inference notebook.
- `submission.csv` — Final verified test predictions (`2,000` rows, `id`, `default_risk`).
- `technical_report.pdf` — Technical methodology, validation progression, and results report.
- `ai_usage_disclosure.pdf` — Mandatory AI assistance, pretrained model/data, and compute disclosures.