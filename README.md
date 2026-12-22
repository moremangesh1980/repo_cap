# repo_cap

**GitHub Repository:** https://github.com/moremangesh1980/repo_cap

## Overview
End-to-end ML, NLP, RAG, and Agentic AI capstone project for refund-risk scoring (`Tuned XGBoost`), support ticket triage (`all-MiniLM-L6-v2` + PyTorch MLP), and policy-grounded customer care drafting (`P01`–`P12`) served via FastAPI (`app.py`).

## Repository Layout
```text
repo_cap/
├── app.py                   # FastAPI service (/predict-risk, /triage, /ask)
├── ProjectCapstone.ipynb    # End-to-end capstone notebook
├── requirements.txt         # Pinned Python dependencies
├── README.md                # Project documentation, results, model card & governance
├── data/
│   ├── raw/                 # Synthetic orders, tickets, and policies.md (P01–P12)
│   └── processed/           # Cleaned datasets, customer segments, and policy store
├── docs/                    # Audit, text classification, and RAG evaluation reports
├── models/                  # Trained model artifacts (.pkl, .pt) and model registry
├── notebooks/               # Supporting notebooks
├── prompts/                 # Agent prompt templates
└── src/                     # Modular pipeline scripts (data, features, models, RAG, agent)
```

## Reproduction Commands

Run the following commands in order from the repository root (`repo_cap/`):

```bash
# 1. Clone the repository and install pinned dependencies
git clone https://github.com
cd repo_cap
pip install -r requirements.txt

# 2. Generate synthetic datasets (orders, customers, tickets)
python src/generate_data.py

# 3. Run data cleaning, schema validation, and audit report
python src/data.py

# 4. Run feature engineering, customer segmentation, and refund-risk modeling (Part B)
python src/features.py
python src/train.py

# 5. Train ticket classifier (Part C) and build RAG policy index (Part D)
python src/train_text.py
python src/rag.py

# 6. Start the FastAPI server (Parts E & F)
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## Results summary

| Component | Report source | Metric | Value |
| --- | --- | --- | --- |
| Part B champion (`Tuned XGBoost`, `models/model_v2.pkl` / `models/champion_model.pkl`) | Part B tuning report | 5-Fold CV ROC AUC | `0.7735` |
| Part B champion (`Tuned XGBoost`, default threshold `0.5`) | Part B tuning report | Test ROC AUC | `0.7945` |
| Part B champion (`Tuned XGBoost`, default threshold `0.5`) | Part B tuning report | Test Precision / Recall / F1 | `1.0000` / `0.1765` / `0.3000` |
| Part B champion (`Tuned XGBoost`, cost-optimal `RISK_THRESHOLD = 0.2`) | Part B threshold & cost table | Test Precision / Recall / F1 (Total Cost) | `0.4043` / `0.4471` / `0.4246` (`INR 6,480`) |
| Part C Classifier 1 (`TF-IDF + Logistic Regression`) | `docs/text_report.md` | Macro-F1 | `0.9500` |
| Part C Classifier 2 (`all-MiniLM-L6-v2` + PyTorch MLP, `models/ticket_mlp_v1.pt`, champion) | `docs/text_report.md` | Macro-F1 | `0.9833` |
| Part D RAG retriever (section semantic, `all-MiniLM-L6-v2`, `12` chunks) | `docs/rag_report.md` | Hit@1 / Hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` |
| Part D RAG retriever (fixed-size semantic, `200` chars, `15` chunks) | `docs/rag_report.md` | Hit@1 / Hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` |
| Part D RAG retriever (keyword baseline, section) | `docs/rag_report.md` | Hit@1 / Hit@3 | `5/12 (41.7%)` / `8/12 (66.7%)` |

## Model card

- **Intended use**: Score individual or batch orders for refund risk (`POST /predict-risk`, `predict_one`, and `predict_batch` at `RISK_THRESHOLD = 0.2`), classify support tickets into six queues (`app_or_account`, `food_quality`, `late_delivery`, `payment_failure`, `refund_status`, `wrong_or_missing_item`) via `POST /triage` and `classify_ticket` (`models/ticket_mlp_v1.pt`), and draft policy-grounded support replies citing sections `P01`–`P12` (`POST /ask`, `run_agent`, `MIN_SCORE = 0.30`). Intended strictly as decision support for care agents and operations teams, never for fully automated refund denials or account restrictions.
- **Data**: **Synthetic data** comprising `4,000` orders across `1,048` customers (stratified 80/20 split into `3,200` train orders with `342` refunds [`10.688%`] and `800` test orders with `85` refunds [`10.625%`]), K-Means customer segments (`K = 3`, silhouette `0.4533`, inertia `1452.06` in `data/processed/customer_segments.csv`: Segment `0` New & Occasional Users [`383` customers, `0.943` orders/90d, `INR 344.259` mean AOV, `74.491` tenure days, `0.111` refund rate], Segment `1` Steady Regulars [`372` customers, `3.503` orders/90d, `INR 301.174` mean AOV, `714.067` tenure days, `0.101` refund rate], and Segment `2` High-Value / Premium Diners [`293` customers, `1.174` orders/90d, `INR 760.823` mean AOV, `533.823` tenure days, `0.120` refund rate]), `900` balanced synthetic support tickets (`150` per category; stratified 80/20 split into `720` train and `180` test tickets), and the `12`-section policy handbook (`P01`–`P12` in `data/raw/policies.md`, stored in `data/processed/policy_store.txt`).
- **Metrics**: Part B champion `Tuned XGBoost` (`{'subsample': 0.7, 'n_estimators': 200, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.01, 'colsample_bytree': 1.0}`) achieved `0.7735` 5-fold stratified CV ROC AUC and `0.7945` test ROC AUC, minimizing test cost at `RISK_THRESHOLD = 0.2` (`INR 6,480` at `FP = INR 15`, `FN = INR 120`: `TN=659, FP=56, FN=47, TP=38`, precision `0.4043`, recall `0.4471`, F1 `0.4246`). Part C champion `all-MiniLM-L6-v2` + PyTorch MLP (`Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`) achieved `0.9833` macro-F1 (`3` errors on `180` test tickets, vs. `0.9500` macro-F1 and `9` errors for `TF-IDF + Logistic Regression`). Part D section semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2`, `(12, 384)`) achieved `10/12 (83.3%)` `hit@1` and `11/12 (91.7%)` `hit@3` (vs. `5/12` and `8/12` for keyword search), refusing `3/3 (100.0%)` out-of-scope queries and returning the right policy ID on `9/12 (75.0%)` in-scope queries at `MIN_SCORE = 0.30`.
- **Fairness findings from Part B**: Audited on `X_test` (`n = 800`) across `city_tier` at `RISK_THRESHOLD = 0.2` (`Metro`: `n = 634`, `67` positives, base rate `0.1057`, DP `0.1025`, recall `0.4328`, precision `0.4462`; `Tier-2`: `n = 166`, `18` positives, base rate `0.1084`, DP `0.1747`, recall `0.5000`, precision `0.3103`). Absolute gaps are `0.0722` for demographic parity (exceeds `0.05` target), `0.0672` for recall / equalized odds (within `0.08`–`0.10` tolerance), and `0.1358` for precision (exceeds `0.08`–`0.10` tolerance). Because `Tier-2` has only `18` positive test orders, a single flipped positive prediction shifts recall by `1 / 18 ≈ 0.056` (`5.6` percentage points), so all gaps are indicative only.
- **Known limitations**:
  - Trained on synthetic data that cannot capture real carrier outages, festive demand surges, or rare refund abuse patterns.
  - Multi-clause support tickets containing a secondary complaint account for the observed test misclassifications in both Part C classifiers (`3` errors for MiniLM + MLP; `9` errors for TF-IDF + LogReg).
  - At `MIN_SCORE = 0.30`, one valid in-scope query (`Q4` for `P04`, score `0.2763`) is refused, while two conversational queries (`Q1` for `P01`, `0.4460`, and `Q12` for `P12`, `0.3322`) match `P04` and `P03` respectively.
  - Small `Tier-2` positive test sample (`18` orders) makes group fairness gaps noisy; per-tier calibration (`Platt` or isotonic) and validation thresholds are recommended before production use.
  - `SESSION_MEMORIES` in `app.py` stores one `Memory` instance per `session_id` in process RAM, resetting on restart and requiring `--workers 1`.
- **Human-oversight rule**: Any order flagged `high_refund_risk = 1` (`refund_probability >= 0.2`) involving a refund denial, cancellation fee, or account restriction—and any `/triage` prediction with confidence below `0.75`, multi-complaint wording, or `/ask` response returning `No policy found for this question.`—must be reviewed by a human care agent before acting. Automated actions are restricted to proactive order-status checks and policy-cited reply drafts.

## Monitoring and retraining

| Signal | How it is tracked | Concrete retraining trigger |
| --- | --- | --- |
| Observed refund rate (`refund_requested`) | Rolling 7-day actual refund rate vs. mean predicted `risk_probability` (baseline `10.63%`–`10.69%`) | Actual 7-day refund rate shifts by **more than ±3.0 percentage points** from baseline, or `|mean_pred - actual_rate|` exceeds **0.04** for 2 consecutive weeks |
| Delivery delay distribution (`delay_min`, `delay_ratio`) | Weekly quantiles (`p50`, `p90`) and Population Stability Index (PSI) against training data | Delay **PSI > 0.20** or `p90` `delay_min` increases by **≥ 2 minutes** (or `p90` delay ratio rises by **≥ 0.15**) relative to the training snapshot |
| Ticket category mix (`classify_ticket` predictions) | Daily share across the 6 balanced categories (`16.67%` baseline each) and share below `0.70` confidence | Any category's weekly share shifts by **≥ 10 percentage points** from `16.67%`, or **> 15%** of tickets score below `0.70` confidence over 7 days |
| RAG refusal rate & top-1 cosine score (`MIN_SCORE = 0.30`) | Weekly share of in-scope queries refused (`score < 0.30`, baseline `1/12 = 8.3%`) and median top-1 score | Refusal rate on care tickets exceeds **15%** or median top-1 cosine score drops below **0.35** (triggering policy re-embedding or threshold re-tuning) |
| `city_tier` fairness & calibration gaps | Monthly audit slice comparing `Metro` vs. `Tier-2` DP, recall, and precision at `RISK_THRESHOLD = 0.2` | Recall (equalized-odds) gap exceeds **0.10** or precision gap remains above **0.12** with at least `50` positive orders per tier |

## Versioning

- **Tracked in Git**: Source code (`app.py`, `src/*.py`), dependency manifests (`requirements.txt`), configuration constants (`RISK_THRESHOLD = 0.2`, `MIN_SCORE = 0.30`), tests, documentation (`README.md`, `docs/*.md`, `models/model_registry.md`), and the static `P01`–`P12` policy handbook (`data/raw/policies.md`).
- **Tracked in DVC (data-and-model version control)**: Raw and processed datasets (`data/raw/orders.csv`, `data/raw/tickets.csv`, `data/processed/*`, including `orders_model.csv`, `customer_segments.csv`, `policy_store.txt`, and batch prediction CSVs), fitted model binaries (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/champion_model.pkl`, `models/segmenter.pkl`, `models/ticket_mlp_v1.pt`), and cached embeddings—storing only lightweight `.dvc` pointer files and `dvc.lock` hashes in Git.
- **Why code alone cannot reproduce a trained model**: Learned tree splits, leaf weights, PyTorch MLP weights, K-Means centroids, TF-IDF vocabularies, feature scalers, and cost-optimal threshold selection (`0.2`) all depend on the exact training rows, text tokens, label distributions, and row ordering in the data snapshot. Re-running identical Python code on updated or regenerated data alters the fitted parameters and metrics, so exact reproduction requires pinning both the Git commit hash and the DVC data hash.

## Responsible AI checklist

| # | Item | Status | Evidence or reason |
| --- | --- | --- | --- |
| 1 | Data representativeness | not met | Orders (`4,000`), customers (`1,048`), and tickets (`900`) are synthetically generated rather than sampled from live production traffic across all seasons and regions. |
| 2 | Missing data and outliers handled | met | Cleaned order schema and missing/outlier audits documented in `src/data.py` and `docs/data_audit.md`, with unseen `customer_id` fallback to modal segment in `src/predict.py`. |
| 3 | Bias evaluated on all groups | not met | Fairness was audited across `city_tier` (`Metro` vs. `Tier-2`) at `RISK_THRESHOLD = 0.2` in the Part B report, but other attributes (such as `payment_mode`, `segment`, and `distance_band`) have not been audited yet. |
| 4 | Stability under cross-validation | met | Evaluated with 5-fold stratified CV in Part B (Logistic Regression: 0.7564 ± 0.0234, Random Forest: 0.7419 ± 0.0125, XGBoost: 0.7465 ± 0.0163; tuned CV ROC AUC 0.7634, 0.7643, and 0.7735 for champion Tuned XGBoost). |
| 5 | Explainability | met | Part B logs L1/L2 sparsity (39 / 52 zeroed under L1 at C = 0.1) plus impurity and test permutation ROC-AUC importance; docs/text_report.md preserves readable lemmas and inspects misclassified tickets; docs/rag_report.md preserves [P01]–[P12] policy IDs and POST /ask returns a step-by-step trace. |
| 6 | Privacy | met | All datasets are synthetic with no real customer PII, and app.py isolates chat state per session_id inside SESSION_MEMORIES. |
| 7 | Human oversight for high-risk decisions | met | Defined in README.md (Model card -> Human-oversight rule), requiring human review before denying refunds or restricting accounts on flagged orders (refund_probability >= 0.2), low-confidence tickets, or out-of-scope refusals. |