Diabetes Readmission Decision-Support System

An LLM-based decision-support prototype that turns 30-day hospital readmission risk for diabetic patients into evidence-grounded care recommendations and staffing-aware follow-up plans for physician review.


Team project for AAI-501 (Introduction to AI), University of San Diego, Fall 2026 
Authors: Tara Rajagopalan & Kyle Abaya. 
Forked from kyleabaya/FinalProject501. Educational prototype only. Not for clinical use.


Research Question

Can an LLM-based decision-support system translate hospital readmission risk into evidence-grounded, operationally feasible interventions that physicians can evaluate and act on?

Diabetic patients face higher readmission risk, and hospitals must allocate limited staff time across many patients. This project is a proof of concept for supporting those decisions.


Patient record ──► XGBoost risk model ──► calibrated risk score + relative risk tier
                                                   │
                         ┌─────────────────────────┴─────────────────────────┐
                         ▼                                                   ▼
              Agent 1: Gemini recommendation agent             Agent 2: follow-up allocation
              - flags missing patient data                     - LLM proposes follow-up type
              - labels modifiable risk factors                 - PuLP integer program allocates
              - recommends evidence-based interventions          follow-ups under a staff-hour budget
              - returns structured JSON for physician review
1) XGBoost risk model. Predicts each patient's relative 30-day readmission risk. Scores are Platt-calibrated and converted to percentile-based tiers: Low (≤40th), Moderate (40th–80th), High (≥80th).

2) Agent 1, recommendation agent (Gemini 3.5 Flash Lite). Reads 22 patient features plus the risk tier. It is grounded with two reference tables:
a variable classification table that labels features as modifiable or not, so labels stay consistent across patients
an evidence table of five interventions (E1–E5) drawn from Rubin & Shah (2021), so the agent only recommends evidence-backed options
* Demographics and payer information are excluded from the agent's reasoning. The agent returns structured JSON.

3) Agent 2, follow-up allocation. Plans at most one follow-up per patient (phone call, pharmacist review, or home visit) under a fixed staff-hour budget.
A binary integer program in PuLP maximizes total expected risk reduction, compared against a rank-by-risk baseline and an LLM-chosen plan. The risk reductions are simulated assumptions, because the dataset has no intervention outcomes.





Data

Source: Diabetes 130-US Hospitals for Years 1999–2008 (Strack et al., 2014), UCI Machine Learning Repository.

Preparation:

* Started with 101,766 encounters and 50 columns. Treated ? as missing.
* Removed 2,423 expired and hospice discharges, since those patients cannot be readmitted.
* Kept each patient's first encounter only, leaving 69,987 patients. This prevents the same patient from appearing in both train and test sets (leakage).
* Built a binary target readmit_30 (readmitted within 30 days). The positive rate is 8.98%, so the classes are imbalanced.
* Dropped weight, which was 97% missing. Grouped ICD-9 diagnosis codes into clinical categories using CMS guidelines, and bucketed admission, discharge, and specialty IDs.
* Created hidden missing-data flags (A1C, glucose, discharge, specialty) to use as ground truth when evaluating Agent 1.
* Used a stratified 80/20 split (random_state=42) with 55,989 train and 13,998 test patients. Two aligned versions of the data: readable text for Agent 1 (X_train.csv, X_test.csv) and 118 numeric features for XGBoost (X_train_model.csv, X_test_model.csv).




Repository Structure

├── data/                                    # raw + cleaned datasets (X_train.csv, X_test.csv, X_train_model.csv, X_test_model.csv)
├── figures/                                 # EDA and evaluation charts
├── baseline_notebook/                       # Kaggle XGBoost baseline comparison
├── Agent 1 Evaluation Tables/               # Agent 1 evaluation outputs
│
├── EDA.ipynb                                # exploratory data analysis
├── EDA_Kyle.ipynb                           # additional EDA + initial XGBoost baseline
├── build_cleanedDataset.py.ipynb            # cleaning (Part A) + feature grouping and missing flags (Part B)
├── encode_for_model.ipynb                   # numeric encoding for XGBoost (118 features)
├── TrainAndTestSetBuilding.ipynb            # stratified 80/20 split, matched across readable + model datasets
├── train_xgboost.ipynb                      # XGBoost + comparison models, threshold, Platt calibration
├── Agent1.ipynb                             # Gemini recommendation agent + evaluation
├── NumRecommendationsCheck.ipynb            # checks recommendation counts per patient
├── Agent2.ipynb                             # LLM + PuLP follow-up allocation under staff budgets
│
├── Agent_1_VariableClassification_Table.xlsx  # modifiable vs. non-modifiable reference table
├── EvidenceBasedTableAgent1.xlsx            # evidence table of interventions E1–E5
├── fairness_eda_raw.csv                     # EDA output: readmission rates by group
├── missing_table.csv                        # EDA output: missing-value summary
└── readmission_by_modifiable_factor.csv     # EDA output: readmission by modifiable factor



How to Run

1) Clone the repo and install dependencies:
pip install pandas numpy scikit-learn xgboost pulp google-genai

2) Download the dataset from the UCI link above and place it in data/.

3) Set your Gemini API key:
export GEMINI_API_KEY="your-key-here"

4) Run the notebooks in this order:
  1. build_cleanedDataset.py.ipynb: clean the data and create the missing-data flags
  2. encode_for_model.ipynb: build the numeric dataset for XGBoost
  3. TrainAndTestSetBuilding.ipynb: create the matched, stratified train/test splits
  4. train_xgboost.ipynb: train the risk model and save calibrated risk scores
  5. Agent1.ipynb: generate and evaluate recommendations
  6. NumRecommendationsCheck.ipynb: check recommendation counts
  7. Agent2.ipynb: allocate follow-ups under staffing budgets

EDA.ipynb, EDA_Kyle.ipynb, and baseline_notebook/ are exploratory and optional.

References
  Strack, B., et al. (2014). Impact of HbA1c measurement on hospital readmission rates. BioMed Research International.
  Rubin, D. J., & Shah, A. A. (2021). Predicting and preventing acute care re-utilization by patients with diabetes. Current Diabetes Reports.
  Centers for Medicare & Medicaid Services. Hospital Readmissions Reduction Program.
