# Diabetes Readmission Decision-Support System

An LLM-based decision-support prototype that turns 30-day hospital readmission risk for diabetic patients into evidence-grounded care recommendations and staffing-aware follow-up plans for physician review.

> **Team project** for AAI-501 (Introduction to AI), University of San Diego, Fall 2026
> **Authors:** Tara Rajagopalan & Kyle Abaya. Forked from [kyleabaya/FinalProject501](https://github.com/kyleabaya/FinalProject501).
> **Educational prototype only. Not for clinical use.**

---

## Research Question

Can an LLM-based decision-support system translate hospital readmission risk into evidence-grounded, operationally feasible interventions that physicians can evaluate and act on?

Diabetic patients face higher readmission risk, and hospitals must allocate limited staff time across many patients. This project is a proof of concept for supporting those decisions.

---

## System Overview

```
Patient record ──► XGBoost risk model ──► calibrated risk score + relative risk tier
                                                   │
                         ┌─────────────────────────┴─────────────────────────┐
                         ▼                                                   ▼
              Agent 1: Gemini recommendation agent             Agent 2: follow-up allocation
              - flags missing patient data                     - LLM proposes follow-up type
              - labels modifiable risk factors                 - PuLP integer program allocates
              - recommends evidence-based interventions          follow-ups under a staff-hour budget
              - returns structured JSON for physician review
```

1. **XGBoost risk model.** Predicts each patient's relative 30-day readmission risk. Scores are Platt-calibrated and converted to percentile-based tiers: Low (≤40th), Moderate (40th–80th), High (≥80th).
2. **Agent 1, recommendation agent (Gemini 3.5 Flash Lite).** Reads 22 patient features plus the risk tier. It is grounded with two reference tables:
   - a **variable classification table** that labels features as modifiable or not, so labels stay consistent across patients
   - an **evidence table** of five interventions (E1–E5) drawn from Rubin & Shah (2021), so the agent only recommends evidence-backed options

   Demographics and payer information are excluded from the agent's reasoning. The agent returns structured JSON.
3. **Agent 2, follow-up allocation.** Plans at most one follow-up per patient (phone call, pharmacist review, or home visit) under a fixed staff-hour budget. A binary integer program in PuLP maximizes total expected risk reduction, compared against a rank-by-risk baseline and an LLM-chosen plan. *The risk reductions are simulated assumptions, because the dataset has no intervention outcomes.*

---

## Data

**Source:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (Strack et al., 2014), UCI Machine Learning Repository.

**Preparation:**
- Started with 101,766 encounters and 50 columns. Treated `?` as missing.
- Removed 2,423 expired and hospice discharges, since those patients cannot be readmitted.
- Kept each patient's **first encounter only**, leaving **69,987 patients**. This prevents the same patient from appearing in both train and test sets (leakage).
- Built a binary target `readmit_30` (readmitted within 30 days). The positive rate is 8.98%, so the classes are imbalanced.
- Dropped `weight`, which was 97% missing. Grouped ICD-9 diagnosis codes into clinical categories using CMS guidelines, following the code ranges in Strack et al. (2014). We bucketed admission, discharge, and specialty IDs. 
- Created hidden missing-data flags (A1C, glucose, discharge, specialty) to use as ground truth when evaluating Agent 1.
- Used a **stratified 80/20 split** (`random_state=42`) with 55,989 train and 13,998 test patients. Two aligned versions of the data: readable text for Agent 1 (`X_train.csv`, `X_test.csv`) and 118 numeric features for XGBoost (`X_train_model.csv`, `X_test_model.csv`).

---

## Results

### Risk model (13,998-patient test set)

| Metric | XGBoost | Logistic Regression | Random Forest |
|---|---|---|---|
| Test AUC | 0.649 | 0.644 | 0.653 |
| Recall | 0.385 | 0.442 | 0.489 |
| F1 | 0.247 | 0.226 | 0.230 |

All three models perform similarly (AUC ≈ 0.65), which suggests the data, not the model type, limits performance.

### Agent 1 (90 test patients, 30 per risk tier)

| Check | Result |
|---|---|
| Recall on truly missing fields | 100% (no missed fields) |
| Precision on missing-data flags | Specialty flag precision 0.81 (9 false positives) |
| Valid JSON output | 100% |
| Correct modifiable/non-modifiable labels | 99.5% |
| Patients receiving 1–3 recommendations | 91.1% (8 low-signal patients received none) |

---

## Limitations & Future Work


- **Clinical fit vs. rule compliance.** Automated checks mostly measure whether the agent follows its rules. Manual review found false missing-data flags and recommendations that weren't always clinically appropriate. 

    - [ ] Next step: compare the grounded agent against a simple rules-based system and an ungrounded LLM on the same patients.

- **Connecting the Agents.** Agent 1 and Agent 2 currently run independently. 

    - [ ] Next step: Feeding Agent 1's recommendations into Agent 2's allocation would create one end-to-end decision-support workflow.

- **Fairness.** Model recall varies by age group (about 23% for ages 30–40 vs. 52% for ages 80–90). 

    - [ ] Next step: Future work would test whether risk-based allocation leads to consistent gaps in care, and whether minimum-access rules help.
   
- **Simulated benefits.** Follow-up risk reductions are assumptions, since the dataset has no intervention outcomes, so allocation results are simulations.

- **Calibration.** Platt scaling aligned the mean predicted risk with the base rate. 

    - [ ] Next step: A reliability plot or Brier score would further validate per-patient probabilities.
---

## Repository Structure

```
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
```

## How to Run

1. **Clone the repo and install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn xgboost pulp google-genai python-dotenv openpyxl matplotlib
   ```
2. **Original Dataset Location:** The original dataset can be found from the UCI link above. The original dataset is called 
"diabetic_data.csv" and the code mappings are found in "IDS_mapping.csv". The original dataset and code mapping data file
are located in the /data folder. 

3. **Set your Gemini API key:**
   Create a .env file in the project root containing 'GEMINI_API_KEY=your-key-here'. It's already in .gitignore. 

4. **Run the notebooks in this order:**
   1. `build_cleanedDataset.py.ipynb`: clean the data and create the missing-data flags
   2. `encode_for_model.ipynb`: build the numeric dataset for XGBoost
   3. `TrainAndTestSetBuilding.ipynb`: create the matched, stratified train/test splits
   4. `train_xgboost.ipynb`: train the risk model and save calibrated risk scores
   5. `Agent1.ipynb`: generate and evaluate recommendations. To reproduce the evaluation without calling the API, 
   load data/agent1_final_batch.csv 
   6. `NumRecommendationsCheck.ipynb`: check recommendation counts
   7. `Agent2.ipynb`: allocate follow-ups under staffing budgets

   `EDA.ipynb`, `EDA_Kyle.ipynb`, and `baseline_notebook/` are exploratory and optional.

---

**Status:** Submitted as a course project (Dec 2026), then extended independently to address instructor feedback. See *December 2026 Update* below.

## December 2026 Update

After submission, I extended the project to address instructor feedback:

- **Connected Agent 1 → Agent 2.** Agent 1's evidence-based recommendations (E1–E5) now define which follow-ups Agent 2 can schedule. Patients with no post-discharge recommendation receive a safety-net phone call option.
- **Fair allocation comparison.** All methods use the same solver and patients; only the option set changes. A random-restricted control (same number of options per patient as Agent 1, chosen at random) tests whether Agent 1's *choices* add value. Result: Agent 1's choices beat random choices in almost every scenario.
- **Sensitivity analysis (simulated).** Re-ran the comparison under four assumptions about intervention effects, including effect sizes from the evidence table. The connected system beats a simple "highest risk first" baseline only when phone calls are effective, which the evidence suggests they may not be.
- **Fairness simulation.** Across 100 simulated discharge groups, only 46–50% of readmitted patients aged 30–40 received follow-up vs 92% of those aged 80–90. Removing race, gender and insurance from the risk model did not close this gap, but a 70% minimum-access rule raised the 30–40 group to 82% at about a 1% cost in expected readmissions prevented.
- **Grounded vs ungrounded vs rules-based evaluation.** Without the evidence table, ~66% of recommendations fell outside the evidence list, using 109 different intervention names (vs 5 with grounding).
- **Agent 1 v4.** Fixed issues found in evaluation: specialty false flags 9 → 0, education recommended without a reason 14 → 0; added a discharge-destination rule.
- **Risk model without demographics.** Removed race, gender and insurance (26 features) to match Agent 1's rules. Test AUC 0.649 → 0.647.
- **Reproducibility and observability.** Fixed error handling and solver checks; cached LLM outputs; added Langfuse tracing (one trace per patient, tagged with risk tier and prompt version).

## Worked Example: One Patient Through the System

**Patient 104802669**, age 60–70, discharged home.

1. **Record:** A1C >8, insulin dose lowered, diabetes medication changed, 3-day stay.
2. **Risk model:** 53rd percentile (moderate tier); calibrated 30-day readmission risk 8.2%.
3. **Agent 1 (grounded):**
   - Risk factors: A1C >8, insulin down, medication change (all modifiable)
   - Missing: max_glu_serum (recommends collecting it)
   - Recommendations: **E5 Pharmacist Coordination** (22 medications and an insulin change), **E1 Inpatient Diabetes Education** (A1C >8 with a medication change), **E3 Multidisciplinary Outpatient Diabetes Clinic** (moderate risk and elevated A1C), each citing its evidence and strength.
4. **Connection:** E5 → pharmacist review, E3 → home visit (proxy); E1 happens before discharge.
5. **Agent 2 (PuLP):**
   - 20 staff hours → not followed (budget went to other patients)
   - 40 hours → pharmacist review
   - 60 hours → home visit

This shows how staffing levels change who receives follow-up, and what kind.

## Contributions

- **Tara Rajagopalan:** data cleaning and train/test split, exploratory data analysis, Agent 1 design (prompting, grounding tables, structured output) and evaluation
- **Kyle Abaya:** XGBoost risk model, calibration, and Agent 2 (LLM and PuLP follow-up allocation)

## References and Sources

- Strack, B., et al. (2014). Impact of HbA1c measurement on hospital readmission rates. *BioMed Research International.*
- Rubin, D. J., & Shah, A. A. (2021). Predicting and preventing acute care re-utilization by patients with diabetes. https://doi.org/10.1007/s11892-021-01402-7 
- Centers for Medicare & Medicaid Services (2026). https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp 



