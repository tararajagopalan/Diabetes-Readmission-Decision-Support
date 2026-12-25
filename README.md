# Diabetes Readmission Decision-Support System

An LLM-based decision-support prototype that turns 30-day hospital readmission risk for diabetic patients into evidence-grounded care recommendations and staffing-aware follow-up plans for physician review.

> **Team project** for AAI-501 (Introduction to AI), University of San Diego, Fall 2026
> **Authors:** Tara Rajagopalan & Kyle Abaya. Forked from [kyleabaya/FinalProject501](https://github.com/kyleabaya/FinalProject501).
> **Educational prototype only. Not for clinical use.**

**Status:** Submitted as a course project (Dec 2026), then extended independently to address instructor feedback. See [December 2026 Update](#december-2026-update).

---

## Research Question

Can an LLM-based decision-support system translate hospital readmission risk into evidence-grounded, operationally feasible interventions that physicians can evaluate and act on?

Diabetic patients face higher readmission risk, and hospitals must allocate limited staff time across many patients. This project is a proof of concept for supporting those decisions.

---

## December 2026 Update

After submission, I extended the project to address instructor feedback:

- **Connected Agent 1 → Agent 2.** Agent 1's evidence-based recommendations (E1–E5) now define which follow-ups Agent 2 can schedule. Patients with no post-discharge recommendation receive a safety-net phone call option.
- **Fair allocation comparison.** All methods use the same solver and the same patients; only the option set changes. A random-restricted control (same number of options per patient as Agent 1, chosen at random) tests whether Agent 1's *choices* add value. Result: Agent 1's choices beat random choices in almost every scenario.
- **Sensitivity analysis (simulated).** Re-ran the comparison under four assumptions about intervention effects, including effect sizes taken from the evidence table. The connected system beats a simple "highest risk first" baseline only when phone calls are effective, which the evidence suggests they may not be.
- **Fairness simulation.** Across 100 simulated discharge groups, only 46–50% of readmitted patients aged 30–40 received follow-up, compared with 92% of those aged 80–90. Removing race, gender and insurance from the risk model did not close this gap, but a 70% minimum-access rule raised the 30–40 group to 82% at about a 1% cost in expected readmissions prevented.
- **Grounded vs ungrounded vs rules-based evaluation.** Without the evidence table, about 66% of recommendations fell outside the evidence list, using 109 different intervention names (vs 5 with grounding).
- **Agent 1 v4.** Fixed issues found in evaluation: specialty false flags 9 → 0, and education recommended without a supporting signal 14 → 0. Added a discharge-destination rule.
- **Risk model without demographics.** Removed race, gender and insurance (26 features) to match Agent 1's rule not to use them. Test AUC 0.649 → 0.647.
- **Reproducibility and observability.** Fixed error handling and solver-status checks, cached LLM outputs so results can be reproduced without API calls, and added Langfuse tracing (one trace per patient, tagged with risk tier and prompt version).
- **Calibration check.** Added a Brier score (0.0793 vs 0.0817 for predicting the base rate for everyone) and a reliability plot.
- **LangGraph pipeline.** Rebuilt the per-patient workflow as a LangGraph graph with a validation step, a retry, and a rules-based fallback, traced node by node in Langfuse with token usage and cost. See [LangGraph Pipeline](#langgraph-pipeline).

---

## System Overview

```
Patient record ──► XGBoost risk model (no race, gender, or insurance) ──► calibrated risk + risk tier
                                              │
                                              ▼
                   Agent 1: Gemini recommendation agent (grounded in evidence table E1–E5)
                   - flags missing patient data
                   - labels modifiable risk factors
                   - recommends evidence-based interventions with cited evidence IDs
                   - returns structured JSON for physician review
                                              │
                                              ▼
                   Connection: evidence IDs → allowed follow-ups (+ safety-net call)
                                              │
                                              ▼
                   Agent 2: PuLP integer program allocates follow-ups under a staff-hour budget
```

The per-patient steps (risk lookup → Agent 1 → validation → allowed follow-ups) also run as a LangGraph graph with a retry and a rules-based fallback. See [LangGraph Pipeline](#langgraph-pipeline).

1. **XGBoost risk model.** Predicts each patient's relative 30-day readmission risk. Scores are Platt-calibrated and converted to percentile-based tiers: Low (≤40th), Moderate (40th–80th), High (≥80th). The current model excludes race, gender and insurance (92 features; test AUC 0.647).
2. **Agent 1, recommendation agent (Gemini 3.5 Flash Lite).** Reads 22 patient features plus the risk tier. It is grounded with two reference tables:
   - a **variable classification table** that labels features as modifiable or not, so labels stay consistent across patients
   - an **evidence table** of five interventions (E1–E5) drawn from Rubin & Shah (2021), so the agent only recommends evidence-backed options

   Demographics and payer information are excluded from the agent's reasoning. Every LLM call is traced in Langfuse.
3. **Connection.** Each evidence ID maps to a follow-up Agent 2 can schedule: E3 → home visit (proxy for the outpatient clinic), E4 → phone call, E5 → pharmacist review. E1 and E2 happen in the hospital before discharge, so they are not scheduled by Agent 2. Patients with no post-discharge recommendation get a safety-net phone call option.
4. **Agent 2, follow-up allocation.** Schedules at most one follow-up per patient from the options Agent 1 recommended, under a fixed staff-hour budget (20, 40 or 60 hours). A binary integer program in PuLP maximizes total expected readmissions prevented. It is compared against a rank-by-risk baseline, unrestricted PuLP (all eligible options) and a random-restricted control. *The risk reductions are simulated assumptions, because the dataset has no intervention outcomes.*

---

## Worked Example: One Patient Through the System

**Patient 104802669**, age 60–70, discharged home.

1. **Record:** A1C >8, insulin dose lowered, diabetes medication changed, 3-day stay.
2. **Risk model:** 53rd percentile (moderate tier); calibrated 30-day readmission risk 8.2%.
3. **Agent 1 (grounded, v4):**
   - Risk factors: A1C >8, insulin down, medication change (all modifiable)
   - Missing: max_glu_serum (recommends collecting it)
   - Recommendations: **E5 Pharmacist Coordination** (22 medications and an insulin change), **E1 Inpatient Diabetes Education** (A1C >8 with a medication change), **E3 Multidisciplinary Outpatient Diabetes Clinic** (moderate risk and elevated A1C), each citing its evidence and strength.
4. **Connection:** E5 → pharmacist review, E3 → home visit (proxy); E1 happens before discharge.
5. **Agent 2 (PuLP):**
   - 20 staff hours → not followed (budget went to other patients)
   - 40 hours → pharmacist review
   - 60 hours → home visit

This shows how staffing levels change who receives follow-up, and what kind.

---

## LangGraph Pipeline

`Agent_graph.ipynb` rebuilds the per-patient workflow as a [LangGraph](https://github.com/langchain-ai/langgraph) graph. In the notebooks, the steps were connected by running them in order and passing CSV files between them. In the graph, each step is a node, one shared **State** carries a patient's information between nodes, and a conditional edge decides what happens when Agent 1's output fails validation.

![LangGraph patient graph](figures/langgraph_patient_graph.png)

**Nodes:**
- `get_risk`: looks up the patient's 22 features, risk percentile and risk tier (no-demographics model)
- `agent1`: builds the v4 prompt (saved in `prompts/`) and calls Gemini
- `validate`: checks Agent 1's output: valid JSON, 1–3 recommendations, real evidence IDs, and intervention names that match their IDs. It records the reason for any failure in the State.
- `rules_based`: the fallback. Runs the rules-based agent from `Agent1_comparison.ipynb` and converts its output to Agent 1's format.
- `agent2_prep`: maps evidence IDs to allowed follow-ups and flags safety-net patients

**Conditional edge (`after_validate`):** valid output → `agent2_prep`; invalid with a retry left → back to `agent1`; invalid twice → `rules_based`.

There are two kinds of retries. `call_gemini` retries when the API call fails (a connection problem). The graph retries when the call succeeds but the output is unusable (a quality problem).

Agent 2's PuLP allocation runs after the graph, across all patients at once, because the staff-hour budget is shared: whether one patient gets a follow-up depends on everyone else's options.

**Observability (Langfuse):** each patient is one trace, with every node nested inside it, including the decision function and the Gemini call. Each Gemini call logs the model name and token usage. A typical call uses about 3,400 input tokens (mostly the reference table and evidence list) and 600 output tokens, at about $0.0025 per patient. Nearly all of each run's time is the Gemini call; the other nodes add almost none.

**Testing:** each path was tested with mocked Gemini responses (no API calls):
- broken JSON, then a valid answer → `get_risk → agent1 → validate → agent1 → validate → agent2_prep`
- broken JSON, then a made-up evidence ID (E9) → `... → agent1 → validate → rules_based → agent2_prep`

**Batch results (10 of the 90 evaluation patients):**
- 8 patients were handled by Agent 1 on the first attempt.
- 2 patients (one moderate, one low) received 0 recommendations on both attempts, so the graph used the fallback. Neither had a clear risk signal, and the rules-based agent also recommended no intervention, so both received the safety-net call. Langfuse traces showed the reason ("0 recommendations (expected 1-3)") at each validation step.
- The retry did not help these 2 patients, because Agent 1 gave the same answer both times. Retries fix random failures such as broken JSON, not systematic ones.
- The allowed follow-ups went directly into Agent 2's `allocate` function. With 2 staff hours (the same ratio as 20 hours per 100 patients), 6 of 10 patients were followed, using all 120 minutes. A high-tier patient whose only option was a 90-minute home visit was not followed, because six shorter follow-ups prevented more expected readmissions in total.

---

## Data

**Source:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (Strack et al., 2014), UCI Machine Learning Repository.

**Preparation:**
- Started with 101,766 encounters and 50 columns. Treated `?` as missing.
- Removed 2,423 expired and hospice discharges, since those patients cannot be readmitted.
- Kept each patient's **first encounter only**, leaving **69,987 patients**. This prevents the same patient from appearing in both train and test sets (leakage).
- Built a binary target `readmit_30` (readmitted within 30 days). The positive rate is 8.98%, so the classes are imbalanced.
- Dropped `weight`, which was 97% missing. Grouped ICD-9 diagnosis codes into clinical categories following the code ranges in Strack et al. (2014). Bucketed admission, discharge, and specialty IDs.
- Created hidden missing-data flags (A1C, glucose, discharge, specialty) to use as ground truth when evaluating Agent 1.
- Used a **stratified 80/20 split** (`random_state=42`) with 55,989 train and 13,998 test patients. Two aligned versions of the data: readable text for Agent 1 (`X_train.csv`, `X_test.csv`) and 118 numeric features for XGBoost (`X_train_model.csv`, `X_test_model.csv`).

---

## Prompt Versions 
* The full prompt text for each version is saved in `prompts/`:
`agent1_v3_instructions.txt` (original, used in the grounded vs ungrounded comparison),
`agent1_v4_instructions.txt` (current, used in the notebook), and
`agent1_ungrounded_v3_instructions.txt` (v3 without the reference tables).


## Results

### Risk model (13,998-patient test set)

| Metric | XGBoost | Logistic Regression | Random Forest |
|---|---|---|---|
| Test AUC | 0.649 | 0.644 | 0.653 |
| Recall | 0.385 | 0.442 | 0.489 |
| F1 | 0.247 | 0.226 | 0.230 |

All three models perform similarly (AUC ≈ 0.65), which suggests the data, not the model type, limits performance.

**Without demographics:** removing race, gender and insurance (26 one-hot features) changed XGBoost's test AUC from 0.649 to 0.647. After Platt calibration, its mean predicted risk (0.0891) matches the actual readmission rate (0.0898).

**Calibration:** the Brier score is 0.0793, compared with 0.0817 for predicting the base rate for every patient. In the reliability plot (`figures/reliability_plot.png`), predicted and actual readmission rates are close in each risk group; the model slightly underestimates the highest-risk group (predicted 18.5%, actual 21.9%). The improvement over the base rate is small, which matches the model's modest AUC.

### Agent 1 (90 test patients)

| Check | Original (v3) | v4 |
|---|---|---|
| Recall on truly missing fields | 100% | — |
| Specialty false missing flags | 9 | **0** |
| Education (E1) recommended without a supporting signal | 14 | **0** |
| Patients receiving no recommendations | 8 | 9 |
| Valid JSON output | 100% | 100% |
| Valid evidence IDs (and names match IDs) | 100% | 100% |
| Correct modifiable/non-modifiable labels | 99.5% | — |

— = not re-measured for v4.

v3 used 30 patients per risk tier. v4 used the same 90 patients with the no-demographics risk model, which shifted the tiers slightly (28 high, 31 moderate, 31 low).

### Grounded vs ungrounded vs rules-based (same 90 patients)

- **Rule-following:** both LLM versions caught nearly every risk factor and missing field (recall ≈ 99–100%). The grounded agent listed more extra risk factors (precision 0.856 vs 0.927 for the ungrounded agent).
- **Evidence and consistency:** the grounded agent used only the 5 evidence-list interventions. The ungrounded agent used 109 different names for 153 recommendations, and about 66% fell outside the evidence list.
- **Clinical fit (manual review of 6 patients):** the grounded agent reliably matched medication changes to pharmacist coordination; the ungrounded agent paid more attention to discharge context but missed pharmacist coordination in 2 of 3 medication-change patients. No version accounted for discharge destination, which led to the v4 discharge rule. *The reviewer is not a clinician.*

### Connected allocation (simulated)

- Agent 1's choices beat random choices of the same size in almost every scenario (e.g. 40 hours: 1.241 vs 1.190 expected readmissions prevented with the original assumptions; about 15–20% better with evidence-based effect sizes).
- A simple baseline (pharmacist review for the highest-risk patients) beats the connected system when phone calls are assumed to work poorly, which the evidence table suggests.
- At 20 hours, Agent 1 + PuLP can leave high-risk patients out when their only recommended option is an expensive home visit.

### Fairness simulation (100 groups of 100 patients, 20 staff hours)

- Without a rule, 46% of readmitted patients aged 30–40 received follow-up, vs 92% of those aged 80–90.
- Removing race, gender and insurance from the risk model did not reduce this gap.
- A 70% minimum-access rule raised the 30–40 group to 82%, at about a 1% cost in expected readmissions prevented (0.834 → 0.824 per group).
- Age groups 10–20, 20–30 and 90–100 had very few readmitted patients, so their results are unreliable.

---

## Limitations & Future Work

- **Clinical fit vs rule compliance.** Automated checks mostly measure whether the agent follows its rules.
    - [x] Compared the grounded agent against a rules-based system and an ungrounded LLM on the same patients, plus a manual clinical-fit review.
    - [ ] Counterfactual tests: change one patient trait at a time to check that recommendations shift for defensible reasons.
    - [ ] Remaining Agent 1 errors (e.g. occasionally listing a missing field as a risk factor).
- **Connecting the agents.**
    - [x] Agent 1's recommendations now define Agent 2's options.
- **Fairness.** Model recall varies by age group (about 23% for ages 30–40 vs 52% for ages 80–90).
    - [x] Simulated repeated discharge groups and tested minimum-access rules.
    - [x] Removed race, gender and insurance from the risk model.
- **Simulated benefits.** Follow-up risk reductions are assumptions, since the dataset has no intervention outcomes, so allocation results are simulations.
    - [x] Sensitivity analysis across four sets of assumptions.
- **Calibration.** Platt scaling aligned the mean predicted risk with the base rate.
    - [x] Brier score and reliability plot to check per-patient probabilities.
- **LangGraph pipeline.**
    - [x] Per-patient graph with validation, retry and rules-based fallback, traced in Langfuse.
    - [ ] Self-correction with feedback: on a retry, add the validation problem to Agent 1's prompt (e.g. "Your previous answer had 0 recommendations; the rules require 1 to 3") instead of resending the same prompt.
    - [ ] Revisit the 1–3 recommendation rule: allow 0 recommendations for patients with no clear risk signals and treat them as safety-net patients directly.
    - [ ] Human-in-the-loop: pause the graph for clinician approval before follow-ups are allocated.
    - [ ] Run the graph on all 90 patients.
- **Theory.**
    - [ ] Write-up of the gradient boosting objective, Platt scaling, and Agent 2 as a formal integer program.

---

## Repository Structure

```
├── data/                                    # raw + cleaned datasets, saved risk scores and agent outputs
├── figures/                                 # EDA and evaluation charts
├── baseline_notebook/                       # Kaggle XGBoost baseline comparison
├── Agent 1 Evaluation Tables/               # Agent 1 evaluation outputs
├── prompts/                                 # saved Agent 1 prompt versions
│
├── EDA.ipynb                                # exploratory data analysis
├── EDA_Kyle.ipynb                           # additional EDA + initial XGBoost baseline
├── build_cleanedDataset.py.ipynb            # cleaning (Part A) + feature grouping and missing flags (Part B)
├── encode_for_model.ipynb                   # numeric encoding for XGBoost (118 features)
├── TrainAndTestSetBuilding.ipynb            # stratified 80/20 split, matched across readable + model datasets
├── train_xgboost.ipynb                      # XGBoost + comparison models, Platt calibration, model without demographics
├── Agent1.ipynb                             # Gemini recommendation agent (v3 and v4) + evaluation, Langfuse tracing
├── Agent1_comparison.ipynb                  # grounded vs ungrounded vs rules-based comparison; v3 vs v4 check
├── NumRecommendationsCheck.ipynb            # checks recommendation counts per patient
├── Agent2.ipynb                             # connected allocation, sensitivity analysis, fairness simulation
├── Agent_graph.ipynb                        # LangGraph pipeline: per-patient graph with retry + fallback, Langfuse tracing
│
├── Agent_1_VariableClassification_Table.xlsx  # modifiable vs non-modifiable reference table
├── EvidenceBasedTableAgent1.xlsx            # evidence table of interventions E1–E5
├── fairness_eda_raw.csv                     # EDA output: readmission rates by group
├── missing_table.csv                        # EDA output: missing-value summary
└── readmission_by_modifiable_factor.csv     # EDA output: readmission by modifiable factor
```

Key saved outputs in `data/`:
- `test_risk_scores.csv`, `test_risk_scores_no_demographics.csv`: risk scores from the original and no-demographics models
- `agent1_final_batch.csv` (v3), `agent1_v4_batch.csv` (v4), `agent1_ungrounded_batch.csv`: Agent 1 outputs for the 90 patients
- `agent2_connected_comparison*.csv`, `agent2_sensitivity*.csv`, `agent2_fairness*.csv`: allocation results (files ending in `_v4` use Agent 1 v4 and the no-demographics model)
- `langgraph_batch10.csv`: LangGraph results for 10 patients (source, attempts, evidence IDs, allowed follow-ups, safety net)

---

## How to Run

1. **Clone the repo and install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn xgboost pulp google-genai python-dotenv openpyxl matplotlib langfuse langgraph
   ```
2. **Dataset:** the original dataset (`diabetic_data.csv`) and code mappings (`IDS_mapping.csv`) are in the `data/` folder, and are also available from the UCI link above.
3. **Set your API keys:** create a `.env` file in the project root (it is already in `.gitignore`):
   ```
   GEMINI_API_KEY=your-key-here
   LANGFUSE_SECRET_KEY=your-key-here
   LANGFUSE_PUBLIC_KEY=your-key-here
   LANGFUSE_BASE_URL=https://cloud.langfuse.com
   ```
   The Langfuse keys are only needed for tracing new LLM calls.
4. **Run the notebooks in this order:**
   1. `build_cleanedDataset.py.ipynb`: clean the data and create the missing-data flags
   2. `encode_for_model.ipynb`: build the numeric dataset for XGBoost
   3. `TrainAndTestSetBuilding.ipynb`: create the matched, stratified train/test splits
   4. `train_xgboost.ipynb`: train the risk models and save calibrated risk scores
   5. `Agent1.ipynb`: generate and evaluate recommendations
   6. `Agent1_comparison.ipynb`: compare grounded, ungrounded and rules-based versions
   7. `NumRecommendationsCheck.ipynb`: check recommendation counts
   8. `Agent2.ipynb`: connected allocation, sensitivity analysis and fairness simulation
   9. `Agent_graph.ipynb`: LangGraph pipeline, path tests and 10-patient batch

   **No API calls needed to reproduce results:** LLM outputs are saved in `data/` (`agent1_final_batch.csv`, `agent1_v4_batch.csv`, `agent1_ungrounded_batch.csv`, `agent2_llm_choices.csv`, `langgraph_batch10.csv`), and the batch cells load these files instead of calling the API when they exist.

   `EDA.ipynb`, `EDA_Kyle.ipynb`, and `baseline_notebook/` are exploratory and optional.

---



## References

- Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International, 2014*, 781670. https://doi.org/10.1155/2014/781670
- Rubin, D. J., & Shah, A. A. (2021). Predicting and preventing acute care re-utilization by patients with diabetes. *Current Diabetes Reports.* https://doi.org/10.1007/s11892-021-01402-7
- Centers for Medicare & Medicaid Services. (2026). *Hospital Readmissions Reduction Program (HRRP).* https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp

