# Dashboard contribution — report and demo guide

**Contributor:** Bhavishya Gottipati  
**Project:** XAI-MarketingDSS

## Implementation

The Streamlit interface provides a decision workflow for marketing managers: overview, segment comparison, customer exploration, explainable AI, marketing decisions and evaluation. The dashboard uses the team's cleaned data, validates unique customer IDs and joins segmented records by ID instead of row position. A model trust check compares stored cluster assignments with predictions from the fitted pipeline using the ordered feature metadata. The user can select customers, understand the source of model explanations, adjust segment-priority criteria and record or export a decision.

## Current verified snapshot

From the repository main branch at commit 675c29d on 26 December 2026:
- 2,240 cleaned customer records and 34 columns.
- 2,240 distinct customer IDs.
- Mean recorded total spending: 605.80 dataset currency units.
- Mean recorded purchases: 12.54.
- Historical Response rate: 14.91%.
- Nine aggregate RFM groups, with total membership matching the cleaned dataset.

RFM is an existing descriptive baseline, not K-Means. The repository did not contain the final model pipeline or XAI/decision modules at inspection. The application shows an explicit pending state instead of manufacturing scores or customer-level RFM labels. The final model and XAI pages activate after the required team handoffs are validated.

## Test evidence

Seventeen automated tests passed against the inspected repository snapshot and separate, isolated synthetic test fixtures. Checks covered cleaned data, missing files, duplicate/mismatched IDs, row-order-independent joins, model consistency, customer lookup, PCA, centroid contribution totals, zero weights, changed weights, neutral criterion handling all application pages in both baseline and test-only model modes, and invocation of the two proposed team module interfaces with isolated mock callables. The test-only model is not a project result and is never shipped as a trained project model.

Full browser screenshots were not captured in the execution environment because its local Chromium executable was unavailable; capture real local screenshots after running Streamlit (see screenshot checklist). The automated Streamlit page tests nevertheless executed and passed.

## Final integration evaluation (complete after teammate handoffs)

Record: final commit, Python and model-library versions, available artifacts, cluster count, model test metrics, assignment agreement, XAI function/source, decision engine source, date of final test, defects and resolution. Do not insert placeholder metrics into the final report.

## Responsible use

The DSS describes historical customer behaviour rather than predicting causal campaign effectiveness. Scores represent user-defined preferences, not guaranteed conversion or ROI. Customer Explorer shows a pseudonymous ID and relevant purchase behaviour only. The manager remains responsible for decision approval, privacy compliance, fair targeting and campaign validation.

## Five-minute demo

1. **Overview (40 sec):** show the real customer count, historical response and segment distribution. Explain the dataset and unit caveats.
2. **Segments (50 sec):** choose a segment, compare spending and channels, show PCA if verified.
3. **Explorer (40 sec):** enter a real valid ID, compare the selected customer with cluster average; show invalid ID handling.
4. **Explainability (60 sec):** select the same ID, compare assigned and alternative clusters, interpret signed contributions. State the actual source of the explanation.
5. **Decisions (60 sec):** choose a business objective, change weights, interpret the ranking and breakdown, record and export the manager decision.
6. **Evaluation (50 sec):** show actual metrics, prediction verification and integration status. Discuss limitations and why human judgment remains necessary.

If teammates have not yet delivered final artifacts, demonstrate the real RFM/data functionality and explain precisely what is pending rather than presenting the fallback as final.
