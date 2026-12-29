# XAI-MarketingDSS — Dashboard and Integration

**Owner:** Bhavishya Gottipati  
**Repository:** https://github.com/Avilakumar/XAI-MarketingDSS  
**Inspected:** 26 December 2026, main and data-eda, commit 675c29d.

## 1. What is complete now

This contribution provides a six-page Streamlit application, validation and integration helpers, automated tests, a system architecture diagram, and a report/demo guide. It reads Avila's *actual* cleaned CSV and existing aggregate RFM files.

The inspected repository had 2,240 unique customers and 34 cleaned fields. Its ML and XAI contributions had not yet been committed. The application enters **Data/RFM mode** until the saved K-Means pipeline, metadata, ID-linked segmentation and model evaluation are delivered by Parvathy. It deliberately does not train a substitute model or claim the existing RFM groups are K-Means clusters.

## 2. Install on Windows with VS Code

Open PowerShell in the folder where you want the project.

### Fresh clone (only if you have not cloned it before)

```powershell
git clone -b main https://github.com/Avilakumar/XAI-MarketingDSS.git
cd XAI-MarketingDSS
git switch -c dashboard-integration
code .
```

If you already cloned the project, open that folder (do not clone a second copy):

```powershell
git status
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c dashboard-integration
```

If the branch already exists use `git switch dashboard-integration` instead. If git reports uncommitted changes, commit or stash your own changes first. Do not delete the team's files. The repository's default branch was data-eda at inspection, but main existed and had the same commit, so these commands intentionally use main.

### Copy the supplied dashboard files

Extract the ZIP. Copy the contents to the repository root, not into a nested directory. Preserve the existing README.md, requirements.txt, src and data. The ZIP is a dashboard-only overlay, not a replacement project. Confirm `app.py` is next to `README.md`.

### Python environment

If your team's requirements are already installed, activate that same environment. Otherwise create a new environment with the agreed Python version (Python 3.12 was used for our checks):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dashboard.txt
```

The existing requirements.txt is a frozen team environment and contains platform-specific packages. If it fails on Windows, install the dashboard-only requirements instead, then coordinate the model-training package versions with Parvathy before loading her model. Do not overwrite or refreeze the shared requirements without approval. If activation is blocked, use the venv Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Verify current data and run

The actual repository already contains `data/processed/customers_cleaned.csv`. If it is absent, repeat Avila's preprocessing using the original data:

```powershell
python src/preprocessing.py
python src/create_data_dictionary.py
```

Run the test suite:

```powershell
python -m pytest -q tests/test_app_integration.py
```

Run the app:

```powershell
python -m streamlit run app.py
```

Open the Local URL shown in your terminal (normally http://localhost:8501). Press Ctrl+C in the terminal to stop.

## 4. Your six dashboard pages

| Page | Available now | After final handoff |
|---|---|---|
| Executive Overview | Real customer count, spending, purchasing, response, channel/product charts and RFM distribution | Verified K-Means segment distribution |
| Customer Segments | Real aggregate RFM summary and selectable profiles | K-Means cluster profiles, sizes, channel comparisons, PCA and profile CSV |
| Customer Explorer | Real customer ID search and comparison with overall averages | Verified cluster and segment averages |
| Explainable AI | Transparent pending status | Global standardized profile heatmap, individual contributions, nearest alternative, evidence and limitations |
| Marketing Decisions | Existing RFM strategy table | Objective, weights, ranking, score breakdown, manager decision and JSON export |
| Model Evaluation | Data quality and missing-handoff status | Real evaluation table/charts, model-prediction consistency, cluster counts and module checks |

## 5. Integrate with Parvathy and Manideep

Read `docs/DASHBOARD_HANDOFF.md`. It specifies precisely what files and function signatures the application expects. Ask Parvathy and Manideep to confirm these names, or update the adapter in `dashboard/integration.py` to match their actual outputs. Do not copy their notebooks or retrain their models yourself.

When teammates merge:
```powershell
git status
git fetch origin
git switch dashboard-integration
git merge origin/main
```

Resolve any legitimate conflicts with the owner. Run the tests and app again after all model artifacts and modules arrive. The visible model status must say **K-Means verified**; the Explainable AI and Marketing Decisions pages must use Manideep's actual module, not the clearly labelled dashboard fallback, for final submission.

## 6. Documentation and screenshots

The architecture diagram is `docs/dashboard_architecture.png` (editable source .dot).
The report material and demo walkthrough are in `docs/DASHBOARD_REPORT.md`.
See `docs/SCREENSHOT_CHECKLIST.md` for exactly which screenshots to capture locally, including final model evidence.

Add this section to the existing repository README.md rather than replacing Avila's work:

```markdown
### Dashboard Development & Integration — Bhavishya Gottipati

Implemented the six-page Streamlit dashboard, customer-ID and model validation,
explainability/decision adapters, integration tests, and system architecture.
See [dashboard setup](README_DASHBOARD.md) and
[team handoff contract](docs/DASHBOARD_HANDOFF.md).

Run: `python -m streamlit run app.py`
Test: `python -m pytest -q tests/test_app_integration.py`
```

Before committing, edit the statement to match your actual integration status and add your final test results.

## 7. Commit only your work

```powershell
git status
git add app.py dashboard/ .streamlit/config.toml requirements-dashboard.txt
git add tests/test_app_integration.py README_DASHBOARD.md README.md
git add docs/DASHBOARD_HANDOFF.md docs/DASHBOARD_REPORT.md docs/SCREENSHOT_CHECKLIST.md
git add docs/dashboard_architecture.dot docs/dashboard_architecture.png
git diff --cached --stat
git commit -m "Build Streamlit marketing DSS dashboard and integration tests"
git push -u origin dashboard-integration
```

If a listed file was not changed or does not yet exist, omit it from the add command. Add screenshots only after capturing the real app and confirming that they disclose no unnecessary customer information. Never stage .venv, secrets, unrelated team changes or synthetic test artifacts. Open a pull request with base main and compare dashboard-integration. Ask a teammate to review before merging.
