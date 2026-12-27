# XAI-MarketingDSS
### Explainable AI-Based Decision Support System for Marketing and Customer Segmentation

## 📌 Project Overview

XAI-MarketingDSS is an Explainable Artificial Intelligence (XAI)-based decision support system designed to support customer segmentation and data-driven marketing strategies.

The project combines data engineering, machine learning, explainable AI, and interactive visualisation to identify customer groups, understand their purchasing behaviour, and generate meaningful marketing insights.

## 🎯 Project Objectives

- Prepare and analyse customer marketing data.
- Identify meaningful customer segments using machine learning.
- Explain customer segmentation results using Explainable AI techniques.
- Generate data-driven marketing recommendations.
- Present insights through an interactive dashboard.

## 🛠️ Technology Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, K-Means
- **Explainable AI:** SHAP / other selected XAI techniques
- **Dashboard:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

## 📂 Project Structure

```text
XAI-MarketingDSS/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── data_preprocessing_and_eda.md
│
├── models/
│
├── notebooks/
│   ├── 01_Data_Preprocessing.ipynb
│   └── 02_Exploratory_Analysis.ipynb
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── preprocessing.py
│   ├── create_data_dictionary.py
│   └── inspect_data.py
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses a customer marketing campaign dataset containing demographic information, purchasing behaviour, product spending, and marketing campaign responses.

- **Original records:** 2,240 customers
- **Original features:** 29
- **Processed features:** 34
- **Data format:** CSV

Dataset source, licence, and download details should be documented before redistribution.

## 👩‍💻 Team Contributions

| Team Member | Responsibility |
|---|---|
| Avila | Data Engineering & Exploratory Data Analysis |
| Parvathy | Machine Learning & Evaluation |
| Manideep | Explainable AI & Decision Support |
| Bhavishya | Dashboard Development & Integration |

### 1. Data Engineering & Exploratory Data Analysis — Avila

- Inspected and analysed the original customer dataset.
- Performed data cleaning and preprocessing.
- Handled missing values, suspicious income records, and data validation.
- Engineered features such as `Total_Spending`, `Total_Purchases`, and `Total_Children`.
- Created a data dictionary and cleaning summary.
- Conducted exploratory analysis of customer demographics, spending patterns, purchasing behaviour, and campaign responses.
- Generated visualisations and supplementary RFM-based marketing insights.

**Key outputs:**
- `data/processed/customers_cleaned.csv`
- `outputs/tables/data_dictionary.csv`
- `outputs/tables/cleaning_summary.csv`
- `outputs/figures/`
- `notebooks/01_Data_Preprocessing.ipynb`
- `notebooks/02_Exploratory_Analysis.ipynb`

Detailed documentation: `docs/data_preprocessing_and_eda.md`

### 2. Machine Learning & Evaluation — Parvathy

- Built a K-Means model to segment 2,240 customers by purchasing behaviour.
- Used six features: Income, Total_Spending, Recency, NumWebPurchases, NumStorePurchases and NumCatalogPurchases.
- Standardised the features with StandardScaler.
- Compared k = 2 to 10 using inertia, Silhouette, Davies-Bouldin, Calinski-Harabasz, cluster size and stability.
- Selected k = 3. Although k = 2 scored better on the quality metrics, k = 3 remains stable and adds a middle group for marketing.

| Cluster | Customers | Average income | Average spending | Description |
|---|---|---|---|---|
| 0 | 1,022 | 34,146 | 94 | Low spending |
| 1 | 588 | 75,783 | 1,431 | High spending |
| 2 | 630 | 58,617 | 665 | Medium spending |

**Results for k = 3:** Silhouette 0.308, Davies-Bouldin 1.522, Calinski-Harabasz 1289.10, mean stability (ARI) 0.975.

**Limitations:** The clusters are only moderately separated, and recency is similar in all three.

**Key outputs:**

- `notebooks/03_Customer_Segmentation.ipynb`
- `src/segmentation.py` and `src/evaluation.py`
- `models/clustering_pipeline.pkl` and `models/model_metadata.json`
- `data/processed/customers_segmented.csv`
- `outputs/tables/model_evaluation.csv` and `cluster_profiles.csv`
- `outputs/figures/` (elbow, silhouette, PCA and cluster size charts)

### 3. Explainable AI & Decision Support — Manideep

- Named the segments from the saved K-Means centroids.
- Explained each customer's assignment with exact per-feature distance contributions.
- Built a segment ranking with adjustable weights for four marketing objectives.
- Added recommendations with evidence and limitations, plus sensitivity and demographic checks.

```bash
python -m src.explainability
python -m src.decision_engine
python -m pytest tests
```

**Key outputs:**
- `src/explainability.py`, `src/decision_engine.py`
- `notebooks/04_Explainable_AI.ipynb`
- `outputs/tables/segment_explanations.csv`
- `outputs/tables/segment_recommendations.csv`

Detailed documentation: `docs/explainable_ai_and_decision_support.md`

### 4. Dashboard Development & Integration — Bhavishya

*To be completed by the responsible team member.*

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone <https://github.com/Avilakumar/XAI-MarketingDSS>
cd XAI-MarketingDSS
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Data Preprocessing Pipeline

Run the preprocessing script from the project root:

```bash
python src/preprocessing.py
```

This generates the cleaned customer dataset and cleaning summary.

To generate the data dictionary:

```bash
python src/create_data_dictionary.py
```

For exploratory analysis, open the notebooks in the `notebooks/` directory using Jupyter Notebook or VS Code.

## 📈 Expected Outcomes

- A validated and cleaned customer dataset.
- Meaningful customer segments.
- Explainable customer segmentation results.
- Data-driven marketing recommendations.
- An interactive decision-support dashboard.

## 🚧 Project Status

**Currently in development.**

Individual project components are being developed and integrated by the team.

## 📄 Documentation

Refer to the `docs/` directory for detailed documentation of the data preprocessing and exploratory data analysis workflow.

## 👥 Contributors

This project is developed collaboratively as part of an academic project.

