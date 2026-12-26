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

*To be completed by the responsible team member.*

### 3. Explainable AI & Decision Support — Manideep

*To be completed by the responsible team member.*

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

