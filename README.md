
<div align="center">

<!-- Animated typing heading -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=28&duration=3000&pause=900&color=00E5FF&center=true&vCenter=true&width=850&lines=ELECTRIC+INTELLIGENCE+%E2%9A%A1;Electric+Scooter+Purchase+Prediction;Machine+Learning+Model+Comparison" alt="Typing SVG" />

<br/>

### ⚡ Predicting Customer Purchase Intent with Machine Learning

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-00C853?style=for-the-badge" />
</p>

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:07111F,50:102A43,100:00B4D8&height=3&section=header" width="100%" />

**A machine learning project that compares three classification algorithms to predict whether a customer is likely to purchase an electric scooter.**

<br/>

</div>

---

## ◈ Navigation

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-problem-statement">Problem</a> •
  <a href="#-features">Features</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-workflow">Workflow</a> •
  <a href="#-model-comparison">Results</a> •
  <a href="#-dashboard">Dashboard</a> •
  <a href="#-installation">Installation</a>
</p>

---

<a id="-overview"></a>

## ◈ 01 — Project Overview

Electric vehicle companies need to understand customer purchase behaviour before making marketing and sales decisions.

This project uses machine learning to analyse customer information and predict whether a potential customer will purchase an electric scooter.

Three classification algorithms are trained and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

Their performance is compared using multiple evaluation metrics. A Streamlit dashboard presents the results and allows users to test predictions using custom customer information.

<details>
<summary><b>Project at a glance</b></summary>

| Attribute | Details |
|---|---|
| Project | Electric Scooter Purchase Intent Prediction |
| Case Study | Case Study 91 |
| Domain | Machine Learning |
| Problem Type | Binary Classification |
| Dataset | 1,000 synthetic customer records |
| Models | Logistic Regression, KNN, Decision Tree |
| Best Performing Model | Logistic Regression |
| Dashboard | Streamlit |

</details>

---

<a id="-problem-statement"></a>

## ◈ 02 — Problem Statement

An electric scooter company wants to identify customers who are more likely to purchase its products.

Manually analysing every prospect is time-consuming. The company needs a data-driven approach to understand customer preferences and estimate purchase intent.

**The objective is to build and compare machine learning models that predict the purchase decision using customer characteristics.**

### Prediction target

| Value | Meaning |
|---|---|
| `1` | Customer purchased the scooter |
| `0` | Customer did not purchase the scooter |

---

<a id="-features"></a>

## ◈ 03 — Project Features

<table>
<tr>
<td width="50%">

### ⚡ Model Comparison
Compare three machine learning algorithms using the same evaluation metrics.

</td>
<td width="50%">

### 📊 Performance Analytics
Visualise accuracy, precision, recall and F1-score.

</td>
</tr>
<tr>
<td width="50%">

### 🔮 Purchase Prediction
Enter customer information and generate a purchase prediction.

</td>
<td width="50%">

### 🧠 Model Evaluation
Evaluate models using test data and 5-fold cross-validation.

</td>
</tr>
</table>

---

<a id="-dataset"></a>

## ◈ 04 — Dataset

The project uses a synthetic dataset containing approximately 1,000 potential electric scooter customers.

### Input features

| Feature | Description | Type |
|---|---|---|
| `age` | Customer age | Numerical |
| `income_band` | Low, Medium or High | Categorical |
| `commute_distance` | Daily commute distance in km | Numerical |
| `home_charging` | Availability of home charging | Categorical |
| `test_ride` | Whether customer took a test ride | Categorical |
| `bought` | Purchase decision | Target |

<details>
<summary><b>Dataset example</b></summary>

| age | income_band | commute_distance | home_charging | test_ride | bought |
|---:|---|---:|---|---|---:|
| 25 | Medium | 12 | Yes | Yes | 1 |
| 32 | Low | 8 | No | No | 0 |
| 41 | High | 25 | Yes | Yes | 1 |
| 29 | Medium | 15 | No | Yes | 0 |
| 36 | High | 30 | Yes | No | 1 |

*Illustrative examples of the dataset format, not a verified extract of individual records.*

</details>

<sub>Note: The dataset is synthetically generated for educational and experimental purposes. It does not represent actual customer purchasing behaviour.</sub>

---

<a id="-workflow"></a>

## ◈ 05 — Machine Learning Workflow

The project follows a complete machine learning pipeline, from data preparation to model evaluation and prediction.

```mermaid
flowchart TD
    A["Synthetic Customer Dataset"] --> B["Data Preprocessing"]
    B --> C["Feature Encoding & Scaling"]
    C --> D["Train-Test Split 80:20"]
    D --> E["Train Machine Learning Models"]

    E --> F["Logistic Regression"]
    E --> G["K-Nearest Neighbors"]
    E --> H["Decision Tree"]

    F --> I["Model Evaluation"]
    G --> I
    H --> I

    I --> J["Accuracy, Precision, Recall, F1"]
    I --> K["5-Fold Cross Validation"]

    J --> L["Model Comparison"]
    K --> L

    L --> M["Streamlit Dashboard"]
    M --> N["Customer Purchase Prediction"]

    style A fill:#102A43,stroke:#00E5FF,color:#fff
    style L fill:#123B50,stroke:#00E5FF,color:#fff
    style M fill:#123B50,stroke:#00E5FF,color:#fff
    style N fill:#123B50,stroke:#00E5FF,color:#fff
```

### Data preprocessing

- Numerical features are standardised using `StandardScaler`.
- Categorical features are encoded using `OneHotEncoder`.
- `ColumnTransformer` combines both preprocessing operations.
- `Pipeline` ensures preprocessing is fitted correctly within training and cross-validation.

### Training configuration

| Configuration | Value |
|---|---|
| Training data | 80% |
| Testing data | 20% |
| Random state | 42 |
| Cross-validation | 5-fold |
| KNN neighbours | 5 |
| Decision Tree max depth | 5 |

---

## ◈ 06 — Machine Learning Models

### 1. Logistic Regression

A classification algorithm that estimates the probability of a customer purchasing an electric scooter.

### 2. K-Nearest Neighbors (KNN)

Predicts the purchase decision by examining the nearest customer records based on feature similarity.

### 3. Decision Tree

Uses a tree-like structure of decision rules to classify whether a customer is likely to purchase a scooter.

---

<a id="-model-comparison"></a>

## ◈ 07 — Model Comparison & Results

All three models were evaluated using the same test dataset and evaluation metrics.

### Performance table

| Model | Accuracy | Precision | Recall | F1-Score | Mean CV Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **78.00%** | **81.22%** | **93.63%** | **86.98%** | **79.13%** |
| KNN | 74.00% | 80.00% | 89.17% | 84.34% | 77.00% |
| Decision Tree | 73.00% | 80.12% | 87.26% | 83.54% | 74.62% |

### Accuracy comparison

```mermaid
xychart-beta
    title "Model Accuracy Comparison"
    x-axis ["Logistic Regression", "KNN", "Decision Tree"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [78, 74, 73]
```

### Evaluation metrics explained

| Metric | What it measures |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | How many predicted purchases were actually purchases |
| Recall | How many actual purchases were correctly identified |
| F1-score | Balance between precision and recall |
| Mean CV Accuracy | Average accuracy across five validation folds |

### 🏆 Best Performing Model: Logistic Regression

Logistic Regression achieved the highest score across all five evaluation metrics in this experiment.

- Highest accuracy: 78.00%
- Highest precision: 81.22%
- Highest recall: 93.63%
- Highest F1-score: 86.98%
- Highest mean cross-validation accuracy: 79.13%

**Conclusion:** Logistic Regression is the recommended model based on the observed results.

<sub>These results apply to the generated synthetic dataset and should not be interpreted as proven real-world performance.</sub>

---

<a id="-dashboard"></a>

## ◈ 08 — Interactive Streamlit Dashboard

The project includes an interactive dashboard built using Streamlit.

The dashboard provides a user-friendly interface to explore model performance and test customer purchase predictions.

### Dashboard capabilities

- Overview of the project and model performance.
- Model selection and comparison.
- Interactive performance charts.
- Customer input form.
- Purchase prediction using trained models.
- Prediction probability where supported by the model.

### Dashboard screenshots

Add your actual dashboard screenshots inside an `assets/` folder.

```text
assets/
├── dashboard-overview.png
├── model-comparison.png
└── prediction-studio.png
```

Once those files exist, uncomment the relevant image lines below:

<!--
<p align="center">
  <img src="assets/dashboard-overview.png" width="90%" alt="Dashboard Overview"/>
  <br/>
  <em>Dashboard Overview</em>
</p>

<p align="center">
  <img src="assets/model-comparison.png" width="90%" alt="Model Comparison"/>
  <br/>
  <em>Model Comparison</em>
</p>

<p align="center">
  <img src="assets/prediction-studio.png" width="90%" alt="Prediction Studio"/>
  <br/>
  <em>Prediction Studio</em>
</p>
-->

---

## ◈ 09 — Project Structure

```text
Electric-Scooter-ML/
│
├── app/
│   └── dashboard.py
│
├── dataset/
│   └── scooter_customers.csv
│
├── models/
│   └── scooter_models.pkl
│
├── notebooks/
│   └── Electric_Scooter_Model_Training.ipynb
│
├── results/
│   ├── model_metrics.csv
│   └── recommendation.txt
│
├── requirements.txt
└── README.md
```

---

<a id="-installation"></a>

## ◈ 10 — Installation & Setup

Follow these steps to run the project locally.

### Step 1 — Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2 — Navigate into the project

```bash
cd Electric-Scooter-ML
```

### Step 3 — Create a virtual environment

```bash
python3 -m venv venv
```

### Step 4 — Activate the environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Step 5 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6 — Run the Streamlit dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard will open in your browser.

<sub>Make sure the dataset, trained model file and metrics CSV are present in the expected project locations before running the application.</sub>

---

## ◈ 11 — Technologies Used

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,sklearn,vscode,github" alt="Technology icons"/>
</p>

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations |
| Pandas | Dataset manipulation |
| Scikit-learn | Machine learning and preprocessing |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualisations |
| Matplotlib / Seaborn | Data visualisation |
| Joblib | Model serialisation |
| Google Colab / Jupyter | Model development and experimentation |

---

## ◈ 12 — Key Learnings

Through this project, the following concepts were implemented:

- Synthetic dataset generation.
- Numerical and categorical data preprocessing.
- Feature scaling and one-hot encoding.
- Machine learning classification.
- Train-test splitting.
- Model evaluation using classification metrics.
- 5-fold cross-validation.
- Model saving and loading using Joblib.
- Interactive dashboard development with Streamlit.
- Making predictions using trained pipelines.

---

## ◈ 13 — Final Conclusion

This project demonstrates how machine learning can be used to analyse customer information and predict electric scooter purchase intent.

Three classification algorithms were implemented and compared. Logistic Regression achieved the strongest overall performance on the synthetic dataset, making it the recommended model for this experiment.

The Streamlit dashboard makes the results accessible through interactive visualisations and customer-level predictions.

**The project provides an end-to-end educational demonstration of a machine learning classification workflow.**

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00B4D8,50:102A43,100:07111F&height=3&section=footer" width="100%" />

### ⚡ ELECTRIC INTELLIGENCE

**Built with Python • Machine Learning • Streamlit**

<sub>Case Study 91 — Electric Scooter Purchase Intent Prediction</sub>

<br/>

<img src="https://img.shields.io/badge/Made%20with-Python-3776AB?style=flat-square&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Powered%20by-Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>

</div>
