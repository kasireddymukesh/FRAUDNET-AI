# FRAUDNET AI
### Graph Neural Network-Based Financial Fraud Ring Detection & Investigation Platform

FRAUDNET AI is a graph-based financial fraud detection prototype that uses Graph Neural Networks (GNNs) to identify suspicious accounts, analyze transaction relationships, detect potential fraud rings, and support investigation through an interactive Streamlit dashboard.

Instead of analyzing transactions only as independent records, FRAUDNET AI models relationships between accounts to identify suspicious network patterns.

**Repository:** https://github.com/kasireddymukesh/FRAUDNET-AI

---

## 1. Problem Statement

Traditional fraud detection systems often analyze individual transactions using predefined rules or conventional machine learning models. These approaches may miss suspicious relationships involving multiple connected accounts.

FRAUDNET AI addresses this challenge by representing financial transactions as a graph and applying GraphSAGE to learn account representations using neighboring account information.

The system identifies potentially suspicious account groups and provides investigation tools to examine their relationships.

## 2. Key Features

- **Transaction Data Upload:** Upload transaction CSV files or use built-in synthetic demonstration data.
- **Graph Construction:** Represent accounts as nodes and financial transactions as edges.
- **GraphSAGE Detection:** Apply a PyTorch-based GraphSAGE model for account-level fraud-risk scoring.
- **Fraud Ring Detection:** Identify suspicious connected components and inspect their account relationships.
- **Graph Explorer:** Explore account connections and trace shortest paths.
- **Risk Threshold Adjustment:** Adjust the fraud classification threshold.
- **Model Comparison:** Compare GraphSAGE against a Random Forest non-graph baseline.
- **Model Evaluation:** View precision, recall, F1-score and average precision.
- **Hard-Negative Analysis:** Examine legitimate high-activity accounts that may be incorrectly flagged.
- **Investigation Audit Log:** Save alerts and record Confirmed, Dismissed or Pending investigator decisions.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Interactive web dashboard |
| PyTorch | Deep learning implementation |
| GraphSAGE | Graph neural network |
| NetworkX | Graph construction and analysis |
| Pandas | Transaction data processing |
| NumPy | Numerical operations |
| Scikit-learn | Random Forest and evaluation metrics |
| Plotly | Interactive charts and visualizations |
| SQLite | Investigation alert logging |

## 4. System Architecture

```mermaid
flowchart TD
    A[Transaction CSV / Synthetic Data] --> B[Data Validation and Preprocessing]
    B --> C[Account Graph Construction]
    C --> D[Account and Relationship Features]
    D --> E[GraphSAGE Model]
    E --> F[Account Fraud Risk Scores]
    F --> G[Fraud Threshold]
    G --> H[Potential Fraud Ring Detection]
    H --> I[Investigation and Evidence]
    I --> J[Streamlit Dashboard]
    J --> K[SQLite Audit Log]
    D --> L[Random Forest Baseline]
    L --> M[Model Comparison]
```

## 5. Project Workflow

1. **Data Collection:** Load transaction data from a CSV file or select the synthetic demo.
2. **Data Preprocessing:** Validate transaction columns and prepare account identifiers and numerical features.
3. **Graph Construction:** Build account relationships using transaction sender and receiver information.
4. **Feature Extraction:** Prepare account and graph-related features.
5. **GraphSAGE Training:** Learn account representations using graph neighborhood information.
6. **Fraud Prediction:** Calculate account-level fraud-risk scores.
7. **Fraud Ring Detection:** Group suspicious connected accounts for further investigation.
8. **Model Evaluation:** Evaluate GraphSAGE and compare it with Random Forest.
9. **Investigation:** Inspect suspicious groups, trace paths and record investigator decisions.

## 6. GraphSAGE Algorithm

GraphSAGE (Graph Sample and Aggregate) is the main graph learning algorithm used in FRAUDNET AI.

It learns account representations by combining information from an account and its neighboring nodes.

The main operations are:

1. Neighbor sampling.
2. Feature aggregation.
3. Representation update.
4. Account-level prediction.

The model uses PyTorch for its implementation.

A Random Forest model is also included as a conventional machine learning baseline to evaluate the value of graph-based learning.

## 7. Dataset

The application supports transaction datasets with the following columns.

### Required columns

| Column | Description |
|---|---|
| `nameOrig` | Sender account identifier |
| `nameDest` | Receiver account identifier |
| `amount` | Transaction amount |

### Optional columns

| Column | Description |
|---|---|
| `step` | Transaction time-step |
| `type` | Transaction type |
| `isFraud` | Transaction fraud label (1 = fraud, 0 = legitimate) |

PaySim-style transaction CSV files are supported.

### Dataset processing limits

To manage memory consumption, the application provides configurable graph sampling.

- Default account limit: 1,000.
- Default transaction sampling limit: 30,000.

The model therefore analyzes a bounded dataset sample rather than automatically processing every transaction in a large file.

**Note:** Upload your dataset through the Streamlit application. Do not commit large or sensitive financial datasets to this public repository.

## 8. Streamlit Dashboard Modules

The application contains the following modules:

| Module | Functionality |
|---|---|
| Overview | Summary of detection results and statistics |
| Fraud Rings | Inspect suspicious account groups |
| Graph Explorer | Explore connections and shortest paths |
| Model Evaluation | Compare GraphSAGE and Random Forest |
| Audit Log | Review alerts and investigator decisions |
| Data Dictionary | Understand dataset fields |

## 9. Installation and Local Execution

### Prerequisites

- Python 3.10 or 3.11
- Git
- Internet connection

### Step 1: Clone the repository

```bash
git clone https://github.com/kasireddymukesh/FRAUDNET-AI.git
cd FRAUDNET-AI
```

### Step 2: Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Run the application

```powershell
python -m streamlit run app.py
```

### Step 5: Open the dashboard

Visit:

```text
http://localhost:8501
```

Keep the terminal running while using the application.

## 10. Deploy on Streamlit Community Cloud

FRAUDNET AI can be deployed through Streamlit Community Cloud using its GitHub repository.

1. Open https://share.streamlit.io/
2. Sign in using GitHub.
3. Select **Create app**.
4. Select the repository:

   `kasireddymukesh/FRAUDNET-AI`

5. Select branch: `main`.
6. Set the main file path to `app.py`.
7. Configure the Python version compatible with the dependencies.
8. Click **Deploy**.

Streamlit Community Cloud will install dependencies from `requirements.txt` and launch the application.

After successful deployment, add the public application URL to this README.

## 11. Model Evaluation

FRAUDNET AI uses the following evaluation metrics:

- **Precision:** Measures the proportion of predicted positive accounts that are positive in the evaluation labels.
- **Recall:** Measures the proportion of positive evaluation accounts detected by the model.
- **F1-score:** Combines precision and recall.
- **Average Precision:** Evaluates the quality of positive-class ranking across thresholds.

The system also compares GraphSAGE with a Random Forest baseline and provides threshold-based performance analysis.

## 12. Important Limitations

This project is a hackathon demonstration prototype, not a production banking fraud detection system.

1. PaySim does not provide verified real-world device or beneficiary identifiers.
2. Device and beneficiary relationships in the prototype use synthetic proxies.
3. Account-level labels are derived from transaction-level fraud labels. They are not independently verified account or fraud-ring ground truth.
4. Fraud-risk predictions are indicators for investigation, not proof of criminal activity.
5. Graph sampling limits the amount of data processed in one run.
6. Model evaluation results depend on the dataset, sampling and label-generation methodology.
7. The SQLite investigation log is prototype storage; persistent production deployment requires a durable database.

## 13. Suggested Demonstration

For a hackathon presentation:

1. Launch the Streamlit dashboard.
2. Select the built-in synthetic demo.
3. Run graph detection.
4. Open Fraud Rings and inspect suspicious groups.
5. Use Graph Explorer to trace account relationships.
6. Open Model Evaluation and compare GraphSAGE with Random Forest.
7. Adjust the risk threshold and observe the results.
8. Save an alert and update its investigation status.
9. Upload a PaySim-style CSV and repeat the analysis.

## 14. Future Enhancements

- Integrate real device and beneficiary identifiers from appropriate data sources.
- Implement scalable graph processing for larger transaction networks.
- Explore heterogeneous graph neural networks.
- Improve explainability with node and edge contribution analysis.
- Integrate persistent database storage.
- Add real-time transaction monitoring.
- Improve model validation using independently verified fraud-ring labels.

## 15. Repository Structure

```text
FRAUDNET-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   └── core.py
│
└── outputs/
```

## 16. License

This repository is intended for educational, research and hackathon demonstration purposes. Add an appropriate open-source license before granting reuse rights.

---

**FRAUDNET AI — Discovering suspicious financial networks through Graph Intelligence.**
