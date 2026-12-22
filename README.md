# FRAUDNET AI

Graph Neural Network-based Financial Fraud Ring Detection & Investigation Platform.

## Run locally (Windows)
1. Install Python 3.10 or 3.11 and Git.
2. Open this folder in VS Code.
3. Create and activate an environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Launch:
   ```powershell
   streamlit run app.py
   ```
6. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Data
Choose the built-in synthetic demo or upload a transaction CSV. The sidebar caps the graph to a configurable number of accounts (default 1,000) and 30,000 sampled transactions so the dense adjacency used by this hackathon GraphSAGE implementation does not exhaust memory on full PaySim. Minimum columns:
- `nameOrig`: source account
- `nameDest`: destination account
- `amount`: transaction amount

Optional columns: `step`, `type`, `isFraud`.

PaySim columns are supported directly. If your file is `transactions_full.csv`, it can be uploaded from the sidebar. Do not commit a large or sensitive dataset to GitHub.

## What is implemented
1. Account, device-proxy, beneficiary-proxy and transaction relationship graph.
2. Native-PyTorch GraphSAGE node scoring.
3. Reproducible synthetic fraud rings and legitimate high-activity hard negatives.
4. Upload and demo data selection.
5. Suspicious connected-component ring inspection, edge evidence and shortest-path tracing.
6. Precision, recall, F1 and average precision; Random Forest non-graph baseline.
7. Adjustable threshold and threshold/precision/recall table.
8. Hard-negative false-positive review.
9. SQLite alert log with timestamp and Confirmed/Dismissed/Pending investigator status.

## Important limitations
PaySim does not contain real device or beneficiary identifiers. This prototype creates clearly marked synthetic proxies for demonstrating heterogeneous graph structure. Account labels are derived from transaction-level `isFraud` labels. This is not proof of real fraud rings and is not validated for production banking use. The demo is designed for hackathon demonstration and reproducible evaluation.

## Suggested demo
1. Start with the synthetic demo and click Run graph detection.
2. Open Fraud rings and inspect a ring's members and edge evidence.
3. Open Graph explorer and trace a path between accounts.
4. Open Model evaluation to compare GraphSAGE with Random Forest and inspect threshold trade-offs.
5. Save a ring alert, then mark it Confirmed or Dismissed in Audit log.
6. Upload PaySim CSV and repeat. Explain that PaySim's transaction fraud labels are projected to accounts.
