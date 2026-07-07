# 📊 Customer Segmentation using RFM Analysis & KMeans Clustering

A production-style, end-to-end machine learning project that segments e-commerce customers into actionable business groups (**Champions, Loyal Customers, At Risk, Lost/Low-Value**) using **RFM (Recency, Frequency, Monetary) analysis** and **KMeans clustering** — deployed as an interactive Streamlit web app.

🔗 **Live Demo:** [Add your deployed Streamlit Cloud link here]

---

## 🚀 Overview

Businesses often treat all customers the same, wasting marketing budget on low-value customers while under-investing in high-value ones. This project builds a full ML pipeline that:

1. Cleans raw transactional data
2. Engineers RFM features per customer
3. Clusters customers using KMeans (with data-driven + business-justified k selection)
4. Labels clusters into human-readable business segments
5. Serves predictions and insights through an interactive Streamlit dashboard where users can upload their own transaction data

---

## 🧠 Key Design Decisions

- **Dataset:** [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii) — ~1M real e-commerce transactions (2009–2011), more resume-worthy than toy datasets like Mall Customers.
- **Feature engineering:** RFM (Recency, Frequency, Monetary) — the industry-standard technique for customer segmentation on transactional data.
- **Outlier handling:** IQR-based outlier removal on RFM features before clustering, since KMeans is sensitive to extreme values.
- **Clustering algorithm:** KMeans, evaluated via the Elbow method and Silhouette score across k=2–10.
- **Choice of k:** While k=2 gave the highest silhouette score (0.455), it produced a business-useless split ("big spenders vs. everyone else"). **k=4 was chosen deliberately** (silhouette=0.408, still strong) to produce interpretable, actionable segments — a practical example of balancing statistical optimality with business value.
- **Segment labeling:** Cluster IDs are programmatically mapped to business labels based on each cluster's average RFM profile (highest monetary+lowest recency → Champions, etc.), so the app never shows meaningless "Cluster 0/1/2/3" labels.

---

## 📁 Project Structure

```
customer-segmentation/
├── data/
│   ├── raw/                     # Original dataset (not committed to git)
│   └── processed/               # Cleaned data, RFM features, clustered output
├── models/                      # Saved model artifacts
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   ├── cluster_labels.json
│   └── feature_columns.json
├── src/                         # Core ML pipeline (modular, reusable)
│   ├── data_loader.py           # Load + clean raw transaction data
│   ├── feature_engineering.py   # RFM computation + outlier removal
│   ├── clustering.py            # Scaling, k-selection, KMeans training
│   └── train.py                 # End-to-end training pipeline (entry point)
├── app/                         # Streamlit web application
│   ├── app.py                   # Main dashboard
│   └── utils.py                 # Model loading + prediction helpers
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Data processing:** pandas, numpy
- **ML:** scikit-learn (KMeans, StandardScaler, silhouette_score)
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web app:** Streamlit
- **Model persistence:** joblib

---

## ⚙️ How It Works (Pipeline)

1. **`data_loader.py`** — Loads raw CSV/Excel, drops cancelled orders and missing CustomerIDs, computes `TotalPrice`.
2. **`feature_engineering.py`** — Aggregates transactions into per-customer RFM features, removes outliers via IQR.
3. **`clustering.py`** — Scales features with `StandardScaler`, evaluates k=2–10 with Elbow/Silhouette, trains final KMeans.
4. **`train.py`** — Orchestrates the full pipeline end-to-end and saves reusable artifacts to `/models`.
5. **`app/app.py`** — Loads saved artifacts, lets users upload their own data (or view demo results), and displays KPIs, visualizations, and business recommendations per segment.

---

## 💻 Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/customer-segmentation.git
cd customer-segmentation

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset (see below) and place it at:
#    data/raw/online_retail_II.csv

# 5. Run the training pipeline
python src/train.py

# 6. Launch the Streamlit app
streamlit run app/app.py
```

### Dataset

Download from Kaggle: [Online Retail II UCI](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
Place the CSV at `data/raw/online_retail_II.csv`.

---

## 📈 Results

| Metric | Value |
|---|---|
| Customers analyzed | ~4,300 (after outlier removal) |
| Clusters (k) | 4 |
| Silhouette score | 0.408 |

**Segments identified:**

| Segment | Description | Recommended Action |
|---|---|---|
| **Champions** | Recent, frequent, high spend | Reward with loyalty perks & early access |
| **Loyal Customers** | Frequent repeat buyers | Upsell/cross-sell opportunities |
| **At Risk** | Haven't purchased recently | Win-back campaigns, targeted discounts |
| **Lost / Low-Value** | Low engagement & spend | Low-cost automated re-engagement |

---

## 🌐 Deployment

This app is deployed on **Streamlit Community Cloud**. See deployment steps in the project setup guide.

---

## 🔮 Future Improvements

- Add additional clustering algorithms (DBSCAN, Hierarchical) for comparison
- Add cohort-based retention analysis
- Support scheduled retraining on new data
- Add authentication for multi-user business use

---

## 📄 License

MIT License — feel free to use this project as a learning reference.
