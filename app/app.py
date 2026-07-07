"""
app.py
------
Main Streamlit application for Customer Segmentation.

Users can:
- Upload their own transaction CSV (same schema as Online Retail II)
- View data preview and EDA
- See predicted customer segments (Champions / Loyal / At Risk / Lost)
- View visualizations of segment distribution and RFM profiles
- Read business insights and recommended actions per segment
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_artifacts, process_uploaded_file, get_segment_insight

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
)

# ---- Cache model artifacts so they load once per session ----
@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def load_default_data():
    """Fallback demo data so the app is explorable without an upload."""
    return pd.read_csv("data/processed/rfm_with_clusters.csv")


def main():
    st.title("📊 Customer Segmentation Dashboard")
    st.markdown(
        "Segment customers using **RFM analysis (Recency, Frequency, Monetary)** "
        "and **KMeans clustering** to identify Champions, Loyal Customers, At-Risk, "
        "and Low-Value segments — with actionable business recommendations."
    )

    model, scaler, cluster_labels, feature_cols = get_artifacts()

    st.sidebar.header("Upload Your Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload a transactions CSV (columns: Invoice, StockCode, Description, "
        "Quantity, InvoiceDate, Price/UnitPrice, Customer ID, Country)",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")
            with st.spinner("Processing data and predicting segments..."):
                rfm = process_uploaded_file(raw_df, model, scaler, cluster_labels, feature_cols)
            st.sidebar.success(f"Processed {len(rfm)} customers.")
            data_source = "your uploaded data"
        except Exception as e:
            st.sidebar.error(f"Error processing file: {e}")
            st.stop()
    else:
        st.sidebar.info("No file uploaded — showing demo results from the training dataset.")
        rfm = load_default_data()
        data_source = "demo data (Online Retail II)"

    st.subheader(f"Results — {data_source}")

    # ---- KPI cards ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", len(rfm))
    col2.metric("Avg Recency (days)", round(rfm["Recency"].mean(), 1))
    col3.metric("Avg Frequency", round(rfm["Frequency"].mean(), 1))
    col4.metric("Avg Monetary ($)", f"{rfm['Monetary'].mean():,.0f}")

    st.divider()

    # ---- Segment distribution ----
    st.subheader("Segment Distribution")
    seg_counts = rfm["Segment"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Count"]

    col_a, col_b = st.columns([1, 1])
    with col_a:
        fig_pie = px.pie(
            seg_counts, names="Segment", values="Count",
            title="Customer Segments Share", hole=0.4,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_bar = px.bar(
            seg_counts, x="Segment", y="Count", color="Segment",
            title="Customer Count per Segment",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ---- RFM scatter / profile ----
    st.subheader("RFM Profile by Segment")
    fig_scatter = px.scatter(
        rfm, x="Recency", y="Monetary", size="Frequency", color="Segment",
        hover_data=["Frequency"],
        title="Recency vs Monetary (bubble size = Frequency)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    avg_profile = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(1)
    st.dataframe(avg_profile, use_container_width=True)

    st.divider()

    # ---- Business insights ----
    st.subheader("Business Insights & Recommended Actions")
    for segment in rfm["Segment"].unique():
        with st.expander(f"🔹 {segment} ({(rfm['Segment'] == segment).sum()} customers)"):
            st.write(get_segment_insight(segment))

    st.divider()

    # ---- Raw data + download ----
    st.subheader("Segmented Customer Data")
    st.dataframe(rfm, use_container_width=True)

    csv = rfm.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Segmented Data as CSV",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
