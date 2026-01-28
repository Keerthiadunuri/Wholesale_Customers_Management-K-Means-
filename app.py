import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# --------------------------------------------------
# Title & Description
# --------------------------------------------------
st.title("🟢 Customer Segmentation Dashboard")
st.write(
    "This system uses **K-Means Clustering** to group customers based on their "
    "purchasing behavior and similarities."
)
st.markdown("👉 *DiscovWer hidden customer groups without predefined labels.*")

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
df = pd.read_csv("Wholesale customers data.csv")

# Spending features only
spending_features = [
    'Fresh', 'Milk', 'Grocery',
    'Frozen', 'Detergents_Paper', 'Delicassen'
]

# --------------------------------------------------
# Sidebar – Input Section
# --------------------------------------------------
st.sidebar.header("🔧 Clustering Controls")

feature_1 = st.sidebar.selectbox(
    "Select Feature 1", spending_features
)

feature_2 = st.sidebar.selectbox(
    "Select Feature 2", spending_features, index=1
)

k = st.sidebar.slider(
    "Number of Clusters (K)", min_value=2, max_value=10, value=3
)

random_state = st.sidebar.number_input(
    "Random State (optional)", value=42, step=1
)

run_clustering = st.sidebar.button("🟦 Run Clustering")

# --------------------------------------------------
# Run Clustering
# --------------------------------------------------
if run_clustering:

    # -----------------------------
    # Data Preparation
    # -----------------------------
    X = df[spending_features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # -----------------------------
    # K-Means Model
    # -----------------------------
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    clusters = kmeans.fit_predict(X_scaled)

    df["Cluster"] = clusters

    # -----------------------------
    # Visualization Section
    # -----------------------------
    st.subheader("📈 Customer Clusters Visualization")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        df[feature_1],
        df[feature_2],
        c=df["Cluster"],
        cmap="viridis",
        s=60
    )

    # Plot cluster centers (inverse transform to original scale)
    centers = scaler.inverse_transform(kmeans.cluster_centers_)

    ax.scatter(
        centers[:, spending_features.index(feature_1)],
        centers[:, spending_features.index(feature_2)],
        s=300,
        c="red",
        marker="X",
        label="Cluster Centers"
    )

    ax.set_xlabel(feature_1)
    ax.set_ylabel(feature_2)
    ax.set_title("Customer Segmentation using K-Means")
    ax.legend()

    st.pyplot(fig)

    # -----------------------------
    # Cluster Summary Section
    # -----------------------------
    st.subheader("📊 Cluster Summary")

    summary = (
        df.groupby("Cluster")
        .agg(
        Count=(feature_1, "count"),
        Avg_Feature_1=(feature_1, "mean"),
        Avg_Feature_2=(feature_2, "mean")
    )
    .reset_index()
)


    st.dataframe(summary)

    # -----------------------------
    # Business Interpretation Section
    # -----------------------------
    st.subheader("💡 Business Interpretation")

    for cluster_id in sorted(df["Cluster"].unique()):
        avg1 = summary.loc[summary["Cluster"] == cluster_id, "Avg_Feature_1"].values[0]
        avg2 = summary.loc[summary["Cluster"] == cluster_id, "Avg_Feature_2"].values[0]

        st.write(
            f"🟢 **Cluster {cluster_id}**: Customers with similar spending patterns in "
            f"**{feature_1}** and **{feature_2}** "
            f"(average spend ≈ {avg1:.1f}, {avg2:.1f})."
        )

    # -----------------------------
    # User Guidance / Insight Box
    # -----------------------------
    st.info(
        "Customers in the same cluster exhibit similar purchasing behaviour "
        "and can be targeted with similar business strategies."
    )

else:
    st.warning("⬅️ Select features, choose K, and click **Run Clustering** to begin.")
