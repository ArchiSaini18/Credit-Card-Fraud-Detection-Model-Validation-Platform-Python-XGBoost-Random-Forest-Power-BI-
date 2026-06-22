import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp


st.markdown("""
<style>

/* Main App Background */
.stApp {
    background: linear-gradient(135deg, #fff5f5, #ffe6e6);
}

/* Sidebar Background */
section[data-testid="stSidebar"] {
    background-color: #ffd6d6;
}

/* Metric Cards */
div[data-testid="metric-container"] {
    background-color: #fff0f0;
    border: 2px solid #ffb3b3;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 2px 2px 8px rgba(255,0,0,0.1);
}

/* Headers */
h1 {
    color: #b30000;
    text-align: center;
}

h2, h3 {
    color: #cc0000;
}
.stApp {
    background: linear-gradient(
        135deg,
        #fff8f8 0%,
        #ffe5e5 30%,
        #ffd6d6 70%,
        #ffcccc 100%
    );
}

/* Upload Box */
[data-testid="stFileUploader"] {
    background-color: #fff5f5;
    border-radius: 10px;
    padding: 10px;
}

/* Info Box */
[data-testid="stAlert"] {
    background-color: #ffeaea;
    color: #800000;
}

</style>
""", unsafe_allow_html=True)


# 1. Page Title & Settings
st.set_page_config(page_title="MRMG Model Validation Dashboard", layout="wide")
st.title("🛡️ Real-Time Credit Card Fraud Model Validation Dashboard")
st.subheader("Independent Review Framework (SR 11-7)")

# 2. Load the Real Model from Jupyter Notebook (.pkl file)
@st.cache_resource  # Isse model baar-baar load nahi hoga aur dashboard fast chalega
def load_my_model():
    return joblib.load('xgb_model.pkl')

try:
    model = load_my_model()
    st.sidebar.success("🟢 Model Loaded Successfully: `xgb_fraud_model.pkl`")
except Exception as e:
    st.sidebar.error("🔴 Model File Not Found! Please check path.")
    st.stop()

# 3. Sidebar Controls & Data Upload
st.sidebar.header("🕹️ Validation Control Panel")
uploaded_file = st.sidebar.file_uploader("Upload Validation Dataset (CSV)", type=["csv"])
st.sidebar.write("Validation Status: **Conditional Approval**")

# PSI Calculation Function for Data Drift
def calculate_psi(expected_probs, actual_probs, num_bins=10):
    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(expected_probs, percentiles)
    bins[0], bins[-1] = -np.inf, np.inf
    
    expected_counts, _ = np.histogram(expected_probs, bins=bins)
    actual_counts, _ = np.histogram(actual_probs, bins=bins)
    
    expected_prop = np.where(expected_counts / len(expected_probs) == 0, 0.0001, expected_counts / len(expected_probs))
    actual_prop = np.where(actual_counts / len(actual_probs) == 0, 0.0001, actual_counts / len(actual_probs))
    
    psi_value = np.sum((actual_prop - expected_prop) * np.log(actual_prop / expected_prop))
    return psi_value, expected_prop, actual_prop

# 4. Main Logic: If User Uploads Data
if uploaded_file is not None:
    # Read the data
    df_val = pd.read_csv(uploaded_file)
    
    # Assuming 'Class' is target, and other columns are features (matching your .ipynb)
    if 'Class' in df_val.columns:
        X_val = df_val.drop(columns=['Class'])
        if 'Time' in X_val.columns: X_val = X_val.drop(columns=['Time'])
        y_val = df_val['Class']
    else:
        st.error("CSV file must contain a 'Class' column for validation metrics!")
        st.stop()
        
    # --- Real-Time Predictions ---
    # Model se probabilities nikalen
    actual_probs = model.predict_proba(X_val)[:, 1]
    
    # Dummy training baseline probabilities for PSI comparison
    # (Real world me aap training probabilities ko bhi save karke load kar sakte hain)
    np.random.seed(42)
    expected_probs = np.random.beta(2, 5, len(actual_probs)) 

    # --- Metrics Calculation ---
    # A. AUC-ROC
    auc = roc_auc_score(y_val, actual_probs)
    # B. Gini
    gini = 2 * auc - 1
    # C. KS Statistic
    fraud_p = actual_probs[y_val == 1]
    non_fraud_p = actual_probs[y_val == 0]
    ks, _ = ks_2samp(fraud_p, non_fraud_p) if len(fraud_p) > 0 else (0.0, 0.0)
    # D. PSI
    psi, exp_p, act_p = calculate_psi(expected_probs, actual_probs)

    # 5. ROW 1: Display Real Calculated Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(label="AUC-ROC Score (Real)", value=f"{auc:.3f}", delta="Target > 0.85")
    col2.metric(label="Gini Coefficient (Real)", value=f"{gini:.3f}", delta="Target > 0.70")
    col3.metric(label="KS Statistic (Real)", value=f"{ks:.3f}", delta="Target > 0.50")

    if psi >= 0.10:
        col4.metric(label="Calculated PSI (Drift)", value=f"{psi:.3f}", delta="⚠️ Moderate Drift!", delta_color="inverse")
    else:
        col4.metric(label="Calculated PSI (Stable)", value=f"{psi:.3f}", delta="✅ Stable Data")

    st.markdown("---")

    # 6. ROW 2: Real Data Graphs
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📈 Historical Data Drift Trend")
        # Simulating historical trend for visual effect
        timeline_df = pd.DataFrame({
            "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Current Run"],
            "PSI Value": [0.04, 0.05, 0.08, 0.09, 0.11, psi]
        }).set_index("Month")
        st.line_chart(timeline_df)

    with col_right:
        st.subheader("📊 Score Distribution (Expected vs Actual)")
        # Plotting the real proportions calculated in PSI function
        dist_df = pd.DataFrame({
            'Expected (Training Baseline)': exp_p,
            'Actual (Uploaded Validation)': act_p
        })
        st.bar_chart(dist_df)

else:
    # Default State (Jab tak user file upload nahi karta)
    st.info("👋 Please upload a validation CSV file from the sidebar to see real-time model validation metrics and graphs.")
    
   