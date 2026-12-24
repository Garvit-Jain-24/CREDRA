import streamlit as st

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CREDIQ | Credit Risk Analyzer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# HEADER
# --------------------------------

st.title("💳 CREDIQ")
st.subheader("AI-Powered Credit Risk Analyzer")

st.divider()

# --------------------------------
# INTRODUCTION
# --------------------------------

st.header("Welcome to CREDIQ")

st.write(
    """
    CREDIQ is an intelligent credit risk analysis platform
    designed to evaluate borrower creditworthiness using
    Machine Learning.

    Our platform aims to provide reliable credit risk
    predictions, borrower insights and portfolio analytics.
    """
)

# --------------------------------
# DASHBOARD METRICS
# --------------------------------

st.header("Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Total Applications",
        value="0"
    )

with col2:
    st.metric(
        label="High Risk Borrowers",
        value="0"
    )

with col3:
    st.metric(
        label="Model Accuracy",
        value="Not Available"
    )

st.divider()

# --------------------------------
# DEVELOPMENT STATUS
# --------------------------------

st.info(
    "CREDIQ is currently under development. "
    "Machine Learning integration is coming soon."
)