import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "results" / "clients_outputs"
sys.path.insert(0, str(ROOT / "scripts"))

REPORTS = {
    "Correct prediction (training client)": "client1_correct_train.html",
    "Wrong prediction (training client)": "client2_wrong_train.html",
    "Kaggle test client (outcome unknown)": "client_test.html",
}

@st.cache_resource
def load_scoring_data():
    from explain import load_model
    from preprocess import load_features, split_data

    model, feature_names = load_model()
    features = load_features()
    train, _, _ = split_data(features)
    return model, feature_names, features, train

st.set_page_config(page_title="Credit scoring dashboard", layout="wide")
st.title("Credit scoring dashboard")
st.write("Explore the client's probability of default and the reasons behind the score.")

view = st.sidebar.radio("Choose a view", ["Example client reports", "Score a client"])

if view == "Example client reports":
    selected = st.selectbox("Choose a client report", list(REPORTS))
    report_path = REPORTS_DIR / REPORTS[selected]
    if report_path.is_file():
        st.iframe(report_path, alt="Interactive client report")
    else:
        st.error(f"Report not found: {report_path.name}. Run `python scripts/client_reports.py` from the project root.")
else:
    st.write("Enter an SK_ID_CURR from the training or Kaggle test data.")
    with st.form("client_form"):
        client_id = st.number_input("Client ID", min_value=0, value=100001, step=1)
        submitted = st.form_submit_button("Show score")

    if submitted:
        import numpy as np

        from explain import (
            force_plot_html,
            histogram_figure,
            key_variables_figure,
            percentile_figure,
            score_client,
            top_reasons_figure,
        )

        try:
            with st.spinner("Loading model and client data..."):
                model, feature_names, features, train = load_scoring_data()
        except FileNotFoundError as error:
            st.error(f"Required model or data file not found: {error}. Run `python scripts/train.py` first.")
            st.stop()

        if client_id not in features.index:
            st.error("Client not found. Please enter a valid client ID.")
        else:
            client_row = features.loc[client_id]
            probability, contributions, base_value = score_client(model, feature_names, client_row)

            if np.isnan(client_row["TARGET"]):
                outcome = "unknown (Kaggle test client)"
            else:
                outcome = "DEFAULTED" if client_row["TARGET"] == 1 else "repaid the loan"

            st.header(f"Client {client_id}")
            st.metric("Probability of default", f"{probability:.1%}")
            st.write(f"Real outcome: **{outcome}**")
            st.subheader("SHAP force plot")
            st.write("Red variables push the score up; blue variables push it down.")
            st.iframe(
                force_plot_html(base_value, contributions, client_row, feature_names),
                height=220,
                alt="SHAP force plot",
            )
            st.plotly_chart(top_reasons_figure(contributions, client_row, feature_names), width="stretch")
            st.plotly_chart(key_variables_figure(client_row, train), width="stretch")
            st.plotly_chart(percentile_figure(client_row, train), width="stretch")
            st.plotly_chart(histogram_figure(client_row, train), width="stretch")
