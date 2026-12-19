import argparse
import io
import warnings
from pathlib import Path

import joblib
import numpy as np
import plotly.graph_objects as go
import shap
from plotly.subplots import make_subplots

from preprocess import ROOT, load_features, split_data

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

MODEL_FILE = ROOT / "results" / "model" / "model.pkl"
OUTPUT_DIR = ROOT / "results" / "clients_outputs"

KEY_VARIABLES = {
    "AGE_YEARS": "Age (years)",
    "YEARS_EMPLOYED": "Years employed",
    "CNT_CHILDREN": "Number of children",
    "CNT_FAM_MEMBERS": "Family members",
    "AMT_INCOME_TOTAL": "Yearly income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Loan annuity (payment per period)",
    "AMT_GOODS_PRICE": "Price of the goods financed",
    "CREDIT_INCOME_RATIO": "Loan amount / income",
    "ANNUITY_INCOME_RATIO": "Annuity / income",
    "EXT_SOURCE_1": "External score 1",
    "EXT_SOURCE_2": "External score 2",
    "EXT_SOURCE_3": "External score 3",
    "BUREAU_SK_ID_BUREAU_COUNT": "Loans at other institutions",
    "PREV_SK_ID_PREV_COUNT": "Previous applications at Home Credit",
    "INST_IS_LATE_MEAN": "Share of late instalments (past loans)",
}
HISTOGRAM_VARIABLES = ["AGE_YEARS", "YEARS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "EXT_SOURCE_3"]

def load_model():
    saved = joblib.load(MODEL_FILE)
    return saved["model"], saved["features"]

#Return the probability of default and the SHAP explanation of it
def score_client(model, feature_names, client_row):
    X = client_row[feature_names].to_frame().T.astype("float32")
    probability = model.predict_proba(X)[0, 1]

    #calculate contributions for each feature
    explainer = shap.TreeExplainer(model) 
    values = explainer.shap_values(X)
    if isinstance(values, list):  # older SHAP versions return one array per class
        values = values[1]
    # SHAP works in log-odds: base_value + sum(contributions) = log-odds of the score
    contributions = np.array(values).reshape(-1)
    base_value = float(np.array(explainer.expected_value).reshape(-1)[-1])

    # Check: the force plot ends at the same score as the model
    plot_score = 1 / (1 + np.exp(-(base_value + contributions.sum()))) #sigmoid
    assert abs(plot_score - probability) < 1e-4, "SHAP and model scores differ"
    return probability, contributions, base_value

def force_plot_html(base_value, contributions, client_row, feature_names):
    plot = shap.force_plot(
        base_value, contributions, client_row[feature_names].values, feature_names=feature_names, link="logit"
    )
    buffer = io.StringIO()
    shap.save_html(buffer, plot, full_html=False)
    return buffer.getvalue()

def top_reasons_figure(contributions, client_row, feature_names, top=10):
    #red pushes the risk up, blue pushes the risk down
    order = np.argsort(-np.abs(contributions))[:top][::-1]  # biggest at the top
    names = [f"{feature_names[i]} = {client_row[feature_names[i]]:.3g}" for i in order]
    values = contributions[order]
    colors = ["crimson" if v > 0 else "royalblue" for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors))
    fig.update_layout(
        title="Top 10 reasons for this score (SHAP value, log-odds scale)",
        xaxis_title="Pushes default risk down  <---  0  --->  pushes default risk up",
        height=450,
        margin=dict(l=300),
    )
    return fig

def format_value(value):
    return "missing" if np.isnan(value) else f"{value:,.2f}"

def key_variables_figure(client_row, reference):
    repaid = reference[reference["TARGET"] == 0]
    defaulted = reference[reference["TARGET"] == 1]
    columns = list(KEY_VARIABLES)
    table = go.Table(
        header=dict(values=["Variable", "This client", "Median: all clients", "Median: repaid", "Median: defaulted"]),
        cells=dict(
            values=[
                list(KEY_VARIABLES.values()),
                [format_value(client_row[c]) for c in columns],
                [format_value(reference[c].median()) for c in columns],
                [format_value(repaid[c].median()) for c in columns],
                [format_value(defaulted[c].median()) for c in columns],
            ],
            align="left",
        ),
    )
    fig = go.Figure(table)
    fig.update_layout(title="Key variables describing the client and the loan (raw values)", height=650)
    return fig

def percentile_figure(client_row, reference):
    percentiles = []
    for column in KEY_VARIABLES:
        others = reference[column].dropna()
        value = client_row[column]
        percentiles.append(np.nan if np.isnan(value) else 100 * (others < value).mean())
    fig = go.Figure(go.Bar(x=percentiles, y=list(KEY_VARIABLES.values()), orientation="h", marker_color="darkorange"))
    fig.add_vline(x=50, line_dash="dash", annotation_text="typical client")
    fig.update_layout(
        title="This client compared with other clients (missing value = no bar)",
        xaxis=dict(title="Percentile: % of other clients with a lower value", range=[0, 100]),
        height=650,
        margin=dict(l=280),
    )
    return fig

def histogram_figure(client_row, reference):
    fig = make_subplots(rows=2, cols=3, subplot_titles=[KEY_VARIABLES[c] for c in HISTOGRAM_VARIABLES])
    for i, column in enumerate(HISTOGRAM_VARIABLES):
        row, col = i // 3 + 1, i % 3 + 1
        values = reference[column].dropna()
        values = values[values.between(values.quantile(0.01), values.quantile(0.99))]  # hide extreme outliers
        counts, edges = np.histogram(values, bins=40)  # count first: keeps the HTML file small
        centers = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Bar(x=centers, y=counts, marker_color="lightgray", showlegend=False), row=row, col=col)
        if not np.isnan(client_row[column]):
            fig.add_vline(x=client_row[column], line_color="red", line_width=3, row=row, col=col)
    fig.update_layout(title="Distribution of other clients (red line = this client)", height=600)
    return fig

def create_report(client_id, features, model, feature_names, reference, out_file, note=""):
    client_row = features.loc[client_id]
    probability, contributions, base_value = score_client(model, feature_names, client_row)

    if np.isnan(client_row["TARGET"]):
        outcome = "unknown (client from the Kaggle test set)"
    else:
        outcome = "DEFAULTED" if client_row["TARGET"] == 1 else "repaid the loan"

    figures = [
        top_reasons_figure(contributions, client_row, feature_names),
        key_variables_figure(client_row, reference),
        percentile_figure(client_row, reference),
        histogram_figure(client_row, reference),
    ]
    figure_html = "".join(fig.to_html(full_html=False, include_plotlyjs=(i == 0)) for i, fig in enumerate(figures))

    average_score = 1 / (1 + np.exp(-base_value))
    html = f"""<html><head><meta charset="utf-8"><title>Client {client_id}</title></head>
        <body style="font-family: sans-serif; margin: 30px">
        <h1>Client {client_id}</h1>
        <h2>Probability of default (score): {probability:.1%}</h2>
        <p>Real outcome: <b>{outcome}</b></p>
        <p>{note}</p>
        <h3>SHAP force plot</h3>
        <p>The plot starts from the base value ({average_score:.1%}, the model's typical score before it looks at the client). Red variables push the
        score up (more risk), blue variables push it down. It ends at this client's score, which is the same score the model
        returns.</p>
        {force_plot_html(base_value, contributions, client_row, feature_names)}
        {figure_html}
        </body></html>"""
    out_file.write_text(html, encoding="utf-8")
    return probability

def main():
    parser = argparse.ArgumentParser(description="Score a client and explain the score.")
    parser.add_argument("client_id", type=int, help="SK_ID_CURR of the client")
    parser.add_argument("--out", help="HTML file to write (default: results/clients_outputs/client_<id>.html)")
    args = parser.parse_args()

    model, feature_names = load_model()
    features = load_features()
    train, _, _ = split_data(features)  # "other clients" = the training clients
    out_file = Path(args.out) if args.out else OUTPUT_DIR / f"client_{args.client_id}.html"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    probability = create_report(args.client_id, features, model, feature_names, train, out_file)
    print(f"Client {args.client_id}: probability of default = {probability:.1%}")
    print("Report saved to", out_file)

if __name__ == "__main__":
    main()
