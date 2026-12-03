import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Bank Retention Analytics", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("European_Bank.csv")
    df = df.drop(columns=["Year"], errors="ignore")

    cutoff = df.loc[df["Balance"] > 0, "Balance"].quantile(0.75)
    conds = [
        (df["IsActiveMember"] == 0) & (df["Balance"] >= cutoff),
        (df["IsActiveMember"] == 0),
        (df["IsActiveMember"] == 1) & (df["NumOfProducts"] == 1),
        (df["IsActiveMember"] == 1) & (df["NumOfProducts"] >= 2),
    ]
    labels = ["Inactive High-Balance", "Inactive Disengaged",
              "Active Low-Product", "Active Engaged"]
    df["Segment"] = np.select(conds, labels, default="Other")

    df["ProductBand"] = np.where(df["NumOfProducts"] >= 3, "3+",
                                 df["NumOfProducts"].astype(str))
    med_tenure = df["Tenure"].median()
    df["RSI"] = (df["IsActiveMember"]
                 + (df["NumOfProducts"] == 2).astype(int)
                 + (df["Tenure"] >= med_tenure).astype(int))
    df["Sticky"] = np.where(
        (df["IsActiveMember"] == 1) & (df["NumOfProducts"] == 2),
        "Sticky", "Not sticky")
    df["Status"] = df["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    return df, cutoff


def churn_table(data, by):
    t = data.groupby(by).agg(
        customers=("CustomerId", "count"),
        churn_rate=("Exited", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    return t


df, cutoff = load_data()

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
eng = st.sidebar.multiselect("Engagement", ["Active", "Inactive"],
                             default=["Active", "Inactive"])
prod_range = st.sidebar.slider("Number of products", 1, 4, (1, 4))

b_min, b_max = float(df["Balance"].min()), float(df["Balance"].max())
bal_range = st.sidebar.slider("Balance range", b_min, b_max, (b_min, b_max))

s_min, s_max = float(df["EstimatedSalary"].min()), float(df["EstimatedSalary"].max())
sal_range = st.sidebar.slider("Estimated salary range", s_min, s_max, (s_min, s_max))

f = df[
    df["Status"].isin(eng)
    & df["NumOfProducts"].between(*prod_range)
    & df["Balance"].between(*bal_range)
    & df["EstimatedSalary"].between(*sal_range)
]

st.title("Customer Engagement & Retention Analytics")

if f.empty:
    st.warning("No customers match these filters. Please widen them.")
    st.stop()

# ---------------- KPI row ----------------
by_act = f.groupby("IsActiveMember")["Exited"].mean()
if 0 in by_act.index and 1 in by_act.index and by_act[1] > 0:
    err = round(by_act[0] / by_act[1], 2)
else:
    err = "n/a"

high = f[f["Balance"] >= cutoff]
hbdr = (round((high["IsActiveMember"] == 0).mean() * 100, 1)
        if len(high) > 0 else "n/a")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(f):,}")
k2.metric("Churn rate", f"{f['Exited'].mean() * 100:.2f}%")
k3.metric("Engagement Retention Ratio", err)
k4.metric("High-Balance Disengagement Rate",
          f"{hbdr}%" if hbdr != "n/a" else hbdr)

tab1, tab2, tab3, tab4 = st.tabs([
    "Engagement vs Churn", "Product Utilization",
    "High-Value Disengaged Detector", "Retention Strength"])

# ---------------- Tab 1 ----------------
with tab1:
    seg = churn_table(f, "Segment")
    fig = px.bar(seg.sort_values("churn_rate"), x="churn_rate", y="Segment",
                 orientation="h", text="churn_rate",
                 title="Churn rate by engagement segment (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(seg, use_container_width=True)

# ---------------- Tab 2 ----------------
with tab2:
    band = churn_table(f, "ProductBand")
    fig = px.bar(band, x="ProductBand", y="churn_rate", text="churn_rate",
                 title="Churn rate by number of products (%)")
    st.plotly_chart(fig, use_container_width=True)

    cross = churn_table(f, ["ProductBand", "Status"])
    fig2 = px.bar(cross, x="ProductBand", y="churn_rate", color="Status",
                  barmode="group", text="churn_rate",
                  title="Churn by products and activity (%)")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Note: customers with 3 or more products are a small group, "
               "so treat those percentages with caution.")

# ---------------- Tab 3 ----------------
with tab3:
    thr = st.number_input("Minimum balance to count as high-value",
                          min_value=0, value=int(cutoff), step=5000)
    at_risk = f[(f["IsActiveMember"] == 0)
                & (f["Exited"] == 0)
                & (f["Balance"] >= thr)].sort_values("Balance", ascending=False)
    c1, c2 = st.columns(2)
    c1.metric("At-risk premium customers", f"{len(at_risk):,}")
    c2.metric("Balance they hold", f"{at_risk['Balance'].sum():,.0f}")
    cols = ["CustomerId", "Surname", "Geography", "Age", "Tenure", "Balance",
            "NumOfProducts", "EstimatedSalary"]
    st.dataframe(at_risk[cols], use_container_width=True)
    st.download_button("Download list as CSV",
                       at_risk[cols].to_csv(index=False),
                       file_name="at_risk_customers.csv")

# ---------------- Tab 4 ----------------
with tab4:
    rsi = churn_table(f, "RSI")
    fig = px.bar(rsi, x="RSI", y="churn_rate", text="churn_rate",
                 title="Churn rate by Relationship Strength Index (%)")
    st.plotly_chart(fig, use_container_width=True)
        fig.update_xaxes(type="category")
    fig2 = px.bar(cross, x="ProductBand", y="churn_rate", color="Status",
                  barmode="group", text="churn_rate",
                  title="Churn by products and activity (%)")
    fig2.update_xaxes(type="category")
    fig = px.bar(rsi, x="RSI", y="churn_rate", text="churn_rate",
                 title="Churn rate by Relationship Strength Index (%)")
    st.caption("RSI = active member + has exactly 2 products + "
               "tenure at or above median (score 0 to 3).")
    st.dataframe(churn_table(f, "Sticky"), use_container_width=True)
