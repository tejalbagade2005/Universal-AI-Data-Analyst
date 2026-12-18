import os
import glob
import json
import hashlib
from html import escape
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils_universal import (
    clean_data,
    detect_column_types,
    generate_data_insights,
    generate_ai_insights,
    generate_dynamic_kpis,
    get_data_profile,
    identify_dataset_type,
    load_data,
    numeric_series,
    train_dynamic_model,
    detect_iqr_anomalies,
)

st.set_page_config(page_title="Universal AI Data Analyst", page_icon=":material/analytics:", layout="wide")

st.html("""
<style>
html, body, [data-testid="stAppViewContainer"] { background:#f7f9fc; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stMainBlockContainer"] { padding-top:1.4rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(155deg,#111c44 0%,#1e3a8a 58%,#6427a7 100%); }
[data-testid="stSidebar"] * { color:#f8fafc; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.18); }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin:6px 0 20px; }
.kpi-card { min-width:0; min-height:118px; background:linear-gradient(145deg,#fff,#f8faff); border:1px solid #e8eef8; border-radius:16px; padding:16px 18px; box-shadow:0 8px 24px rgba(37,99,235,.08); transition:.18s ease; }
.kpi-card:hover { transform:translateY(-2px); box-shadow:0 12px 28px rgba(37,99,235,.14); }
.kpi-label { color:#64748b; font-size:.78rem; line-height:1.25; font-weight:800; text-transform:uppercase; letter-spacing:.04em; min-height:32px; }
.kpi-value { color:#172554; font-size:clamp(1.15rem,2vw,1.75rem); line-height:1.15; font-weight:800; overflow-wrap:anywhere; word-break:break-word; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#fff,#f9fbff); border:1px solid #e8eef8; border-radius:16px; padding:16px; box-shadow:0 8px 24px rgba(37,99,235,.08); min-width:0; }
[data-testid="stMetricLabel"] { color:#64748b !important; font-weight:700; }
[data-testid="stMetricValue"] { color:#172554 !important; font-weight:800; font-size:clamp(1.15rem,2vw,1.65rem); overflow-wrap:anywhere; }
h1,h2,h3 { color:#172554; letter-spacing:-.02em; }
.stPlotlyChart { background:#fff; border:1px solid #edf2f8; border-radius:16px; padding:.35rem; box-shadow:0 7px 22px rgba(15,23,42,.055); }
[data-testid="stDataFrame"] { border:1px solid #e8eef8; border-radius:14px; overflow:hidden; }
hr { border-color:#eef2f7; }
</style>
""")

COLORS = ["#2563EB", "#7C3AED", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899"]


def chart_layout(fig, title, height=360):
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=17, color="#172554")),
        height=height, margin=dict(l=20, r=20, t=58, b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", color="#475569"),
        hoverlabel=dict(bgcolor="#172554", font_color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#EEF2F7", linecolor="#E2E8F0")
    return fig


def ask_external_ai(question, context):
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    prompt = f"You are a data analyst. Answer only from this dataset context:\n{context}\n\nQuestion: {question}"
    if gemini_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}"
        request = urllib.request.Request(url, data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode())
        return result["candidates"][0]["content"]["parts"][0]["text"]
    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        payload = {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "messages": [{"role": "system", "content": "Use only the supplied dataset context."}, {"role": "user", "content": prompt}], "temperature": 0.2}
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode())
        return result["choices"][0]["message"]["content"]
    return None


with st.sidebar:
    st.markdown("## Universal AI Analyst")
    st.caption("CSV ï¿½ XLSX ï¿½ XLS")
    st.divider()
    uploaded = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls"])

    if st.button("Reset dataset", width="stretch", icon=":material/restart_alt:"):
        for key in ("uploaded_data", "cleaned_data", "cleaning_notes", "source_name", "source_identity", "chat_history"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    page = st.radio("Navigation", ["Dashboard", "Data Explorer", "Data Cleaning", "Visualization", "AI Insights", "Anomaly Detection", "Prediction", "Reports"], label_visibility="collapsed")


if uploaded is not None:
    import hashlib
    uploaded_bytes = uploaded.getvalue()
    source_identity = f"{getattr(uploaded, 'name', 'uploaded')}:{hashlib.sha256(uploaded_bytes).hexdigest()}"
    try:
        raw = load_data(uploaded)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
        st.stop()
    if st.session_state.get("source_identity") != source_identity:
        cleaned, notes = clean_data(raw)
        st.session_state["uploaded_data"] = raw
        st.session_state["cleaned_data"] = cleaned
        st.session_state["cleaning_notes"] = notes
        st.session_state["source_name"] = getattr(uploaded, "name", "Uploaded dataset")
        st.session_state["source_identity"] = source_identity
        st.session_state.pop("chat_history", None)
else:
    raw = st.session_state.get("uploaded_data")
    if raw is None:
        candidate_paths = sorted(glob.glob(os.path.join("data", "*.csv")))
        candidate_paths += sorted(glob.glob("*.csv"))
        raw = None
        for path in candidate_paths:
            try:
                raw = pd.read_csv(path)
                st.session_state["source_name"] = os.path.basename(path)
                st.session_state["source_identity"] = path
                break
            except Exception:
                pass
        if raw is None:
            st.info("Upload a CSV or Excel dataset to begin.")
            st.stop()

source_name = st.session_state.get("source_name", "Uploaded dataset")
raw = st.session_state["uploaded_data"] if "uploaded_data" in st.session_state else raw
cleaned = st.session_state.get("cleaned_data")
if cleaned is None:
    cleaned, cleaning_notes = clean_data(raw)
    st.session_state["cleaned_data"] = cleaned
else:
    cleaning_notes = st.session_state.get("cleaning_notes", [])

profile = get_data_profile(cleaned)
types = profile
dataset_type = identify_dataset_type(cleaned)

# A global, optional category filter stays generic and never assumes sales semantics.
filtered = cleaned.copy()
category_candidates = types["categorical"]
with st.sidebar:
    st.divider()
    st.markdown("**Global filters**")
    filter_category = st.selectbox("Categorical filter", ["None"] + category_candidates, key="global_category") if category_candidates else "None"
    if filter_category != "None":
        values = ["All"] + sorted(filtered[filter_category].dropna().astype(str).unique().tolist())[:500]
        selected = st.selectbox("Category value", values, key="global_category_value")
        if selected != "All":
            filtered = filtered[filtered[filter_category].astype(str) == selected]

    date_candidates = types["date"] + types["datetime"]
    filter_date = st.selectbox("Date filter", ["None"] + date_candidates, key="global_date") if date_candidates else "None"
    if filter_date != "None":
        dates = pd.to_datetime(filtered[filter_date], errors="coerce")
        valid = dates.dropna()
        if not valid.empty:
            bounds = (valid.min().date(), valid.max().date())
            date_range = st.date_input("Date range", value=bounds, key="global_date_range")
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
                mask = (dates >= start) & (dates < end)
                filtered = filtered[mask]

cleaned = filtered
profile = get_data_profile(cleaned)
kpis = generate_dynamic_kpis(cleaned)

page_titles = {
    "Dashboard": ("Executive data dashboard", "Automatic KPIs and dataset-specific analysis."),
    "Data Explorer": ("Data explorer", "Search, filter and inspect the uploaded data."),
    "Data Cleaning": ("Data cleaning", "Review quality issues and create a cleaned analysis copy."),
    "Visualization": ("Visual analytics", "Explore distributions and relationships dynamically."),
    "AI Insights": ("AI insights", "Evidence-based observations from the current dataset."),
    "Anomaly Detection": ("Anomaly detection", "Identify unusually high and low values with IQR analysis."),
    "Prediction": ("Trend forecasting", "Forecast a numeric target from a detected date column."),
    "Reports": ("Download reports", "Export the cleaned dataset and KPI summary."),
}
title, subtitle = page_titles[page]
st.markdown(f"### {title}")
st.caption(subtitle)
st.markdown(f"<span style='color:#64748b;font-size:.86rem;'>Source: <b>{source_name}</b> &nbsp;Â·&nbsp; {len(cleaned):,} rows &nbsp;Â·&nbsp; {len(cleaned.columns)} columns &nbsp;Â·&nbsp; {dataset_type}</span>", unsafe_allow_html=True)
st.divider()


if page == "Dashboard":
    kpi_cards = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{escape(str(label))}</div><div class="kpi-value">{escape(str(value))}</div></div>'
        for label, value in kpis[:12]
    )
    st.markdown(f'<div class="kpi-grid">{kpi_cards}</div>', unsafe_allow_html=True)

    numeric = profile["numeric"]
    categorical = profile["categorical"]
    dates = profile["date"] + profile["datetime"]
    left, right = st.columns(2)
    with left:
        if numeric:
            col = numeric[0]
            fig = px.histogram(cleaned, x=col, nbins=30, color_discrete_sequence=[COLORS[0]])
            st.plotly_chart(chart_layout(fig, f"Distribution of {col}"), alt=f"Distribution histogram for {col}", width="stretch")
        else:
            st.info("No numeric column is available for a distribution chart.")
    with right:
        if categorical:
            col = categorical[0]
            counts = cleaned[col].fillna("Unknown").astype(str).value_counts().head(15).rename_axis(col).reset_index(name="Count")
            fig = px.bar(counts, x=col, y="Count", color=col, color_discrete_sequence=COLORS)
            st.plotly_chart(chart_layout(fig, f"{col} distribution"), alt=f"Category bar chart for {col}", width="stretch")
        else:
            st.info("No categorical column is available for a category chart.")

    left, right = st.columns(2)
    with left:
        if dates and numeric:
            date_col, value_col = dates[0], numeric[0]
            temp = pd.DataFrame({"Date": pd.to_datetime(cleaned[date_col], errors="coerce"), "Value": numeric_series(cleaned, value_col)})
            temp = temp.dropna().sort_values("Date")
            if not temp.empty:
                fig = px.line(temp, x="Date", y="Value", markers=True, color_discrete_sequence=[COLORS[1]])
                st.plotly_chart(chart_layout(fig, f"{value_col} over time"), alt=f"Time series of {value_col}", width="stretch")
            else:
                st.info("No valid dates are available for a time-series chart.")
        else:
            st.info("A date and numeric column are needed for a trend chart.")
    with right:
        if categorical and numeric:
            cat, val = categorical[0], numeric[0]
            grouped = cleaned[[cat, val]].copy()
            grouped["_value"] = numeric_series(grouped, val)
            grouped = grouped.groupby(cat, as_index=False, dropna=False)["_value"].mean().nlargest(15, "_value")
            fig = px.bar(grouped, x=cat, y="_value", color=cat, color_discrete_sequence=COLORS)
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_layout(fig, f"Average {val} by {cat}"), alt=f"Average {val} grouped by {cat}", width="stretch")
        elif len(numeric) >= 2:
            fig = px.scatter(cleaned, x=numeric[0], y=numeric[1], color_discrete_sequence=[COLORS[2]])
            st.plotly_chart(chart_layout(fig, f"{numeric[0]} vs {numeric[1]}"), alt=f"Scatter plot of {numeric[0]} and {numeric[1]}", width="stretch")
        else:
            st.info("A categorical and numeric column, or two numeric columns, are needed for relationship analysis.")

elif page == "Data Explorer":
    top = st.columns(3)
    top[0].metric("Total rows", f"{len(cleaned):,}", border=True)
    top[1].metric("Total columns", f"{len(cleaned.columns):,}", border=True)
    top[2].metric("Missing cells", f"{int(cleaned.isna().sum().sum()):,}", border=True)

    search = st.text_input("Search values", placeholder="Enter text to search", key="explorer_search")
    view = cleaned.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]

    filter_col = st.selectbox("Filter by column", ["None"] + list(cleaned.columns))
    if filter_col != "None":
        options = view[filter_col].dropna().astype(str).unique().tolist()[:500]
        selected = st.multiselect(f"Values in {filter_col}", sorted(options))
        if selected:
            view = view[view[filter_col].astype(str).isin(selected)]

    st.caption(f"Showing {len(view):,} of {len(cleaned):,} rows")
    st.dataframe(view, hide_index=True, height=430, alt="Rows from the uploaded dataset", width="stretch")
    st.subheader("Column information")
    st.dataframe(profile["dtypes"], hide_index=True, alt="Data types, missing values and unique counts", width="stretch")
    st.subheader("Statistical summary")
    st.dataframe(profile["summary"], hide_index=True, height=360, alt="Statistical summary of dataset columns", width="stretch")

elif page == "Data Cleaning":
    a, b, c = st.columns(3)
    a.metric("Missing cells", f"{int(raw.isna().sum().sum()):,}", border=True)
    b.metric("Duplicate rows", f"{int(raw.duplicated().sum()):,}", border=True)
    c.metric("Source rows", f"{len(raw):,}", border=True)

    st.subheader("Missing values")
    missing = raw.isna().sum()
    missing_table = pd.DataFrame({"Column": missing.index, "Missing values": missing.values, "Missing %": (raw.isna().mean() * 100).round(2).values})
    missing_table = missing_table[missing_table["Missing values"] > 0]
    if missing_table.empty:
        st.success("No missing values detected.")
    else:
        st.dataframe(missing_table, hide_index=True, alt="Missing value count by column", width="stretch")

    st.subheader("Cleaning preview")
    drop_duplicates = st.toggle("Remove duplicate rows")
    missing_option = st.selectbox("Missing value handling", ["Keep missing values", "Drop rows with missing values", "Fill numeric with median / text with Unknown"])
    if st.button("Apply cleaning to copy", type="primary", icon=":material/cleaning_services:"):
        strategy = "keep"
        if missing_option.startswith("Drop"):
            strategy = "drop_rows"
        elif missing_option.startswith("Fill"):
            strategy = "fill_missing"
        new_cleaned, notes = clean_data(raw, drop_duplicates=drop_duplicates, missing_strategy=strategy)
        st.session_state["cleaned_data"] = new_cleaned
        st.session_state["cleaning_notes"] = notes
        st.success("Cleaning was applied to the analysis copy; the source data is unchanged.")
        st.rerun()

    for note in st.session_state.get("cleaning_notes", ["No cleaning options have been applied."]):
        st.caption(f"ï¿½ {note}")
    preview = st.session_state.get("cleaned_data", raw)
    st.dataframe(preview.head(30), hide_index=True, alt="Preview of cleaned analysis data", width="stretch")
    st.download_button("Download cleaned CSV", preview.to_csv(index=False).encode("utf-8-sig"), "cleaned_dataset.csv", "text/csv", icon=":material/download:", width="stretch")

elif page == "Visualization":
    numeric = profile["numeric"]
    categorical = profile["categorical"]
    dates = profile["date"] + profile["datetime"]

    st.subheader("Custom visual analysis")
    dimensions = categorical + dates + [c for c in cleaned.columns if c in profile["text"]]
    x_col = st.selectbox("X-axis", [c for c in cleaned.columns])
    y_options = numeric if numeric else list(cleaned.columns)
    y_col = st.selectbox("Y-axis", y_options)
    chart_type = st.segmented_control("Chart type", ["Histogram", "Bar", "Line", "Scatter", "Box", "Pie", "Donut"])

    fig = None
    if chart_type == "Histogram" and y_col in numeric:
        fig = px.histogram(cleaned, x=y_col, nbins=30, color_discrete_sequence=[COLORS[0]])
    elif chart_type == "Box" and y_col in numeric:
        fig = px.box(cleaned, x=x_col if x_col in dimensions else None, y=y_col, color_discrete_sequence=COLORS)
    elif chart_type in ("Pie", "Donut"):
        counts = cleaned[x_col].fillna("Unknown").astype(str).value_counts().head(20).rename_axis(x_col).reset_index(name="Count")
        fig = px.pie(counts, names=x_col, values="Count", hole=.58 if chart_type == "Donut" else 0)
    elif chart_type == "Scatter" and y_col in numeric:
        fig = px.scatter(cleaned, x=x_col, y=y_col, color_discrete_sequence=[COLORS[2]])
    elif chart_type == "Line":
        temp = cleaned[[x_col, y_col]].copy() if x_col in cleaned.columns and y_col in cleaned.columns else pd.DataFrame()
        if not temp.empty:
            if y_col in numeric:
                temp["_y"] = numeric_series(temp, y_col)
                plot = temp.groupby(x_col, as_index=False, dropna=False)["_y"].mean()
                fig = px.line(plot, x=x_col, y="_y", markers=True)
    else:
        temp = cleaned[[x_col, y_col]].copy() if x_col in cleaned.columns and y_col in cleaned.columns else pd.DataFrame()
        if not temp.empty:
            if y_col in numeric:
                temp["_y"] = numeric_series(temp, y_col)
                plot = temp.groupby(x_col, as_index=False, dropna=False)["_y"].sum().nlargest(25, "_y")
                fig = px.bar(plot, x=x_col, y="_y", color=x_col, color_discrete_sequence=COLORS)
    if fig is not None:
        st.plotly_chart(chart_layout(fig, f"{chart_type}: {y_col} by {x_col}"), alt=f"Custom {chart_type.lower()} chart for {x_col} and {y_col}", width="stretch")
    else:
        st.info("This chart type is not compatible with the selected columns.")

    if len(numeric) >= 2:
        st.subheader("Correlation analysis")
        corr = cleaned[numeric].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r")
        st.plotly_chart(chart_layout(fig, "Numeric correlation matrix", 420), alt="Correlation heatmap for numeric columns", width="stretch")

elif page == "AI Insights":
    st.caption("All observations below are calculated from the current uploaded or cleaned dataset.")

    insight_cards = generate_ai_insights(cleaned)
    insight_columns = st.columns(2)
    for idx, card in enumerate(insight_cards):
        with insight_columns[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {card['icon']} {card['title']}")
                st.write(card["text"])

    with st.expander("Detailed insight report"):
        for idx, insight in enumerate(generate_data_insights(cleaned), 1):
            st.markdown(f"**{idx}.** {insight}")

    st.subheader("Ask about this dataset")
    st.session_state.setdefault("chat_history", [])
    question = st.chat_input("Ask about trends, totals, categories or missing data")
    if question:
        context = "\n".join(generate_data_insights(cleaned))
        context += f"\nRows: {len(cleaned)}, Columns: {len(cleaned.columns)}\nColumn names: {', '.join(map(str, cleaned.columns))}"
        st.session_state["chat_history"].append(("user", question))
        try:
            answer = ask_external_ai(question, context)
            if answer is None:
                answer = "No cloud AI key is configured. Set GEMINI_API_KEY or OPENAI_API_KEY for cloud answers. " + context
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            answer = f"The AI service could not answer this request. ({exc})"
        st.session_state["chat_history"].append(("assistant", answer))
    for role, message in st.session_state["chat_history"]:
        with st.chat_message(role):
            st.write(message)

elif page == "Anomaly Detection":
    st.caption("IQR-based anomaly analysis uses the selected numeric columns. The original dataset is never modified.")

    numeric_columns = profile["numeric"]
    if not numeric_columns:
        st.info("No numeric columns were detected. Upload or clean data containing numeric values to run anomaly detection.")
    else:
        selected_columns = st.multiselect(
            "Numeric columns to analyze",
            numeric_columns,
            default=numeric_columns[: min(3, len(numeric_columns))],
            help="Each selected column is evaluated independently using Q1 - 1.5×IQR and Q3 + 1.5×IQR.",
        )
        multiplier = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.25)

        if not selected_columns:
            st.warning("Select at least one numeric column to begin anomaly detection.")
        else:
            normal_records, anomaly_records, skipped, anomaly_meta = detect_iqr_anomalies(
                cleaned,
                selected_columns,
                multiplier,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total records", f"{anomaly_meta['total_records']:,}", border=True)
            m2.metric("Anomalies", f"{anomaly_meta['anomaly_count']:,}", border=True)
            m3.metric("Normal records", f"{anomaly_meta['normal_count']:,}", border=True)
            m4.metric("Anomaly %", f"{anomaly_meta['anomaly_percentage']:.2f}%", border=True)

            for item in anomaly_meta["skipped"]:
                st.warning(item["reason"])

            tab_anomalies, tab_normal, tab_bounds = st.tabs(["Detected anomalies", "Normal records", "IQR boundaries"])

            with tab_anomalies:
                if anomaly_records.empty:
                    st.success("No anomalies were detected for the selected columns and IQR settings.")
                else:
                    st.dataframe(anomaly_records, hide_index=True, height=420, alt="Detected anomaly records", width="stretch")
                    st.download_button(
                        "Download anomaly records as CSV",
                        anomaly_records.to_csv(index=False).encode("utf-8-sig"),
                        "detected_anomalies.csv",
                        "text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

            with tab_normal:
                st.dataframe(normal_records, hide_index=True, height=420, alt="Records without detected anomalies", width="stretch")

            with tab_bounds:
                if anomaly_meta["summaries"]:
                    bounds = pd.DataFrame([
                        {
                            "Column": col,
                            "Q1": summary["q1"],
                            "Q3": summary["q3"],
                            "IQR": summary["iqr"],
                            "Low bound": summary["lower_bound"],
                            "High bound": summary["upper_bound"],
                            "Low anomalies": summary["low_count"],
                            "High anomalies": summary["high_count"],
                        }
                        for col, summary in anomaly_meta["summaries"].items()
                    ])
                    st.dataframe(bounds, hide_index=True, alt="IQR boundaries and anomaly counts", width="stretch")

            left, right = st.columns(2)
            with left:
                box_column = st.selectbox("Box plot column", selected_columns, key="anomaly_box_column")
                box_values = numeric_series(cleaned, box_column).dropna()
                if len(box_values):
                    box_df = pd.DataFrame({"value": box_values, "Status": "Normal"})
                    bounds = anomaly_meta["summaries"].get(box_column)
                    if bounds:
                        anomalies_for_column = (box_df["value"] < bounds["lower_bound"]) | (box_df["value"] > bounds["upper_bound"])
                        box_df.loc[anomalies_for_column, "Status"] = "Anomaly"
                    fig = px.box(box_df, y="value", points="all", color="Status", color_discrete_map={"Normal": COLORS[0], "Anomaly": "#EF4444"})
                    st.plotly_chart(chart_layout(fig, f"IQR Box Plot: {box_column}"), alt=f"Box plot for {box_column}", width="stretch")
                else:
                    st.info("The selected column has no valid numeric values.")

            with right:
                scatter_column = st.selectbox("Scatter value column", selected_columns, key="anomaly_scatter_column")
                scatter_df = cleaned.copy()
                scatter_df["Index"] = np.arange(len(scatter_df))
                scatter_df["Status"] = "Normal"
                bounds = anomaly_meta["summaries"].get(scatter_column)
                scatter_values = numeric_series(scatter_df, scatter_column)
                if bounds:
                    anomaly_points = scatter_values.notna() & ((scatter_values < bounds["lower_bound"]) | (scatter_values > bounds["upper_bound"]))
                    scatter_df.loc[anomaly_points, "Status"] = "Anomaly"
                fig = px.scatter(
                    scatter_df,
                    x="Index",
                    y=scatter_column,
                    color="Status",
                    color_discrete_map={"Normal": COLORS[0], "Anomaly": "#EF4444"},
                    hover_data=[scatter_column],
                )
                fig.update_traces(marker=dict(size=9))
                st.plotly_chart(chart_layout(fig, f"Anomaly Scatter Plot: {scatter_column}"), alt=f"Scatter plot for {scatter_column}", width="stretch")

elif page == "Prediction":
    st.subheader("Generic date-based forecasting")
    date_candidates = profile["date"] + profile["datetime"]
    numeric = profile["numeric"]
    if date_candidates and numeric:
        date_col = st.selectbox("Date column", date_candidates)
        target_col = st.selectbox("Numeric target", numeric)
        forecast_days = st.slider("Forecast horizon (days)", 7, 90, 30)
        if st.button("Train model and forecast", type="primary", icon=":material/model_training:"):
            try:
                forecast, mae, r2 = train_dynamic_model(cleaned, date_col, target_col, forecast_days)
                c1, c2 = st.columns(2)
                c1.metric("Mean absolute error", f"{mae:,.2f}", border=True)
                c2.metric("Rï¿½ score", f"{r2:.3f}", border=True)
                fig = px.line(forecast, x="date", y="predicted_target", markers=True, color_discrete_sequence=[COLORS[1]])
                st.plotly_chart(chart_layout(fig, f"Next {forecast_days} days: {target_col}"), alt=f"Forecast of {target_col}", width="stretch")
                st.dataframe(forecast, hide_index=True, alt="Forecasted dates and target values", width="stretch")
                st.download_button("Download forecast CSV", forecast.to_csv(index=False).encode("utf-8-sig"), "forecast.csv", "text/csv")
            except Exception as exc:
                st.error(f"Prediction unavailable: {exc}")
    else:
        st.info("Prediction requires at least one valid date column and one numeric column.")

elif page == "Reports":
    st.subheader("Export current analysis")
    export_df = st.session_state.get("cleaned_data", cleaned)
    left, right = st.columns(2)
    with left:
        st.download_button("Download cleaned dataset", export_df.to_csv(index=False).encode("utf-8-sig"), "cleaned_dataset.csv", "text/csv", icon=":material/table_view:", width="stretch")
    kpi_summary = pd.DataFrame(kpis, columns=["Metric", "Value"])
    with right:
        st.download_button("Download KPI summary", kpi_summary.to_csv(index=False).encode("utf-8-sig"), "kpi_summary.csv", "text/csv", icon=":material/summarize:", width="stretch")
    st.subheader("KPI summary")
    st.dataframe(kpi_summary, hide_index=True, alt="Current dynamic KPI values", width="stretch")

st.divider()
st.caption("Universal AI Data Analyst ï¿½ Pandas ï¿½ NumPy ï¿½ Plotly ï¿½ Scikit-learn")


