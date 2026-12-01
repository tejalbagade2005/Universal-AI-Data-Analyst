import os
import json
import hashlib
from pathlib import Path
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils_universal import (
    clean_data,
    generate_dynamic_charts,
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

st.markdown(
    f"<style>{(Path(__file__).parent / 'assets' / 'dashboard.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

COLORS = ["#2563EB", "#7C3AED", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899"]
DATASET_WIDGET_KEYS = (
    "global_category",
    "global_category_value",
    "global_date",
    "global_date_range",
    "explorer_search",
    "explorer_filter_column",
    "explorer_filter_values",
    "clean_drop_duplicates",
    "clean_missing_strategy",
    "visualization_x",
    "visualization_y",
    "visualization_chart_type",
    "anomaly_columns",
    "anomaly_box_column",
    "anomaly_scatter_column",
    "prediction_date_column",
    "prediction_target_column",
    "prediction_horizon",
)


def chart_layout(fig, title, height=360):
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=17, color="#172554")),
        height=height, margin=dict(l=20, r=20, t=58, b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", color="#475569"),
        hoverlabel=dict(bgcolor="#172554", font_color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        bargap=.28,
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F7", linecolor="#E2E8F0")
    return fig


def kpi_icon(label):
    text = str(label).lower()
    if "record" in text or "row" in text:
        return ":material/table_rows:"
    if "column" in text:
        return ":material/view_column:"
    if "average" in text or "mean" in text:
        return ":material/functions:"
    if "maximum" in text or "highest" in text:
        return ":material/trending_up:"
    if "minimum" in text or "lowest" in text:
        return ":material/trending_down:"
    if "unique" in text:
        return ":material/category:"
    if "date" in text or "earliest" in text or "latest" in text:
        return ":material/calendar_today:"
    if "sum" in text or "total" in text:
        return ":material/payments:"
    return ":material/insights:"


def short_kpi_label(label):
    """Keep dynamic KPI labels compact while retaining source names in tooltips."""
    label = str(label).strip()
    if " · " in label:
        return label.split(" · ", 1)[0]
    if " - " not in label:
        return label

    column, metric = label.rsplit(" - ", 1)
    column_display = column if len(column) <= 23 else f"{column[:20]}..."
    metric_display = {
        "sum": "Total",
        "average": "Average",
        "maximum": "Maximum",
        "unique": "Unique values",
        "most frequent": "Top value",
        "earliest": "First date",
        "latest": "Last date",
    }.get(metric.casefold(), metric)
    return f"{column_display} · {metric_display}"


def display_filename(filename):
    """Collapse repeated copies of the same supported extension for display."""
    name = os.path.basename(str(filename or "Uploaded dataset"))
    supported_extensions = {".csv", ".xlsx", ".xls"}
    while True:
        stem, extension = os.path.splitext(name)
        _, previous_extension = os.path.splitext(stem)
        if (
            extension.lower() in supported_extensions
            and previous_extension.lower() == extension.lower()
        ):
            name = stem
        else:
            return name


def section_heading(title, description=None, icon=":material/analytics:"):
    st.markdown(f"#### {icon} {title}")
    if description:
        st.caption(description)


def render_chart(fig, title, alt, key, height=360):
    with st.container(border=True, key=f"chart-panel-{key}"):
        st.plotly_chart(
            chart_layout(fig, title, height),
            alt=alt,
            width="stretch",
            config={"responsive": True},
        )


def suggested_figure(df, spec):
    kind = spec["kind"]
    x_col = spec["x"]

    if kind == "histogram":
        fig = px.histogram(df, x=x_col, nbins=30, color_discrete_sequence=[COLORS[0]])
    elif kind == "category_bar":
        counts = (
            df[x_col].fillna("Unknown").astype(str).value_counts().head(15)
            .rename_axis(x_col).reset_index(name="Count")
        )
        fig = px.bar(counts, x=x_col, y="Count", color=x_col, color_discrete_sequence=COLORS)
        fig.update_layout(showlegend=False)
    elif kind == "time_series":
        date_values = pd.to_datetime(df[x_col], errors="coerce")
        values = numeric_series(df, spec["y"])
        temp = pd.DataFrame({"date": date_values, "value": values}).dropna()
        if temp.empty:
            return None
        if spec.get("period") == "year":
            temp["period"] = pd.to_datetime(temp["date"].dt.year.astype(str) + "-01-01")
        else:
            temp["period"] = temp["date"].dt.to_period("M").dt.to_timestamp()
        plot = temp.groupby("period", as_index=False)["value"].mean()
        fig = px.line(plot, x="period", y="value", markers=True, color_discrete_sequence=[COLORS[1]])
    elif kind == "grouped_bar":
        temp = pd.DataFrame({
            "category": df[x_col].fillna("Unknown").astype(str),
            "value": numeric_series(df, spec["y"]),
        }).dropna(subset=["value"])
        if temp.empty:
            return None
        plot = (
            temp.groupby("category", as_index=False)["value"].mean()
            .nlargest(15, "value")
        )
        fig = px.bar(plot, x="category", y="value", color="category", color_discrete_sequence=COLORS)
        fig.update_layout(showlegend=False)
    elif kind == "scatter":
        temp = pd.DataFrame({
            spec["x"]: numeric_series(df, spec["x"]),
            spec["y"]: numeric_series(df, spec["y"]),
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if temp.empty:
            return None
        fig = px.scatter(temp, x=spec["x"], y=spec["y"], color_discrete_sequence=[COLORS[2]])
    else:
        return None

    return fig


def custom_figure(df, chart_type, x_col, y_col, numeric_columns):
    if chart_type == "Histogram":
        if y_col not in numeric_columns:
            return None
        return px.histogram(df, x=y_col, nbins=30, color_discrete_sequence=[COLORS[0]])

    if chart_type == "Box":
        if y_col not in numeric_columns:
            return None
        categories = df[x_col].fillna("Unknown").astype(str) if x_col != y_col else None
        return px.box(
            df,
            x=categories,
            y=numeric_series(df, y_col),
            color_discrete_sequence=COLORS,
        )

    if chart_type in ("Pie", "Donut"):
        if x_col in numeric_columns:
            return None
        counts = (
            df[x_col].fillna("Unknown").astype(str).value_counts().head(20)
            .rename_axis(x_col).reset_index(name="Count")
        )
        return px.pie(counts, names=x_col, values="Count", hole=.58 if chart_type == "Donut" else 0)

    if chart_type == "Scatter":
        if x_col not in numeric_columns or y_col not in numeric_columns:
            return None
        temp = pd.DataFrame({
            x_col: numeric_series(df, x_col),
            y_col: numeric_series(df, y_col),
        }).replace([np.inf, -np.inf], np.nan).dropna()
        return px.scatter(temp, x=x_col, y=y_col, color_discrete_sequence=[COLORS[2]]) if not temp.empty else None

    if chart_type == "Line":
        if y_col not in numeric_columns:
            return None
        temp = pd.DataFrame({
            "x": df[x_col],
            "y": numeric_series(df, y_col),
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if temp.empty:
            return None
        if pd.api.types.is_datetime64_any_dtype(temp["x"]) or "date" in str(x_col).casefold() or "time" in str(x_col).casefold():
            temp["x"] = pd.to_datetime(temp["x"], errors="coerce")
            temp = temp.dropna().sort_values("x")
            if temp.empty:
                return None
            temp["x"] = temp["x"].dt.to_period("M").dt.to_timestamp()
            temp = temp.groupby("x", as_index=False)["y"].mean()
        elif not pd.api.types.is_numeric_dtype(temp["x"]):
            temp["x"] = temp["x"].fillna("Unknown").astype(str)
            temp = temp.groupby("x", as_index=False)["y"].mean()
        else:
            temp = temp.sort_values("x")
        return px.line(temp, x="x", y="y", markers=True, color_discrete_sequence=[COLORS[1]])

    if chart_type == "Bar":
        if y_col in numeric_columns:
            temp = pd.DataFrame({
                "x": df[x_col].fillna("Unknown").astype(str),
                "y": numeric_series(df, y_col),
            }).replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
            if temp.empty:
                return None
            plot = temp.groupby("x", as_index=False)["y"].sum().nlargest(25, "y")
        else:
            plot = (
                df[x_col].fillna("Unknown").astype(str).value_counts().head(25)
                .rename_axis("x").reset_index(name="y")
            )
        return px.bar(plot, x="x", y="y", color="x", color_discrete_sequence=COLORS)

    return None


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
    with st.container(key="sidebar-brand"):
        st.markdown("## :material/auto_awesome: Universal AI")
        st.caption("DATA ANALYST")
    st.caption("CSV | XLSX | XLS")
    uploaded = st.file_uploader(
        "Upload dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload a CSV or Excel workbook",
        key="dataset-upload",
    )

    if st.button("Reset dataset", width="stretch", icon=":material/restart_alt:", key="reset-dataset"):
        for key in ("uploaded_data", "cleaned_data", "cleaning_notes", "source_name", "source_identity", "chat_history"):
            st.session_state.pop(key, None)
        st.rerun()

    st.markdown("<div style='height:1px;background:rgba(255,255,255,.12);margin:10px 0 8px'></div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Dashboard", "Data Explorer", "Data Cleaning", "Visualization", "AI Insights", "Anomaly Detection", "Prediction", "Reports"],
        format_func=lambda name: {
            "Dashboard": ":material/dashboard:  Dashboard",
            "Data Explorer": ":material/table_chart:  Data Explorer",
            "Data Cleaning": ":material/cleaning_services:  Data Cleaning",
            "Visualization": ":material/bar_chart:  Visualization",
            "AI Insights": ":material/auto_awesome:  AI Insights",
            "Anomaly Detection": ":material/crisis_alert:  Anomaly Detection",
            "Prediction": ":material/query_stats:  Prediction",
            "Reports": ":material/summarize:  Reports",
        }[name],
        label_visibility="collapsed",
        key="primary-navigation",
    )


if uploaded is not None:
    uploaded_bytes = uploaded.getvalue()
    source_identity = f"{getattr(uploaded, 'name', 'uploaded')}:{hashlib.sha256(uploaded_bytes).hexdigest()}"
    try:
        raw = load_data(uploaded)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
        st.stop()
    if st.session_state.get("source_identity") != source_identity:
        cleaned, notes = clean_data(raw)
        for key in DATASET_WIDGET_KEYS:
            st.session_state.pop(key, None)
        st.session_state["uploaded_data"] = raw
        st.session_state["cleaned_data"] = cleaned
        st.session_state["cleaning_notes"] = notes
        st.session_state["source_name"] = getattr(uploaded, "name", "Uploaded dataset")
        st.session_state["source_identity"] = source_identity
        st.session_state.pop("chat_history", None)
else:
    raw = st.session_state.get("uploaded_data")
    saved_identity = st.session_state.get("source_identity", "")
    if saved_identity and Path(saved_identity).is_file():
        for key in ("uploaded_data", "cleaned_data", "cleaning_notes", "source_name", "source_identity", "chat_history"):
            st.session_state.pop(key, None)
        raw = None
    if raw is None:
        st.title("Universal AI Data Analyst", icon=":material/auto_awesome:")
        st.info(
            "Upload a CSV, XLSX, or XLS dataset from the sidebar to build a dashboard "
            "from its actual columns and values."
        )
        st.markdown(
            "The application detects the data types, profiles data quality, suggests "
            "visualizations, and generates dataset-specific insights. No bundled sample "
            "dataset is loaded automatically."
        )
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
display_title = "Executive Analytics Dashboard" if page == "Dashboard" else title
display_source_name = display_filename(source_name)
with st.container(key="dashboard-header"):
    st.title(display_title, icon=":material/auto_awesome:" if page == "Dashboard" else None)
    st.caption(subtitle)
    with st.container(horizontal=True, wrap=True, gap="small"):
        st.badge(
            f"Dataset · {display_source_name}",
            icon=":material/database:",
            color="blue",
            help=f"Source file: {source_name}",
        )
        st.badge(f"{len(cleaned):,} rows", icon=":material/table_rows:", color="violet")
        st.badge(f"{len(cleaned.columns):,} columns", icon=":material/view_column:", color="primary")
        st.badge(dataset_type, icon=":material/data_object:", color="gray")


if page == "Dashboard":
    with st.grid(
        4,
        min_column_width=205,
        gap="medium",
        key="dashboard-kpi-grid",
        row_height=156,
    ):
        for index, (label, value) in enumerate(kpis[:12]):
            with st.container(
                border=True,
                height="stretch",
                key=f"kpi-card-{index}",
            ):
                st.metric(
                    short_kpi_label(label),
                    value,
                    icon=kpi_icon(label),
                    help=f"Full metric: {label}",
                    border=False,
                    height="stretch",
                )

    numeric = profile["numeric"]
    categorical = profile["categorical"]
    st.caption(f"Detected dataset profile: {dataset_type}")
    section_heading(
        "Data quality overview",
        "A quick health check of the currently filtered dataset.",
        ":material/verified:",
    )
    with st.grid(4, min_column_width=170, gap="small", key="data-quality-grid"):
        st.metric("Missing cells", f"{profile['missing_cells']:,}", border=True, height="stretch")
        st.metric("Duplicate rows", f"{profile['duplicates']:,}", border=True, height="stretch")
        st.metric("Numeric fields", f"{len(numeric):,}", border=True, height="stretch")
        st.metric("Category fields", f"{len(categorical):,}", border=True, height="stretch")

    section_heading(
        "Explore your data",
        "Suggested visualizations are selected from the detected column types.",
        ":material/monitoring:",
    )
    chart_suggestions = generate_dynamic_charts(cleaned)["charts"]
    if not chart_suggestions:
        st.info("No charts can be suggested yet. Add rows with numeric or categorical values to visualize this dataset.")
    else:
        for start in range(0, len(chart_suggestions), 2):
            chart_columns = st.columns(2)
            for offset, spec in enumerate(chart_suggestions[start:start + 2]):
                with chart_columns[offset]:
                    figure = suggested_figure(cleaned, spec)
                    if figure is not None:
                        render_chart(
                            figure,
                            spec["title"],
                            spec["title"],
                            f"main-suggested-{start + offset}",
                        )
                    else:
                        st.info(f"Not enough valid values are available for {spec['title']}.")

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

    filter_col = st.selectbox(
        "Filter by column",
        ["None"] + list(cleaned.columns),
        key="explorer_filter_column",
    )
    if filter_col != "None":
        options = view[filter_col].dropna().astype(str).unique().tolist()[:500]
        selected = st.multiselect(
            f"Values in {filter_col}",
            sorted(options),
            key="explorer_filter_values",
        )
        if selected:
            view = view[view[filter_col].astype(str).isin(selected)]

    st.caption(f"Showing {len(view):,} of {len(cleaned):,} rows")
    st.dataframe(view, hide_index=True, alt="Rows from the uploaded dataset", width="stretch")
    st.subheader("Column information")
    st.dataframe(profile["dtypes"], hide_index=True, alt="Data types, missing values and unique counts", width="stretch")
    st.subheader("Statistical summary")
    st.dataframe(profile["summary"], hide_index=True, alt="Statistical summary of dataset columns", width="stretch")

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
    drop_duplicates = st.toggle("Remove duplicate rows", key="clean_drop_duplicates")
    missing_option = st.selectbox(
        "Missing value handling",
        ["Keep missing values", "Drop rows with missing values", "Fill numeric with median / text with Unknown"],
        key="clean_missing_strategy",
    )
    if st.button("Apply cleaning to copy", type="primary", icon=":material/cleaning_services:", key="apply-cleaning"):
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
        st.caption(f"- {note}")
    preview = st.session_state.get("cleaned_data", raw)
    st.dataframe(preview.head(30), hide_index=True, alt="Preview of cleaned analysis data", width="stretch")
    st.download_button("Download cleaned CSV", preview.to_csv(index=False).encode("utf-8-sig"), "cleaned_dataset.csv", "text/csv", icon=":material/download:", width="stretch")

elif page == "Visualization":
    numeric = profile["numeric"]

    section_heading(
        "Custom visual analysis",
        "Choose fields and a chart style to explore the dataset.",
        ":material/insert_chart:",
    )
    if not cleaned.columns.size:
        st.info("This dataset has no columns to visualize.")
    elif cleaned.empty:
        st.info("This dataset has column headers but no rows to visualize.")
    else:
        x_candidates = list(dict.fromkeys(
            profile["categorical"] + profile["boolean"] + profile["date"]
            + profile["datetime"] + profile["text"] + numeric + profile["empty"]
        ))
        x_col = st.selectbox(
            "X-axis",
            x_candidates,
            key="visualization_x",
        )
        y_candidates = numeric + [column for column in cleaned.columns if column not in numeric]
        y_col = st.selectbox(
            "Y-axis",
            y_candidates,
            key="visualization_y",
        )
        chart_type = st.segmented_control(
            "Chart type",
            ["Histogram", "Bar", "Line", "Scatter", "Box", "Pie", "Donut"],
            default="Bar",
            key="visualization_chart_type",
        )

        figure = custom_figure(cleaned, chart_type, x_col, y_col, numeric)
        if figure is not None:
            render_chart(
                figure,
                f"{chart_type}: {y_col} by {x_col}",
                f"{chart_type} of selected dataset fields",
                "analysis-custom",
            )
        else:
            st.info(
                "That chart needs compatible values. Choose a numeric Y-axis for "
                "histograms, box plots, lines, and numeric scatter plots; choose a "
                "categorical X-axis for pie and donut charts."
            )

    if len(numeric) >= 2:
        section_heading(
            "Correlation analysis",
            "Relationships between numeric fields; correlation does not imply causation.",
            ":material/hub:",
        )
        corr = cleaned[numeric].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r")
        render_chart(fig, "Numeric correlation matrix", "Correlation heatmap for numeric columns", "analysis-correlation", 420)

elif page == "AI Insights":
    section_heading(
        "AI-powered insights",
        "Evidence-based observations calculated from the current dataset.",
        ":material/auto_awesome:",
    )

    insight_cards = generate_ai_insights(cleaned)
    insight_columns = st.columns(2)
    for idx, card in enumerate(insight_cards):
        with insight_columns[idx % 2]:
            with st.container(border=True, key=f"insight-card-{idx}"):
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
    section_heading(
        "Anomaly detection",
        "Review unusually low or high values using the selected IQR thresholds. The original dataset remains unchanged.",
        ":material/crisis_alert:",
    )

    numeric_columns = profile["numeric"]
    if not numeric_columns:
        st.info("No numeric columns were detected. Upload or clean data containing numeric values to run anomaly detection.")
    else:
        selected_columns = st.multiselect(
            "Numeric columns to analyze",
            numeric_columns,
            default=numeric_columns[: min(3, len(numeric_columns))],
            help="Each selected column is evaluated independently using Q1 - 1.5×IQR and Q3 + 1.5×IQR.",
            key="anomaly_columns",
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

            with st.grid(4, min_column_width=170, gap="small", key="anomaly-metrics"):
                st.metric("Total records", f"{anomaly_meta['total_records']:,}", border=True, height="stretch")
                st.metric("Anomalies", f"{anomaly_meta['anomaly_count']:,}", border=True, height="stretch")
                st.metric("Normal records", f"{anomaly_meta['normal_count']:,}", border=True, height="stretch")
                st.metric("Anomaly %", f"{anomaly_meta['anomaly_percentage']:.2f}%", border=True, height="stretch")

            for item in anomaly_meta["skipped"]:
                st.warning(item["reason"])

            section_heading(
                "Detection results",
                "Compare flagged records with normal records and review the calculated IQR boundaries.",
                ":material/fact_check:",
            )
            tab_anomalies, tab_normal, tab_bounds = st.tabs(["Detected anomalies", "Normal records", "IQR boundaries"])

            with tab_anomalies:
                if anomaly_records.empty:
                    st.success("No anomalies were detected for the selected columns and IQR settings.")
                else:
                    st.dataframe(anomaly_records, hide_index=True, alt="Detected anomaly records", width="stretch")
                    st.download_button(
                        "Download anomaly records as CSV",
                        anomaly_records.to_csv(index=False).encode("utf-8-sig"),
                        "detected_anomalies.csv",
                        "text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

            with tab_normal:
                st.dataframe(normal_records, hide_index=True, alt="Records without detected anomalies", width="stretch")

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

            section_heading(
                "Anomaly visual diagnostics",
                "Inspect the distribution and record-level location of outliers.",
                ":material/monitoring:",
            )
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
                    render_chart(fig, f"IQR Box Plot: {box_column}", f"Box plot for {box_column}", "anomaly-box")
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
                render_chart(fig, f"Anomaly Scatter Plot: {scatter_column}", f"Scatter plot for {scatter_column}", "anomaly-scatter")

elif page == "Prediction":
    st.subheader("Generic date-based forecasting")
    date_candidates = profile["date"] + profile["datetime"]
    numeric = profile["numeric"]
    if date_candidates and numeric:
        date_col = st.selectbox("Date column", date_candidates, key="prediction_date_column")
        target_col = st.selectbox("Numeric target", numeric, key="prediction_target_column")
        forecast_days = st.slider("Forecast horizon (days)", 7, 90, 30, key="prediction_horizon")
        if st.button("Train model and forecast", type="primary", icon=":material/model_training:"):
            try:
                forecast, mae, r2 = train_dynamic_model(cleaned, date_col, target_col, forecast_days)
                c1, c2 = st.columns(2)
                c1.metric("Mean absolute error", f"{mae:,.2f}", border=True)
                c2.metric("R-squared score", f"{r2:.3f}", border=True)
                fig = px.line(forecast, x="date", y="predicted_target", markers=True, color_discrete_sequence=[COLORS[1]])
                render_chart(fig, f"Next {forecast_days} days: {target_col}", f"Forecast of {target_col}", "analysis-forecast")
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
st.caption("Universal AI Data Analyst | Pandas | NumPy | Plotly | Scikit-learn")
