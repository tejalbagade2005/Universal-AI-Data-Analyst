import re
import pandas as pd
import numpy as np


def load_data(file):
    name = getattr(file, "name", "").lower()
    if name.endswith(".csv"):
        file.seek(0)
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="utf-8-sig")
        except Exception:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    if name.endswith(".xlsx"):
        file.seek(0)
        return pd.read_excel(file, engine="openpyxl")
    if name.endswith(".xls"):
        file.seek(0)
        return pd.read_excel(file, engine="xlrd")
    raise ValueError("Unsupported file format. Upload a CSV, XLSX, or XLS file.")


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find_matching_column(df, aliases, numeric_columns=None, allow_partial=True):
    normalized_columns = [(_normalize(column), column) for column in df.columns]
    normalized_aliases = [_normalize(alias) for alias in aliases]
    numeric_columns = set(numeric_columns) if numeric_columns is not None else None

    for alias in normalized_aliases:
        for normalized, original in normalized_columns:
            if normalized == alias and (numeric_columns is None or original in numeric_columns):
                return original
    if not allow_partial:
        return None
    for alias in normalized_aliases:
        if len(alias) < 4:
            continue
        for normalized, original in normalized_columns:
            if alias in normalized and (numeric_columns is None or original in numeric_columns):
                return original
    return None


def find_col(df, field):
    """Conservative alias lookup kept for optional domain analysis."""
    aliases = {
        "date": ["date", "datetime", "timestamp", "orderdate", "transactiondate", "createddate", "join_date"],
        "category": ["category", "department", "segment", "channel", "region", "grade", "status", "type"],
        "order": ["order", "orderid", "orderno", "transactionid", "invoiceid"],
        "customer": ["customer", "customerid", "client", "employee", "employeeid", "student", "studentid"],
        "product": ["product", "productname", "item", "sku"],
        "city": ["city", "location", "town", "state"],
        "sales": ["sales", "revenue", "amount", "salesamount", "totalamount", "income", "billing"],
    }
    normalized = {_normalize(c): c for c in df.columns}
    for candidate in aliases.get(field, [field]):
        key = _normalize(candidate)
        if key in normalized:
            return normalized[key]
    field_key = _normalize(field)
    for key, original in normalized.items():
        if field_key in key or key in field_key:
            return original
    if field == "date":
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
    return None


def numeric_series(df, col):
    if not col or col not in df.columns:
        return pd.Series(index=df.index, dtype="float64")
    if pd.api.types.is_numeric_dtype(df[col]):
        return pd.to_numeric(df[col], errors="coerce")
    return pd.to_numeric(
        df[col].astype("string").str.replace(r"[₹,$,%\u2212]", "", regex=True)
        .str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def detect_column_types(df):
    profile = {"numeric": [], "categorical": [], "date": [], "datetime": [], "boolean": [], "text": [], "empty": []}
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            profile["empty"].append(col)
            continue
        if pd.api.types.is_bool_dtype(series) or (series.dtype == object and non_null.isin([True, False, "True", "False", "TRUE", "FALSE", "Yes", "No", "Y", "N"]).all()):
            profile["boolean"].append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            profile["datetime"].append(col)
        elif pd.api.types.is_numeric_dtype(series):
            profile["numeric"].append(col)
        else:
            stripped = str(col).lower().replace("_", " ").replace("-", " ")
            sample = non_null.astype(str).head(200)
            numeric_ratio = pd.to_numeric(sample.str.replace(r"[,$₹%\u2212]", "", regex=True).str.replace(",", "", regex=False), errors="coerce").notna().mean()
            date_ratio = pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()
            date_hint = any(token in stripped for token in ("date", "time", "timestamp"))
            if date_hint and date_ratio >= 0.5:
                profile["date"].append(col)
            elif numeric_ratio >= 0.6:
                profile["numeric"].append(col)
            elif date_ratio >= 0.95:
                profile["date"].append(col)
            elif non_null.nunique(dropna=True) <= max(20, len(non_null) * 0.05):
                profile["categorical"].append(col)
            else:
                profile["text"].append(col)
    return profile


def identify_dataset_type(df):
    """Infer a likely dataset domain from column names without assuming a schema."""
    domains = {
        "E-commerce / sales": [
            (3, ("sales", "revenue", "orderid", "ordernumber", "product", "sku")),
            (2, ("quantity", "unitprice", "paymentmethod", "cart", "invoice")),
            (1, ("category", "customer", "transactiondate")),
        ],
        "HR analytics": [
            (3, ("employee", "staffid", "hiredate", "jobtitle")),
            (2, ("salary", "department", "tenure", "attrition", "experience")),
            (1, ("performance", "manager", "worklocation")),
        ],
        "Student analytics": [
            (3, ("student", "studentid", "gpa", "exam", "school")),
            (2, ("marks", "score", "subject", "attendance", "grade")),
            (1, ("classroom", "course", "semester")),
        ],
        "Finance analytics": [
            (3, ("income", "expense", "balance", "cashflow", "portfolio")),
            (2, ("transaction", "debit", "credit", "account", "loan")),
            (1, ("tax", "currency", "paymentdate")),
        ],
        "Marketing analytics": [
            (3, ("campaign", "conversion", "impression", "clickthrough")),
            (2, ("click", "lead", "adspend", "engagement", "channel")),
            (1, ("openrate", "audience", "creative")),
        ],
    }

    normalized_columns = [_normalize(column) for column in df.columns]
    scores = {}
    for domain, signal_groups in domains.items():
        score = 0
        for weight, aliases in signal_groups:
            if any(
                _normalize(alias) in column
                for alias in aliases
                for column in normalized_columns
            ):
                score += weight
        scores[domain] = score

    best_domain = max(scores, key=scores.get)
    if scores[best_domain] >= 2:
        return best_domain
    return "General data analysis"


def clean_data(df, drop_duplicates=False, missing_strategy="keep"):
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]
    notes = []

    duplicate_count = int(data.duplicated().sum())
    if drop_duplicates:
        data = data.drop_duplicates()
        notes.append(f"Removed {duplicate_count} duplicate row(s).")
    else:
        notes.append(f"Duplicate rows detected: {duplicate_count}; no rows changed.")

    profile = detect_column_types(data)
    for col in profile["date"] + profile["datetime"]:
        converted = pd.to_datetime(data[col], errors="coerce")
        invalid = int(converted.isna().sum() - data[col].isna().sum())
        if converted.notna().sum() > 0:
            data[col] = converted
            notes.append(f"Converted '{col}' to datetime." + (f" {invalid} invalid value(s) detected." if invalid > 0 else ""))

    for col in profile["numeric"]:
        if not pd.api.types.is_numeric_dtype(data[col]):
            converted = pd.to_numeric(
                data[col].astype("string").str.replace(r"[₹,$,%\u2212]", "", regex=True)
                .str.replace(",", "", regex=False).str.strip(),
                errors="coerce",
            )
            if converted.notna().sum() > 0:
                data[col] = converted
                notes.append(f"Converted '{col}' to numeric.")

    if missing_strategy == "drop_rows":
        before = len(data)
        data = data.dropna()
        notes.append(f"Dropped {before - len(data)} row(s) containing missing values.")
    elif missing_strategy == "fill_missing":
        fill_count = int(data.isna().sum().sum())
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].median())
            elif pd.api.types.is_datetime64_any_dtype(data[col]):
                data[col] = data[col].ffill().bfill()
            else:
                data[col] = data[col].fillna("Unknown")
        notes.append(f"Filled {fill_count} missing cell(s).")

    notes.append(f"Analysis copy contains {len(data):,} rows and {len(data.columns):,} columns.")
    return data, notes


def generate_dynamic_kpis(df):
    profile = detect_column_types(df)
    kpis = [("Records", f"{len(df):,}"), ("Columns", f"{len(df.columns):,}")]

    def add_numeric_kpi(label, aliases, operation):
        col = _find_matching_column(df, aliases, numeric_columns=profile["numeric"])
        if col is None:
            return
        values = numeric_series(df, col).replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            return
        result = {
            "sum": values.sum,
            "average": values.mean,
            "minimum": values.min,
            "maximum": values.max,
        }[operation]()
        kpis.append((f"{label} · {col}", f"{result:,.2f}"))

    def add_unique_kpi(label, aliases):
        col = _find_matching_column(df, aliases, allow_partial=False)
        if col is not None and df[col].notna().any():
            kpis.append((f"{label} · {col}", f"{df[col].nunique(dropna=True):,}"))

    domain = identify_dataset_type(df)
    if domain == "E-commerce / sales":
        add_numeric_kpi("Total revenue", ("revenue", "salesamount", "netsales", "sales"), "sum")
        add_numeric_kpi("Total profit", ("profit", "netprofit", "grossprofit"), "sum")
        add_unique_kpi("Orders", ("orderid", "ordernumber", "transactionid", "invoiceid"))
        add_unique_kpi("Products", ("product", "productid", "productname", "sku", "itemid", "itemname"))
        add_unique_kpi("Customers", ("customerid", "customername", "clientid", "clientname"))
    elif domain == "HR analytics":
        add_unique_kpi("Employees", ("employeeid", "employeenumber", "employee", "staffid", "employeename"))
        add_numeric_kpi("Average salary", ("salary", "annualsalary", "compensation", "pay"), "average")
        add_numeric_kpi("Average experience", ("experience", "yearsofexperience", "tenure"), "average")
        add_unique_kpi("Departments", ("department", "dept", "team", "division"))
    elif domain == "Student analytics":
        add_unique_kpi("Students", ("studentid", "student", "studentname", "learnerid"))
        add_numeric_kpi("Average marks", ("marks", "mark", "score", "gpa", "gradepoint"), "average")
        add_numeric_kpi("Highest score", ("marks", "mark", "score", "gpa", "gradepoint"), "maximum")
        add_unique_kpi("Subjects", ("subject", "course", "class"))
    elif domain == "Finance analytics":
        add_numeric_kpi("Total income", ("income", "revenue", "credits", "creditamount"), "sum")
        add_numeric_kpi("Total expenses", ("expenses", "expense", "debits", "debitamount"), "sum")
        add_unique_kpi("Transactions", ("transactionid", "transactionnumber", "transactionno", "recordid"))
    elif domain == "Marketing analytics":
        add_unique_kpi("Campaigns", ("campaignid", "campaign", "campaignname"))
        add_numeric_kpi("Total conversions", ("conversions", "conversioncount"), "sum")
        add_numeric_kpi("Total clicks", ("clicks", "clickcount"), "sum")
        add_numeric_kpi("Total impressions", ("impressions", "impressioncount"), "sum")

    for col in profile["numeric"]:
        values = numeric_series(df, col).dropna()
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        kpis.extend([
            (f"{col} - Sum", f"{values.sum():,.2f}"),
            (f"{col} - Average", f"{values.mean():,.2f}"),
            (f"{col} - Minimum", f"{values.min():,.2f}"),
            (f"{col} - Maximum", f"{values.max():,.2f}"),
        ])
    for col in (profile["categorical"] + profile["boolean"] )[:2]:
        counts = df[col].dropna().astype(str).value_counts()
        if not counts.empty:
            kpis.append((f"{col} - Unique", f"{df[col].nunique(dropna=True):,}"))
            kpis.append((f"{col} - Most frequent", str(counts.index[0])))
    for col in (profile["date"] + profile["datetime"])[:2]:
        dates = pd.to_datetime(df[col], errors="coerce").dropna()
        if not dates.empty:
            kpis.append((f"{col} - Earliest", dates.min().strftime("%Y-%m-%d")))
            kpis.append((f"{col} - Latest", dates.max().strftime("%Y-%m-%d")))
    unique_kpis = []
    seen_labels = set()
    for label, value in kpis:
        if label not in seen_labels:
            unique_kpis.append((label, value))
            seen_labels.add(label)
    return unique_kpis[:12]


def get_data_profile(df):
    types = detect_column_types(df)
    info = pd.DataFrame({
        "Column": df.columns,
        "Detected Type": [next((group for group, cols in types.items() if c in cols), "text") for c in df.columns],
        "Pandas Type": df.dtypes.astype(str).values,
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean() * 100).round(2).values,
        "Unique Values": df.nunique(dropna=True).values,
    })
    summary = df.describe(include="all").transpose().reset_index(names="Column")
    summary = summary.astype("string").fillna("")
    return {"rows": len(df), "columns": len(df.columns), "missing_cells": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()), "dtypes": info, "summary": summary, **types}


def generate_data_insights(df):
    """Generate factual, dataset-specific observations and recommendations."""
    profile = detect_column_types(df)
    insights = []

    missing = int(df.isna().sum().sum())
    missing_columns = int((df.isna().sum() > 0).sum())
    duplicates = int(df.duplicated().sum())

    if missing:
        insights.append(f"📊 Data quality: {missing:,} missing value(s) were found across {missing_columns:,} column(s).")
    else:
        insights.append("✅ Data quality: No missing values were detected in the uploaded data.")
    if duplicates:
        insights.append(f"🧾 Duplicate records: {duplicates:,} duplicate row(s) are present.")
    else:
        insights.append("🧾 Duplicate records: No duplicate rows were detected.")

    numeric = profile["numeric"]
    strongest_correlations = []
    if len(numeric) >= 2:
        numeric_df = df[numeric].apply(lambda s: numeric_series(df, s.name)).replace([np.inf, -np.inf], np.nan)
        corr = numeric_df.corr(numeric_only=True)
        for i, left in enumerate(numeric):
            for right in numeric[i + 1:]:
                value = corr.loc[left, right] if left in corr.index and right in corr.columns else np.nan
                if pd.notna(value):
                    strongest_correlations.append((abs(float(value)), float(value), left, right))

    for col in numeric:
        values = numeric_series(df, col).dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue

        minimum = float(values.min())
        maximum = float(values.max())
        average = float(values.mean())
        median = float(values.median())
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()) if iqr >= 0 else 0

        insights.append(
            f"📈 '{col}' highest value: {maximum:,.2f}; lowest value: {minimum:,.2f}; "
            f"average: {average:,.2f}; median: {median:,.2f}."
        )
        if outliers:
            insights.append(
                f"⚠️ '{col}' contains {outliers:,} potential outlier(s) based on the IQR rule. "
                "Review extreme rows before making decisions."
            )

    for col in profile["categorical"] + profile["boolean"]:
        counts = df[col].dropna().astype(str).value_counts()
        if counts.empty:
            continue
        top_value = str(counts.index[0])
        top_count = int(counts.iloc[0])
        share = top_count / len(df[col].dropna()) * 100 if len(df[col].dropna()) else 0
        insights.append(
            f"🏷️ '{col}' is most frequently '{top_value}' with {top_count:,} record(s) "
            f"({share:.1f}% of available values)."
        )

    date_columns = profile["date"] + profile["datetime"]
    for col in date_columns:
        dates = pd.to_datetime(df[col], errors="coerce").dropna()
        if dates.empty:
            continue
        insights.append(
            f"📅 '{col}' spans from {dates.min().strftime('%Y-%m-%d')} to "
            f"{dates.max().strftime('%Y-%m-%d')}."
        )

        if numeric:
            for target_col in numeric[:2]:
                temp = pd.DataFrame({
                    "date": dates,
                    "value": numeric_series(df.loc[dates.index], target_col).to_numpy()
                }).dropna()
                if len(temp) >= 3:
                    temp = temp.sort_values("date")
                    first, last = float(temp.iloc[0]["value"]), float(temp.iloc[-1]["value"])
                    if first != 0:
                        change = (last - first) / abs(first) * 100
                        direction = "increased" if change > 0 else "decreased" if change < 0 else "remained unchanged"
                        insights.append(
                            f"📈 Trend: '{target_col}' {direction} by {abs(change):.1f}% "
                            f"from the first to the last available '{col}' record."
                        )

    if strongest_correlations:
        strongest_correlations.sort(reverse=True)
        _, value, left, right = strongest_correlations[0]
        direction = "positive" if value >= 0 else "negative"
        strength = "strong" if abs(value) >= 0.7 else "moderate" if abs(value) >= 0.4 else "weak"
        insights.append(
            f"🔗 Correlation: '{left}' and '{right}' have a {strength} {direction} relationship "
            f"(correlation {value:.2f}). This indicates association, not causation."
        )

    if missing:
        insights.append("💡 Recommendation: Review or fill missing values only after checking whether they are truly unknown or structurally absent.")
    if duplicates:
        insights.append("💡 Recommendation: Verify duplicate rows before removing them to preserve legitimate repeated observations.")
    if numeric:
        insights.append("💡 Recommendation: Focus on the highest and lowest numeric values and investigate any identified outliers against the source records.")
    if len(profile["categorical"]):
        insights.append("💡 Recommendation: Monitor the most frequent category values and compare them with less common segments for meaningful differences.")
    if len(profile["date"] + profile["datetime"]) and numeric:
        insights.append("💡 Recommendation: Use the date range to review periodic changes and identify whether recent periods differ from earlier periods.")

    if not numeric and not profile["categorical"] and not date_columns:
        insights.append("The dataset profile is ready. Add numeric, categorical, or date columns to reveal more specific patterns.")

    return insights


def generate_ai_insights(df):
    """Structured insight cards for the Streamlit AI Insights page."""
    profile = detect_column_types(df)
    cards = []

    cards.append({
        "icon": "📊",
        "title": "Data overview",
        "text": f"Analyzed {len(df):,} records and {len(df.columns):,} columns.",
        "kind": "overview",
    })

    missing = int(df.isna().sum().sum())
    cards.append({
        "icon": "🧹",
        "title": "Data quality",
        "text": f"{missing:,} missing value(s) found; {int(df.duplicated().sum()):,} duplicate row(s) found.",
        "kind": "quality",
    })

    for col in profile["numeric"]:
        values = numeric_series(df, col).dropna()
        if values.empty:
            continue
        cards.append({
            "icon": "📈",
            "title": f"Highest and lowest: {col}",
            "text": f"Highest: {float(values.max()) :,.2f} | Lowest: {float(values.min()) :,.2f} | Average: {float(values.mean()) :,.2f}",
            "kind": "numeric",
        })

    for col in profile["categorical"] + profile["boolean"]:
        counts = df[col].dropna().astype(str).value_counts()
        if counts.empty:
            continue
        cards.append({
            "icon": "🏷️",
            "title": f"Most frequent: {col}",
            "text": f"'{counts.index[0]}' appears {int(counts.iloc[0]):,} time(s) ({counts.iloc[0] / counts.sum() * 100:.1f}% of available values).",
            "kind": "categorical",
        })

    numeric = profile["numeric"]
    if len(numeric) >= 2:
        corr_values = []
        numeric_df = df[numeric].apply(lambda s: numeric_series(df, s.name)).replace([np.inf, -np.inf], np.nan)
        corr = numeric_df.corr(numeric_only=True)
        for i, left in enumerate(numeric):
            for right in numeric[i + 1:]:
                value = corr.loc[left, right] if left in corr.index and right in corr.columns else np.nan
                if pd.notna(value):
                    corr_values.append((abs(float(value)), float(value), left, right))
        if corr_values:
            _, value, left, right = max(corr_values)
            cards.append({
                "icon": "🔗",
                "title": "Strongest numeric relationship",
                "text": f"'{left}' and '{right}' have a correlation of {value:.2f}. This is association, not proof of causation.",
                "kind": "correlation",
            })

    for col in profile["date"] + profile["datetime"]:
        dates = pd.to_datetime(df[col], errors="coerce").dropna()
        if dates.empty:
            continue
        cards.append({
            "icon": "📅",
            "title": f"Date coverage: {col}",
            "text": f"The available records span {dates.min().strftime('%Y-%m-%d')} through {dates.max().strftime('%Y-%m-%d')}.",
            "kind": "date",
        })

    if missing:
        cards.append({
            "icon": "💡",
            "title": "Recommendation: improve data quality",
            "text": "Identify why values are missing and whether they should be filled, retained, or removed based on their meaning.",
            "kind": "recommendation",
        })
    if numeric:
        cards.append({
            "icon": "🎯",
            "title": "Recommendation: investigate extremes",
            "text": "Review the highest, lowest and outlying values against source records before applying operational decisions.",
            "kind": "recommendation",
        })

    return cards


def make_kpis(df):
    return generate_dynamic_kpis(df)


def generate_insights(df):
    return generate_data_insights(df)


def detect_iqr_anomalies(df, columns=None, multiplier=1.5):
    """Detect unusually low and high values using the IQR rule.

    The input dataframe is never modified. Columns with fewer than four valid
    numeric values are skipped with an explanation, making this safe for small
    datasets and missing-heavy columns.
    """
    if df is None or df.empty:
        return df.iloc[0:0].copy(), df.iloc[0:0].copy(), [], {}

    if columns:
        selected = [col for col in columns if col in df.columns]
    else:
        selected = detect_column_types(df)["numeric"]

    if not selected:
        return df.iloc[0:0].copy(), df.copy(), [], {"selected_columns": [], "message": "No numeric columns are available."}

    work = df.copy()
    anomaly_mask = pd.Series(False, index=work.index)
    reasons = pd.Series("", index=work.index, dtype="string")
    summaries = {}
    skipped = []

    for col in selected:
        values = numeric_series(work, col).replace([np.inf, -np.inf], np.nan)
        valid_values = values.dropna()

        if len(valid_values) < 4:
            skipped.append({
                "column": col,
                "reason": f"Skipped because only {len(valid_values)} valid numeric value(s) are available; at least 4 are required.",
            })
            continue

        q1 = float(valid_values.quantile(0.25))
        q3 = float(valid_values.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        low_mask = values.notna() & (values < lower_bound)
        high_mask = values.notna() & (values > upper_bound)
        column_mask = low_mask | high_mask
        anomaly_mask |= column_mask

        low_text = values.map(lambda value: f"{col}={value:,.2f} is unusually low below {lower_bound:,.2f}; " if pd.notna(value) and value < lower_bound else "")
        high_text = values.map(lambda value: f"{col}={value:,.2f} is unusually high above {upper_bound:,.2f}; " if pd.notna(value) and value > upper_bound else "")
        column_reason = low_text.fillna("") + high_text.fillna("")
        reasons = reasons.mask(column_mask, reasons.fillna("").add(column_reason[column_mask].fillna("")))

        summaries[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "low_count": int(low_mask.sum()),
            "high_count": int(high_mask.sum()),
            "count": int(column_mask.sum()),
        }

    anomalies = work.loc[anomaly_mask].copy()
    normal = work.loc[~anomaly_mask].copy()

    if len(anomalies):
        anomalies["Anomaly Reason"] = reasons.loc[anomalies.index].astype("string").str.rstrip("; ")
        anomalies["Anomaly Type"] = ""
        for col, summary in summaries.items():
            values = numeric_series(anomalies, col)
            low_mask = values.notna() & (values < summary["lower_bound"])
            high_mask = values.notna() & (values > summary["upper_bound"])
            anomalies.loc[low_mask, "Anomaly Type"] = anomalies.loc[low_mask, "Anomaly Type"].add(f"{col}: Low; ").str.rstrip()
            anomalies.loc[high_mask, "Anomaly Type"] = anomalies.loc[high_mask, "Anomaly Type"].add(f"{col}: High; ").str.rstrip()

    total_count = len(anomalies)
    percentage = (total_count / len(work) * 100) if len(work) else 0.0
    metadata = {
        "selected_columns": selected,
        "summaries": summaries,
        "skipped": skipped,
        "total_records": len(work),
        "anomaly_count": total_count,
        "normal_count": len(normal),
        "anomaly_percentage": percentage,
    }
    return normal, anomalies, skipped, metadata


def generate_dynamic_charts(df):
    """Suggest chart specifications that match the uploaded dataset's column types."""
    types = detect_column_types(df)
    numeric = types["numeric"]
    categorical = types["categorical"] + types["boolean"]
    dates = types["date"] + types["datetime"]
    charts = []

    for column in numeric[:2]:
        if numeric_series(df, column).notna().any():
            charts.append({"kind": "histogram", "x": column, "title": f"Distribution of {column}"})
    for column in categorical[:2]:
        if df[column].notna().any():
            charts.append({"kind": "category_bar", "x": column, "title": f"{column} distribution"})
    if dates and numeric:
        valid_dates = pd.to_datetime(df[dates[0]], errors="coerce").dropna()
        period = "year" if len(valid_dates) and (valid_dates.max() - valid_dates.min()).days >= 1095 else "month"
        charts.append({
            "kind": "time_series",
            "x": dates[0],
            "y": numeric[0],
            "period": period,
            "title": f"{numeric[0]} {period}ly trend",
        })
    if categorical and numeric:
        charts.append({
            "kind": "grouped_bar",
            "x": categorical[0],
            "y": numeric[0],
            "title": f"Average {numeric[0]} by {categorical[0]}",
        })
    if len(numeric) >= 2:
        charts.append({
            "kind": "scatter",
            "x": numeric[0],
            "y": numeric[1],
            "title": f"{numeric[0]} vs {numeric[1]}",
        })

    return {
        "types": types,
        "numeric": numeric[:8],
        "categorical": categorical[:8],
        "dates": dates,
        "charts": charts[:6],
    }


def train_dynamic_model(df, date_col, target_col, forecast_days=30):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    temp = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce"), "target": numeric_series(df, target_col)})
    temp = temp.dropna().sort_values("date").groupby("date", as_index=False)["target"].mean()
    if len(temp) < 14:
        raise ValueError("At least 14 valid date-and-target observations are required.")
    temp["time_index"] = np.arange(len(temp), dtype=float)
    features = ["time_index"]
    split = max(2, int(len(temp) * 0.8))
    model = RandomForestRegressor(n_estimators=150, random_state=42, min_samples_leaf=2)
    model.fit(temp.iloc[:split][features], temp.iloc[:split]["target"])
    pred = model.predict(temp.iloc[split:][features]) if len(temp.iloc[split:]) else model.predict(temp.iloc[-1:][features])
    mae = float(mean_absolute_error(temp.iloc[split:]["target"], pred)) if len(temp.iloc[split:]) else 0.0
    r2 = float(r2_score(temp.iloc[split:]["target"], pred)) if len(temp.iloc[split:]) > 1 else 0.0
    last = temp["date"].max()
    last_index = temp["time_index"].max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=forecast_days, freq="D")
    future = pd.DataFrame({"date": future_dates})
    future["time_index"] = np.arange(last_index + 1, last_index + 1 + forecast_days)
    future["predicted_target"] = np.maximum(model.predict(future[features]), 0)
    return future, mae, r2


def train_sales_model(df, date_col, sales_col, forecast_days=30):
    return train_dynamic_model(df, date_col, sales_col, forecast_days)
