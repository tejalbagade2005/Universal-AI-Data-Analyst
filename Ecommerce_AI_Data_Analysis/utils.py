import re
import pandas as pd
import numpy as np


def load_data(file):
    name = getattr(file, "name", "").lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="utf-8-sig")
        except Exception:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    raise ValueError("Unsupported file format. Upload a CSV or Excel (.xlsx) file.")


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_col(df, field):
    """Return the original dataframe column name for a business field.

    Matching is case-insensitive and ignores spaces, underscores, punctuation,
    and common suffix/prefix variations. It is intentionally alias-based so it
    works across CSV and Excel uploads with different header conventions.
    """
    if df is None or df.empty:
        return None

    aliases = {
        "order": ["orderid", "orderno", "ordernumber", "transactionid", "invoiceid", "invoicenumber", "order", "ordercode"],
        "date": ["orderdate", "purchasedate", "purchase date", "date", "transactiondate", "invoicedate", "saldate", "shipdate", "createddate"],
        "customer": ["customerid", "customer", "customername", "clientid", "client", "clientname", "userid", "accountid", "buyerid"],
        "category": ["category", "productcategory", "itemcategory", "department", "categoryname", "subcategory", "producttype", "segment"],
        "product": ["product", "productname", "item", "itemname", "sku", "productid", "productcode", "itemdescription", "description"],
        "city": ["city", "town", "location", "shipcity", "customercity", "region", "state", "customerlocation", "shippingcity"],
        "sales": ["sales", "revenue", "totalsales", "grosssales", "netsales", "orderamount", "amount", "salesamount", "totalamount", "totalrevenue", "billamount", "saleamount"],
        "profit": ["profit", "netprofit", "grossprofit", "profitamount", "totalprofit", "netmargin", "earnings"],
        "quantity": ["quantity", "qty", "units", "unitquantity", "orderquantity", "pieces", "volume"],
        "payment": ["paymentmethod", "paymenttype", "paymentmode", "paymode", "payment", "paymentoption", "modeofpayment"],
    }

    normalized = {_normalize(col): col for col in df.columns}
    field_key = _normalize(field)

    # 1. Exact match, including aliases and names with spaces/underscores removed.
    candidates = aliases.get(field_key, aliases.get(field.lower(), [field]))
    for candidate in candidates:
        exact = _normalize(candidate)
        if exact in normalized:
            return normalized[exact]

    # 2. Exact normalized match using the field supplied directly.
    if field_key in normalized:
        return normalized[field_key]

    # 3. Conservative token/sub-string matching.
    for key, original in normalized.items():
        if field_key and (field_key in key or key in field_key):
            return original

    if field_key in ("sales", "revenue"):
        for key, original in normalized.items():
            if any(token in key for token in ("sale", "revenue", "amount", "netbill", "selling")):
                return original
    if field_key == "profit":
        for key, original in normalized.items():
            if "profit" in key or key in ("margin", "netmargin"):
                return original
    if field_key == "date":
        for key, original in normalized.items():
            if "date" in key or "time" in key:
                return original
    return None


def numeric_series(df, col):
    if not col or col not in df.columns:
        return pd.Series([0.0] * len(df), index=df.index, dtype="float64")
    cleaned = (df[col].astype("string").str.replace(r"[₹,$,%]", "", regex=True)
               .str.replace(",", "", regex=False)
               .str.replace("−", "-", regex=False)
               .str.strip())
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def clean_data(df, drop_duplicates=False, missing_strategy="keep"):
    data = df.copy()
    notes = []

    data.columns = [str(c).strip().replace(" ", "_") for c in data.columns]

    before = len(data)
    if drop_duplicates:
        data = data.drop_duplicates()
        notes.append(f"Removed {before - len(data)} duplicate row(s).")
    else:
        notes.append(f"Duplicate rows detected: {int(df.duplicated().sum())}; no rows changed.")

    for col in data.columns:
        if any(token in col.lower() for token in ["date", "time"]):
            converted = pd.to_datetime(data[col], errors="coerce")
            if converted.notna().sum() > 0:
                data[col] = converted
                notes.append(f"Converted '{col}' to datetime.")

    for col in data.columns:
        if any(token in col.lower() for token in ["sales", "revenue", "profit", "price", "quantity", "qty", "discount", "amount"]):
            converted = pd.to_numeric(
                data[col].astype("string").str.replace(r"[₹,$,%]", "", regex=True)
                .str.replace(",", "", regex=False),
                errors="coerce",
            )
            if converted.notna().sum() > 0:
                data[col] = converted

    missing = int(data.isna().sum().sum())
    if missing_strategy == "drop_rows":
        before_missing = len(data)
        data = data.dropna()
        notes.append(f"Dropped {before_missing - len(data)} row(s) containing missing values.")
    elif missing_strategy == "fill_missing":
        fill_count = int(data.isna().sum().sum())
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].median())
            else:
                data[col] = data[col].fillna("Unknown")
        notes.append(f"Filled {fill_count} missing cell(s) with median or 'Unknown'.")

    notes.append(f"Final cleaned view contains {len(data):,} rows and {len(data.columns):,} columns.")
    return data, notes


def make_kpis(df):
    sales_col = find_col(df, "sales")
    profit_col = find_col(df, "profit")
    order_col = find_col(df, "order")
    customer_col = find_col(df, "customer")
    product_col = find_col(df, "product")

    sales = float(numeric_series(df, sales_col).sum())
    profit = float(numeric_series(df, profit_col).sum())

    if order_col:
        orders = int(df[order_col].nunique(dropna=True))
    else:
        orders = len(df)

    customers = int(df[customer_col].nunique(dropna=True)) if customer_col else 0
    products = int(df[product_col].nunique(dropna=True)) if product_col else 0

    sales_values = numeric_series(df, sales_col)
    positive_sales = sales_values[sales_values != 0]
    return {
        "sales": sales,
        "profit": profit,
        "orders": orders,
        "customers": customers,
        "aov": sales / orders if orders else 0.0,
        "products": products,
        "average": float(sales_values.mean()) if len(sales_values) else 0.0,
        "maximum": float(sales_values.max()) if len(sales_values) else 0.0,
        "minimum": float(positive_sales.min()) if len(positive_sales) else 0.0,
    }


def generate_insights(df):
    insights = []
    k = make_kpis(df)
    sales_col = find_col(df, "sales")
    profit_col = find_col(df, "profit")
    cat_col = find_col(df, "category")
    city_col = find_col(df, "city")
    date_col = find_col(df, "date")
    product_col = find_col(df, "product")

    if sales_col:
        insights.append(f"Total revenue is ₹{k['sales']:,.2f} across {k['orders']:,} unique orders.")
    if profit_col:
        insights.append(f"Total profit is ₹{k['profit']:,.2f}.")

    if cat_col and sales_col:
        sums = df.groupby(cat_col, dropna=True)[sales_col].apply(numeric_series if False else lambda s: pd.to_numeric(s, errors="coerce").fillna(0).sum()).sort_values(ascending=False)
        if not sums.empty:
            insights.append(f"Highest-revenue category: '{sums.index[0]}' at ₹{sums.iloc[0]:,.2f}.")
            insights.append(f"Lowest-performing category: '{sums.index[-1]}' at ₹{sums.iloc[-1]:,.2f}.")

    if product_col and profit_col:
        temp = df[[product_col, profit_col]].copy()
        temp["_profit"] = numeric_series(temp, profit_col)
        sums = temp.groupby(product_col, dropna=True)["_profit"].sum().sort_values(ascending=False)
        if not sums.empty:
            insights.append(f"Most profitable product: '{sums.index[0]}', contributing ₹{sums.iloc[0]:,.2f}.")

    if city_col and sales_col:
        temp = df[[city_col, sales_col]].copy()
        temp["_sales"] = numeric_series(temp, sales_col)
        sums = temp.groupby(city_col, dropna=True)["_sales"].sum().sort_values(ascending=False)
        if not sums.empty:
            insights.append(f"Highest-sales city: '{sums.index[0]}', with ₹{sums.iloc[0]:,.2f} in sales.")

    if date_col and sales_col:
        temp = df[[date_col, sales_col]].copy()
        temp["_date"] = pd.to_datetime(temp[date_col], errors="coerce")
        temp["_sales"] = numeric_series(temp, sales_col)
        temp = temp.dropna(subset=["_date"])
        if not temp.empty:
            monthly = temp.groupby(temp["_date"].dt.to_period("M"))["_sales"].sum()
            if not monthly.empty:
                month = monthly.idxmax()
                insights.append(f"Best-performing month: {month.strftime('%B %Y')} with ₹{monthly.max():,.2f} in sales.")

    if len(insights) == 0:
        insights.append("Required columns such as Sales, Profit, Category, City, Product, or Order Date were not found. Upload a compatible dataset to unlock insights.")
    return insights


def get_data_profile(df):
    numeric = df.select_dtypes(include=np.number)
    summary = df.describe(include="all").transpose().reset_index(names="Column")
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": pd.DataFrame({"Column": df.columns, "Data Type": df.dtypes.astype(str).values}),
        "summary": summary,
        "numeric_columns": numeric.columns.tolist(),
    }


def train_sales_model(df, date_col, sales_col, forecast_days=30):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score

    temp = df[[date_col, sales_col]].copy()
    temp["date"] = pd.to_datetime(temp[date_col], errors="coerce")
    temp["sales"] = numeric_series(temp, sales_col)
    temp = temp.dropna(subset=["date"]).groupby("date", as_index=False)["sales"].sum().sort_values("date")

    if len(temp) < 14:
        raise ValueError("At least 14 valid date-based observations are required for prediction.")

    temp["time_index"] = np.arange(len(temp), dtype=float)
    temp["day"] = temp["date"].dt.day
    temp["month"] = temp["date"].dt.month
    temp["weekday"] = temp["date"].dt.weekday
    features = ["time_index", "day", "month", "weekday"]

    split = max(2, int(len(temp) * 0.8))
    x_train, x_test = temp.iloc[:split][features], temp.iloc[split:][features]
    y_train, y_test = temp.iloc[:split]["sales"], temp.iloc[split:]["sales"]

    model = RandomForestRegressor(n_estimators=150, random_state=42, min_samples_leaf=2)
    model.fit(x_train, y_train)

    test_predictions = model.predict(x_test) if len(x_test) else model.predict(x_train.iloc[-1:])
    mae = float(mean_absolute_error(y_test, test_predictions)) if len(y_test) else 0.0
    r2 = float(r2_score(y_test, test_predictions)) if len(y_test) > 1 else 0.0

    last_date = temp["date"].max()
    last_index = temp["time_index"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")
    future = pd.DataFrame({"date": future_dates})
    future["time_index"] = np.arange(last_index + 1, last_index + 1 + forecast_days)
    future["day"] = future["date"].dt.day
    future["month"] = future["date"].dt.month
    future["weekday"] = future["date"].dt.weekday
    future["predicted_sales"] = np.maximum(model.predict(future[features]), 0)

    return future[["date", "predicted_sales"]], mae, r2
