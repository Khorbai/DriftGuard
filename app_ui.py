"""
app_ui.py - presentation app for DriftGuard (Streamlit).

Author: Bailey Khor
Design: Bailey Khor (what the app shows and how it loads data).
Code: generated with Claude from my design (see PROMPTS.md).

Run:  python -m streamlit run app_ui.py
Tabs: Live replay, Compare strategies, Tree performance heatmap.
"""

import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from drift_guard import DriftGuard

st.set_page_config(page_title="DriftGuard: learning when to retrain", layout="wide")

NAVY = "#14213D"
PAPER = "#F7F6F1"
ORANGE = "#D9822B"
BLUE = "#2F5F98"
GREY = "#8A94A6"
RED = "#C2410C"
TEAL = "#3E8E7E"
LIGHT_BLUE = "#7FA7D1"
LIGHT_TEAL = "#8CC2B5"
PURPLE = "#6B4FA3"

NO_LABEL = -1

MISSING_LABEL_TEXT = {"", "unknown", "unlabeled", "unlabelled", "?", "na", "n/a", "nan", "none", "null", "-"}

COMMON_LABEL_NAMES = ["label", "labels", "class", "target", "y", "fraud", "is_fraud", "isfraud",
                      "fraud_bool", "outcome", "illicit"]
LABEL_WORDS = ["fraud", "label", "target", "class"]
NORMAL_NAMES = {"benign", "normal", "licit", "legit", "legitimate", "no", "false", "negative", "0"}
TIME_NAMES = ["time_step", "timestep", "step", "month", "week", "day", "year", "date", "timestamp", "time"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stMetric {{font-family: 'Inter', 'Segoe UI', sans-serif;}}
.block-container {{padding-top: 1.6rem; max-width: 1450px;}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, #1E3A66 55%, {BLUE} 100%); color: white;
  padding: 30px 38px 26px 38px; border-radius: 16px; margin-bottom: 1.3rem;
  box-shadow: 0 10px 30px rgba(20, 33, 61, .25);}}
.hero h1 {{color: white; font-size: 2.6rem; font-weight: 800; margin: 0; letter-spacing: -0.5px;}}
.hero p {{color: #D6E0F0; font-size: 1.15rem; margin: .35rem 0 1rem 0;}}
.chip {{display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  color: white; padding: 5px 13px; border-radius: 999px; font-size: .85rem; margin: 0 6px 4px 0;}}
div[data-testid="stMetric"] {{background: white; border: 1px solid #E6E9EF; border-radius: 12px;
  padding: 14px 18px; box-shadow: 0 1px 4px rgba(20,33,61,.06); border-top: 4px solid {BLUE};}}
div[data-testid="stMetricValue"] {{font-weight: 700;}}
button[data-baseweb="tab"] p {{font-size: 1.05rem; font-weight: 600;}}
.stButton > button {{border-radius: 10px; font-weight: 600; padding: .55rem 1.3rem;}}
.note {{color: #5B6575; font-size: .97rem; line-height: 1.5;}}
.status {{border-radius: 14px; padding: 16px 18px; color: white; margin-top: .4rem;
  box-shadow: 0 4px 14px rgba(20,33,61,.12);}}
.status .big {{font-size: 1.7rem; font-weight: 800; letter-spacing: .5px;}}
.status .small {{font-size: .92rem; opacity: .95; margin-top: 4px;}}
.keep {{background: linear-gradient(135deg, #2F8F7E, #3FA98F);}}
.retrain {{background: linear-gradient(135deg, {ORANGE}, #E9A23B);}}
.wait {{background: linear-gradient(135deg, {RED}, #DC5A2A);}}
.idle {{background: linear-gradient(135deg, #8A94A6, #A3ACBB);}}
.banner {{background: #EEF4FB; border-left: 6px solid {BLUE}; border-radius: 10px; padding: 16px 20px;
  font-size: 1.08rem; color: {NAVY}; margin: .6rem 0 1rem 0;}}
.flow {{display: flex; gap: 14px; margin: .5rem 0 1.4rem 0; flex-wrap: wrap;}}
.step {{flex: 1; min-width: 190px; background: white; border: 1px solid #E6E9EF; border-radius: 14px;
  padding: 16px 18px; box-shadow: 0 1px 4px rgba(20,33,61,.06);}}
.step .num {{display: inline-block; width: 30px; height: 30px; border-radius: 50%; background: {BLUE};
  color: white; text-align: center; line-height: 30px; font-weight: 700; margin-bottom: 8px;}}
.step h4 {{margin: 0 0 6px 0; color: {NAVY};}}
.step p {{margin: 0; color: #5B6575; font-size: .93rem;}}
</style>
<div class="hero">
  <h1>DriftGuard</h1>
  <p>A model that watches its own learned patterns, and retrains only when they stop working.</p>
  <span class="chip">Random Forest</span><span class="chip">Pattern survival</span>
  <span class="chip">Tree agreement (no labels)</span><span class="chip">Any CSV</span>
</div>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading the Elliptic dataset...")
def load_elliptic(folder):
    """Read the two Elliptic files and return one table: time_step, 165 features, label (illicit / licit / unknown)."""
    features = pd.read_csv(os.path.join(folder, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(os.path.join(folder, "elliptic_txs_classes.csv"))
    data = features.merge(classes, left_on=0, right_on="txId")

    table = pd.DataFrame(data.iloc[:, 2:167].to_numpy(np.float32),
                         columns=[f"f{i}" for i in range(165)])
    table.insert(0, "time_step", data[1].to_numpy())

    labels = []
    for value in data["class"].astype(str):
        if value == "1":
            labels.append("illicit")
        elif value == "2":
            labels.append("licit")
        else:
            labels.append("unknown")
    table["label"] = labels
    return table


@st.cache_data(show_spinner="Looking for the Elliptic dataset...")
def find_elliptic():
    """Look for the Elliptic folder next to the app, in the current folder, Downloads, Desktop, Documents and home (3 levels deep)."""
    here = Path(__file__).resolve().parent
    home = Path.home()
    places = [here, Path.cwd(), here.parent, home / "Downloads", home / "Desktop", home / "Documents", home]
    patterns = ["elliptic_txs_features.csv", "*/elliptic_txs_features.csv",
                "*/*/elliptic_txs_features.csv", "*/*/*/elliptic_txs_features.csv"]
    for place in places:
        if not place.is_dir():
            continue
        for pattern in patterns:
            try:
                for found in place.glob(pattern):
                    if (found.parent / "elliptic_txs_classes.csv").is_file():
                        return str(found.parent)
            except OSError:
                pass
    return ""


@st.cache_data(show_spinner="Reading the CSV...")
def load_csv(path_or_file):
    """Read CSV, TSV, Excel or Parquet. If a CSV comes out as one column, guess the separator (for example ';')."""
    name = str(getattr(path_or_file, "name", path_or_file)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(path_or_file)
    if name.endswith((".tsv", ".tab")):
        return pd.read_csv(path_or_file, sep="\t")
    table = pd.read_csv(path_or_file)
    if table.shape[1] == 1:
        if hasattr(path_or_file, "seek"):
            path_or_file.seek(0)
        table = pd.read_csv(path_or_file, sep=None, engine="python")
    return table


def looks_like_dates(column):
    """True if at least 90% of a sample of the column can be read as dates."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return True
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return False
    sample = column.dropna().astype(str).head(300)
    if len(sample) == 0 or not sample.str.contains(r"\d", regex=True).all():
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def parse_moments(column):
    """Turn a date column into timestamps, choosing day-first or month-first.
    Pick the reading with fewer failures; then the one that keeps the rows in time order;
    then the one with the smaller time span (a real recording covers a short period).
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return column

    month_first = pd.to_datetime(column, errors="coerce", format="mixed", dayfirst=False)
    day_first = pd.to_datetime(column, errors="coerce", format="mixed", dayfirst=True)

    if day_first.isna().sum() < month_first.isna().sum():
        return day_first
    if month_first.isna().sum() < day_first.isna().sum():
        return month_first

    in_order_month_first = (month_first.diff().dropna() >= pd.Timedelta(0)).mean()
    in_order_day_first = (day_first.diff().dropna() >= pd.Timedelta(0)).mean()
    if in_order_day_first > in_order_month_first + 0.01:
        return day_first
    if in_order_month_first > in_order_day_first + 0.01:
        return month_first

    span_month_first = month_first.max() - month_first.min()
    span_day_first = day_first.max() - day_first.min()
    if span_day_first < span_month_first:
        return day_first
    return month_first


def looks_like_regression(column):
    """A numeric label with more than 20 values is a regression target (split at the median)."""
    values = column[~is_missing(column)]
    return pd.api.types.is_numeric_dtype(values) and values.nunique() > 20


def is_missing(column):
    """True for empty cells and texts like 'unknown', '?', 'n/a' that mean 'no label'."""
    as_text = column.astype(str).str.strip().str.lower()
    return column.isna() | as_text.isin(MISSING_LABEL_TEXT)


def guess_label_column(df):
    """Guess the label column: a usual name (label, class, fraud...), then a name containing such a word, then a column with 2-10 values."""
    for name in COMMON_LABEL_NAMES:
        for column in df.columns:
            if str(column).strip().lower() == name:
                return column

    for column in df.columns:
        name = str(column).lower()
        for word in LABEL_WORDS:
            if word in name and df[column].nunique() <= 10:
                return column

    few_values = []
    for column in df.columns:
        n_values = df[column][~is_missing(df[column])].nunique()
        if 2 <= n_values <= 10:
            few_values.append(column)

    if few_values:
        return few_values[-1]
    return df.columns[-1]


# ---------------------------------------------------------------- 1. Choose the dataset
with st.sidebar:
    st.header("1 · Dataset")
    source = st.radio("Source", ["Elliptic (folder)", "Upload a CSV", "CSV file path"],
                      help="Large files load faster from a file path.")
    df = None
    is_elliptic = False

    try:
        if source == "Elliptic (folder)":
            folder = st.text_input("Folder", find_elliptic(),
                                   help="Found automatically. Paste another folder here if needed.")
            if folder and os.path.isfile(os.path.join(folder, "elliptic_txs_features.csv")):
                df = load_elliptic(folder)
                is_elliptic = True
            else:
                st.warning("Elliptic dataset not found. Paste the folder that has elliptic_txs_features.csv.")

        elif source == "Upload a CSV":
            uploaded = st.file_uploader("Data file", type=["csv", "tsv", "txt", "xlsx", "xls", "parquet"])
            if uploaded is not None:
                df = load_csv(uploaded)

        else:
            path = st.text_input("Path to a data file (.csv, .xlsx, .parquet...)")
            if path and os.path.isfile(path):
                df = load_csv(path)
            elif path:
                st.warning("File not found.")

    except Exception as error:
        st.error(f"Could not read the data: {error}")
        df = None

if df is None:
    st.info("Choose a dataset in the sidebar to begin. Any CSV with a label column works: "
            "rows in time order, or a column that says which period each row belongs to.")
    st.stop()


all_columns = list(df.columns)

# ---------------------------------------------------------------- 2. Label, class to detect, time column
with st.sidebar:
    st.header("2 · Columns")
    guessed = guess_label_column(df)
    label_col = st.selectbox("Label column (what to predict)", all_columns,
                             index=all_columns.index(guessed),
                             help="Found automatically from its name or its few distinct values; "
                                  "change it if needed.")

    if looks_like_regression(df[label_col]):
        cut = float(df[label_col][~is_missing(df[label_col])].median())
        new_labels = []
        for value in df[label_col]:
            if pd.isna(value):
                new_labels.append(None)
            elif value > cut:
                new_labels.append("high")
            else:
                new_labels.append("low")
        df = df.copy()
        df[label_col] = new_labels
        st.caption(f"This label is a number, so it is turned into two classes: **high** (above the "
                   f"median, {cut:g}) and **low**.")

    missing = is_missing(df[label_col])
    n_labelled = int((~missing).sum())
    n_unlabelled = len(df) - n_labelled
    if n_labelled == len(df):
        kind = "fully labelled"
    elif n_labelled == 0:
        kind = "not labelled"
    else:
        kind = "partly labelled"
    st.caption(f"Detected: **{kind}** · {n_labelled:,} labelled rows ({n_labelled / len(df):.0%}), "
               f"{n_unlabelled:,} without a label")

    if n_labelled == 0:
        st.error("No labels found in this column. DriftGuard needs labels for at least the first batches, "
                 "to learn what the patterns look like. After that, new batches may come without labels.")
        st.stop()

    class_counts = df[label_col][~missing].value_counts()
    class_values = class_counts.index.tolist()
    if len(class_values) < 2:
        st.error("The label column needs at least two different values.")
        st.stop()

    normal_class = None
    for value in class_values:
        if str(value).strip().lower() in NORMAL_NAMES:
            normal_class = value
            break

    rest_of = None
    if len(class_values) == 2:
        one_class = True
    else:
        one_class = st.toggle("Score one class against the rest", value=True,
                              help="Off: macro F1 over all classes.")
    if one_class and len(class_values) > 2 and normal_class is not None:
        choices = [f"Anything except '{normal_class}'"] + class_values
        picked = st.selectbox("Class to detect (scored with F1)", choices, index=0,
                              help="With several kinds of attack or fraud, the usual task is to catch "
                                   "anything that is not normal.")
        if picked == choices[0]:
            rest_of = normal_class
            positive = f"not {normal_class}"
        else:
            positive = picked
        mode = "binary"
    elif one_class:
        if "illicit" in class_values:
            default_class = class_values.index("illicit")
        elif "high" in class_values and "low" in class_values:
            default_class = class_values.index("high")
        elif 1 in class_values and len(class_values) == 2:
            default_class = class_values.index(1)
        else:
            default_class = len(class_values) - 1
        positive = st.selectbox("Class to detect (scored with F1)", class_values, index=default_class,
                                help="By default the rarest class, which is usually the one to catch.")
        mode = "binary"
    else:
        positive = None
        mode = "macro"

    options = []
    for column in all_columns:
        if column != label_col:
            options.append(column)

    found_time = None
    for name in TIME_NAMES:
        for column in options:
            if str(column).lower() == name and found_time is None:
                found_time = column
    if found_time is None:
        for column in options:
            if looks_like_dates(df[column]):
                found_time = column
                break

    if is_elliptic or found_time is not None:
        split_default = 0
    else:
        split_default = 1
    split = st.radio("Split the stream into batches by", ["A time column", "Fixed batch size"],
                     index=split_default)
    time_col = None
    batch_size = None
    target_batches = 30
    shuffle = False
    if split == "A time column":
        default_time = 0
        if found_time is not None:
            default_time = options.index(found_time)
        time_col = st.selectbox("Time column", options, index=default_time)
        if df[time_col].nunique() > 100:
            target_batches = st.slider("Number of batches", 8, 100, 30,
                                       help="This time column has many values, so time is cut into "
                                            "this many periods.")
    else:
        default_size = len(df) / 30
        if default_size >= 1000:
            default_size = round(default_size, -2)
        elif default_size >= 100:
            default_size = round(default_size, -1)
        default_size = int(min(100_000, max(5, default_size)))
        batch_size = st.number_input("Rows per batch", 5, 100_000, default_size, step=10)
        shuffle = st.checkbox("Shuffle the rows first", value=False,
                              help="Only for files with no time order (for example sorted by class).")

    can_ignore = []
    for column in all_columns:
        if column != label_col and column != time_col:
            can_ignore.append(column)
    ignored = st.multiselect("Columns to ignore (IDs...)", can_ignore)


@st.cache_data(show_spinner="Looking at the columns...")
def gives_away_label(values, labels):
    """True if a text column with few values is a stand-in for the label: every value of the column
    always goes with the same label (for example an "Attack Name" column). Training on it would
    be label leakage, so such columns are skipped."""
    known = ~is_missing(labels)
    values = values[known].astype(str)
    labels = labels[known].astype(str)
    if values.nunique() < 2 or values.nunique() > 100:
        return False
    labels_per_value = labels.groupby(values).nunique()
    return bool((labels_per_value == 1).all())


def looks_like_identifier(name):
    """Column names of identifiers such as IP addresses or flow IDs (they let a model memorise
    who the attacker is instead of learning what the traffic looks like)."""
    words = str(name).lower().replace("_", " ").replace("-", " ").split()
    return "ip" in words or "id" in words or str(name).lower().endswith("ip")


def column_roles(df, label_col, time_col, ignored):
    """Sort columns into numeric features, text features to encode (few distinct values)
    and skipped columns (dates, IDs, IP addresses, free text, and columns that give away the label).
    """
    numeric = []
    encoded = []
    skipped = []
    for column in df.columns:
        if column in (label_col, time_col) or column in ignored:
            continue
        values = df[column]
        is_number = pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values)
        if looks_like_identifier(column) or (not is_number and gives_away_label(values, df[label_col])):
            skipped.append(column)
        elif is_number:
            numeric.append(column)
        elif looks_like_dates(values):
            skipped.append(column)
        else:
            n_values = values.nunique()
            if n_values <= 1 or n_values > 0.5 * len(values):
                skipped.append(column)
            else:
                encoded.append(column)
    return numeric, encoded, skipped


numeric_cols, encoded_cols, skipped_text_cols = column_roles(df, label_col, time_col, tuple(ignored))
feature_cols = numeric_cols + encoded_cols

if not feature_cols:
    st.error("No usable feature columns left. Check the column choices in the sidebar.")
    st.stop()


def number_the_values(values):
    """Number each distinct value in order of first appearance (batch numbers and their names)."""
    order = []
    position = {}
    for value in values:
        if pd.isna(value) or value in position:
            continue
        position[value] = len(order)
        order.append(value)

    numbers = []
    for value in values:
        if pd.isna(value):
            numbers.append(-1)
        else:
            numbers.append(position[value])
    names = [str(value) for value in order]
    return np.array(numbers), names


def equal_batches(times, target_batches):
    """Cut rows already in time order into target_batches batches of equal size."""
    numbers = (np.arange(len(times)) * target_batches) // len(times)
    names = []
    for b in range(target_batches):
        part = times[numbers == b]
        if len(part) == 0:
            names.append(str(b + 1))
        elif pd.api.types.is_datetime64_any_dtype(part):
            names.append(part.iloc[0].strftime("%Y-%m-%d %H:%M"))
        else:
            names.append(f"{part.iloc[0]} – {part.iloc[-1]}")
    return numbers, names


def batch_numbers(times, target_batches):
    """Batch number for every row from a time column. For dates, try hours, days, weeks,
    months, quarters and years and keep the period whose count of batches is closest to the target.
    """
    if looks_like_dates(times):
        moments = parse_moments(times)

        best_periods = None
        best_distance = None
        for period in ["h", "D", "W", "M", "Q", "Y"]:
            periods = moments.dt.to_period(period)
            count = periods.nunique()
            if count < 8 or count > 100:
                continue
            distance = abs(count - target_batches)
            if best_distance is None or distance < best_distance:
                best_periods = periods
                best_distance = distance

        if best_periods is not None:
            return number_the_values(best_periods)
        return equal_batches(moments.reset_index(drop=True), target_batches)

    if times.nunique() <= 100:
        return number_the_values(times)
    return equal_batches(times.reset_index(drop=True), target_batches)


@st.cache_data(show_spinner="Preparing the stream...")
def prepare(df, label_col, time_col, batch_size, target_batches, numeric_cols, encoded_cols, positive, mode,
            shuffle, rest_of):
    """Data preprocessing: optional shuffle, sort by time, assign batches, fill missing numbers with the
    median, encode text columns as category codes, and build the label (1 = class to detect, -1 = unknown).
    """
    data = df.reset_index(drop=True)
    if shuffle:
        order = np.random.default_rng(0).permutation(len(data))
        data = data.iloc[order].reset_index(drop=True)

    if time_col is not None:
        if looks_like_dates(data[time_col]):
            moments = parse_moments(data[time_col]).to_numpy()
            order = np.argsort(moments, kind="stable")
            data = data.iloc[order].reset_index(drop=True)
        else:
            data = data.sort_values(time_col, kind="stable").reset_index(drop=True)
        batch_of_row, batch_names = batch_numbers(data[time_col], target_batches)
    else:
        batch_of_row = np.arange(len(data)) // int(batch_size)
        n_batches = int(batch_of_row.max()) + 1
        batch_names = []
        for i in range(n_batches):
            batch_names.append(str(i + 1))

    parts = []
    if numeric_cols:
        numbers = data[list(numeric_cols)].astype(np.float32)
        numbers = numbers.fillna(numbers.median())
        numbers = numbers.fillna(0.0)
        parts.append(numbers.to_numpy())
    for column in encoded_cols:
        codes = pd.factorize(data[column].astype(str))[0].astype(np.float32)
        parts.append(codes.reshape(-1, 1))
    X = np.hstack(parts).astype(np.float32)

    missing = is_missing(data[label_col]).to_numpy()
    if mode == "binary" and rest_of is not None:
        y = (data[label_col] != rest_of).to_numpy().astype(np.int64)
    elif mode == "binary":
        y = (data[label_col] == positive).to_numpy().astype(np.int64)
    else:
        y = np.array(pd.factorize(data[label_col].where(~missing))[0], dtype=np.int64)
    y[missing] = NO_LABEL

    batches = []
    names = []
    for b in range(len(batch_names)):
        rows = np.flatnonzero(batch_of_row == b)
        if len(rows) > 0:
            batches.append(rows)
            names.append(batch_names[b])
    return X, y, batches, names


X, y, batches, batch_names = prepare(df, label_col, time_col, batch_size, target_batches,
                                     tuple(numeric_cols), tuple(encoded_cols), positive, mode, shuffle, rest_of)
n_batches = len(batches)

if n_batches < 4:
    st.error(f"Only {n_batches} batches. Use a smaller batch size or another time column.")
    st.stop()


def features_per_split(n_features):
    """Features each tree split may look at: 50 for wide tables, the square root otherwise."""
    if n_features >= 100:
        return 50
    return max(1, int(math.sqrt(n_features)))


def trees_needed(n_features):
    """Number of trees: at least 50; with many features, enough trees that each feature has a 99%
    chance of being looked at by the top split of some tree: ln(0.01) / ln(1 - m/p), at most 300.
    """
    looked_at = features_per_split(n_features)
    if looked_at >= n_features:
        return 50
    chance_missed = 1 - looked_at / n_features
    needed = math.ceil(math.log(0.01) / math.log(chance_missed))
    if needed < 50:
        return 50
    if needed > 300:
        return 300
    return needed


# ---------------------------------------------------------------- 3. Model and limits, 4. labels in the stream
with st.sidebar:
    st.header("3 · Model")
    if is_elliptic:
        default_first = min(34, n_batches - 2)
    else:
        default_first = max(1, int(n_batches * 0.3))
    n_first = st.slider("Batches used to train the first model", 1, n_batches - 2, default_first)
    limit_options = {
        "Statistical (confidence interval + control charts)": "statistical",
        "Fixed (the numbers below)": "fixed",
    }
    limits_name = st.radio("How to set the limits", list(limit_options),
                           help="Statistical: a batch is only checked with labels when the score is precise "
                                "enough (Wilson 95% interval narrower than 0.3). Sudden drift: retrain when the "
                                "share of working patterns falls below its usual level minus 3 standard "
                                "deviations. Gradual drift: retrain when the running average (EWMA) of the "
                                "trees' scores slides too low. Fixed: at least 3 positive cases, and the share below.")
    limits = limit_options[limits_name]
    threshold = st.slider("Retrain when fewer than this share of patterns work (also the starting limit)",
                          0.1, 0.9, 0.5, 0.05)

    if mode == "binary":
        positive_rate = float(y[y != NO_LABEL].mean())
    else:
        positive_rate = 1.0

    if positive_rate < 0.05:
        rule_default = 1
    else:
        rule_default = 0
    rule_options = {
        "Its F1 stays above a fixed value": "fixed",
        "It keeps part of its own earlier F1 (rare classes)": "relative",
    }
    rule_name = st.radio("A pattern still works if...", list(rule_options),
                         index=rule_default,
                         help="For rare classes (under 5%), even good trees have a low F1, so each tree is "
                              "compared with its own earlier F1 instead, and the alarm threshold is tuned.")
    pattern_rule = rule_options[rule_name]
    if pattern_rule == "relative":
        keep_share = st.slider("Share of its earlier F1 a pattern must keep", 0.1, 0.9, 0.5, 0.05)
    else:
        keep_share = 0.5

    st.header("4 · Labels in the stream")
    check_options = {
        "Auto": "auto",
        "With labels only (tree F1)": "labels",
        "Without labels (tree agreement)": "agreement",
    }
    check_name = st.radio("How to check the patterns", list(check_options),
                          help="Auto: each batch that has enough labels is checked with each tree's F1; "
                               "a batch without labels is checked by how well the trees agree with each other.")
    check = check_options[check_name]
    label_share = st.slider("Replayed batches that arrive with labels", 0, 100, 100, 10, format="%d%%",
                            help="Hide the labels of some batches to see how the model copes without them. "
                                 "Hidden labels are still used to score the model, never by the model itself.")

    with st.expander("More settings"):
        auto_trees = st.checkbox("Choose the number of trees automatically", value=True,
                                 help="At least 50 trees. With many features, enough trees that every feature has "
                                      "a 99% chance of being looked at by the top split of some tree "
                                      "(at most 300, to keep it fast).")
        if auto_trees:
            n_trees = trees_needed(len(feature_cols))
            st.caption(f"Trees: {n_trees} (for {len(feature_cols)} features)")
        else:
            n_trees = st.slider("Trees (learned patterns)", 10, 200, 50, 10)
        tree_f1_min = st.slider("A pattern 'works' if its F1 is at least", 0.1, 0.9, 0.5, 0.05)
        st.caption("If the class is common, this bar is raised to the F1 of always guessing the class, "
                   "measured on the training batches.")

    if len(encoded_cols) > 0:
        names = ", ".join(str(c) for c in encoded_cols[:8])
        if len(encoded_cols) > 8:
            names = names + " ..."
        st.caption("Text columns turned into numbers: " + names)
    if len(skipped_text_cols) > 0:
        names = ", ".join(str(c) for c in skipped_text_cols[:8])
        if len(skipped_text_cols) > 8:
            names = names + " ..."
        st.caption("Skipped (dates, IDs, IP addresses, free text, or columns that give away the label): " + names)

if len(feature_cols) >= 100:
    max_features = 50
else:
    max_features = "sqrt"

model_settings = {
    "survival_threshold": threshold,
    "tree_f1_min": tree_f1_min,
    "n_estimators": n_trees,
    "max_features": max_features,
    "average": mode,
    "check": check,
    "pattern_rule": pattern_rule,
    "keep_share": keep_share,
    "tune_threshold": pattern_rule == "relative",
    "limits": limits,
}

if mode == "binary":
    score_name = f"F1 ({positive})"
else:
    score_name = "Macro F1"
has_label = y != NO_LABEL


# ---------------------------------------------------------------- Summary of the data
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{len(y):,}", f"{has_label.mean():.0%} labelled", delta_color="off", delta_arrow="off")
col2.metric("Features", f"{len(feature_cols):,}")
col3.metric("Batches", f"{n_batches}", f"{n_batches - n_first} replayed", delta_color="off", delta_arrow="off")
if mode == "binary":
    col4.metric(f"Share of '{positive}'", f"{y[has_label].mean():.1%}")
else:
    col4.metric("Classes", f"{len(np.unique(y[has_label]))}")

if n_batches - n_first > 300:
    st.warning("More than 300 batches will be replayed; a larger batch size makes the demo faster.")


first_rows = np.concatenate(batches[:n_first])
first_rows = first_rows[y[first_rows] != NO_LABEL]
if len(np.unique(y[first_rows])) < 2:
    st.error("The batches used to train the first model need labels from at least two classes. "
             "Use more batches for the first model, or tick 'Shuffle the rows first' if the file is "
             "sorted by class and has no time order.")
    st.stop()

replay_batches = list(range(n_first, n_batches))

# Hide the labels of some replayed batches (chosen at random, fixed seed) to test the label-free check.
n_with_labels = round(len(replay_batches) * label_share / 100)
shuffled = np.random.default_rng(0).permutation(replay_batches)
batches_with_labels = set(shuffled[:n_with_labels].tolist())


def labels_given_to_model(b):
    """Labels of batch b as the model sees them (hidden batches get NO_LABEL)."""
    rows = batches[b]
    if b in batches_with_labels:
        return y[rows]
    return np.full(len(rows), NO_LABEL)


def true_score(model, b):
    """F1 of the model on batch b using all true labels; NaN when the batch has no positive case."""
    rows = batches[b]
    rows = rows[y[rows] != NO_LABEL]
    if len(rows) == 0:
        return np.nan
    if mode == "binary" and (y[rows] == 1).sum() == 0:
        return np.nan
    return model.score(y[rows], model.predict(X[rows]))


def label_status(b):
    """Text for the table: labels given, hidden, or not in the data."""
    if not (y[batches[b]] != NO_LABEL).any():
        return "no labels in data"
    if b in batches_with_labels:
        return "labels given"
    return "labels hidden"


def new_model():
    """Train the first model on the labelled rows of the first batches."""
    return DriftGuard(**model_settings).fit(X[first_rows], y[first_rows])


# Any change of settings clears the saved replay, comparison and heatmap.
current_settings = (len(y), label_col, time_col, positive, mode, n_first, threshold, n_trees, tree_f1_min,
                    tuple(feature_cols), check, label_share, pattern_rule, keep_share, target_batches, shuffle,
                    limits)
if st.session_state.get("settings") != current_settings:
    st.session_state.clear()
    st.session_state["settings"] = current_settings


CHART_FONT = dict(family="Inter, Segoe UI, sans-serif", size=14, color=NAVY)
GRID = "#EEF0F4"


def style(fig, height):
    """Shared look for all charts."""
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=60, b=20), plot_bgcolor="white",
                      paper_bgcolor="white", font=CHART_FONT, hoverlabel=dict(font_size=13),
                      barcornerradius=5)
    fig.update_xaxes(showgrid=False, linecolor="#D5DAE1")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def x_axis_title():
    """Name of the x axis: the time column, or 'Batch'."""
    if time_col:
        return str(time_col)
    return "Batch"


def replay_chart(rows):
    """Live replay chart. Top: F1 on each batch with retrain markers. Bottom: share of working
    trees (bars, red when below the limit), the Shewhart limit, and the EWMA line with its limit.
    """
    batch_list = []
    score_list = []
    for r in rows:
        batch_list.append(r["batch"])
        score_list.append(r["score"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.1,
                        subplot_titles=(f"<b>{score_name}</b> on each new batch",
                                        "<b>Share of learned patterns that still work</b> (bars) and "
                                        "<b>average tree score</b> (purple)"))

    fig.add_trace(go.Scatter(x=batch_list, y=score_list, mode="lines+markers", name=score_name,
                             line=dict(color=BLUE, width=3),
                             marker=dict(size=8, color="white", line=dict(color=BLUE, width=2.5)),
                             fill="tozeroy", fillcolor="rgba(47,95,152,0.10)", connectgaps=False),
                  row=1, col=1)

    retrain_batches = []
    retrain_scores = []
    for r in rows:
        if r["retrained"]:
            retrain_batches.append(r["batch"])
            retrain_scores.append(r["score"])
            fig.add_vline(x=r["batch"], line=dict(color=ORANGE, width=1.5, dash="dot"), opacity=0.6)
    fig.add_trace(go.Scatter(x=retrain_batches, y=retrain_scores, mode="markers",
                             name="Retrained after this batch",
                             marker=dict(symbol="triangle-up", size=18, color=ORANGE,
                                         line=dict(color="white", width=1.5))),
                  row=1, col=1)

    waiting_batches = []
    for r in rows:
        if r["needs_labels"]:
            waiting_batches.append(r["batch"])
    if len(waiting_batches) > 0:
        fig.add_trace(go.Scatter(x=waiting_batches, y=[0.03] * len(waiting_batches), mode="markers",
                                 name="Retrain due, waiting for labels",
                                 marker=dict(symbol="x", size=13, color=RED)),
                      row=1, col=1)

    add_bars(fig, rows, "labels", "Checked with labels (tree F1)", LIGHT_BLUE, "")
    add_bars(fig, rows, "agreement", "Checked without labels (tree agreement)", LIGHT_TEAL, "/")

    if limits == "statistical":
        limit_list = []
        for r in rows:
            limit_list.append(r["limit"])
        fig.add_trace(go.Scatter(x=batch_list, y=limit_list, mode="lines", name="Retrain limit",
                                 line=dict(color=RED, dash="dash", width=2, shape="hvh")),
                      row=2, col=1)

        trend_list = []
        trend_limit_list = []
        for r in rows:
            trend_list.append(r["trend"])
            trend_limit_list.append(r["trend_limit"])
        fig.add_trace(go.Scatter(x=batch_list, y=trend_list, mode="lines+markers",
                                 name="Average tree score (EWMA)",
                                 line=dict(color=PURPLE, width=3),
                                 marker=dict(size=7, symbol="diamond", color=PURPLE)),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=batch_list, y=trend_limit_list, mode="lines", name="EWMA limit",
                                 line=dict(color="#B39DDB", dash="dash", width=3)),
                      row=2, col=1)
    else:
        fig.add_hline(y=threshold, line=dict(color=RED, dash="dash", width=2), row=2, col=1,
                      annotation_text=f"retrain below {threshold:.0%}", annotation_position="top left",
                      annotation_font=dict(color=RED, size=13))

    style(fig, 660)
    fig.update_yaxes(range=[0, 1.08], row=1, col=1)
    fig.update_yaxes(range=[0, 1.22], tickformat=".0%", row=2, col=1)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=batch_list,
                     title_text=x_axis_title(), row=2, col=1)
    fig.update_layout(legend=dict(orientation="h", y=1.2, x=0, font=dict(size=13)), barmode="overlay",
                      margin=dict(l=20, r=20, t=110, b=20))
    return fig


def add_bars(fig, rows, check_type, name, colour, stripes):
    """Add the bars of one check type (labels or agreement) to the replay chart."""
    bar_x = []
    bar_y = []
    bar_text = []
    bar_colours = []
    for r in rows:
        if r["check"] != check_type:
            continue
        bar_x.append(r["batch"])
        bar_y.append(r["survival"])
        bar_text.append(f"{r['survival']:.0%}")
        if r["survival"] < r["limit"]:
            bar_colours.append(RED)
        else:
            bar_colours.append(colour)

    if len(bar_x) == 0:
        return

    fig.add_trace(go.Bar(x=bar_x, y=bar_y, name=name, text=bar_text, textposition="outside",
                         cliponaxis=False, textfont=dict(size=12, color=NAVY),
                         marker=dict(color=bar_colours, line=dict(width=0), opacity=0.6,
                                     pattern=dict(shape=stripes, fillmode="overlay", fgcolor="white",
                                                  size=9, solidity=0.35))),
                  row=2, col=1)


def gauge(value, limit):
    """Gauge showing the share of working trees against the current limit."""
    if value is None:
        shown = 0
        colour = GREY
    elif value < limit:
        shown = value * 100
        colour = RED
    else:
        shown = value * 100
        colour = "#2F8F7E"

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=shown, number=dict(suffix="%", font=dict(size=36, color=NAVY)),
        title=dict(text="Patterns still working", font=dict(size=15, color=NAVY)),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=1, tickcolor="#B7BFCC"),
                   bar=dict(color=colour, thickness=0.32), bgcolor="white", borderwidth=0,
                   steps=[dict(range=[0, limit * 100], color="#FBE7E0"),
                          dict(range=[limit * 100, 100], color="#E3F2EE")],
                   threshold=dict(line=dict(color=RED, width=3), thickness=0.8, value=limit * 100))))
    fig.update_layout(height=250, margin=dict(l=35, r=40, t=50, b=5), paper_bgcolor="white", font=CHART_FONT)
    return fig


def status_card(kind, title, text):
    """Coloured card with the latest decision (KEEP, RETRAIN, WAITING, DONE)."""
    return f"<div class='status {kind}'><div class='big'>{title}</div><div class='small'>{text}</div></div>"


def check_last_batch(model, b):
    """Measure the last batch without updating the model (nothing comes after it)."""
    rows = batches[b]
    labels = labels_given_to_model(b)
    labelled = labels != NO_LABEL

    if check != "agreement" and model._n_positive(labels[labelled]) >= model.min_fraud_for_check:
        return model.pattern_survival(X[rows][labelled], labels[labelled]), "labels"
    if check == "labels":
        return None, "none"
    agreement = model.tree_agreement(X[rows])
    if agreement is None:
        return None, "none"
    return agreement, "agreement"


CHECK_DESCRIPTION = {
    "labels": "checked with labels",
    "agreement": "tree agreement, no labels",
    "none": "not enough evidence",
}


def live_status(row):
    """Pick the status card for the latest row of the replay."""
    batch = f"Batch {row['batch']} · {CHECK_DESCRIPTION[row['check']]}"
    if row["retrained"]:
        return status_card("retrain", "RETRAIN", f"{batch}. Too few patterns still work.")
    if row["needs_labels"]:
        return status_card("wait", "WAITING", f"{batch}. A retrain is due; waiting for labels.")
    if row["decision"] == "(last batch)":
        return status_card("idle", "DONE", f"{batch}. End of the stream.")
    return status_card("keep", "KEEP", f"{batch}. The learned patterns still hold.")


# ---------------------------------------------------------------- The three tabs
tab_live, tab_compare, tab_map = st.tabs(
    ["📈 Live replay", "⚖️ Compare strategies", "🧭 Tree performance heatmap"])


with tab_live:
    st.markdown(f"<p class='note'>The first model is trained on the labelled rows of batches 1–{n_first}. "
                "Each later batch is predicted, then DriftGuard checks how many of its learned patterns still "
                "work: with each tree's F1 when the batch has labels, or by how well the trees agree with each "
                "other when it has none. It retrains only when too few patterns work. "
                f"Mode: <b>{check_name}</b>; {len(batches_with_labels)} of {len(replay_batches)} replayed "
                "batches come with labels.</p>", unsafe_allow_html=True)

    button_cols = st.columns([1, 1, 1, 3])
    start_clicked = button_cols[0].button("⟲  Start / reset", type="primary")
    next_clicked = button_cols[1].button("⏭  Next batch")
    run_clicked = button_cols[2].button("⏩  Run to the end")

    metric_cols = st.columns(5)
    metric_boxes = []
    for col in metric_cols:
        metric_boxes.append(col.empty())
    chart_col, side_col = st.columns([3.2, 1])
    with chart_col:
        chart_box = st.empty()
    with side_col:
        gauge_box = st.empty()
        status_box = st.empty()
    table_box = st.empty()

    def replay_one_batch(model, b):
        """Score batch b, let DriftGuard update on it, and return one row for the chart and the table."""
        score = true_score(model, b)

        if b < n_batches - 1:
            report = model.update(X[batches[b]], labels_given_to_model(b))
            survival = report.survival
            check_used = report.check
            limit = threshold
            if report.limit is not None:
                limit = report.limit
            trend = report.trend
            trend_limit = report.trend_limit
            retrained = report.retrained
            needs_labels = report.needs_labels
            if retrained:
                decision = "Retrain: " + report.reason
            elif needs_labels:
                decision = "Wait: " + report.reason
            else:
                decision = "Keep: " + report.reason
        else:
            survival, check_used = check_last_batch(model, b)
            limit = threshold
            if check_used != "none":
                limit = model._limit_for(check_used, threshold)
            trend = None
            trend_limit = None
            retrained = False
            needs_labels = False
            decision = "(last batch)"

        return {
            "batch": batch_names[b],
            "score": score,
            "survival": survival,
            "check": check_used,
            "retrained": retrained,
            "needs_labels": needs_labels,
            "limit": limit,
            "trend": trend,
            "trend_limit": trend_limit,
            "labels": label_status(b),
            "decision": decision,
        }

    # The replay is computed once (the slow part), then each button only shows more of it,
    # so 'Next batch' is instant during a presentation.
    if start_clicked or next_clicked or run_clicked:
        if "live_all" not in st.session_state:
            model = new_model()
            all_rows = []
            progress_bar = st.progress(0.0, text="Preparing the replay (only once)...")
            for b in replay_batches:
                all_rows.append(replay_one_batch(model, b))
                progress_bar.progress(len(all_rows) / len(replay_batches),
                                      text=f"Preparing the replay (only once)... batch {len(all_rows)} "
                                           f"of {len(replay_batches)}")
            progress_bar.empty()
            st.session_state["live_all"] = all_rows
            st.session_state["live_shown"] = 0

        all_rows = st.session_state["live_all"]
        shown = st.session_state.get("live_shown", 0)
        if start_clicked:
            shown = 0
        if next_clicked:
            shown = min(shown + 1, len(all_rows))
        if run_clicked:
            shown = len(all_rows)
        st.session_state["live_shown"] = shown
        st.session_state["live"] = all_rows[:shown]

    rows = st.session_state.get("live", [])

    if len(rows) == 0:
        gauge_box.plotly_chart(gauge(None, threshold), key="gauge_idle", config={"displayModeBar": False})
        status_box.markdown(status_card("idle", "READY",
                                        "Press Next batch to replay the stream one batch at a time, "
                                        "or Run to the end. The first click prepares the whole replay, "
                                        "then every step is instant."),
                            unsafe_allow_html=True)
    else:
        last = rows[-1]
        scores_so_far = []
        n_retrains = 0
        n_waiting = 0
        for r in rows:
            if not np.isnan(r["score"]):
                scores_so_far.append(r["score"])
            if r["retrained"]:
                n_retrains += 1
            if r["needs_labels"]:
                n_waiting += 1

        mean_text = ""
        if len(scores_so_far) > 0:
            mean_text = f"mean so far {np.mean(scores_so_far):.3f}"

        score_text = "n/a"
        if not np.isnan(last["score"]):
            score_text = f"{last['score']:.3f}"

        survival_text = "n/a"
        if last["survival"] is not None:
            survival_text = f"{last['survival']:.0%}"

        metric_boxes[0].metric("Batch", last["batch"], f"{len(rows)} of {len(replay_batches)}",
                               delta_color="off", delta_arrow="off")
        metric_boxes[1].metric(score_name, score_text, mean_text, delta_color="off", delta_arrow="off")
        metric_boxes[2].metric("Patterns working", survival_text, CHECK_DESCRIPTION[last["check"]],
                               delta_color="off", delta_arrow="off")
        metric_boxes[3].metric("Retrains", n_retrains)
        metric_boxes[4].metric("Waiting for labels", n_waiting)
        chart_box.plotly_chart(replay_chart(rows), key="live_chart", config={"displayModeBar": False})
        gauge_box.plotly_chart(gauge(last["survival"], last["limit"]), key="live_gauge",
                               config={"displayModeBar": False})
        status_box.markdown(live_status(last), unsafe_allow_html=True)

    if len(rows) > 0:
        log = pd.DataFrame(rows)
        log = log.rename(columns={"batch": "Batch", "score": score_name, "survival": "Patterns working",
                                  "labels": "Labels", "check": "Check", "decision": "Decision"})
        log["Check"] = log["Check"].map({"labels": "tree F1", "agreement": "tree agreement", "none": "-"})
        table_box.dataframe(
            log[["Batch", "Labels", "Check", score_name, "Patterns working", "Decision"]],
            hide_index=True,
            column_config={
                score_name: st.column_config.NumberColumn(format="%.3f"),
                "Patterns working": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            },
        )


# Strategies compared in the 'Compare strategies' tab (None = not a DriftGuard strategy).
STRATEGIES = {
    "Never retrain": None,
    "Retrain when F1 drops": None,
    "DriftGuard · tree F1 (labels)": "labels",
    "DriftGuard · tree agreement (no labels)": "agreement",
    "DriftGuard · auto": "auto",
    "Retrain every batch": None,
}
STRATEGY_COLOURS = {
    "Never retrain": GREY,
    "Retrain when F1 drops": BLUE,
    "DriftGuard · tree F1 (labels)": ORANGE,
    "DriftGuard · tree agreement (no labels)": TEAL,
    "DriftGuard · auto": RED,
    "Retrain every batch": NAVY,
}


def run_strategy(name, on_progress=None):
    """Replay the whole stream with one retraining strategy (Compare strategies tab).
    Returns the F1 of every batch, the number of retrains and the time taken.
    """
    driftguard_check = STRATEGIES[name]
    settings = dict(model_settings)
    if driftguard_check is None:
        settings["check"] = "auto"
    else:
        settings["check"] = driftguard_check
    model = DriftGuard(**settings).fit(X[first_rows], y[first_rows])

    scores = []
    past_f1 = []
    n_retrains = 0
    start = time.time()

    done = 0
    for b in replay_batches:
        scores.append(true_score(model, b))

        if b < n_batches - 1:
            labels = labels_given_to_model(b)

            if driftguard_check is not None:
                report = model.update(X[batches[b]], labels)
                if report.retrained:
                    n_retrains += 1

            elif (labels != NO_LABEL).any():
                labelled = labels != NO_LABEL
                X_new = X[batches[b]][labelled]
                y_new = labels[labelled]
                model.X_hist = np.vstack([model.X_hist, X_new])
                model.y_hist = np.concatenate([model.y_hist, y_new])

                f1 = model.score(y_new, model.predict(X_new))
                recent = past_f1[-3:]
                past_f1.append(f1)

                if name == "Retrain every batch":
                    should_retrain = True
                elif name == "Retrain when F1 drops":
                    should_retrain = False
                    if len(recent) > 0 and f1 < np.mean(recent) - 0.1:
                        should_retrain = True
                else:
                    should_retrain = False

                if should_retrain:
                    model._retrain()
                    n_retrains += 1

        done += 1
        if on_progress is not None:
            on_progress(done)

    result = {
        "scores": np.array(scores),
        "retrains": n_retrains,
        "seconds": time.time() - start,
    }
    return result


# ---------------------------------------------------------------- Compare strategies
with tab_compare:
    st.markdown("<p class='note'>Every strategy starts from the same first model and sees the same batches, "
                "with the same labels hidden. Scores use all true labels. Retraining every batch is the "
                "expensive upper reference.</p>", unsafe_allow_html=True)

    if st.button("Run comparison", type="primary"):
        results = {}
        progress_bar = st.progress(0.0, text="Running...")
        total_steps = len(STRATEGIES) * len(replay_batches)

        number = 0
        for name in STRATEGIES:
            progress_bar.progress(number * len(replay_batches) / total_steps, text=f"{name}...")
            results[name] = run_strategy(name)
            number += 1

        progress_bar.empty()
        st.session_state["compare"] = results

    if "compare" in st.session_state:
        results = st.session_state["compare"]
        names = list(STRATEGIES)
        mean_score = {}
        for name in names:
            mean_score[name] = float(np.nanmean(results[name]["scores"]))

        best = "DriftGuard · auto"
        every = "Retrain every batch"
        never = "Never retrain"
        if mean_score[every] > 0:
            share_acc = mean_score[best] / mean_score[every]
            fewer = 1 - results[best]["retrains"] / max(results[every]["retrains"], 1)
            st.markdown(
                f"<div class='banner'><b>DriftGuard (auto)</b> reached <b>{mean_score[best]:.3f}</b>, "
                f"<b>{share_acc:.0%}</b> of the accuracy of retraining every batch, with "
                f"<b>{results[best]['retrains']}</b> retrains instead of <b>{results[every]['retrains']}</b> "
                f"({fewer:.0%} fewer). Never retraining gives {mean_score[never]:.3f}.</div>",
                unsafe_allow_html=True)

        left, right = st.columns(2)

        pairs = []
        for name in names:
            pairs.append((mean_score[name], name))
        pairs.sort()
        order = []
        for value, name in pairs:
            order.append(name)
        bar_values = []
        bar_colours = []
        bar_text = []
        for name in order:
            bar_values.append(mean_score[name])
            bar_colours.append(STRATEGY_COLOURS[name])
            retrains = results[name]["retrains"]
            if retrains == 1:
                bar_text.append(f"{mean_score[name]:.3f} · 1 retrain")
            else:
                bar_text.append(f"{mean_score[name]:.3f} · {retrains} retrains")

        bars = go.Figure(go.Bar(y=order, x=bar_values, orientation="h", marker=dict(color=bar_colours),
                                text=bar_text, textposition="outside", cliponaxis=False))
        style(bars, 400)
        bars.update_layout(title=f"<b>Mean {score_name}</b>", xaxis=dict(range=[0, max(mean_score.values()) * 1.6]),
                           margin=dict(l=20, r=40, t=60, b=20))
        left.plotly_chart(bars, key="compare_bars", config={"displayModeBar": False})

        scatter = go.Figure()
        for name in names:
            if "DriftGuard" in name:
                size = 22
            else:
                size = 15
            scatter.add_trace(go.Scatter(
                x=[results[name]["retrains"]], y=[mean_score[name]], mode="markers", name=name,
                marker=dict(size=size, color=STRATEGY_COLOURS[name], line=dict(color="white", width=2),
                            opacity=0.9)))
        style(scatter, 400)
        scatter.update_layout(title="<b>Accuracy vs cost</b> (top-left is best)", xaxis_title="Retrains (cost)",
                              yaxis_title=f"Mean {score_name}", legend=dict(font=dict(size=11), y=0.5))
        right.plotly_chart(scatter, key="compare_scatter", config={"displayModeBar": False})

        replay_names = []
        for b in replay_batches:
            replay_names.append(batch_names[b])

        lines = go.Figure()
        for name in names:
            width = 2
            if "DriftGuard" in name:
                width = 4
            dash = "solid"
            if name == "Never retrain":
                dash = "dot"
            lines.add_trace(go.Scatter(
                x=replay_names, y=results[name]["scores"], mode="lines+markers", name=name,
                line=dict(color=STRATEGY_COLOURS[name], width=width, dash=dash), marker=dict(size=6)))
        style(lines, 460)
        lines.update_layout(title=f"<b>{score_name}</b> per batch", yaxis=dict(range=[0, 1.05]),
                            xaxis=dict(type="category"), legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(lines, key="compare_lines", config={"displayModeBar": False})


# ---------------------------------------------------------------- Tree performance heatmap
with tab_map:
    st.markdown("<p class='note'>Each row is one tree of the first model (one learned pattern); each column is "
                "a later batch. Green = the pattern still works, red = it stopped working. A column turning red "
                "all at once means the patterns lost their meaning: fraud itself changed. Blank columns are batches with "
                "too few positive cases to judge. First model: the original model, never retrained, to see its "
                "patterns age. DriftGuard: the model DriftGuard is using at each batch; dotted lines mark the "
                "retrains, and after each one the rows are new trees.</p>",
                unsafe_allow_html=True)

    map_kind = st.radio("Measure each pattern", ["With labels (tree F1)", "Without labels (tree agreement)"],
                        horizontal=True)
    use_labels = map_kind.startswith("With labels")

    model_choice = st.radio("Model", ["First model (never retrained)", "DriftGuard (retrains when needed)"],
                            horizontal=True,
                            help="First model: shows how the original patterns age. DriftGuard: uses the model "
                                 "DriftGuard is running at each batch; after a retrain the rows are new trees.")
    use_driftguard = model_choice.startswith("DriftGuard")

    if st.button("Draw the heatmap", type="primary"):
        model = new_model()
        columns = []
        retrain_positions = []
        position = 0
        if pattern_rule == "relative":
            limit = model.keep_share
        else:
            limit = model.f1_min()

        with st.spinner("Scoring every learned pattern on every batch..."):
            for b in replay_batches:
                rows = batches[b]
                values = None
                if use_labels:
                    rows = rows[y[rows] != NO_LABEL]
                    enough = len(rows) > 0
                    if mode == "binary" and (y[rows] == 1).sum() < model.min_fraud_for_check:
                        enough = False
                    if enough:
                        values, limit = model.tree_health(X[rows], y[rows])
                else:
                    values, found_limit = model.agreement_health(X[rows])
                    if found_limit is not None:
                        limit = found_limit

                if values is None:
                    columns.append(np.full(n_trees, np.nan))
                else:
                    columns.append(values)

                if use_driftguard and b < n_batches - 1:
                    report = model.update(X[batches[b]], labels_given_to_model(b))
                    if report.retrained:
                        retrain_positions.append(position)
                position += 1

        st.session_state["map"] = (map_kind, np.column_stack(columns), limit, model_choice, retrain_positions)

    if "map" in st.session_state:
        kind_drawn, tree_by_batch, limit, model_drawn, retrain_positions = st.session_state["map"]
        n_cols = tree_by_batch.shape[1]

        if not model_drawn.startswith("DriftGuard"):
            first_third = tree_by_batch[:, :max(1, n_cols // 3)]
            early_score = np.nanmean(first_third, axis=1)
            early_score = np.nan_to_num(early_score, nan=0)
            tree_by_batch = tree_by_batch[np.argsort(-early_score)]

        share_working = []
        for col in range(n_cols):
            values = tree_by_batch[:, col]
            values = values[~np.isnan(values)]
            if len(values) == 0:
                share_working.append(np.nan)
            else:
                share_working.append(np.mean(values >= limit))

        x = []
        for b in replay_batches:
            x.append(batch_names[b])

        point_colours = []
        for value in share_working:
            if not np.isnan(value) and value < threshold:
                point_colours.append(RED)
            else:
                point_colours.append("#2F8F7E")

        if pattern_rule == "relative":
            colour_title = "Share of<br>own F1"
        elif kind_drawn.startswith("With labels"):
            colour_title = "F1"
        else:
            colour_title = "Agreement"

        if model_drawn.startswith("DriftGuard"):
            map_title = f"<b>DriftGuard's model</b> · {kind_drawn}"
        else:
            map_title = f"<b>First model</b> · {kind_drawn}"

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06,
                            subplot_titles=(map_title,
                                            "<b>Share of patterns still working</b>"))
        fig.add_trace(go.Heatmap(
            z=np.clip(tree_by_batch, 0, 1), x=x, zmin=0, zmax=1,
            colorscale=[[0, "#B83A16"], [0.35, "#F2A541"], [0.65, "#F5E3A3"], [1, "#2F8F7E"]],
            colorbar=dict(title=colour_title, len=0.7, y=0.65)), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x, y=share_working, mode="lines+markers", line=dict(color=NAVY, width=3),
            marker=dict(size=8, color=point_colours),
            fill="tozeroy", fillcolor="rgba(20,33,61,0.07)", showlegend=False), row=2, col=1)
        fig.add_hline(y=threshold, line=dict(color=RED, dash="dash", width=2), row=2, col=1)
        for position in retrain_positions:
            fig.add_vline(x=position + 0.5, line=dict(color=NAVY, width=3, dash="dot"))
        if len(retrain_positions) > 0:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Retrained here",
                                     line=dict(color=NAVY, width=3, dash="dot")), row=2, col=1)
            fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0))
        style(fig, 680)
        fig.update_yaxes(title_text="Pattern (tree)", showticklabels=False, row=1, col=1)
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%", row=2, col=1)
        fig.update_xaxes(type="category", row=1, col=1)
        fig.update_xaxes(type="category", title_text=x_axis_title(), row=2, col=1)
        st.plotly_chart(fig, key="map", config={"displayModeBar": False})

        known = []
        for value in share_working:
            if not np.isnan(value):
                known.append(value)

        if len(known) > 0:
            box1, box2, box3 = st.columns(3)

            first = share_working[0]
            last = share_working[-1]
            lowest = int(np.nanargmin(share_working))

            if np.isnan(first):
                box1.metric("Patterns working, first batch", "n/a")
            else:
                box1.metric("Patterns working, first batch", f"{first:.0%}")

            box2.metric("Lowest share working", f"{share_working[lowest]:.0%}",
                        f"batch {batch_names[replay_batches[lowest]]}", delta_color="off", delta_arrow="off")

            if np.isnan(last):
                box3.metric("Patterns working, last batch", "n/a")
            else:
                box3.metric("Patterns working, last batch", f"{last:.0%}")
