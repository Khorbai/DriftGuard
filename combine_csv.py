"""
combine_csv.py - data preprocessing for ACI-IoT-2023: joins the CSV files of a folder into one
file sorted by time (day-first or month-first dates chosen by the smaller time span), keeps at
most 200,000 random rows per file, and uses the file name as the label if a file has none.

Author: Bailey Khor
Data and design: Bailey Khor (found and downloaded ACI-IoT-2023, combined into one stream).
Code: Claude help design and polish the code (see PROMPTS.md).
Run: python combine_csv.py [folder] [output.csv]   (no argument = the script's own folder)
"""

import os
import sys

import pandas as pd

MAX_ROWS_PER_FILE = 200_000

if len(sys.argv) > 1:
    folder = sys.argv[1]
else:
    folder = os.path.dirname(os.path.abspath(__file__))
print("Reading the CSV files in", folder)
if len(sys.argv) > 2:
    output = sys.argv[2]
else:
    output = os.path.join(folder, "combined.csv")

# Read every CSV in the folder (except the output file itself).
tables = []
for name in sorted(os.listdir(folder)):
    if not name.lower().endswith(".csv") or name == os.path.basename(output):
        continue

    path = os.path.join(folder, name)
    table = pd.read_csv(path, low_memory=False)
    print(f"{name}: {len(table):,} rows")

    if len(table) > MAX_ROWS_PER_FILE:
        table = table.sample(MAX_ROWS_PER_FILE, random_state=0)
        print(f"   kept a random {MAX_ROWS_PER_FILE:,} rows")

    has_label = False
    for column in table.columns:
        if str(column).strip().lower() == "label":
            has_label = True
    if not has_label:
        table["Label"] = name[:-4]
        print("   no Label column, so the file name is used as the label")

    tables.append(table)

if len(tables) == 0:
    print("No CSV files found in", folder)
    sys.exit()

combined = pd.concat(tables, ignore_index=True)

# Sort by the Timestamp column so the rows form a stream in time order.

time_column = None
for column in combined.columns:
    if "timestamp" in str(column).lower() and time_column is None:
        time_column = column

if time_column is not None:
    month_first = pd.to_datetime(combined[time_column], errors="coerce", format="mixed", dayfirst=False)
    day_first = pd.to_datetime(combined[time_column], errors="coerce", format="mixed", dayfirst=True)
    if day_first.max() - day_first.min() < month_first.max() - month_first.min():
        moments = day_first
    else:
        moments = month_first
    combined = combined.iloc[moments.argsort(kind="stable")]
    print("Sorted by", time_column)
else:
    print("No timestamp column found, so the rows keep the file order")

combined.to_csv(output, index=False)
print(f"Saved {len(combined):,} rows to {output}")
