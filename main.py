import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

input_path = r"C:\Users\acer\Documents\LIMPAHAN_CS2A\ML\Data Cleaning\LoanData_Raw_v1.0 (1) (1).csv"
output_path = r"C:\Users\acer\Documents\LIMPAHAN_CS2A\ML\Data Cleaning\Cleaned_LoanData.csv"
preprocessed_output_path = r"C:\Users\acer\Documents\LIMPAHAN_CS2A\ML\Data Cleaning\LoanData_Preprocessed.csv"

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv(input_path)
print("Available columns:", df.columns.tolist())

# -----------------------------
# DATA CLEANING
# -----------------------------

# 1. Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace(r"[^\w_]", "", regex=True)
)

# 2. Remove duplicate rows
df = df.drop_duplicates()

# 3. Trim whitespace in string columns
string_cols = df.select_dtypes(include="object").columns
for col in string_cols:
    df[col] = df[col].astype(str).str.strip()
    
# 3.5 Fix dirty zero artifacts ('0', :0, etc.)
for col in df.select_dtypes(include="object").columns:
    df[col] = (
        df[col]
        .str.replace("'", "", regex=False)
        .str.replace(":", "", regex=False)
        .replace(
            {
                "": pd.NA,
                "nan": pd.NA,
                "None": pd.NA
            }
        )
    )


# 4. Handle missing values
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        if df[col].isna().any():
            mode = df[col].mode()
            if not mode.empty:
                df[col] = df[col].fillna(mode[0])

# 5. Convert date-like columns
for col in df.columns:
    if "date" in col or "issued" in col:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# 6. Convert numeric strings
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

# -----------------------------
# SAVE CLEANED DATA
# -----------------------------

df.to_csv(output_path, index=False)
print(f"Cleaned file saved to:\n{output_path}")

# -----------------------------
# DEFINE & SEPARATE LABEL
# -----------------------------

label_column = "default"   # adjust only if column name differs

if label_column not in df.columns:
    raise ValueError(f"Label column '{label_column}' not found in dataset")

y = df[label_column]
X = df.drop(columns=[label_column])

# -----------------------------
# ENCODE CATEGORICAL FEATURES
# -----------------------------

X_encoded = pd.get_dummies(X, drop_first=True)

# -----------------------------
# FEATURE SCALING (NUMERIC ONLY)
# -----------------------------

scaler = StandardScaler()

numeric_features = X_encoded.select_dtypes(
    include=["int64", "float64"]
).columns

X_encoded[numeric_features] = scaler.fit_transform(
    X_encoded[numeric_features]
)

# -----------------------------
# RECOMBINE FEATURES & LABEL
# -----------------------------

df_preprocessed = pd.concat(
    [X_encoded, y.reset_index(drop=True)],
    axis=1
)

# -----------------------------
# SAVE PREPROCESSED DATA
# -----------------------------

df_preprocessed.to_csv(preprocessed_output_path, index=False)

print("Data cleaning, encoding, and scaling completed successfully.")
print(f"Final shape: {df_preprocessed.shape}")
print(f"Preprocessed file saved to:\n{preprocessed_output_path}")
print("Submitted by: Limpahan, Mark Vincent and Locsin, Roxanne from CS3A")