import pandas as pd
import numpy as np
import os

def clean_loan_data(
    input_path=r"C:\Users\acer\Documents\LIMPAHAN_CS2A\ML\Data Cleaning\LoanData_Raw_v1.0 (1) (1).csv",
    output_path=r"C:\Users\acer\Documents\LIMPAHAN_CS2A\ML\Data Cleaning\Cleaned_LoanData.csv",
):
    """
    Cleans a raw loan CSV dataset and saves a cleaned version.
    """

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. Load data
    df = pd.read_csv(input_path)

    # 2. Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^\w_]", "", regex=True)
    )

    # 3. Remove duplicate rows
    df = df.drop_duplicates()

    # 4. Trim whitespace in string columns
    string_cols = df.select_dtypes(include="object").columns
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()

    # 5. Handle missing values safely
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            if df[col].isna().any():
                mode = df[col].mode()
                if not mode.empty:
                    df[col] = df[col].fillna(mode[0])

    # 6. Attempt type conversions
    for col in df.columns:
        if "date" in col or "issued" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")

    # 7. Save cleaned data
    df.to_csv(output_path, index=False)

    print(f"✅ Cleaned file saved to:\n{output_path}")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    return df


# 🔹 ACTUALLY RUN THE FUNCTION
cleaned_df = clean_loan_data()