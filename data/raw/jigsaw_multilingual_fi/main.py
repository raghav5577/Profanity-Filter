import pandas as pd

# Open a single Parquet file
df = pd.read_parquet("jigsaw_fi.parquet")

# Or open a folder containing multiple partitioned Parquet files
df_dataset = pd.read_parquet("path/to/parquet_folder/")

print(df.head())
