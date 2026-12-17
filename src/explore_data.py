
import pandas as pd

# Load the machine failure dataset
df = pd.read_csv("data/ai4i2020.csv")

# Display first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Count machine failures
print("\nMACHINE FAILURE COUNTS:")
print(df["Machine failure"].value_counts())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)
