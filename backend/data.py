# upload_to_sup.py - CORRECTED (matches YOUR columns)
import kagglehub
import pandas as pd
import os
from supabase import create_client
from dotenv import load_dotenv
import shutil

load_dotenv()

print("📥 Downloading dataset...")
path = kagglehub.dataset_download("akashbommidi/customer-support-data")

# Find CSV (✅ WORKS)
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
csv_path = os.path.join(path, csv_files[0])
shutil.copy(csv_path, "./customer_support_data.csv")
print(f"✅ CSV copied: {csv_files[0]}")

# Load data
df = pd.read_csv(csv_path)
print(f"✅ Dataset: {df.shape[0]} tickets, {df.shape[1]} columns")

# YOUR ACTUAL COLUMNS (from error)
print("\n✅ YOUR Columns:")
print(df.columns.tolist())

# Show sample with CORRECT column names
print("\n✅ Sample data:")
sample_cols = ['Unique id', 'category', 'Customer Remarks', 'CSAT Score']
print(df[sample_cols].head())

# Rename columns for clean agent use
df_clean = df.rename(columns={
    'Unique id': 'ticket_id',
    'channel_name': 'channel',
    'category': 'issue_category',
    'Customer Remarks': 'customer_remarks',
    'CSAT Score': 'csat_score',
    'Order_id': 'order_id'
}).head(5000)  # Smaller sample for speed

print(f"\n✅ Cleaned data: {len(df_clean)} tickets ready")
