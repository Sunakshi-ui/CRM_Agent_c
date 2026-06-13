import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# Load and drop explicit missing metrics
df = pd.read_csv('customer_support_data.csv')
df = df.dropna(subset=['Customer Remarks', 'category', 'Customer_City'])

# 1. Feature Engineering
df['order_date_time'] = pd.to_datetime(df['order_date_time'], errors='coerce', dayfirst=True)
df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce', dayfirst=True)

# Asymmetric date imputation
df['time_diff'] = df['order_date_time'] - df['Issue_reported at']
mean_diff = df['time_diff'].mean()
missing_mask = df['order_date_time'].isnull() & df['Issue_reported at'].notnull()
df.loc[missing_mask, 'order_date_time'] = df.loc[missing_mask, 'Issue_reported at'] + mean_diff

df['report_delay_days'] = (df['Issue_reported at'] - df['order_date_time']).dt.days.fillna(0).astype(int)
df['hour_reported'] = df['Issue_reported at'].dt.hour.fillna(12).astype(int)
df['customer_remarks'] = df['Customer Remarks'].str.lower().str.strip()

# 2. Hybrid Pipeline Processing Setup
text_features = 'customer_remarks'
num_features = ['report_delay_days', 'hour_reported']
cat_features = ['Customer_City']

preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(max_features=5000, stop_words='english'), text_features),
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ]
)

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
])

# 3. Validation & Training Execution
X = df[['customer_remarks', 'report_delay_days', 'hour_reported', 'Customer_City']]
y = df['category']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_pipeline.fit(X_train, y_train)

print("📊 Model Evaluation Breakdown:")
y_pred = model_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Persist both the complete pipeline architecture
joblib.dump(model_pipeline, 'ticket_classifier.pkl')
print("📦 Pipeline safely serialized to ticket_classifier.pkl")