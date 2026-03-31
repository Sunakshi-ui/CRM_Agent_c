import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv('customer_support_data.csv')  # From Kaggle [web:9]
df = df.dropna(subset=['Customer Remarks'])  # Keep only 28,742 rows with text
df = df.dropna(subset=['CSAT Score'])
# 1. Convert to datetime
df['order_date_time'] = pd.to_datetime(df['order_date_time'], errors='coerce', dayfirst=True)
df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce', dayfirst=True)

# 2. Time diff imputation (your insight)
df['time_diff'] = df['order_date_time'] - df['Issue_reported at']
mean_diff = df['time_diff'].mean()
missing_mask = df['order_date_time'].isnull() & df['Issue_reported at'].notnull()
df.loc[missing_mask, 'order_date_time'] = df.loc[missing_mask, 'Issue_reported at'] + mean_diff
df.drop(columns=['time_diff'], inplace=True)

# 3. City mode by date
mode_by_date = df.groupby('order_date_time')['Customer_City'].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
df['Customer_City'] = df.apply(lambda row: mode_by_date[row['order_date_time']] if pd.isnull(row['Customer_City']) else row['Customer_City'], axis=1)

# print("Filled:", missing_mask.sum(), "order times,", (df['Customer_City'].isnull().sum() - orig_nulls), "cities")
df['report_delay_days'] = (df['Issue_reported at'] - df['order_date_time']).dt.days  # New feature!
df['hour_reported'] = df['Issue_reported at'].dt.hour
# Use in ColumnTransformer with text
X = df['Customer Remarks'].str.lower().str.strip()  # Clean instead


y = df['category']
 

print(df.isnull().sum())
print(df.duplicated().sum())


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
    ('clf', LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
print(f"Accuracy: {model.score(X_test, y_test):.1%}")  # Paste this!
joblib.dump(model, 'ticket_classifier.pkl')