"""
Quick test to generate test_out.csv
This is a simplified version for testing purposes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "student_resource" / "dataset"
OUTPUT_DIR = BASE_DIR

print("🚀 Quick Test - Generating test_out.csv")
print("=" * 50)

# Load data
print("Loading data...")
train_df = pd.read_csv(DATASET_DIR / "train.csv")
test_df = pd.read_csv(DATASET_DIR / "test.csv")

print(f"✅ Training data: {train_df.shape}")
print(f"✅ Test data: {test_df.shape}")

# Simple feature engineering
print("Creating simple features...")
train_df['text_length'] = train_df['catalog_content'].str.len()
test_df['text_length'] = test_df['catalog_content'].str.len()

train_df['word_count'] = train_df['catalog_content'].str.split().str.len()
test_df['word_count'] = test_df['catalog_content'].str.split().str.len()

# Prepare features
X_train = train_df[['text_length', 'word_count']].fillna(0)
y_train = train_df['price']
X_test = test_df[['text_length', 'word_count']].fillna(0)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train simple model
print("Training model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Make predictions
print("Making predictions...")
predictions = model.predict(X_test_scaled)

# Ensure positive predictions
predictions = np.maximum(predictions, 0.01)

# Create submission file
submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': predictions
})

# Save to file
submission_path = OUTPUT_DIR / "test_out.csv"
submission_df.to_csv(submission_path, index=False)

print(f"✅ test_out.csv created at: {submission_path}")
print(f"✅ File shape: {submission_df.shape}")
print(f"✅ Sample predictions:")
print(submission_df.head(10))

print("\n🎉 test_out.csv is ready for submission!")
