"""
Debug script to identify issues and create test_out.csv
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

print("🔍 Debugging and Creating test_out.csv")
print("=" * 50)

# Check current directory
print(f"Current working directory: {os.getcwd()}")

# Check if data files exist
train_path = '/Users/yuvraj/Desktop/AmazonML/student_resource/dataset/train.csv'
test_path = '/Users/yuvraj/Desktop/AmazonML/student_resource/dataset/test.csv'

print(f"\n📁 Checking data files:")
print(f"Train file exists: {os.path.exists(train_path)}")
print(f"Test file exists: {os.path.exists(test_path)}")

if not os.path.exists(train_path):
    print("❌ Train file not found! Let's check what's in the directory:")
    dataset_dir = '/Users/yuvraj/Desktop/AmazonML/student_resource/dataset/'
    if os.path.exists(dataset_dir):
        print("Files in dataset directory:")
        for file in os.listdir(dataset_dir):
            print(f"  - {file}")
    else:
        print("Dataset directory doesn't exist!")
        print("Available directories:")
        for item in os.listdir('/Users/yuvraj/Desktop/AmazonML/'):
            print(f"  - {item}")

# Try to load data
try:
    print(f"\n📊 Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"✅ Train data loaded: {train_df.shape}")
    print(f"✅ Test data loaded: {test_df.shape}")
    
    # Show sample data
    print(f"\n📋 Sample train data:")
    print(train_df.head(2))
    
    print(f"\n📋 Sample test data:")
    print(test_df.head(2))
    
    # Create simple predictions
    print(f"\n🤖 Creating simple predictions...")
    
    # Simple feature: text length
    train_df['text_length'] = train_df['catalog_content'].str.len()
    test_df['text_length'] = test_df['catalog_content'].str.len()
    
    # Simple model: predict based on text length
    # Use median price for different text length ranges
    train_df['text_length_bin'] = pd.cut(train_df['text_length'], bins=5, labels=False)
    price_by_bin = train_df.groupby('text_length_bin')['price'].median()
    
    # Apply to test data
    test_df['text_length_bin'] = pd.cut(test_df['text_length'], bins=5, labels=False)
    test_predictions = test_df['text_length_bin'].map(price_by_bin).fillna(train_df['price'].median())
    
    # Ensure positive predictions
    test_predictions = np.maximum(test_predictions, 0.01)
    
    # Create submission
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_predictions
    })
    
    # Save file
    output_path = '/Users/yuvraj/Desktop/AmazonML/test_out.csv'
    submission_df.to_csv(output_path, index=False)
    
    print(f"✅ test_out.csv created successfully!")
    print(f"✅ File location: {output_path}")
    print(f"✅ File size: {os.path.getsize(output_path)} bytes")
    print(f"✅ Number of predictions: {len(submission_df)}")
    
    # Verify file
    if os.path.exists(output_path):
        print(f"\n📋 Sample of created file:")
        sample_df = pd.read_csv(output_path)
        print(sample_df.head(10))
        
        print(f"\n📊 Prediction statistics:")
        print(f"Min price: ${sample_df['price'].min():.2f}")
        print(f"Max price: ${sample_df['price'].max():.2f}")
        print(f"Mean price: ${sample_df['price'].mean():.2f}")
        print(f"Median price: ${sample_df['price'].median():.2f}")
        
    else:
        print("❌ File was not created successfully")
        
except Exception as e:
    print(f"❌ Error occurred: {str(e)}")
    import traceback
    traceback.print_exc()

print(f"\n🔍 Final check - files in current directory:")
for file in os.listdir('/Users/yuvraj/Desktop/AmazonML/'):
    if file.endswith('.csv'):
        print(f"  ✅ {file}")
    else:
        print(f"  - {file}")

print(f"\n🎯 If test_out.csv is still not created, please share the error message above!")
