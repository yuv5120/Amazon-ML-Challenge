
# Smart Product Pricing Challenge - Methodology Summary

## Overview
This solution predicts product prices using text features from product catalog data with a robust, dependency-light approach.

## Methodology

### 1. Data Preprocessing
- **Text Cleaning**: Removed HTML tags, URLs, special characters, and normalized case
- **Feature Engineering**: Extracted word count, character count, and boolean flags for bullet points, quantity mentions, price mentions, and brand mentions
- **No External Dependencies**: Avoided NLTK and other heavy dependencies that can cause SSL issues

### 2. Feature Extraction
- **Text Embeddings**: Used TF-IDF vectorization to generate 500-dimensional text embeddings
- **Feature Selection**: Applied min_df=5, max_df=0.8 to filter relevant terms
- **N-gram Features**: Used unigrams and bigrams for better text representation

### 3. Model Architecture
- **Algorithm**: Random Forest Regressor
- **Hyperparameters**: 
  - n_estimators: 100
  - max_depth: 20
  - min_samples_split: 5
  - min_samples_leaf: 2
- **Preprocessing**: StandardScaler for feature normalization

### 4. Feature Engineering Techniques
- **Text Features**: 6 engineered features (word count, character count, boolean flags)
- **Text Embeddings**: 500-dimensional TF-IDF embeddings
- **Total Features**: 506 features per sample

### 5. Model Performance
- **Validation SMAPE**: 67.06%
- **Validation MAE**: 14.99
- **Validation RMSE**: 34.21

### 6. Key Insights
- Text embeddings contribute 93.0% to feature importance
- Other engineered features contribute 7.0% to feature importance

## Technical Implementation
- **Libraries**: pandas, numpy, scikit-learn, matplotlib, seaborn
- **Models**: TF-IDF (text), Random Forest (regression)
- **Hardware**: CPU compatible implementation
- **License Compliance**: All models use open-source licenses

## Results
The model successfully predicts product prices using textual information, achieving competitive performance on the validation set while maintaining simplicity and reliability.
