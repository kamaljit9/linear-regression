import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Load all datasets
train_df = pd.read_csv("C:/Users/Surji/Downloads/house-prices-advanced-regression-techniques/train.csv")
test_df = pd.read_csv("C:/Users/Surji/Downloads/house-prices-advanced-regression-techniques/test.csv")
sample_submission = pd.read_csv("C:/Users/Surji/Downloads/house-prices-advanced-regression-techniques/sample_submission.csv")

# Data preprocessing function
def preprocess_data(df):
    """Preprocess the housing data"""
    df_processed = df.copy()
    
    # Create total bathrooms feature
    df_processed['TotalBath'] = df_processed['FullBath'] + 0.5 * df_processed['HalfBath']
    
    # Handle missing values in our key features
    for col in ['GrLivArea', 'BedroomAbvGr', 'TotalBath']:
        if col in df_processed.columns:
            # Fill missing values with median of training data
            if col == 'TotalBath':
                # For test data, we might need to handle FullBath/HalfBath missingness first
                if 'FullBath' in df_processed.columns and df_processed['FullBath'].isna().any():
                    df_processed['FullBath'].fillna(0, inplace=True)
                if 'HalfBath' in df_processed.columns and df_processed['HalfBath'].isna().any():
                    df_processed['HalfBath'].fillna(0, inplace=True)
                df_processed['TotalBath'] = df_processed['FullBath'] + 0.5 * df_processed['HalfBath']
            else:
                # For other features, fill with median from training data
                median_val = train_df[col].median() if col in train_df.columns else 0
                df_processed[col].fillna(median_val, inplace=True)
    
    return df_processed

# Preprocess both datasets
train_processed = preprocess_data(train_df)
test_processed = preprocess_data(test_df)

# Prepare features
features = ['GrLivArea', 'BedroomAbvGr', 'TotalBath']

# Train the model on ALL training data
X_train = train_processed[features]
y_train = train_processed['SalePrice']

model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on test data
X_test = test_processed[features]
test_predictions = model.predict(X_test)

# Create submission file
submission = sample_submission.copy()
submission['SalePrice'] = test_predictions

# Save the submission file
submission.to_csv('my_submission.csv', index=False)

print("✅ Submission file created: 'my_submission.csv'")
print(f"📊 Predicted prices for {len(test_predictions)} houses in test set")
print(f"💰 Price range: ${test_predictions.min():,.0f} - ${test_predictions.max():,.0f}")

# Show model coefficients
print("\n📈 Model Coefficients:")
for feature, coef in zip(features, model.coef_):
    print(f"   {feature}: {coef:,.2f}")
print(f"   Intercept: ${model.intercept_:,.2f}")

# Show some example predictions
print("\n👀 Sample Predictions from Test Set:")
sample_indices = test_processed.head().index
for i in sample_indices:
    sqft = test_processed.loc[i, 'GrLivArea']
    beds = test_processed.loc[i, 'BedroomAbvGr']
    baths = test_processed.loc[i, 'TotalBath']
    price = test_predictions[i]
    print(f"   {sqft} sqft, {beds} beds, {baths:.1f} baths → ${price:,.0f}")