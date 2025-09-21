import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the training data
train_df = pd.read_csv("C:/Users/Surji/Downloads/house-prices-advanced-regression-techniques/train.csv")

# Data preprocessing
def preprocess_data(df):
    df_processed = df.copy()
    # Create total bathrooms feature
    df_processed['TotalBath'] = df_processed['FullBath'] + 0.5 * df_processed['HalfBath']
    return df_processed

train_processed = preprocess_data(train_df)

# Prepare features and target
features = ['GrLivArea', 'BedroomAbvGr', 'TotalBath']
target = 'SalePrice'

# Handle any missing values
X_train = train_processed[features].fillna(train_processed[features].median())
y_train = train_processed[target]

# Train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on training data for visualization
train_predictions = model.predict(X_train)

# Create visualizations
plt.figure(figsize=(15, 5))

# 1. Actual vs Predicted
plt.subplot(1, 3, 1)
plt.scatter(y_train, train_predictions, alpha=0.6)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted Prices (Training Data)')

# 2. Residual plot
plt.subplot(1, 3, 2)
residuals = y_train - train_predictions
plt.scatter(train_predictions, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Residual Plot (Training Data)')

# 3. Feature importance
plt.subplot(1, 3, 3)
feature_importance = pd.DataFrame({
    'Feature': features,
    'Coefficient': model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)
plt.bar(feature_importance['Feature'], feature_importance['Coefficient'])
plt.title('Feature Importance (Coefficients)')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Show performance metrics
mse = mean_squared_error(y_train, train_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_train, train_predictions)

print(f"📊 Training Performance:")
print(f"Root Mean Squared Error: ${rmse:,.2f}")
print(f"R-squared Score: {r2:.4f}")
print(f"Intercept: ${model.intercept_:,.2f}")
print("Coefficients:")
for feature, coef in zip(features, model.coef_):
    print(f"  {feature}: ${coef:,.2f}")

# Show example predictions
print("\n👀 Example Predictions:")
examples = [
    (1500, 3, 2.0),
    (2000, 4, 2.5), 
    (2500, 4, 3.0),
    (3000, 5, 3.5)
]

for sqft, beds, baths in examples:
    prediction = model.predict(pd.DataFrame({
        'GrLivArea': [sqft],
        'BedroomAbvGr': [beds],
        'TotalBath': [baths]
    }))[0]
    print(f"  {sqft} sqft, {beds} beds, {baths} baths → ${prediction:,.0f}")