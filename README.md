# California House Price Prediction

Linear regression model to predict median house prices in California, with exploratory analysis and model evaluation.

## Dataset
California Housing dataset (scikit-learn) — 20,640 blocks of houses with features like median income, house age, average rooms, and geographic location.

## Exploratory Data Analysis

### Correlation Matrix
![Correlation Matrix](correlation_matrix.png)

MedInc (median income) is the only feature with significant correlation to price (0.69). All other features show weak correlation, suggesting linear regression will have limited predictive power.

## Model

Linear Regression trained on an 80/20 train-test split.

- **R² Score**: 0.576 — the model explains 57.6% of price variation
- **RMSE**: 0.746 — predictions deviate ~$74,600 on average from actual prices

### Actual vs Predicted
![Actual vs Predicted](actual_vs_predicted.png)

The model performs well for low and medium prices but struggles with high-value properties. At higher price ranges, additional factors not captured in the dataset (exclusive location, luxury features) likely drive prices — a classic sign of heteroscedasticity.

### Feature Coefficients
![Feature Coefficients](feature_coefficients.png)

Despite weak correlation, AveBedrms has the largest coefficient — a result of multicollinearity with AveRooms. MedInc remains the most interpretable predictor, consistent with the correlation analysis. Latitude and Longitude have significant negative coefficients, confirming that geographic location influences prices.

## Key Insights
- Median income is the strongest predictor of house prices
- Linear regression is insufficient for high-value properties — a non-linear model (Random Forest, XGBoost) would likely improve R² significantly
- Multicollinearity between AveRooms and AveBedrms affects coefficient interpretation

## Tech Stack
- Python
- scikit-learn
- pandas
- matplotlib / seaborn

## Files
- `house_price.ipynb` — full notebook with EDA, model training, and evaluation