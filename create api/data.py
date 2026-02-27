# Example: simple linear regression
from sklearn.linear_model import LinearRegression
import joblib
import pandas as pd

# Sample data
data = pd.DataFrame({'TV':[100, 200, 300], 'Sales':[10, 20, 30]})
X = data[['TV']]
y = data['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, 'sales_model.pkl')
