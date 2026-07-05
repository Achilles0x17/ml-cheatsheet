# Machine Learning Syntax Cheat Sheet

A quick reference for common scikit-learn, pandas, and ML workflow syntax.

## Table of Contents
- [Imports](#imports)
- [Loading Data](#loading-data)
- [Exploring Data](#exploring-data)
- [Selecting Features & Target](#selecting-features--target)
- [Splitting Data](#splitting-data)
- [Building Models](#building-models)
- [Making Predictions](#making-predictions)
- [Evaluating Models](#evaluating-models)
- [Handling Missing Values](#handling-missing-values)
- [Categorical Data](#categorical-data)
- [Pipelines](#pipelines)
- [Cross-Validation](#cross-validation)
- [XGBoost](#xgboost)

---

## Imports
```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
```

## Loading Data
```python
# Load a CSV
data = pd.read_csv(file_path)

# Load with a specific index column
data = pd.read_csv(file_path, index_col='Id')
```

## Exploring Data
```python
data.describe()      # Summary statistics
data.head()          # First 5 rows
data.columns         # List of column names
data.shape           # (rows, columns)
data.info()          # Data types and non-null counts
data.isnull().sum()  # Count missing values per column
```

## Selecting Features & Target
```python
# Prediction target (y)
y = data.Price
# or
y = data['Price']

# Features (X)
feature_names = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X = data[feature_names]

# Use .copy() if you'll modify X later, so changes don't touch `data` (avoids SettingWithCopyWarning)
X = data[feature_names].copy()
```

## Splitting Data
```python
# Split into train/validation
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)
```

## Building Models
```python
# Decision Tree
model = DecisionTreeRegressor(random_state=1)
model.fit(train_X, train_y)

# Control tree size to fight over/underfitting
model = DecisionTreeRegressor(max_leaf_nodes=100, random_state=1)

# Random Forest (usually more accurate)
model = RandomForestRegressor(random_state=1)
model.fit(train_X, train_y)
```

## Making Predictions
```python
predictions = model.predict(val_X)
```

## Evaluating Models
```python
# Mean Absolute Error
mae = mean_absolute_error(val_y, predictions)
print(f"MAE: {mae}")
```

```python
# Helper to compare max_leaf_nodes values
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    preds = model.predict(val_X)
    return mean_absolute_error(val_y, preds)

for max_leaf_nodes in [5, 50, 500, 5000]:
    my_mae = get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y)
    print(f"Max leaf nodes: {max_leaf_nodes}  \t MAE: {my_mae}")
```

## Handling Missing Values
```python
from sklearn.impute import SimpleImputer

# Option 1: Drop columns with missing values
cols_with_missing = [col for col in X.columns if X[col].isnull().any()]
reduced_X = X.drop(cols_with_missing, axis=1)

# Option 2: Imputation (fill with column mean)
imputer = SimpleImputer()
imputed_X = pd.DataFrame(imputer.fit_transform(X))
imputed_X.columns = X.columns  # imputation removes column names; put them back
```

## Categorical Data
```python
# Find categorical columns
object_cols = [col for col in X.columns if X[col].dtype == "object"]

# Option 1: Drop categorical columns
X_num = X.select_dtypes(exclude=['object'])

# Option 2: Ordinal encoding
from sklearn.preprocessing import OrdinalEncoder
encoder = OrdinalEncoder()
X[object_cols] = encoder.fit_transform(X[object_cols])

# Option 3: One-hot encoding
from sklearn.preprocessing import OneHotEncoder
OH_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
OH_cols = pd.DataFrame(OH_encoder.fit_transform(X[object_cols]))
OH_cols.index = X.index  # one-hot encoding removes the index; put it back
```

## Pipelines
```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Preprocessing for numerical data
numerical_transformer = SimpleImputer(strategy='constant')

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Bundle preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_transformer, numerical_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Bundle preprocessing + model
my_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=0))
])

my_pipeline.fit(train_X, train_y)
preds = my_pipeline.predict(val_X)
```

## Cross-Validation
```python
from sklearn.model_selection import cross_val_score

# Multiply by -1 since sklearn returns *negative* MAE
scores = -1 * cross_val_score(my_pipeline, X, y,
                              cv=5,
                              scoring='neg_mean_absolute_error')
print(f"Average MAE score: {scores.mean()}")
```

## XGBoost
```python
from xgboost import XGBRegressor

model = XGBRegressor(n_estimators=1000, learning_rate=0.05, n_jobs=4)
model.fit(train_X, train_y,
          early_stopping_rounds=5,
          eval_set=[(val_X, val_y)],
          verbose=False)

predictions = model.predict(val_X)
```

## Saving Predictions (Kaggle Submission)
```python
output = pd.DataFrame({'Id': test_data.Id,
                       'SalePrice': predictions})
output.to_csv('submission.csv', index=False)
```
