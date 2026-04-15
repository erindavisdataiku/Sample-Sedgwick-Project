import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# 1. Load the dataset
print("Loading data...")
file_path = r'/Users/erin.davis@dataiku.com/Desktop/VS Code Projects/Sample Sedgwick Project/evaluation_sample.csv'
# Use this just for testing to see if the code runs
df = pd.read_csv(file_path, dtype=object, nrows=50000)

# 2. Define features to drop (Your specific list)
cols_to_drop = [
    'VNUMBER2', 'MCARR_ID', 'MCARR_I2',  # Added these leaky features
    'L_YEAR', 'HARM_EV', 'MAN_COLL', 'UNITTYPE', 'OWNER', 'MAK_MOD', 
    'BODY_TYPE', 'UNDERIDE', 'ROLLOVER', 'TOWED', 'CDL_STAT', 'L_ENDORS', 
    'L_COMPL', 'L_RESTRI', 'DR_SF1', 'VTRAFWAY', 'VPAVTYPE', 'P_CRASH2', 
    'PCRASH5', 'TRLR1VIN', 'TRLR2VIN', 'TRLR3VIN', 'PRE_SUS1', 'PREV_SUS2', 
    'PREV_SUS3', 'PVH_INVL', 'PERNOTMVIT', 'PERMVIT', 'YEAR', 'NHS', 
    'SP_JUR', 'AOI1', 'SOE', 'AOI2'
]

X = df.drop(columns=['Target'] + [c for c in cols_to_drop if c in df.columns])
y = df['Target']
y = y.astype(float).astype(int)

# 3. Separate Continuous and Categorical features
# Using the updated Pandas syntax to avoid the warning you saw
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

print(f"Continuous features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")

# 4. Feature Engineering
# Rescaling Continuous Features
if numeric_cols:
    print("Scaling continuous features...")
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# INSTEAD OF DUMMY ENCODING: Convert to 'category' type
# This is the "secret sauce" to stop the 'killed' error
print("Converting categories (Native XGBoost handling)...")
for col in categorical_cols:
    X[col] = X[col].astype('category')

# 5. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train the Model (Native Categorical Mode)
print(f"Training XGBoost on {X_train.shape[1]} features...")
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='binary:logistic',
    # These two parameters are critical for categorical data without dummies:
    tree_method='hist',
    enable_categorical=True, 
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. Predictions
print("Evaluating...")
y_pred = model.predict(X_test)

print("\n--- FINAL RESULTS ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# Add this to the end of your existing script
import matplotlib.pyplot as plt

# 8. Feature Importance Diagnosis
print("\n--- TOP 10 PREDICTIVE FEATURES ---")

# For the sklearn wrapper, we use feature_importances_
importances = model.feature_importances_
feature_names = X_train.columns

# Create a list of (feature, score) tuples and sort them
feature_importance_list = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

for name, score in feature_importance_list[:10]:
    print(f"{name}: {score:.4f}")