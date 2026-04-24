import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

# 1. Load the dataset
print("Loading data...")
file_path = r'/Users/erin.davis@dataiku.com/Desktop/VS Code Projects/Sample Sedgwick Project/evaluation_sample.csv'
df = pd.read_csv(file_path, dtype=object, nrows=50000)

# 2. Cleanup and Target Prep
cols_to_drop = [
    'VNUMBER2', 'MCARR_ID', 'MCARR_I2', 'L_YEAR', 'HARM_EV', 'MAN_COLL', 
    'UNITTYPE', 'OWNER', 'MAK_MOD', 'BODY_TYPE', 'UNDERIDE', 'ROLLOVER', 
    'TOWED', 'CDL_STAT', 'L_ENDORS', 'L_COMPL', 'L_RESTRI', 'DR_SF1', 
    'VTRAFWAY', 'VPAVTYPE', 'P_CRASH2', 'PCRASH5', 'TRLR1VIN', 'TRLR2VIN', 
    'TRLR3VIN', 'PRE_SUS1', 'PREV_SUS2', 'PREV_SUS3', 'PVH_INVL', 
    'PERNOTMVIT', 'PERMVIT', 'YEAR', 'NHS', 'SP_JUR', 'AOI1', 'SOE', 'AOI2'
]

X = df.drop(columns=['Target'] + [c for c in cols_to_drop if c in df.columns])
y = df['Target'].astype(float).astype(int)

# Identify column types BEFORE splitting
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

# Convert strings to 'category' type immediately
for col in categorical_cols:
    X[col] = X[col].astype('category')

# 3. Split the data (DO THIS BEFORE SCALING)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ... (Keep your loading and splitting code the same) ...

# 4. Build the Pipeline
# ADD THIS: set_output ensures the transformer returns a DataFrame, not a NumPy array
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', 'passthrough', categorical_cols)
    ],
    remainder='drop'
).set_output(transform="pandas") # <--- THIS IS THE KEY

clf = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='binary:logistic',
    tree_method='hist',
    enable_categorical=True, 
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', clf)
])

# 5. Train
print(f"Training Pipeline on {X_train.shape[1]} features...")
# XGBoost needs the categories to be 'category' type. 
# The ColumnTransformer might have stripped that, so we cast one last time.
pipeline.fit(X_train, y_train)

# 6. Evaluation
print("Evaluating...")
y_pred = pipeline.predict(X_test)
print("\n--- FINAL RESULTS ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# 7. Save the entire Pipeline
# This saves the Scaler, the Category list, AND the Model in one file.
#model_filename = 'full_pipeline.pkl'
#with open(model_filename, 'wb') as file:
#    pickle.dump(pipeline, file)

#print(f"!!! PIPELINE SAVED SUCCESSFULLY TO {model_filename} !!!")