import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Starting End-to-End Data Science Analysis...")

    # 1. Data Retrieval
    print("\n--- 1. Data Retrieval ---")
    df = pd.read_csv("../hospital_readmissions_30k.csv")
    print(f"Original Dataset Shape: {df.shape}")

    # 2. Data Preparation & Cleansing
    print("\n--- 2. Data Preparation ---")
    
    # Split blood_pressure into systolic and diastolic
    df[['systolic_bp', 'diastolic_bp']] = df['blood_pressure'].str.split('/', expand=True).astype(float)
    df.drop('blood_pressure', axis=1, inplace=True)

    # Check for missing values
    print("Missing values before cleaning:\n", df.isnull().sum())
    
    # Impute missing values if any (synthetic data may not have missing values, but good practice)
    df.fillna(df.median(numeric_only=True), inplace=True)
    for col in df.select_dtypes(include=['object']).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Handling impossible values/outliers
    # e.g., age < 0 or > 120, negative cholesterol, etc.
    df = df[(df['age'] >= 0) & (df['age'] <= 120)]
    df = df[df['cholesterol'] >= 0]
    df = df[(df['systolic_bp'] > 50) & (df['systolic_bp'] < 250)]
    df = df[(df['diastolic_bp'] > 30) & (df['diastolic_bp'] < 150)]
    
    print(f"Dataset Shape after Cleansing: {df.shape}")

    # 3. Exploratory Data Analysis (EDA)
    print("\n--- 3. Exploratory Data Analysis ---")
    sns.set_theme(style="whitegrid")
    
    # 3.1 Age Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['age'], bins=30, kde=True, color='skyblue')
    plt.title('Age Distribution of Patients')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.savefig('age_distribution.png')
    plt.close()

    # 3.2 Readmission by Discharge Destination
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='discharge_destination', hue='readmitted_30_days', palette='pastel')
    plt.title('Readmission by Discharge Destination')
    plt.xlabel('Discharge Destination')
    plt.ylabel('Count')
    plt.savefig('readmission_discharge.png')
    plt.close()
    
    # Encode categorical variables for correlation heatmap
    categorical_cols = df.select_dtypes(include=['object']).columns
    le_dict = {}
    df_encoded = df.copy()
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        le_dict[col] = le
    
    # 3.3 Correlation Heatmap
    plt.figure(figsize=(12, 8))
    corr = df_encoded.drop('patient_id', axis=1).corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    plt.close()

    # 4. Modeling
    print("\n--- 4. Modeling ---")
    # Features and Target
    X = df_encoded.drop(['patient_id', 'readmitted_30_days'], axis=1)
    y = df_encoded['readmitted_30_days']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Dictionary to store results
    results = {}

    # 4.1 Logistic Regression (Simple Model)
    print("Training Logistic Regression...")
    lr = LogisticRegression(random_state=42, class_weight='balanced')
    lr.fit(X_train_scaled, y_train)
    lr_preds = lr.predict(X_test_scaled)
    lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
    
    results['Logistic Regression'] = {
        'Accuracy': accuracy_score(y_test, lr_preds),
        'Precision': precision_score(y_test, lr_preds),
        'Recall': recall_score(y_test, lr_preds),
        'F1-Score': f1_score(y_test, lr_preds),
        'ROC-AUC': roc_auc_score(y_test, lr_probs)
    }

    # 4.2 Random Forest (Complex Model)
    print("Training Random Forest...")
    rf = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10, class_weight='balanced')
    rf.fit(X_train, y_train) # Tree-based models don't necessarily need scaled data
    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]

    results['Random Forest'] = {
        'Accuracy': accuracy_score(y_test, rf_preds),
        'Precision': precision_score(y_test, rf_preds),
        'Recall': recall_score(y_test, rf_preds),
        'F1-Score': f1_score(y_test, rf_preds),
        'ROC-AUC': roc_auc_score(y_test, rf_probs)
    }
    
    # Print Results
    print("\n--- Model Evaluation ---")
    res_df = pd.DataFrame(results).T
    print(res_df)

    # Plot ROC Curve
    plt.figure(figsize=(8, 6))
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
    
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {results['Logistic Regression']['ROC-AUC']:.3f})")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {results['Random Forest']['ROC-AUC']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.savefig('roc_curve.png')
    plt.close()
    
    print("\nAll tasks completed successfully. Visualizations saved as PNG files.")

if __name__ == "__main__":
    main()
