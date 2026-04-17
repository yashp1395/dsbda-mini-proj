"""
===============================================================================
CREDIT CARD FRAUD DETECTION - FINAL YEAR PROJECT
===============================================================================
Project: Credit Card Fraud Detection using Machine Learning
Dataset: Kaggle - mlg-ulb/creditcardfraud
Author: DSBDL Final Year Submission
Date: March 2026
===============================================================================
"""

# ============================================================================
# SECTION 1: IMPORT REQUIRED LIBRARIES
# ============================================================================
print("="*80)
print("CREDIT CARD FRAUD DETECTION SYSTEM")
print("="*80)
print("\n[1] Importing Required Libraries...")

import warnings
warnings.filterwarnings('ignore')

# Data Processing Libraries
import pandas as pd
import numpy as np
import os

# Data Visualization Libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Evaluation Metrics
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, roc_curve, auc, 
                            classification_report, roc_auc_score)

# Handling Imbalanced Data
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

# Model Saving
import joblib

print("✓ All libraries imported successfully!\n")

# Set plot style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# SECTION 2: DATA LOADING
# ============================================================================
print("\n" + "="*80)
print("[2] DATA LOADING")
print("="*80)

print("\nLoading dataset from local file...")
try:
    # Get the current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to the CSV file
    csv_path = os.path.join(current_dir, "creditcard.csv")
    
    # Check if file exists
    if not os.path.exists(csv_path):
        print(f"❌ Error: creditcard.csv not found in {current_dir}")
        print("\nPlease ensure creditcard.csv is in the same folder as this script.")
        exit()
    
    print(f"✓ Found dataset at: {csv_path}")
    
    # Load the dataset
    df = pd.read_csv(csv_path)
    print("✓ Dataset loaded successfully!\n")
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    print("\nPlease ensure:")
    print("1. creditcard.csv is in the same folder as this script")
    print("2. The CSV file is not corrupted")
    exit()

# Display basic dataset information
print("-" * 80)
print("DATASET INFORMATION")
print("-" * 80)

print(f"\n📊 Dataset Shape: {df.shape}")
print(f"   - Total Transactions: {df.shape[0]:,}")
print(f"   - Total Features: {df.shape[1]}")

print("\n📋 First 5 Rows:")
print(df.head())

print("\n📊 Dataset Info:")
print(df.info())

print("\n📊 Statistical Summary:")
print(df.describe())

# Check for null values
print("\n🔍 Checking for Null Values:")
null_counts = df.isnull().sum()
print(null_counts)
if null_counts.sum() == 0:
    print("✓ No null values found in the dataset!")

# Check class distribution
print("\n📊 CLASS DISTRIBUTION:")
print("-" * 80)
fraud_count = df['Class'].value_counts()
print(fraud_count)

genuine = fraud_count[0]
fraud = fraud_count[1]
total = len(df)

print(f"\n💳 Genuine Transactions: {genuine:,} ({genuine/total*100:.2f}%)")
print(f"🚨 Fraudulent Transactions: {fraud:,} ({fraud/total*100:.2f}%)")
print(f"⚠️  Class Imbalance Ratio: {genuine/fraud:.2f}:1")

# ============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*80)
print("[3] EXPLORATORY DATA ANALYSIS (EDA)")
print("="*80)

# Create figure directory
if not os.path.exists('figures'):
    os.makedirs('figures')
    print("✓ Created 'figures' folder for plots\n")

# 3.1 Count Plot - Fraud vs Genuine
print("\n[3.1] Generating Count Plot...")
plt.figure(figsize=(8, 6))
sns.countplot(x='Class', data=df, palette=['#2ecc71', '#e74c3c'])
plt.title('Distribution of Transactions: Genuine vs Fraudulent', fontsize=14, fontweight='bold')
plt.xlabel('Class (0 = Genuine, 1 = Fraud)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks([0, 1], ['Genuine', 'Fraudulent'])
for i, v in enumerate(fraud_count):
    plt.text(i, v + 1000, f'{v:,}\n({v/total*100:.2f}%)', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('figures/1_class_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/1_class_distribution.png")
plt.close()

# 3.2 Correlation Heatmap
print("\n[3.2] Generating Correlation Heatmap...")
plt.figure(figsize=(20, 16))
correlation = df.corr()
sns.heatmap(correlation, cmap='coolwarm', center=0, linewidths=0.5, 
            cbar_kws={"shrink": 0.8}, square=True)
plt.title('Correlation Heatmap of All Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/2_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/2_correlation_heatmap.png")
plt.close()

# 3.3 Distribution of Amount
print("\n[3.3] Generating Amount Distribution Plot...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Distribution of Amount (log scale)
axes[0].hist(df['Amount'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Transaction Amount', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Distribution of Transaction Amount', fontsize=14, fontweight='bold')
axes[0].set_yscale('log')

# Box plot
axes[1].boxplot([df[df['Class']==0]['Amount'], df[df['Class']==1]['Amount']], 
                labels=['Genuine', 'Fraudulent'], patch_artist=True,
                boxprops=dict(facecolor='lightblue'))
axes[1].set_ylabel('Transaction Amount', fontsize=12)
axes[1].set_title('Amount Comparison: Genuine vs Fraudulent', fontsize=14, fontweight='bold')
axes[1].set_yscale('log')

plt.tight_layout()
plt.savefig('figures/3_amount_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/3_amount_distribution.png")
plt.close()

# 3.4 Fraud vs Amount Comparison
print("\n[3.4] Generating Fraud vs Amount Comparison Plot...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

genuine_amount = df[df['Class'] == 0]['Amount']
fraud_amount = df[df['Class'] == 1]['Amount']

axes[0].hist([genuine_amount, fraud_amount], bins=50, label=['Genuine', 'Fraudulent'],
            color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Transaction Amount', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Transaction Amount Distribution by Class', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].set_xlim([0, 500])

axes[1].scatter(df[df['Class']==0].index, df[df['Class']==0]['Amount'], 
               c='green', alpha=0.3, s=1, label='Genuine')
axes[1].scatter(df[df['Class']==1].index, df[df['Class']==1]['Amount'], 
               c='red', alpha=0.8, s=10, label='Fraudulent')
axes[1].set_xlabel('Transaction Index', fontsize=12)
axes[1].set_ylabel('Transaction Amount', fontsize=12)
axes[1].set_title('Transaction Amount over Time', fontsize=14, fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('figures/4_fraud_vs_amount.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/4_fraud_vs_amount.png")
plt.close()

# 3.5 Time vs Fraud Analysis
print("\n[3.5] Generating Time vs Fraud Analysis Plot...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].hist(df[df['Class']==0]['Time'], bins=50, alpha=0.7, color='green', label='Genuine')
axes[0].hist(df[df['Class']==1]['Time'], bins=50, alpha=0.7, color='red', label='Fraudulent')
axes[0].set_xlabel('Time (seconds)', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Time Distribution: Genuine vs Fraudulent', fontsize=14, fontweight='bold')
axes[0].legend()

# Time-based fraud rate
time_bins = pd.cut(df['Time'], bins=24)
fraud_by_time = df.groupby(time_bins)['Class'].mean()
axes[1].plot(range(24), fraud_by_time.values, marker='o', color='red', linewidth=2)
axes[1].set_xlabel('Time Period (2-hour bins)', fontsize=12)
axes[1].set_ylabel('Fraud Rate', fontsize=12)
axes[1].set_title('Fraud Rate Over Time Periods', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/5_time_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/5_time_analysis.png")
plt.close()

print("\n✓ EDA completed successfully!")

# ============================================================================
# SECTION 4: DATA PREPROCESSING
# ============================================================================
print("\n" + "="*80)
print("[4] DATA PREPROCESSING")
print("="*80)

# 4.1 Feature Scaling
print("\n[4.1] Scaling 'Amount' and 'Time' features...")
scaler = StandardScaler()

# Scale Amount and Time
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Drop original Amount and Time columns
df_scaled = df.drop(['Amount', 'Time'], axis=1)

print("✓ Features scaled successfully!")
print(f"\nDataset shape after scaling: {df_scaled.shape}")
print(df_scaled.head())

# 4.2 Separate Features and Target
print("\n[4.2] Separating Features (X) and Target (y)...")
X = df_scaled.drop('Class', axis=1)
y = df_scaled['Class']

print(f"✓ Features shape: {X.shape}")
print(f"✓ Target shape: {y.shape}")

# 4.3 Handling Class Imbalance
print("\n[4.3] Handling Class Imbalance...")
print("-" * 80)

print("\n📊 Original Dataset Distribution:")
original_dist = pd.Series(y).value_counts()
print(original_dist)
print(f"   Genuine: {original_dist[0]:,} ({original_dist[0]/len(y)*100:.2f}%)")
print(f"   Fraudulent: {original_dist[1]:,} ({original_dist[1]/len(y)*100:.2f}%)")

# Method 1: Random Under-Sampling
print("\n🔹 Method 1: Random Under-Sampling")
rus = RandomUnderSampler(random_state=42)
X_rus, y_rus = rus.fit_resample(X, y)
print(f"✓ After Under-Sampling:")
rus_dist = pd.Series(y_rus).value_counts()
print(rus_dist)
print(f"   Dataset shape: {X_rus.shape}")
print(f"   Genuine: {rus_dist[0]:,} ({rus_dist[0]/len(y_rus)*100:.2f}%)")
print(f"   Fraudulent: {rus_dist[1]:,} ({rus_dist[1]/len(y_rus)*100:.2f}%)")

# Method 2: SMOTE (Synthetic Minority Over-sampling Technique)
print("\n🔹 Method 2: SMOTE (Synthetic Minority Over-sampling)")
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)
print(f"✓ After SMOTE:")
smote_dist = pd.Series(y_smote).value_counts()
print(smote_dist)
print(f"   Dataset shape: {X_smote.shape}")
print(f"   Genuine: {smote_dist[0]:,} ({smote_dist[0]/len(y_smote)*100:.2f}%)")
print(f"   Fraudulent: {smote_dist[1]:,} ({smote_dist[1]/len(y_smote)*100:.2f}%)")

# Visualize class distribution
print("\n[4.4] Visualizing Class Distribution Before and After Balancing...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Original
axes[0].bar(['Genuine', 'Fraudulent'], original_dist, color=['#2ecc71', '#e74c3c'])
axes[0].set_title('Original Dataset', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12)
for i, v in enumerate(original_dist):
    axes[0].text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold')

# Under-Sampling
axes[1].bar(['Genuine', 'Fraudulent'], rus_dist, color=['#2ecc71', '#e74c3c'])
axes[1].set_title('After Under-Sampling', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12)
for i, v in enumerate(rus_dist):
    axes[1].text(i, v + 10, f'{v:,}', ha='center', fontweight='bold')

# SMOTE
axes[2].bar(['Genuine', 'Fraudulent'], smote_dist, color=['#2ecc71', '#e74c3c'])
axes[2].set_title('After SMOTE', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Count', fontsize=12)
for i, v in enumerate(smote_dist):
    axes[2].text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('figures/6_class_balancing.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/6_class_balancing.png")
plt.close()

# 4.4 Train-Test Split
print("\n[4.5] Splitting Dataset into Training and Testing Sets (80-20)...")

# We'll use SMOTE-balanced data for training
X_train, X_test, y_train, y_test = train_test_split(X_smote, y_smote, 
                                                      test_size=0.2, 
                                                      random_state=42, 
                                                      stratify=y_smote)

print(f"✓ Training set shape: {X_train.shape}")
print(f"✓ Testing set shape: {X_test.shape}")
print(f"✓ Training labels: {y_train.shape}")
print(f"✓ Testing labels: {y_test.shape}")

print("\n✓ Data preprocessing completed successfully!")

# ============================================================================
# SECTION 5: MODEL BUILDING
# ============================================================================
print("\n" + "="*80)
print("[5] MODEL BUILDING")
print("="*80)

print("\nTraining multiple machine learning models...\n")

# Dictionary to store models
models = {}
model_names = []

# 5.1 Logistic Regression
print("[5.1] Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
models['Logistic Regression'] = lr_model
model_names.append('Logistic Regression')
print("✓ Logistic Regression trained successfully!")

# 5.2 Decision Tree
print("\n[5.2] Training Decision Tree Classifier...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
models['Decision Tree'] = dt_model
model_names.append('Decision Tree')
print("✓ Decision Tree trained successfully!")

# 5.3 Random Forest
print("\n[5.3] Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
models['Random Forest'] = rf_model
model_names.append('Random Forest')
print("✓ Random Forest trained successfully!")

# 5.4 K-Nearest Neighbors
print("\n[5.4] Training K-Nearest Neighbors Classifier...")
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
models['KNN'] = knn_model
model_names.append('KNN')
print("✓ KNN trained successfully!")

print(f"\n✓ All {len(models)} models trained successfully!")

# ============================================================================
# SECTION 6: MODEL EVALUATION
# ============================================================================
print("\n" + "="*80)
print("[6] MODEL EVALUATION")
print("="*80)

# Dictionary to store results
results = {
    'Model': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1 Score': [],
    'AUC Score': []
}

# Create directory for model-specific figures
if not os.path.exists('figures/models'):
    os.makedirs('figures/models')

print("\nEvaluating all models on test data...\n")

for model_name in model_names:
    print("=" * 80)
    print(f"EVALUATING: {model_name}")
    print("=" * 80)
    
    model = models[model_name]
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    # Store results
    results['Model'].append(model_name)
    results['Accuracy'].append(accuracy)
    results['Precision'].append(precision)
    results['Recall'].append(recall)
    results['F1 Score'].append(f1)
    results['AUC Score'].append(auc_score)
    
    # Print metrics
    print(f"\n📊 Performance Metrics:")
    print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"   F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"   AUC Score: {auc_score:.4f} ({auc_score*100:.2f}%)")
    
    # Classification Report
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fraudulent']))
    
    # 6.1 Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Genuine', 'Fraudulent'],
                yticklabels=['Genuine', 'Fraudulent'],
                cbar_kws={'label': 'Count'})
    axes[0].set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Normalized Confusion Matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens', ax=axes[1],
                xticklabels=['Genuine', 'Fraudulent'],
                yticklabels=['Genuine', 'Fraudulent'],
                cbar_kws={'label': 'Percentage'})
    axes[1].set_title(f'Normalized Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'figures/models/{model_name.replace(" ", "_")}_confusion_matrix.png', 
                dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: figures/models/{model_name.replace(' ', '_')}_confusion_matrix.png")
    plt.close()
    
    # 6.2 ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'figures/models/{model_name.replace(" ", "_")}_roc_curve.png', 
                dpi=300, bbox_inches='tight')
    print(f"✓ Saved: figures/models/{model_name.replace(' ', '_')}_roc_curve.png")
    plt.close()
    
    print(f"\n✓ {model_name} evaluation completed!\n")

print("="*80)
print("✓ All models evaluated successfully!")
print("="*80)

# ============================================================================
# SECTION 7: FEATURE IMPORTANCE
# ============================================================================
print("\n" + "="*80)
print("[7] FEATURE IMPORTANCE ANALYSIS")
print("="*80)

print("\nAnalyzing feature importance using Random Forest...\n")

# Get feature importances from Random Forest
rf_model = models['Random Forest']
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("📊 Top 15 Most Important Features:")
print("-" * 80)
print(feature_importance.head(15).to_string(index=False))

# Plot top 10 features
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(10)
sns.barplot(x='Importance', y='Feature', data=top_features, palette='viridis')
plt.title('Top 10 Most Important Features (Random Forest)', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig('figures/7_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: figures/7_feature_importance.png")
plt.close()

print("\n✓ Feature importance analysis completed!")

# ============================================================================
# SECTION 8: MODEL COMPARISON
# ============================================================================
print("\n" + "="*80)
print("[8] MODEL COMPARISON")
print("="*80)

# Create comparison dataframe
comparison_df = pd.DataFrame(results)
comparison_df = comparison_df.round(4)

print("\n📊 COMPREHENSIVE MODEL COMPARISON:")
print("="*80)
print(comparison_df.to_string(index=False))
print("="*80)

# Find best model based on Recall
best_model_idx = comparison_df['Recall'].idxmax()
best_model_name = comparison_df.loc[best_model_idx, 'Model']
best_model_recall = comparison_df.loc[best_model_idx, 'Recall']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   Selected based on: RECALL SCORE")
print(f"   Recall: {best_model_recall:.4f} ({best_model_recall*100:.2f}%)")
print(f"\n   ⚠️  Note: In fraud detection, RECALL is crucial because:")
print(f"      - We want to catch as many fraudulent transactions as possible")
print(f"      - Missing a fraud (False Negative) is more costly than a false alarm")

# Visualize comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Accuracy comparison
axes[0, 0].bar(comparison_df['Model'], comparison_df['Accuracy'], color='skyblue', edgecolor='black')
axes[0, 0].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Accuracy', fontsize=12)
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].set_ylim([0, 1])
for i, v in enumerate(comparison_df['Accuracy']):
    axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

# Precision comparison
axes[0, 1].bar(comparison_df['Model'], comparison_df['Precision'], color='lightgreen', edgecolor='black')
axes[0, 1].set_title('Precision Comparison', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Precision', fontsize=12)
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].set_ylim([0, 1])
for i, v in enumerate(comparison_df['Precision']):
    axes[0, 1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

# Recall comparison (MOST IMPORTANT)
bars = axes[1, 0].bar(comparison_df['Model'], comparison_df['Recall'], 
                       color=['gold' if x == best_model_name else 'lightcoral' 
                              for x in comparison_df['Model']], 
                       edgecolor='black', linewidth=2)
axes[1, 0].set_title('Recall Comparison ⭐ (MOST IMPORTANT)', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Recall', fontsize=12)
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].set_ylim([0, 1])
for i, v in enumerate(comparison_df['Recall']):
    axes[1, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

# F1 Score comparison
axes[1, 1].bar(comparison_df['Model'], comparison_df['F1 Score'], color='plum', edgecolor='black')
axes[1, 1].set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('F1 Score', fontsize=12)
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].set_ylim([0, 1])
for i, v in enumerate(comparison_df['F1 Score']):
    axes[1, 1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('figures/8_model_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: figures/8_model_comparison.png")
plt.close()

# All metrics in one plot
plt.figure(figsize=(14, 8))
x = np.arange(len(comparison_df['Model']))
width = 0.15

plt.bar(x - 2*width, comparison_df['Accuracy'], width, label='Accuracy', color='skyblue')
plt.bar(x - width, comparison_df['Precision'], width, label='Precision', color='lightgreen')
plt.bar(x, comparison_df['Recall'], width, label='Recall ⭐', color='gold')
plt.bar(x + width, comparison_df['F1 Score'], width, label='F1 Score', color='plum')
plt.bar(x + 2*width, comparison_df['AUC Score'], width, label='AUC Score', color='lightcoral')

plt.xlabel('Models', fontsize=12, fontweight='bold')
plt.ylabel('Score', fontsize=12, fontweight='bold')
plt.title('Comprehensive Model Performance Comparison', fontsize=14, fontweight='bold')
plt.xticks(x, comparison_df['Model'], rotation=45, ha='right')
plt.ylim([0, 1.1])
plt.legend(loc='upper right', fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/8_all_metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/8_all_metrics_comparison.png")
plt.close()

print("\n✓ Model comparison completed!")

# ============================================================================
# SECTION 9: PREDICTION FUNCTION
# ============================================================================
print("\n" + "="*80)
print("[9] CREATING PREDICTION FUNCTION")
print("="*80)

# Get the best model
best_model = models[best_model_name]

def predict_transaction(input_data, model=best_model):
    """
    Predict whether a transaction is fraudulent or genuine.
    
    Parameters:
    -----------
    input_data : array-like
        Transaction features (should have same number of features as training data)
    model : trained model
        The ML model to use for prediction (default: best model)
    
    Returns:
    --------
    prediction : str
        "Fraudulent Transaction" or "Genuine Transaction"
    confidence : float
        Confidence probability of the prediction
    """
    # Ensure input is in correct format
    if len(input_data.shape) == 1:
        input_data = input_data.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    confidence = model.predict_proba(input_data)[0]
    
    # Display result
    print("\n" + "="*80)
    print("TRANSACTION PREDICTION RESULT")
    print("="*80)
    
    if prediction == 1:
        print("\n🚨 ALERT: Fraudulent Transaction Detected!")
        print(f"   Confidence: {confidence[1]*100:.2f}%")
        print("   ⚠️  Action Required: Flag for manual review")
        result = "Fraudulent Transaction"
    else:
        print("\n✅ Transaction Approved: Genuine Transaction")
        print(f"   Confidence: {confidence[0]*100:.2f}%")
        print("   ✓ Transaction can proceed normally")
        result = "Genuine Transaction"
    
    print("="*80)
    
    return result, confidence

print(f"\n✓ Prediction function created successfully!")
print(f"✓ Using model: {best_model_name}")

# Test the prediction function
print("\n[9.1] Testing Prediction Function...")
print("-" * 80)

# Get a few test samples
print("\nTest Case 1: Known Fraudulent Transaction")
fraud_sample = X_test[y_test == 1].iloc[0:1]
result1, conf1 = predict_transaction(fraud_sample.values)

print("\nTest Case 2: Known Genuine Transaction")
genuine_sample = X_test[y_test == 0].iloc[0:1]
result2, conf2 = predict_transaction(genuine_sample.values)

print("\n✓ Prediction function tested successfully!")

# ============================================================================
# SECTION 10: MODEL SAVING AND LOADING
# ============================================================================
print("\n" + "="*80)
print("[10] MODEL SAVING AND LOADING")
print("="*80)

# Create models directory
if not os.path.exists('saved_models'):
    os.makedirs('saved_models')
    print("✓ Created 'saved_models' directory")

# Save the best model
model_filename = f'saved_models/best_model_{best_model_name.replace(" ", "_").lower()}.pkl'
joblib.dump(best_model, model_filename)
print(f"\n✓ Best model saved: {model_filename}")

# Save the scaler as well (needed for new predictions)
scaler_filename = 'saved_models/scaler.pkl'
joblib.dump(scaler, scaler_filename)
print(f"✓ Scaler saved: {scaler_filename}")

# Save feature names
feature_filename = 'saved_models/feature_names.pkl'
joblib.dump(X.columns.tolist(), feature_filename)
print(f"✓ Feature names saved: {feature_filename}")

# Test loading the model
print("\n[10.1] Testing Model Loading...")
print("-" * 80)

loaded_model = joblib.load(model_filename)
loaded_scaler = joblib.load(scaler_filename)
loaded_features = joblib.load(feature_filename)

print(f"✓ Model loaded successfully: {type(loaded_model).__name__}")
print(f"✓ Scaler loaded successfully: {type(loaded_scaler).__name__}")
print(f"✓ Features loaded successfully: {len(loaded_features)} features")

# Test the loaded model
print("\n[10.2] Testing Loaded Model...")
test_sample = X_test.iloc[0:1]
original_prediction = best_model.predict(test_sample)[0]
loaded_prediction = loaded_model.predict(test_sample)[0]

print(f"Original model prediction: {original_prediction}")
print(f"Loaded model prediction: {loaded_prediction}")

if original_prediction == loaded_prediction:
    print("✓ Model loaded and verified successfully!")
else:
    print("⚠️  Warning: Predictions don't match!")

print("\n✓ Model saving and loading completed!")

# ============================================================================
# SECTION 11: BONUS FEATURES
# ============================================================================
print("\n" + "="*80)
print("[11] BONUS FEATURES")
print("="*80)

# 11.1 K-Fold Cross Validation
print("\n[11.1] Applying K-Fold Cross Validation...")
print("-" * 80)

print(f"\nPerforming 5-Fold Cross Validation on {best_model_name}...")

cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='recall', n_jobs=-1)

print(f"\n📊 Cross Validation Results:")
print(f"   Fold 1: {cv_scores[0]:.4f}")
print(f"   Fold 2: {cv_scores[1]:.4f}")
print(f"   Fold 3: {cv_scores[2]:.4f}")
print(f"   Fold 4: {cv_scores[3]:.4f}")
print(f"   Fold 5: {cv_scores[4]:.4f}")
print(f"\n   Mean Recall: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"   Min Recall: {cv_scores.min():.4f}")
print(f"   Max Recall: {cv_scores.max():.4f}")

# Visualize CV scores
plt.figure(figsize=(10, 6))
plt.plot(range(1, 6), cv_scores, marker='o', linestyle='-', linewidth=2, markersize=10, color='blue')
plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {cv_scores.mean():.4f}')
plt.xlabel('Fold Number', fontsize=12, fontweight='bold')
plt.ylabel('Recall Score', fontsize=12, fontweight='bold')
plt.title(f'K-Fold Cross Validation Results - {best_model_name}', fontsize=14, fontweight='bold')
plt.xticks(range(1, 6))
plt.ylim([min(cv_scores) - 0.05, max(cv_scores) + 0.05])
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/9_cross_validation.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: figures/9_cross_validation.png")
plt.close()

print("✓ Cross validation completed!")

# 11.2 GridSearchCV for Hyperparameter Tuning
print("\n[11.2] Applying GridSearchCV for Hyperparameter Tuning...")
print("-" * 80)

print(f"\nOptimizing {best_model_name} hyperparameters...")
print("⏳ This may take a few minutes...\n")

# Define parameter grid based on best model
if best_model_name == 'Random Forest':
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    tuning_model = RandomForestClassifier(random_state=42)
elif best_model_name == 'Logistic Regression':
    param_grid = {
        'C': [0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear']
    }
    tuning_model = LogisticRegression(random_state=42, max_iter=1000)
elif best_model_name == 'Decision Tree':
    param_grid = {
        'max_depth': [5, 10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    tuning_model = DecisionTreeClassifier(random_state=42)
else:  # KNN
    param_grid = {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
    tuning_model = KNeighborsClassifier()

# Perform GridSearchCV
grid_search = GridSearchCV(tuning_model, param_grid, cv=3, scoring='recall', 
                          n_jobs=-1, verbose=0)
grid_search.fit(X_train, y_train)

print(f"✓ GridSearchCV completed!")
print(f"\n🏆 BEST PARAMETERS FOUND:")
print("-" * 80)
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"\n📊 Best Cross-Validation Recall: {grid_search.best_score_:.4f}")

# Test the tuned model
tuned_model = grid_search.best_estimator_
y_pred_tuned = tuned_model.predict(X_test)
tuned_recall = recall_score(y_test, y_pred_tuned)

print(f"\n📊 Performance Comparison:")
print(f"   Original {best_model_name} Recall: {best_model_recall:.4f}")
print(f"   Tuned {best_model_name} Recall: {tuned_recall:.4f}")
print(f"   Improvement: {(tuned_recall - best_model_recall):.4f} ({(tuned_recall - best_model_recall)*100:+.2f}%)")

# Save the tuned model
tuned_model_filename = f'saved_models/tuned_best_model_{best_model_name.replace(" ", "_").lower()}.pkl'
joblib.dump(tuned_model, tuned_model_filename)
print(f"\n✓ Tuned model saved: {tuned_model_filename}")

print("\n✓ Hyperparameter tuning completed!")

# ============================================================================
# SECTION 12: BUSINESS INSIGHTS AND CONCLUSION
# ============================================================================
print("\n" + "="*80)
print("[12] BUSINESS INSIGHTS AND FINAL CONCLUSION")
print("="*80)

print("\n" + "="*80)
print("💡 BUSINESS INSIGHT: Why RECALL is More Important Than ACCURACY")
print("="*80)

print("""
In credit card fraud detection, RECALL (Sensitivity) is the most critical metric.
Here's why:

1️⃣  COST OF FALSE NEGATIVES (Missing Fraud):
   - Missing a fraudulent transaction (False Negative) means:
     * Direct financial loss to the bank/customer
     * Potential for larger fraud amounts if pattern continues
     * Damage to customer trust and brand reputation
     * Legal and compliance issues
     * Average fraud loss: $100 - $10,000+ per transaction

2️⃣  COST OF FALSE POSITIVES (False Alarm):
   - Flagging a genuine transaction as fraud (False Positive) means:
     * Minor customer inconvenience (verification call)
     * Temporary transaction hold
     * Minimal operational cost for review
     * Customer can verify and complete transaction
     * Average cost: $1 - $5 per false alarm

3️⃣  BUSINESS PRIORITY:
   - Better to flag 100 transactions for review and catch all frauds
   - Than to miss even 1 fraudulent transaction worth $5,000
   - Cost-Benefit Ratio: False Negative >> False Positive

4️⃣  WHY NOT ACCURACY?
   - In highly imbalanced datasets (99.8% genuine, 0.2% fraud):
     * A model predicting ALL transactions as genuine gets 99.8% accuracy
     * But it catches ZERO frauds (0% Recall) - completely useless!
     * Accuracy is misleading in imbalanced datasets

5️⃣  RECALL EXPLANATION:
   Recall = True Positives / (True Positives + False Negatives)
   
   - Measures: "Of all actual frauds, how many did we catch?"
   - High Recall (e.g., 95%) = We caught 95% of all fraudulent transactions
   - Our goal: Maximize fraud detection, minimize missed frauds

6️⃣  REAL-WORLD IMPACT:
   - With 99% Recall: Catch 990 out of 1,000 frauds → Save ~$990,000
   - With 90% Recall: Catch 900 out of 1,000 frauds → Save ~$900,000
   - Missing 100 frauds costs ~$90,000 → UNACCEPTABLE
   
   Even if this creates 1,000 false positives at $5 each = $5,000 cost
   Total Savings: $900,000 - $5,000 = $895,000 → WORTH IT!

7️⃣  INDUSTRY STANDARD:
   - Financial institutions typically aim for 95%+ Recall
   - Accept higher False Positive rates (can be manually reviewed)
   - Use multi-layer verification for flagged transactions

📊 CONCLUSION: In fraud detection, catching frauds (high Recall) is far more
    important than overall accuracy. Missing fraud is costly; false alarms
    are manageable.
""")

print("="*80)
print("📊 FINAL PROJECT CONCLUSION")
print("="*80)

print(f"""
🎯 PROJECT SUMMARY:
{'='*80}

📁 Dataset: Credit Card Transactions (Kaggle - mlg-ulb/creditcardfraud)
   - Total Transactions: {df.shape[0]:,}
   - Fraudulent: {fraud:,} ({fraud/total*100:.2f}%)
   - Genuine: {genuine:,} ({genuine/total*100:.2f}%)

🔬 Models Trained & Evaluated:
   1. Logistic Regression
   2. Decision Tree
   3. Random Forest
   4. K-Nearest Neighbors

🏆 Best Model: {best_model_name}
   - Recall: {best_model_recall:.4f} ({best_model_recall*100:.2f}%)
   - Precision: {comparison_df.loc[best_model_idx, 'Precision']:.4f}
   - F1 Score: {comparison_df.loc[best_model_idx, 'F1 Score']:.4f}
   - AUC Score: {comparison_df.loc[best_model_idx, 'AUC Score']:.4f}
   - Accuracy: {comparison_df.loc[best_model_idx, 'Accuracy']:.4f}

✅ Techniques Applied:
   • Data Preprocessing & Feature Scaling
   • Exploratory Data Analysis (EDA)
   • Class Imbalance Handling (SMOTE & Under-Sampling)
   • Multiple ML Algorithm Comparison
   • Comprehensive Model Evaluation
   • Feature Importance Analysis
   • K-Fold Cross Validation
   • GridSearchCV Hyperparameter Tuning
   • Model Persistence (Saving/Loading)

📈 Business Impact:
   • High recall ensures maximum fraud detection
   • Reduced financial losses for banks and customers
   • Improved customer trust and satisfaction
   • Automated flagging system for manual review
   • Scalable solution for real-time fraud detection

💾 Deliverables:
   • Trained and optimized ML model
   • Comprehensive visualizations ({len([f for f in os.listdir('figures') if f.endswith('.png')])} plots)
   • Saved models for deployment
   • Prediction function for real-time detection
   • Complete documentation and analysis

🎓 Academic Value:
   • Demonstrates end-to-end ML project workflow
   • Covers data science best practices
   • Addresses real-world business problem
   • Includes advanced techniques (SMOTE, Cross-validation, GridSearch)
   • Production-ready code structure

{'='*80}
""")

print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")
print("="*80)
print("""
📂 Generated Files:
   • figures/ - All visualization plots
   • saved_models/ - Trained models and scalers
   • credit_card_fraud_detection.py - Complete source code

💡 Next Steps:
   1. Review all generated visualizations in 'figures' folder
   2. Test the saved model with new data
   3. Deploy the model for real-time fraud detection
   4. Set up monitoring and model retraining pipeline

🎓 For Viva Preparation:
   • Explain why Recall is prioritized over Accuracy
   • Discuss SMOTE and class imbalance handling
   • Describe Random Forest feature importance
   • Explain ROC curve and AUC interpretation
   • Discuss real-world deployment considerations

✅ This project is ready for DSBDL final year submission!
""")

print("="*80)
print("Thank you for using Credit Card Fraud Detection System!")
print("="*80)
