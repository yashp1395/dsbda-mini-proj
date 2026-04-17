# 🔒 Credit Card Fraud Detection System

**Final Year DSBDL Project - Machine Learning Based Fraud Detection**

---

## 📋 Project Overview

This project implements a comprehensive **Credit Card Fraud Detection System** using Machine Learning algorithms. It analyzes transaction patterns to identify potentially fraudulent transactions, helping financial institutions minimize losses and protect customers.

### 🎯 Key Features

- ✅ **Multiple ML Models**: Logistic Regression, Decision Tree, Random Forest, KNN
- ✅ **Class Imbalance Handling**: SMOTE and Random Under-Sampling
- ✅ **Comprehensive EDA**: 10+ visualization plots
- ✅ **Model Optimization**: GridSearchCV and K-Fold Cross-Validation
- ✅ **Feature Importance Analysis**: Identify key fraud indicators
- ✅ **Model Persistence**: Save and load trained models
- ✅ **Real-time Prediction**: Function to predict new transactions
- ✅ **Business Insights**: Detailed explanation of metrics importance

---

## 📊 Dataset

**Source**: Kaggle - [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **Total Transactions**: 284,807
- **Fraudulent**: 492 (0.172%)
- **Genuine**: 284,315 (99.828%)
- **Features**: 30 (28 PCA-transformed + Time + Amount)
- **Target**: Class (0 = Genuine, 1 = Fraud)

### Dataset Features

- **Time**: Seconds elapsed between transactions
- **V1-V28**: PCA-transformed features (confidential)
- **Amount**: Transaction amount
- **Class**: Target variable (0 or 1)

---

## 🚀 Installation & Setup

### Prerequisites

- **Operating System**: Windows 11 (also compatible with Windows 10, Linux, macOS)
- **Python**: 3.10 or higher
- **IDE**: VS Code (recommended) or any Python IDE
- **Kaggle Account**: Required for dataset download

### Step 1: Install Python

Download and install Python 3.10+ from [python.org](https://www.python.org/downloads/)

Verify installation:
```bash
python --version
```

### Step 2: Install Required Libraries

Open terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib kagglehub
```

### Step 3: Configure Kaggle API (Important!)

1. **Create Kaggle Account**: Sign up at [kaggle.com](https://www.kaggle.com)

2. **Get API Token**:
   - Go to Kaggle → Account → Settings
   - Scroll to "API" section
   - Click "Create New Token"
   - Download `kaggle.json`

3. **Place Token** (Windows):
   ```
   C:\Users\<YourUsername>\.kaggle\kaggle.json
   ```

   Or (Linux/Mac):
   ```
   ~/.kaggle/kaggle.json
   ```

4. **Set Permissions** (Linux/Mac only):
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

---

## ▶️ How to Run

### Option 1: Run Complete Script (Recommended)

```bash
python credit_card_fraud_detection.py
```

This will:
1. Download the dataset automatically
2. Perform complete EDA
3. Train all 4 ML models
4. Generate 15+ visualization plots
5. Save the best model
6. Display comprehensive results

**Expected Runtime**: 5-10 minutes (depending on system)

### Option 2: Run in Interactive Mode

```bash
python -i credit_card_fraud_detection.py
```

After execution, you can interact with the model:

```python
# Make predictions on custom data
sample_transaction = X_test.iloc[0:1]
result, confidence = predict_transaction(sample_transaction.values)
```

---

## 📂 Project Structure

```
CREDIT CARD/
│
├── credit_card_fraud_detection.py    # Main Python script (complete project)
├── requirements.txt                   # Required Python libraries
├── README.md                          # This file
│
├── figures/                           # Generated visualization plots
│   ├── 1_class_distribution.png
│   ├── 2_correlation_heatmap.png
│   ├── 3_amount_distribution.png
│   ├── 4_fraud_vs_amount.png
│   ├── 5_time_analysis.png
│   ├── 6_class_balancing.png
│   ├── 7_feature_importance.png
│   ├── 8_model_comparison.png
│   ├── 8_all_metrics_comparison.png
│   ├── 9_cross_validation.png
│   └── models/
│       ├── Logistic_Regression_confusion_matrix.png
│       ├── Logistic_Regression_roc_curve.png
│       ├── Decision_Tree_confusion_matrix.png
│       ├── Decision_Tree_roc_curve.png
│       ├── Random_Forest_confusion_matrix.png
│       ├── Random_Forest_roc_curve.png
│       ├── KNN_confusion_matrix.png
│       └── KNN_roc_curve.png
│
└── saved_models/                      # Trained models
    ├── best_model_random_forest.pkl   # Best performing model
    ├── tuned_best_model_random_forest.pkl  # Hyperparameter tuned model
    ├── scaler.pkl                     # StandardScaler for new data
    └── feature_names.pkl              # List of feature names
```

---

## 🎯 Project Components

### 1. Data Loading ✅
- Downloads dataset using `kagglehub`
- Loads `creditcard.csv`
- Displays dataset info, shape, and statistics
- Checks for null values
- Shows fraud vs genuine distribution

### 2. Exploratory Data Analysis (EDA) ✅
- **Count Plot**: Fraud vs Genuine distribution
- **Correlation Heatmap**: Feature relationships
- **Amount Distribution**: Transaction amount analysis
- **Fraud vs Amount**: Comparison plots
- **Time Analysis**: Fraud patterns over time

### 3. Data Preprocessing ✅
- **Feature Scaling**: StandardScaler for Amount and Time
- **Class Imbalance Handling**:
  - Random Under-Sampling
  - SMOTE (Synthetic Minority Over-sampling)
- **Train-Test Split**: 80-20 split with stratification

### 4. Model Building ✅
Trains 4 machine learning models:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

### 5. Model Evaluation ✅
For each model:
- Accuracy, Precision, Recall, F1 Score
- Confusion Matrix (heatmap)
- ROC Curve and AUC Score
- Classification Report

### 6. Feature Importance ✅
- Random Forest feature importance
- Top 10 important features visualization

### 7. Model Comparison ✅
- Comprehensive comparison table
- Best model selection based on **RECALL**
- Visual comparison of all metrics

### 8. Prediction Function ✅
```python
predict_transaction(input_data)
```
- Scales input data
- Predicts using best model
- Returns "Fraudulent" or "Genuine"

### 9. Model Saving ✅
- Saves best model using `joblib`
- Saves scaler and feature names
- Loads and verifies saved model

### 10. Bonus Features ✅
- **K-Fold Cross Validation**: 5-fold CV
- **GridSearchCV**: Hyperparameter tuning
- Displays best parameters

### 11. Business Insights ✅
Explains why **RECALL > ACCURACY** in fraud detection:
- Cost of False Negatives (missed fraud)
- Cost of False Positives (false alarms)
- Business priority and real-world impact

### 12. Final Conclusion ✅
- Project summary
- Best model details
- Business impact
- Deliverables

---

## 📊 Expected Results

### Model Performance (Typical)

| Model | Accuracy | Precision | Recall | F1 Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| Logistic Regression | 0.97+ | 0.96+ | 0.98+ | 0.97+ | 0.99+ |
| Decision Tree | 0.95+ | 0.93+ | 0.97+ | 0.95+ | 0.95+ |
| **Random Forest** | **0.98+** | **0.97+** | **0.99+** | **0.98+** | **0.99+** |
| KNN | 0.96+ | 0.95+ | 0.97+ | 0.96+ | 0.98+ |

**Note**: Results may vary based on random state and data split.

---

## 🎓 Viva Questions & Answers

### Q1: Why is Recall more important than Accuracy in fraud detection?

**Answer**: In fraud detection:
- **Missing fraud (False Negative)** = Direct financial loss ($100-$10,000+)
- **False alarm (False Positive)** = Minor inconvenience ($1-$5)
- Cost of missing fraud >> Cost of false alarm
- High recall ensures we catch maximum frauds
- Accuracy is misleading in imbalanced datasets (99.8% genuine)

### Q2: What is SMOTE and why did you use it?

**Answer**: SMOTE (Synthetic Minority Over-sampling Technique):
- Creates synthetic samples for minority class (fraud)
- Balances the dataset without losing information
- Better than random over-sampling (duplicates)
- Helps models learn fraud patterns effectively
- Addresses class imbalance (0.172% fraud)

### Q3: Why Random Forest over other models?

**Answer**: Random Forest advantages:
- Highest recall (catches most frauds)
- Handles non-linear relationships
- Robust to outliers
- Provides feature importance
- Reduces overfitting through ensemble
- Good with imbalanced data

### Q4: What is ROC curve and AUC?

**Answer**:
- **ROC Curve**: Plots True Positive Rate vs False Positive Rate
- **AUC (Area Under Curve)**: Model's ability to distinguish classes
- AUC = 1.0: Perfect classifier
- AUC = 0.5: Random classifier
- Higher AUC = Better model performance

### Q5: How would you deploy this model?

**Answer**:
1. Save model using joblib/pickle
2. Create REST API (Flask/FastAPI)
3. Real-time prediction endpoint
4. Transaction validation before approval
5. Manual review for flagged transactions
6. Continuous monitoring and retraining
7. A/B testing for model updates

---

## 🐛 Troubleshooting

### Issue: Kaggle API Error

**Solution**:
```bash
pip install --upgrade kagglehub
# Re-download kaggle.json from Kaggle website
# Place in correct directory
```

### Issue: Import Errors

**Solution**:
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

### Issue: Memory Error

**Solution**:
- Close other applications
- Use smaller subset of data
- Reduce n_estimators in Random Forest
- Use 32-bit precision instead of 64-bit

### Issue: Slow Execution

**Solution**:
- Reduce GridSearchCV parameter grid
- Use fewer cross-validation folds
- Set `n_jobs=-1` for parallel processing
- Comment out visualization code if needed

---

## 📈 Future Enhancements

- [ ] Deep Learning models (Neural Networks)
- [ ] Real-time streaming fraud detection
- [ ] Time-series analysis
- [ ] Anomaly detection algorithms
- [ ] Web dashboard for visualization
- [ ] API deployment on cloud (AWS/Azure)
- [ ] Model explainability (SHAP, LIME)
- [ ] Ensemble of multiple models

---

## 📚 References

1. **Dataset**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. **SMOTE**: Chawla et al., 2002 - "SMOTE: Synthetic Minority Over-sampling Technique"
3. **Random Forest**: Breiman, 2001 - "Random Forests"
4. **Scikit-learn**: [Documentation](https://scikit-learn.org/)
5. **Imbalanced-learn**: [Documentation](https://imbalanced-learn.org/)

---

## 👨‍🎓 Academic Information

**Project Type**: Final Year DSBDL (Data Science and Big Data Analytics)  
**Difficulty**: Advanced  
**Estimated Time**: Project demonstrates complete ML workflow  
**Skills Demonstrated**:
- Data Analysis
- Machine Learning
- Feature Engineering
- Model Evaluation
- Business Understanding
- Python Programming

---

## 📝 License

This project is created for educational purposes as part of DSBDL final year submission.

---

## 👤 Author

**DSBDL Final Year Student**  
**Date**: March 2026

---

## 📧 Contact

For questions or improvements, please contact your project guide or instructor.

---

## ⭐ Acknowledgments

- Thanks to Kaggle for providing the dataset
- Thanks to Machine Learning Research (ULB) for publishing the data
- Thanks to scikit-learn and imbalanced-learn communities

---

**🎉 Good luck with your presentation and viva! 🎉**

---

## 🚀 Quick Start Commands

```bash
# 1. Clone/Download project
cd "C:\Users\23159_YASH_24_25\Desktop\CREDIT CARD"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the project
python credit_card_fraud_detection.py

# 4. View results
# Check 'figures' folder for visualizations
# Check 'saved_models' folder for trained models
```

---

**✅ This project is complete and ready for submission!**
