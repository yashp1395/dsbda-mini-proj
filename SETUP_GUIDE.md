# 🔧 Quick Setup Guide for Credit Card Fraud Detection

## ⚡ 3-Minute Setup

### Step 1: Install Python Packages (1 minute)

Open **Command Prompt** or **PowerShell** in this folder and run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib kagglehub
```

**Wait for installation to complete...**

---

### Step 2: Setup Kaggle API (2 minutes) ⚠️ IMPORTANT!

#### A. Get Kaggle API Token

1. Go to: https://www.kaggle.com
2. Sign in or create account
3. Click your profile picture (top right) → **Account**
4. Scroll down to **API** section
5. Click **"Create New API Token"**
6. File `kaggle.json` will download automatically

#### B. Place Token in Correct Location

**For Windows:**

1. Open File Explorer
2. Go to: `C:\Users\<YourUsername>\`
3. Create folder named `.kaggle` (with dot)
4. Copy `kaggle.json` into `C:\Users\<YourUsername>\.kaggle\`

**Quick Path:**
```
C:\Users\23159_YASH_24_25\.kaggle\kaggle.json
```

**Check if it's correct:**
```bash
dir C:\Users\%USERNAME%\.kaggle\kaggle.json
```

---

### Step 3: Run the Project! (5-10 minutes execution)

```bash
python credit_card_fraud_detection.py
```

**What will happen:**
1. ✅ Dataset downloads automatically (~150 MB)
2. ✅ Data analysis and visualization
3. ✅ 4 models train automatically
4. ✅ Results and plots generate
5. ✅ Best model saves for later use

**Output folders created:**
- `figures/` - 15+ visualization plots
- `saved_models/` - Trained ML models

---

## 🚨 Common Issues & Fixes

### ❌ Error: "No kaggle.json found"

**Fix:**
```bash
# Check if file exists
dir C:\Users\%USERNAME%\.kaggle\kaggle.json

# If not found, download again from Kaggle and place correctly
```

### ❌ Error: "Module not found"

**Fix:**
```bash
# Reinstall all packages
pip install --upgrade pip
pip install -r requirements.txt
```

### ❌ Error: "Permission denied"

**Fix:** Run Command Prompt as **Administrator**

---

## ✅ Verification Checklist

Before running, ensure:

- [ ] Python 3.10+ installed (`python --version`)
- [ ] All packages installed (`pip list`)
- [ ] Kaggle token in correct folder
- [ ] Internet connection active (for dataset download)
- [ ] At least 1 GB free disk space

---

## 📞 Quick Test

Test if setup is correct:

```python
python -c "import kagglehub; print('✓ Kaggle setup OK')"
```

If you see `✓ Kaggle setup OK`, you're ready to run!

---

## 🎯 What You'll Get

After execution:

1. **15+ Visualization Plots** in `figures/` folder
2. **4 Trained Models** with performance metrics
3. **Best Model Saved** in `saved_models/` folder
4. **Complete Analysis** printed in terminal
5. **Business Insights** for viva preparation

---

## 🎓 For Viva

**Key Points to Remember:**

1. **Why Recall?** - Missing fraud costs more than false alarms
2. **SMOTE** - Balances imbalanced dataset
3. **Random Forest** - Usually best performer (ensemble method)
4. **GridSearchCV** - Optimizes model parameters
5. **Real-world Impact** - Saves banks millions of dollars

---

## ⏱️ Expected Runtime

- Dataset download: 30 seconds - 2 minutes
- Model training: 3-5 minutes
- Visualization: 1-2 minutes
- **Total: 5-10 minutes**

---

## 📊 Expected Console Output

You'll see sections like:

```
================================================================================
CREDIT CARD FRAUD DETECTION SYSTEM
================================================================================

[1] Importing Required Libraries...
✓ All libraries imported successfully!

[2] DATA LOADING
================================================================================
Downloading dataset from Kaggle...
✓ Dataset downloaded successfully!
...

[5] MODEL BUILDING
================================================================================
Training multiple machine learning models...
[5.1] Training Logistic Regression...
✓ Logistic Regression trained successfully!
...

🏆 BEST MODEL: Random Forest
...

🎉 PROJECT COMPLETED SUCCESSFULLY!
```

---

## 💾 Files Generated

```
CREDIT CARD/
├── credit_card_fraud_detection.py (exists)
├── requirements.txt (exists)
├── README.md (exists)
├── SETUP_GUIDE.md (this file)
│
├── figures/ (generated)
│   ├── 1_class_distribution.png
│   ├── 2_correlation_heatmap.png
│   ├── ... (15+ files)
│   └── models/ (8 files)
│
└── saved_models/ (generated)
    ├── best_model_random_forest.pkl
    ├── scaler.pkl
    └── feature_names.pkl
```

---

## 🎉 Ready to Run?

```bash
python credit_card_fraud_detection.py
```

**Sit back and watch the magic happen! ✨**

---

**Good Luck! 🍀**
