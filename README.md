# 🚢 Titanic Survival Prediction

A complete machine learning pipeline to predict passenger survival on the Titanic dataset from Kaggle.

---

## 📌 Overview

This project builds a classification model to predict whether a passenger survived the Titanic disaster using features like age, gender, class, and family size.

---

## 📂 Dataset

The dataset is sourced from Kaggle's Titanic competition:

- `train.csv` – training data with labels  
- `test.csv` – test data for predictions  

> Note: Dataset files are not included in this repository. Please download them from Kaggle.

---

## ⚙️ Tech Stack

- numpy  
- pandas  
- matplotlib  
- seaborn  
- scikit-learn  

---

## 🔍 Project Workflow

### 1. Data Loading
- Load training and test datasets
- Preview using `.head()`

---

### 2. Exploratory Data Analysis (EDA)
- Analyze missing values  
- Understand dataset size and structure  
- Study survival trends based on:
  - Gender  
  - Passenger class  

---

### 3. Data Cleaning
Handle missing values:

**Train Dataset**
- `Age` → median  
- `Embarked` → mode  

**Test Dataset**
- `Age` → median  
- `Fare` → median  

---

### 4. Feature Engineering
Transform raw data into model-ready features:

- Encode `Sex`:
  - male → 0  
  - female → 1  

- Encode `Embarked`:
  - S → 0  
  - C → 1  
  - Q → 2  

- Create new feature:
  - `FamilySize = SibSp + Parch + 1`

---

### 5. Model Training
- Model: **Logistic Regression**
- Features used:
  - Pclass  
  - Sex  
  - Age  
  - Fare  
  - FamilySize  
  - Embarked  

- Train-validation split:
  - `test_size = 0.2`
  - `random_state = 42`

- Train model and evaluate accuracy

---

### 6. Prediction
- Generate predictions on test dataset:
```python
predictions = model.predict(test[features])
