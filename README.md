# 🧠 Alzheimer’s Disease Detection (Machine Learning Project)

## 📌 Overview
This project focuses on predicting Alzheimer’s disease using medical, cognitive, and lifestyle data. The goal is to identify high-risk patients early and support better healthcare decisions.

---

## 🎯 Objective
- Detect early signs of Alzheimer’s disease
- Identify key risk factors
- Build a predictive classification model

---

## 📊 Dataset Description
The dataset includes:
- Demographics (Age, Gender, Education)
- Lifestyle factors (Diet, Sleep, Physical Activity)
- Medical history (Diabetes, Hypertension)
- Cognitive scores (MMSE, ADL, Functional Assessment)
- Symptoms (Memory complaints, Behavioral problems)

Target:
- Diagnosis (0 = No Alzheimer’s, 1 = Alzheimer’s)

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing
- Removed irrelevant columns (PatientID, Doctor)
- Handled missing values
- Checked outliers

### 2️⃣ Exploratory Data Analysis (EDA)
- Distribution of age and cognitive scores
- Relationship between symptoms and diagnosis
- Correlation heatmap

### 3️⃣ Feature Engineering
- CardioRiskScore (Hypertension + Diabetes + Cardiovascular)
- CognitiveScore (MMSE + ADL + Functional Assessment)
- LifestyleScore (Activity + Diet + Sleep)

### 4️⃣ Model Building
- Logistic Regression
- Random Forest (Selected final model)

### 5️⃣ Model Evaluation
- Accuracy
- Confusion Matrix
- Classification Report
- ROC-AUC Score

---

## 🚀 Deployment
- Built using Flask
- User inputs key medical indicators
- Model predicts Alzheimer’s risk (High / Low)

---

## 🧾 Selected Features for Deployment
- MMSE
- FunctionalAssessment
- ADL
- MemoryComplaints
- BehavioralProblems
- CholesterolTriglycerides
- DietQuality

These features provide a balance of cognitive, medical, and lifestyle indicators.

---

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- Seaborn, Matplotlib
- Scikit-learn
- Flask

---

## 📌 Key Insights
- Lower MMSE strongly indicates Alzheimer’s risk
- Functional decline is a key factor
- Symptoms like memory complaints improve prediction accuracy

---

## 📈 Future Improvements
- Add deep learning models
- Integrate with hospital systems
- Build interactive dashboards

---

## 👨‍💻 Author
Prasanna Nagarale
