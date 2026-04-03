# 📊 DeepCSAT – Customer Satisfaction Prediction App

DeepCSAT is an **End-to-End Machine Learning Project** that predicts **Customer Satisfaction Score (CSAT)** for ecommerce customer support interactions.

The project uses a **Random Forest Machine Learning Model** trained on customer service data and deployed using a **Streamlit Web Application** for real-time predictions.

---

# 🚀 Project Overview

Customer Satisfaction (CSAT) is a key metric used by ecommerce companies to measure service quality.
This project predicts the CSAT score based on customer interaction features such as product information, handling time, and interaction category.

This project demonstrates a **complete machine learning workflow**, including:

* Data Cleaning & Preprocessing
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Model Training (Random Forest)
* Model Serialization
* Prediction Pipeline
* Web Application Deployment using Streamlit

---

# 🧠 Machine Learning Model

**Model Used**

Random Forest Classifier

**Why Random Forest?**

* Works well with tabular datasets
* Handles both categorical and numerical features
* Reduces overfitting using ensemble learning
* Provides strong prediction performance

---

# 📂 Project Structure

```
Ecommerce_Customer/
│
├── data/
│   └── raw/
│       └── eCommerce_raw_data.csv
│
├── models/
│   ├── random_forest_model.pkl
│   └── scaler.pkl
│
├── DeepCSAT_EDA_Model.ipynb
├── model_pipeline.py
├── app.py
├── requirements.txt
├── README.md
└── report.pdf
```

---

# ⚙️ Installation

Clone the repository:

```
git clone https://github.com/yourusername/deepcsat-project.git
cd deepcsat-project
```

Install required libraries:

```
pip install -r requirements.txt
```

---

## 🚀 How to Run the Project

### Step 1 — Install Requirements

```
py -m pip install -r requirements.txt
```

---
### Step 2 — Train and Export Model

```
jupyter nbconvert --to notebook --execute DeepCSAT_EDA_Model.ipynb --inplace
```

---
### Step 3 — Run ML Pipeline

```
py model_pipeline.py
```

---

### Step 4 — Launch Streamlit App

```
py -m streamlit run streamlit_app.py
```

---

# 🖥️ Application Interface

The web application allows users to:

1. Enter customer interaction details
2. Predict the CSAT score
3. View customer satisfaction insights instantly

Example Output:

```
Predicted CSAT Score: 5
Customer is likely Satisfied 🙂
```

---

# 📊 Dataset Features

Some important features used in the model include:

* Channel Name
* Category
* Sub-Category
* Customer City
* Product Category
* Item Price
* Connected Handling Time
* Agent Shift
* Tenure Bucket

These features were encoded and scaled before training the model.

---

# 🔍 Model Pipeline

The prediction pipeline performs the following steps:

1. Load trained machine learning model
2. Load scaler used during training
3. Preprocess input features
4. Apply feature scaling
5. Predict CSAT score

---

# 📈 Future Improvements

Possible future enhancements:

* Feature importance visualization
* CSAT probability prediction
* Interactive analytics dashboard
* Model monitoring and retraining
* Cloud deployment

---

# 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit
* Jupyter Notebook
* Matplotlib
* Seaborn

---

# 👨‍💻 Author

**Srujay Kokkula**

Machine Learning & Data Analytics Enthusiast

---

# ⭐ Project Goal

The goal of this project is to demonstrate a **complete machine learning lifecycle**, from raw data processing to deployment as a web application.