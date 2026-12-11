# Crop Recommendation System

A machine learning-based web application that analyzes agricultural data and recommends suitable crops based on soil and environmental conditions.

## Project Overview

The Crop Recommendation System uses machine learning techniques to process agricultural data, identify patterns, and provide crop recommendations through an interactive Streamlit interface.

## Features

- Crop recommendation based on agricultural input data.
- Data preprocessing and feature scaling.
- Machine learning models including Decision Tree and Random Forest.
- K-Means clustering for identifying crop similarity groups.
- Principal Component Analysis (PCA) for dimensionality reduction and visualization.
- Model evaluation and performance analysis.
- Interactive visualizations and model explainability using SHAP.

## Technologies Used

- **Programming Language:** Python
- **Web Framework:** Streamlit
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, SHAP
- **Model Storage:** Joblib / Pickle

## Project Structure

```text
Crop-Recommendation-System/
│
├── app.py
├── train.py
├── utils.py
├── requirements.txt
│
├── data/
│   └── crop.csv
│
└── model/
    ├── model.pkl
    ├── scaler.pkl
    ├── pca.pkl
    ├── kmeans.pkl
    ├── metrics.pkl
    └── other evaluation files
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/yogitaa20/Crop-Recommendation-System.git
```

2. Navigate to the project directory:

```bash
cd Crop-Recommendation-System
```

3. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

4. Install the required dependencies:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
streamlit run app.py
```

## Purpose

This project explores the use of machine learning and data analysis in agriculture to support data-driven crop selection.

## Author

**Yogita Kauthankar**

GitHub: [yogitaa20](https://github.com/yogitaa20)
