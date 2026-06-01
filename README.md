# AI-Classification-Model-DecodeLabs
# Data Classification Using AI — Project 2

> A beginner-friendly machine learning project built during my internship at **Decodelabs**.  
> Trains a Decision Tree classifier on the Iris dataset and achieves **100% accuracy**.

---

## Project Overview

This project demonstrates a complete supervised learning pipeline — from loading a dataset to training a classifier and evaluating its performance. It is the second project in my AI/ML internship series at Decodelabs.

| Detail | Info |
|---|---|
| Internship | Decodelabs |
| Project | #2 — Data Classification |
| Dataset | Iris (built-in via scikit-learn) |
| Algorithm | Decision Tree Classifier |
| Accuracy | 100% |
| Language | Python 3 |

---

## Goals

- Load and explore a real dataset
- Split data into training and testing sets
- Train a simple classification algorithm
- Evaluate model performance with accuracy and a classification report
- Understand which features matter most (feature importance)

---

## Project Structure

```
project2-data-classification/
├── classify.py          # Main script — run this
├── requirements.txt     # Python dependencies
└── README.md            # You are here
```

---

## Dataset

The **Iris dataset** is one of the most well-known datasets in machine learning, introduced by statistician Ronald Fisher in 1936.

- **150 samples** across **3 flower species**: Setosa, Versicolor, Virginica
- **4 features**: sepal length, sepal width, petal length, petal width (all in cm)
- **Target**: species label (0, 1, or 2)

```
Shape: (150, 5)

   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  target
0                5.1               3.5                1.4               0.2       0
1                4.9               3.0                1.4               0.2       0
2                4.7               3.2                1.3               0.2       0
```

---

## How It Works

### 1. Load Dataset
The Iris dataset is loaded directly from `sklearn.datasets` — no file download needed.

### 2. Split Data
Data is split into **80% training / 20% testing** using `train_test_split` with `random_state=42` for reproducibility.

```
Training set size : 120
Testing set size  : 30
```

### 3. Train the Model
A `DecisionTreeClassifier` from scikit-learn is fitted on the training data.

### 4. Evaluate
The model is evaluated on the test set using accuracy score and a full classification report.

```
Accuracy: 1.0000

              precision    recall  f1-score   support
           0       1.00      1.00      1.00        10
           1       1.00      1.00      1.00         9
           2       1.00      1.00      1.00        11
    accuracy                           1.00        30
```

### 5. Feature Importance
```
          feature  importance
petal length (cm)    0.906143
 petal width (cm)    0.077186
 sepal width (cm)    0.016670
sepal length (cm)    0.000000
```

> **Key Insight:** Petal length alone drives over 90% of the model's decisions. This shows how powerful the right features can be — even a simple model can achieve perfect accuracy with clean, well-separated data.

---

## 🚀 Getting Started

### Prerequisites
Make sure Python 3 is installed, then install dependencies:

```bash
pip install -r requirements.txt
```

### Run the project

```bash
python classify.py
```

---

## Tools & Libraries

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| scikit-learn | Dataset, model training, evaluation |
| pandas | Data exploration and display |
| VS Code | Development environment |

---

## Key Learnings

- How to load and explore a dataset programmatically
- The importance of splitting data before training to avoid bias
- How Decision Trees make classification decisions
- What feature importance tells us about the data
- Why 100% accuracy on the Iris dataset is expected (not overfitting)

---

## About This Internship

This project was completed as part of my AI/ML internship at **[Decodelabs](https://decodelabs.com)**.  
Decodelabs provides hands-on, project-based learning in artificial intelligence and software development.

---

## License

This project is open source and available under the [MIT License](LICENSE).
