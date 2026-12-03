# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project uses Machine Learning to identify fraudulent credit card transactions. It uses Logistic Regression to classify transactions as genuine or fraudulent.

## Objectives
- Detect fraudulent credit card transactions.
- Analyse transaction patterns.
- Train a Machine Learning classification model.
- Evaluate model performance using different metrics.

## Dataset
- Source: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Total transactions: 284,807
- Genuine transactions: 284,315
- Fraudulent transactions: 492
- Total features: 30

**Note:** Download `creditcard.csv` from Kaggle and place it inside a folder named `dataset` before running the project.

## Technologies Used
- Python 3.13
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Algorithm
**Logistic Regression**

The model uses class weighting to help handle the imbalance between genuine and fraudulent transactions.

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.55% |
| Precision | 6.10% |
| Recall | 91.84% |
| F1-score | 11.44% |
| PR-AUC | 0.7159 |

The model identifies most fraudulent transactions, but its precision indicates that many genuine transactions are also incorrectly flagged. Further improvements are planned.

## Confusion Matrix

![Credit Card Fraud Detection Confusion Matrix](confusion_matrix.png)

## How to Run the Project

1. Clone this repository.
2. Download the dataset from Kaggle.
3. Place `creditcard.csv` inside the `dataset` folder.
4. Install dependencies:

```bash
py -m pip install -r requirements.txt
```

5. Run the project:

```bash
py model.py
```

## Project Structure

```text
credit-card-fraud-detection/
│
├── dataset/
│   └── creditcard.csv
│
├── model.py
├── requirements.txt
├── confusion_matrix.png
├── .gitignore
└── README.md
```

## Future Improvements
- Random Forest classification.
- SMOTE-based sampling experiments.
- Prediction threshold optimization.
- Interactive fraud detection dashboard.
- Improved precision and F1-score.

## Author
Mythri Reddy

**Project:** Credit Card Fraud Detection Using Machine Learning