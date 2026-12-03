
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

print("CREDIT CARD FRAUD DETECTION")
print("=" * 45)

# 1. Load dataset
data = pd.read_csv("dataset/creditcard.csv")

print("\nDataset loaded:", data.shape)
print("\nTransaction distribution:")
print(data["Class"].value_counts())

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Prepare Logistic Regression
preprocessor = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), ["Time", "Amount"])
    ],
    remainder="passthrough"
)

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# 5. Prepare Random Forest
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest_model
}

results = []

# 6. Train and evaluate both models
for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)

    model.fit(X_train, y_train)

    print(name, "training completed!")

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc
    })

    print("\nPerformance Results:")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    # 7. Save confusion matrix separately
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Genuine", "Fraud"],
        yticklabels=["Genuine", "Fraud"]
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_cm.png"
    plt.savefig(filename)
    plt.close()

    # 8. Save trained model
    model_filename = name.lower().replace(" ", "_") + "_model.pkl"
    joblib.dump(model, model_filename)

    print("Saved:", model_filename)
    print("Saved:", filename)

# 9. Compare models
comparison = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# 10. Display model comparison chart
comparison.set_index("Model")[
    ["Precision", "Recall", "F1 Score", "PR-AUC"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Algorithms")
plt.xticks(rotation=0)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()

print("\nModel comparison chart saved!")
print("\nPROJECT COMPLETED SUCCESSFULLY!")

