# Evaluation Script

import os
import sys

sys.path.append(os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)
from tensorflow.keras.models import load_model

from preprocessing import load_and_preprocess


def evaluate_mlp():
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess()

    # Load saved model
    model_path = 'models/best_model.h5'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} not found. Run src/train.py first.")

    model = load_model(model_path)

    y_test_probs = model.predict(X_test)
    y_test_pred = (y_test_probs >= 0.5).astype(int)

    print("=== MLP: Test Classification Report ===")
    print(classification_report(y_test, y_test_pred, target_names=['normal', 'attack']))

    auc = roc_auc_score(y_test, y_test_probs)
    print("MLP Test AUC-ROC:", auc)

    # Testing wether or not results have coresponding directories
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)

    # Save metrics
    with open('results/metrics/mlp_metrics.txt', 'w') as f:
        f.write("MLP Test AUC-ROC: {:.4f}\n".format(auc))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)

    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap='Blues')
    plt.title('MLP Confusion Matrix (Test)')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.colorbar()
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha='center', va='center', color='black')
    plt.tight_layout()
    plt.savefig('results/figures/mlp_confusion_matrix.png')
    plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_test_probs)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"MLP (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label="Random guess")
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('MLP ROC Curve (Test)')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/figures/mlp_roc_curve.png')
    plt.close()


def main():
    evaluate_mlp()


if __name__ == "__main__":
    main()
