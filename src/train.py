# Training Script

import os
import sys

sys.path.append(os.path.dirname(__file__))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from preprocessing import load_and_preprocess
from model import build_mlp


def train_baseline(X_train, y_train, X_val, y_val, X_test, y_test):
    baseline_clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    baseline_clf.fit(X_train, y_train)

    # Validation metrics
    y_val_pred = baseline_clf.predict(X_val)
    y_val_prob = baseline_clf.predict_proba(X_val)[:, 1]
    print("=== Baseline Logistic Regression: Validation ===")
    print(classification_report(y_val, y_val_pred, target_names=['normal', 'attack']))
    print("Validation AUC-ROC:", roc_auc_score(y_val, y_val_prob))

    # Test metrics
    y_test_pred = baseline_clf.predict(X_test)
    y_test_prob = baseline_clf.predict_proba(X_test)[:, 1]
    print("\n=== Baseline Logistic Regression: Test ===")
    print(classification_report(y_test, y_test_pred, target_names=['normal', 'attack']))
    print("Test AUC-ROC:", roc_auc_score(y_test, y_test_prob))
    print("\nConfusion matrix (baseline, test):")
    print(confusion_matrix(y_test, y_test_pred))

    return baseline_clf, y_test_prob


def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, epochs=20, batch_size=256):
    input_dim = X_train.shape[1]
    model = build_mlp(input_dim)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nMLP Test loss: {test_loss:.4f}")
    print(f"MLP Test accuracy: {test_acc:.4f}")

    # Save model
    os.makedirs('models', exist_ok=True)
    model.save('models/best_model.h5')
    print("Saved MLP model to models/best_model.h5")

    return model, history


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess()

    print("Training baseline model...")
    baseline_clf, y_test_prob_baseline = train_baseline(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    print("\nTraining MLP model...")
    model, history = train_mlp(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

if __name__ == "__main__":
    main()
