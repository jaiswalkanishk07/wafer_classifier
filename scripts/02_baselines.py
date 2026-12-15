import sys
sys.path.append(".")

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from wafer_utils import CLASS_NAMES

data = np.load("data/processed/wafer_data.npz")
x_train = data["x_train"]
y_train = data["y_train"]
x_val = data["x_val"]
y_val = data["y_val"]

NONE_ID = CLASS_NAMES.index("none")
DEFECT_IDS = list(range(8))


def make_features(x):
    # x has shape (n, 64, 64), values 0 (no die), 1 (good), 2 (failed)
    fail = (x == 2).astype(np.float32)
    die = (x > 0).astype(np.float32)
    rows, cols = np.mgrid[0:64, 0:64]
    radius = np.sqrt((rows - 31.5) ** 2 + (cols - 31.5) ** 2) / 32.0

    features = []

    # overall fraction of failed dies
    features.append(fail.sum(axis=(1, 2)) / (die.sum(axis=(1, 2)) + 0.000001))

    # fraction of failed dies in 5 rings from center to edge
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 5.0]
    for i in range(5):
        ring = ((radius >= edges[i]) & (radius < edges[i + 1])).astype(np.float32)
        failed_in_ring = (fail * ring).sum(axis=(1, 2))
        dies_in_ring = (die * ring).sum(axis=(1, 2)) + 0.000001
        features.append(failed_in_ring / dies_in_ring)

    # fraction of failed dies in left, right, top, bottom halves
    halves = [cols < 32, cols >= 32, rows < 32, rows >= 32]
    for half in halves:
        half = half.astype(np.float32)
        failed_in_half = (fail * half).sum(axis=(1, 2))
        dies_in_half = (die * half).sum(axis=(1, 2)) + 0.000001
        features.append(failed_in_half / dies_in_half)

    return np.stack(features, axis=1)


def show_scores(name, y_true, y_pred):
    print("-----", name, "-----")
    print("Accuracy:", (y_true == y_pred).mean())
    print("Macro-F1 (all 9 classes):",
          f1_score(y_true, y_pred, average="macro", zero_division=0))
    print("Macro-F1 (8 defect classes only):",
          f1_score(y_true, y_pred, labels=DEFECT_IDS, average="macro", zero_division=0))


# Baseline 1: always predict "none"
pred_majority = np.full(len(y_val), NONE_ID)
show_scores("Always predict none (validation)", y_val, pred_majority)

# Baseline 2: hand-made features + random forest
f_train = make_features(x_train)
f_val = make_features(x_val)
print("Feature shape:", f_train.shape)

forest = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=42, n_jobs=-1)
forest.fit(f_train, y_train)
pred_forest = forest.predict(f_val)
show_scores("Random forest on hand-made features (validation)", y_val, pred_forest)

print(classification_report(y_val, pred_forest, target_names=CLASS_NAMES,
                            digits=3, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(y_val, pred_forest))
