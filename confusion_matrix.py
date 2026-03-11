#!/usr/bin/env python3
"""Confusion matrix — classification metrics from predictions."""
import sys
def confusion_matrix(y_true, y_pred, labels=None):
    if not labels: labels = sorted(set(y_true) | set(y_pred))
    n = len(labels); idx = {l: i for i, l in enumerate(labels)}
    cm = [[0]*n for _ in range(n)]
    for t, p in zip(y_true, y_pred): cm[idx[t]][idx[p]] += 1
    return cm, labels
def metrics(cm, labels):
    n = len(labels)
    for i, l in enumerate(labels):
        tp = cm[i][i]; fp = sum(cm[j][i] for j in range(n)) - tp
        fn = sum(cm[i]) - tp; tn = sum(sum(r) for r in cm) - tp - fp - fn
        prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
        print(f"  {l}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (TP={tp} FP={fp} FN={fn})")
    acc = sum(cm[i][i] for i in range(n)) / sum(sum(r) for r in cm)
    print(f"  Accuracy: {acc:.3f}")
if __name__ == "__main__":
    y_true = [0,0,0,1,1,1,2,2,2,0,1,2]
    y_pred = [0,0,1,1,1,0,2,2,1,0,1,2]
    cm, labels = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(f"{'':>5s} " + " ".join(f"{l:>4}" for l in labels))
    for i, l in enumerate(labels):
        print(f"{l:>5} " + " ".join(f"{cm[i][j]:>4}" for j in range(len(labels))))
    print("\nMetrics:")
    metrics(cm, labels)
