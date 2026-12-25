import numpy as np


def _confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    for t, p in zip(y_true.astype(np.int64), y_pred.astype(np.int64)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_metrics(y_true, y_pred, num_classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    num_classes = int(num_classes)
    cm = _confusion_matrix(y_true, y_pred, num_classes)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    oa = float(correct / total) if total > 0 else 0.0

    row_sum = cm.sum(axis=1).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    diag = np.diag(cm).astype(np.float64)

    class_accuracy = np.divide(diag, row_sum, out=np.zeros_like(diag), where=row_sum > 0)
    precision = np.divide(diag, col_sum, out=np.zeros_like(diag), where=col_sum > 0)
    recall = class_accuracy.copy()
    f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(diag), where=(precision + recall) > 0)

    aa = float(class_accuracy.mean()) if num_classes > 0 else 0.0
    macro_f1 = float(f1.mean()) if num_classes > 0 else 0.0

    if total > 0:
        pe = float((row_sum * col_sum).sum() / (total * total))
        kappa = float((oa - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else 0.0
    else:
        kappa = 0.0

    per_class = []
    for i in range(num_classes):
        per_class.append({
            'class_index': int(i),
            'accuracy': float(class_accuracy[i]),
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(row_sum[i]),
            'predicted': int(col_sum[i]),
        })

    return {
        'oa': oa,
        'aa': aa,
        'macro_f1': macro_f1,
        'kappa': kappa,
        'class_accuracy': [float(x) for x in class_accuracy],
        'per_class': per_class,
        'cm': cm,
    }
