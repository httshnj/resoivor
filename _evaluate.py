# _evaluate.py として新規作成

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score,
                              confusion_matrix, roc_auc_score)

def evaluate_model(model, x_test, y_test) -> dict:
    """
    モデルの評価指標をまとめて計算する

    Returns:
        dict: 各指標の値
    """
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]  # 異常クラスの確率

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy"   : accuracy_score(y_test, y_pred),
        "precision"  : precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall"     : recall_score(y_test, y_pred, pos_label=1),
        "f1"         : f1_score(y_test, y_pred, pos_label=1),
        "specificity": tn / (tn + fp),
        "auc_roc"    : roc_auc_score(y_test, y_prob),
    }

def print_results(results: dict):
    """
    全モデルの結果を比較表として表示する
    """
    metrics = ["accuracy", "precision", "recall", "f1", "specificity", "auc_roc"]

    # ヘッダ
    header = f"{'Model':<22}" + "".join(f"{m:>13}" for m in metrics)
    print(header)
    print("-" * len(header))

    for model_name, scores in results.items():
        row = f"{model_name:<22}" + "".join(f"{scores[m]:>13.4f}" for m in metrics)
        print(row)