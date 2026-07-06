# _analysis.py として新規作成

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """
    混同行列を可視化する
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"見逃し（FN）: 異常を正常と判定 → {fn}件")
    print(f"誤報  （FP）: 正常を異常と判定 → {fp}件")

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["正常", "異常"]
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("混同行列")
    plt.tight_layout()
    plt.show()

def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray):
    """
    ROC曲線とAUCを可視化する

    Args:
        y_prob: 異常クラスの予測確率 shape=(n_samples,)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc_score = auc(fpr, tpr)

    # Youden指数で最適閾値を求める
    youden_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[youden_idx]
    best_fpr = fpr[youden_idx]
    best_tpr = tpr[youden_idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='tomato', linewidth=2,
            label=f'ROC曲線 (AUC={auc_score:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', label='ランダム')

    # 最適閾値の点
    ax.scatter(best_fpr, best_tpr, color='navy', zorder=5,
               label=f'最適閾値={best_threshold:.3f}\n'
                     f'(FPR={best_fpr:.3f}, TPR={best_tpr:.3f})')

    ax.set_xlabel('False Positive Rate（1 - 特異度）')
    ax.set_ylabel('True Positive Rate（感度）')
    ax.set_title('ROC曲線')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"Youden指数による最適閾値: {best_threshold:.4f}")
    print(f"その時の Recall={best_tpr:.4f}, FPR={best_fpr:.4f}")
    return best_threshold

def plot_misclassified(x_wave: np.ndarray,
                       y_true: np.ndarray,
                       y_pred: np.ndarray,
                       fs: int = 360,
                       n_show: int = 6):
    """
    誤分類サンプルの波形を可視化する

    FN: 異常を正常と判定（見逃し）← 医療的に最も危険
    FP: 正常を異常と判定（誤報）
    """
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]  # 見逃し
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]  # 誤報

    print(f"FN（見逃し）: {len(fn_idx)}件")
    print(f"FP（誤報）  : {len(fp_idx)}件")

    t = np.arange(x_wave.shape[1]) / fs * 1000

    for title, indices, color in [
        ("FN：異常を見逃したサンプル", fn_idx, "tomato"),
        ("FP：正常を誤報したサンプル", fp_idx, "steelblue"),
    ]:
        show = indices[:n_show]
        if len(show) == 0:
            continue

        fig, axes = plt.subplots(2, 3, figsize=(14, 6))
        axes = axes.flatten()
        fig.suptitle(title, fontsize=13)

        for i, idx in enumerate(show):
            axes[i].plot(t, x_wave[idx], color=color, linewidth=0.8)
            axes[i].set_title(f"sample {idx}")
            axes[i].set_xlabel("Time (ms)")
            axes[i].grid(True, alpha=0.3)

        # 余ったaxesを非表示
        for j in range(len(show), len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.show()