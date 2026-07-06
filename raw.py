import numpy as np
import matplotlib.pyplot as plt
from common.ECGloader import *
from _preprocess import *
from _features import *
from _models import *
from _evaluate import *
from _search import grid_search_svm
from _experiment import ExperimentLogger
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from _analysis import plot_confusion_matrix, plot_roc_curve, plot_misclassified

# -------------------------------------------------------
# 可視化関数
# -------------------------------------------------------

def plot_preprocessing_effect(x_raw: np.ndarray,
                               x_processed: np.ndarray,
                               idx: int = 0,
                               fs: int = 360):
    t = np.arange(x_raw.shape[1]) / fs * 1000

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, x_raw[idx], color='steelblue', linewidth=0.8)
    axes[0].set_title(f'前処理前  (sample {idx})')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, x_processed[idx], color='tomato', linewidth=0.8)
    axes[1].set_title(f'前処理後')
    axes[1].set_ylabel('Amplitude')
    axes[1].set_xlabel('Time (ms)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_feature_distribution(x_feat: np.ndarray, y: np.ndarray):
    scaler   = StandardScaler()
    x_scaled = scaler.fit_transform(x_feat)
    pca      = PCA(n_components=2, random_state=42)
    x_2d     = pca.fit_transform(x_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, name, color in [(0, '正常', 'steelblue'), (1, '異常', 'tomato')]:
        mask = y == label
        ax.scatter(x_2d[mask, 0], x_2d[mask, 1],
                   label=name, color=color, alpha=0.4, s=15)

    ax.set_xlabel(f'PC1 (寄与率 {pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 (寄与率 {pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('PCAによる特徴量分布（正常 vs 異常）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def remove_outliers_iqr(x_feat, x_wave, y, k=3.0):
    Q1  = np.percentile(x_feat, 25, axis=0)
    Q3  = np.percentile(x_feat, 75, axis=0)
    IQR = Q3 - Q1

    lower = Q1 - k * IQR
    upper = Q3 + k * IQR
    mask  = np.all((x_feat >= lower) & (x_feat <= upper), axis=1)

    print(f"除去前: {len(x_feat)}サンプル")
    print(f"除去後: {mask.sum()}サンプル  ({(~mask).sum()}件除去)")
    print(f"除去されたラベル内訳: 正常={((~mask) & (y==0)).sum()}, "
          f"異常={((~mask) & (y==1)).sum()}")

    return x_feat[mask], x_wave[mask], y[mask]


# -------------------------------------------------------
# 設定
# -------------------------------------------------------

CONFIG = {
    "dataset_root"     : "dataset",
    "n_normal_train"   : 1000,   # 正常訓練
    "n_abnormal_train" : 1000,   # 異常訓練  1:1
    "n_normal_test"    : 500,    # 正常テスト
    "n_abnormal_test"  : 500,    # 異常テスト 1:1
    "random_state"     : 42,
}

# -------------------------------------------------------
# 1. データ読み込み・サンプリング
# -------------------------------------------------------

dataset_root = r'dataset'

x_train_raw, y_train_raw, x_test_raw, y_test_raw = load_ecg_dataset(
    dataset_root, gain=1, bias=0
)

x_train_s, y_train_s = data_extraction(
    x_train_raw, y_train_raw,
    CONFIG["n_normal_train"],
    CONFIG["n_abnormal_train"],
)
x_test_s, y_test_s = data_extraction(
    x_test_raw, y_test_raw,
    CONFIG["n_normal_test"],
    CONFIG["n_abnormal_test"],
)

print(f"train: {(y_train_s==0).sum()} 正常, {(y_train_s==1).sum()} 異常")
print(f"test : {(y_test_s==0).sum()} 正常, {(y_test_s==1).sum()} 異常")

# -------------------------------------------------------
# 2. 前処理
# -------------------------------------------------------

x_train_p = preprocess_pipeline(x_train_s)
x_test_p  = preprocess_pipeline(x_test_s)

# -------------------------------------------------------
# 3. 特徴量抽出・外れ値除去
# -------------------------------------------------------

x_train_feat = extract_all_features(x_train_p)
x_test_feat  = extract_all_features(x_test_p)

x_train_feat_clean, x_train_clean, y_train_clean = remove_outliers_iqr(
    x_train_feat, x_train_p, y_train_s
)

# testはtrainのIQRで除去する（パイプラインの一貫性）
Q1  = np.percentile(x_train_feat, 25, axis=0)
Q3  = np.percentile(x_train_feat, 75, axis=0)
IQR = Q3 - Q1
lower = Q1 - 3.0 * IQR
upper = Q3 + 3.0 * IQR
test_mask = np.all((x_test_feat >= lower) & (x_test_feat <= upper), axis=1)
x_test_feat_clean = x_test_feat[test_mask]
x_test_clean      = x_test_p[test_mask]
y_test_clean      = y_test_s[test_mask]

print(f"\n外れ値除去後:")
print(f"train: {(y_train_clean==0).sum()} 正常, {(y_train_clean==1).sum()} 異常")
print(f"test : {(y_test_clean==0).sum()} 正常, {(y_test_clean==1).sum()} 異常")

# -------------------------------------------------------
# 4. グリッドサーチ（SVM）
# -------------------------------------------------------

best = grid_search_svm(
    x_train_feat_clean, y_train_clean,
    x_test_feat_clean,  y_test_clean,
)

# -------------------------------------------------------
# 5. 全実験サマリー
# -------------------------------------------------------

logger = ExperimentLogger()
logger.summary()

# best_model と x_test_clean, y_test_clean は前ステップで作成済み
best_model = best["model"]
y_pred = best_model.predict(x_test_feat_clean)
y_prob = best_model.predict_proba(x_test_feat_clean)[:, 1]

# 混同行列
plot_confusion_matrix(y_test_clean, y_pred)

# ROC曲線・最適閾値
best_threshold = plot_roc_curve(y_test_clean, y_prob)

# 最適閾値で再判定
y_pred_opt = (y_prob >= best_threshold).astype(int)
print("\n--- 最適閾値での評価 ---")
from sklearn.metrics import classification_report
print(classification_report(y_test_clean, y_pred_opt,
                             target_names=["正常", "異常"]))

# 誤分類波形の確認
plot_misclassified(x_test_clean, y_test_clean, y_pred_opt)