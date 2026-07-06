# _models.py として新規作成

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def build_models() -> dict:
    """
    比較するモデルを辞書で返す
    Pipelineでスケーリングとモデルを一体化する

    Returns:
        models: {"モデル名": Pipeline}
    """
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(
                           max_iter=1000,
                           class_weight="balanced",  # クラス不均衡対処
                           random_state=42)),
        ]),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(
                           kernel="rbf",
                           class_weight="balanced",
                           probability=True,         # AUC計算に必要
                           random_state=42)),
        ]),

        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                           n_estimators=100,
                           class_weight="balanced",
                           random_state=42,
                           n_jobs=-1)),              # 全コアを使う
        ]),
    }
    return models