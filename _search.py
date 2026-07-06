# _search.py として新規作成

import numpy as np
from itertools import product
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from _evaluate import evaluate_model
from _experiment import ExperimentLogger
# _search.py の grid_search_svm を修正

from sklearn.model_selection import cross_val_score, StratifiedKFold

def grid_search_svm(x_train, y_train, x_test, y_test,
                    param_grid: dict = None) -> dict:

    if param_grid is None:
        param_grid = {
            "C"    : [0.1, 1.0, 10.0],
            "gamma": ["scale", "auto"],
        }

    logger  = ExperimentLogger()
    results = []
    keys    = list(param_grid.keys())
    values  = list(param_grid.values())

    # StratifiedKFold: クラス比率を保ったまま分割
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for combo in product(*values):
        params = dict(zip(keys, combo))

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(kernel="rbf",
                           class_weight="balanced",
                           probability=True,
                           random_state=42,
                           **params)),
        ])

        # ← testではなくtrainのCV評価でパラメータを選ぶ
        cv_scores = cross_val_score(
            model, x_train, y_train,
            cv=cv, scoring="f1"
        )
        cv_f1 = cv_scores.mean()

        print(f"C={params['C']}, gamma={params['gamma']} "
              f"→ CV F1={cv_f1:.4f} ± {cv_scores.std():.4f}")

        results.append({
            "params" : params,
            "cv_f1"  : cv_f1,
            "cv_std" : cv_scores.std(),
        })

    # CV F1最大のパラメータで最終モデルを学習
    best = max(results, key=lambda r: r["cv_f1"])
    print(f"\n最良パラメータ: {best['params']}")
    print(f"CV F1: {best['cv_f1']:.4f} ± {best['cv_std']:.4f}")

    # 最良パラメータでtrain全体を再学習 → testで最終評価（1回だけ）
    best_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    SVC(kernel="rbf",
                       class_weight="balanced",
                       probability=True,
                       random_state=42,
                       **best["params"])),
    ])
    best_model.fit(x_train, y_train)
    metrics = evaluate_model(best_model, x_test, y_test)

    print(f"\n--- 最終評価（test・1回のみ）---")
    print(f"F1={metrics['f1']:.4f}, Recall={metrics['recall']:.4f}, "
          f"AUC={metrics['auc_roc']:.4f}")

    logger.log("SVM_RBF", best["params"], metrics)
    return {"params": best["params"], "metrics": metrics, "model": best_model}