# _experiment.py として新規作成

import json
import os
from datetime import datetime
import numpy as np

class ExperimentLogger:
    """
    実験条件と結果をJSONで記録するシンプルなロガー
    """

    def __init__(self, log_dir: str = "experiments"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def log(self, model_name: str, params: dict, metrics: dict):
        """
        1回の実験を記録する

        Args:
            model_name: モデル名
            params    : ハイパーパラメータ
            metrics   : 評価指標
        """
        record = {
            "timestamp" : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model"     : model_name,
            "params"    : params,
            "metrics"   : metrics,
        }

        # ファイル名にタイムスタンプを入れて上書きを防ぐ
        filename = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.log_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

        print(f"実験を記録しました: {filepath}")
        return filepath

    def load_all(self) -> list:
        """
        全実験結果を読み込んで比較できる形で返す
        """
        records = []
        for fname in sorted(os.listdir(self.log_dir)):
            if fname.endswith(".json"):
                with open(os.path.join(self.log_dir, fname)) as f:
                    records.append(json.load(f))
        return records

    def summary(self):
        """
        全実験をF1スコア順に表示する
        """
        records = self.load_all()
        if not records:
            print("記録された実験がありません")
            return

        # F1スコアで降順ソート
        records.sort(key=lambda r: r["metrics"].get("f1", 0), reverse=True)

        print(f"\n{'Rank':<6}{'Model':<22}{'C':>8}{'gamma':>10}"
              f"{'F1':>8}{'Recall':>8}{'AUC':>8}  Timestamp")
        print("-" * 80)

        for i, r in enumerate(records):
            p = r["params"]
            m = r["metrics"]
            print(f"{i+1:<6}{r['model']:<22}"
                  f"{str(p.get('C',''))  :>8}"
                  f"{str(p.get('gamma','')):>10}"
                  f"{m.get('f1',0):>8.4f}"
                  f"{m.get('recall',0):>8.4f}"
                  f"{m.get('auc_roc',0):>8.4f}"
                  f"  {r['timestamp']}")