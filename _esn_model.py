import numpy as np
import reservoirpy as rpy
from reservoirpy.nodes import Reservoir, Ridge

rpy.set_seed(42)

def to_reservoir_input(x: np.ndarray) -> list:
    """
    (n_samples, timesteps) → [(timesteps, 1), ...] に変換

    ReservoirPyはサンプルをリストで受け取る
    """
    return [x[i].reshape(-1, 1) for i in range(len(x))]


def build_esn(units: int = 100,
              sr: float=0.9,
              lr: float=0.3,
              input_scaling: float =0.1,
              ridge: float=1e-5) -> rpy.Model:
    
    """
    Echo State Networkを構築する

    Args:
        units        : リザバーのユニット数
        sr           : スペクトル半径（0〜1未満）
        lr           : リーク率（0〜1）
        input_scaling: 入力重みのスケール
        ridge        : Readoutの正則化係数

    Returns:
        ESNモデル
    """

    reservoir = Reservoir(
        units=units,
        sr=sr,
        lr=lr,
        input_scaling=input_scaling,
    )
    readout = Ridge(
        output_dim=1,
        ridge=ridge,
    )
    return reservoir >> readout

def train_esn(model, x_train: list, y_train: np.ndarray):
    
    n_timesteps = x_train[0].shape[0]  # 720

    # 全タイムステップに同じラベルを繰り返す
    y_list = [
        np.full((n_timesteps, 1), y)   # shape: (720, 1)
        for y in y_train
    ]

    model.fit(x_train, y_list, warmup=10)
    return model


def predict_esn(model, x_test: list) -> np.ndarray:
    """
    ESNで予測する

    Returns:
        y_prob: (n_samples,)  異常スコア（0〜1）
    """
    predictions = model.run(x_test)
    # 各サンプルの最終タイムステップの出力を取得
    y_prob = np.array([pred[-1,0] for pred in predictions])
    # 0〜1にクリップ
    y_prob = np.clip(y_prob, 0, 1)
    return y_prob

