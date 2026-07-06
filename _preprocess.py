import numpy as np
from scipy.signal import butter, filtfilt

def bandpass_filter(x: np.ndarray, fs: int = 360,
                    low: float = 0.5, high: float = 40.0,
                    order: int =  3) -> np.ndarray:
    
    """
    バンドパスフィルタ（ゼロ位相）

    Args:
        x   : 入力信号 shape=(n_samples, n_timesteps)
        fs  : サンプリングレート（Hz）
        low : 下限周波数（Hz）
        high: 上限周波数（Hz）
        order: フィルタ次数

    Returns:
        フィルタ済み信号 shape=(n_samples, n_timesteps)
    """

    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')

    return filtfilt(b, a ,x, axis=1)

def normalize_per_beat(x:np.ndarray, eps: float = 1e-8) -> np.ndarray:

    """
    ビート単位でz-score正規化

    Args:
        x  : shape=(n_samples, n_timesteps)
        eps: ゼロ除算防止

    Returns:
        正規化済み shape=(n_samples, n_timesteps)
    """

    mean = x.mean(axis = 1, keepdims=True)
    std  = x.std(axis=   1, keepdims=True)
    return (x - mean)/(std+eps)

def preprocess_pipeline(x: np.ndarray, fs: int = 360) -> np.ndarray:
    """
    前処理の全ステップを順番に適用する

    Steps:
        1. バンドパスフィルタ（0.5-40Hz）
        2. ビート単位正規化
    """

    x = bandpass_filter(x,fs=fs)
    x = normalize_per_beat(x)
    return x