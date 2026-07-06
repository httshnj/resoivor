import numpy as np
from scipy.stats import skew, kurtosis

def extract_time_features(x: np.ndarray) -> np.ndarray:
    """
    時間領域特徴量の抽出

    Args:
        x: shape=(n_samples, n_timesteps)

    Returns:
        features: shape=(n_samples, 8)
    """
        
    features= np.column_stack([  
            x.mean(axis=1),                 #平均
            x.std(axis=1),                  #標準偏差
            x.max(axis=1),                  #最大値
            x.min(axis=1),                  #最小値
            x.max(axis=1)- x.min(axis=1),   #振幅範囲
            np.percentile(x,25,axis=1),     #第一四分位数
            np.percentile(x, 75, axis=1),   #第三四分位数
            _rms(x),
            skew(x, axis=1),      # 歪度：波形の左右非対称性
            kurtosis(x, axis=1),  # 尖度：ピークの鋭さ         
                                                           
    ])

    return features

def _rms(x:np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x ** 2,axis=1))

def extract_freq_features(x: np.ndarray, fs: int = 360,
                          n_bands: int = 5) -> np.ndarray:
    """
    周波数領域特徴量の抽出

    各周波数バンドのエネルギー比率を特徴量とする

    Args:
        x      : shape=(n_samples, n_timesteps)
        fs     : サンプリングレート（Hz）
        n_bands: 分割するバンド数

    Returns:
        features: shape=(n_samples, n_bands)
    """
    n_timesteps = x.shape[1]

    # FFTで周波数成分を取得（実数信号なのでrfftを使う）
    fft_vals = np.abs(np.fft.rfft(x, axis=1)) ** 2  # パワースペクトル
    freqs    = np.fft.rfftfreq(n_timesteps, d= 1.0/fs)

    #5等分なら内部に4本線を引いて端の2個を足すのでセルの個数は等分数＋１
    band_edges = np.linspace(0.5,40.0,n_bands + 1)
    band_energies = []

    for i in range(n_bands):
        low, high = band_edges[i], band_edges[i+1]
        mask = (freqs >= low) & (freqs < high)
        energy = fft_vals[:, mask].sum(axis=1)
        band_energies.append(energy)
    
    #列方向に結合
    features = np.column_stack(band_energies)

    total = features.sum(axis=1, keepdims=True) + 1e-8
    return features/total

def extract_all_features(x: np.ndarray, fs: int = 360) -> np.ndarray:
    """
    全特徴量を結合して返す

    Returns:
        shape=(n_samples, 13)  # 時間8 + 周波数5
    """
    time_feats = extract_time_features(x)
    freq_feats = extract_freq_features(x, fs=fs)
    return np.hstack([time_feats, freq_feats])

    