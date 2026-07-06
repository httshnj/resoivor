# 心電図（ECG）波形分類 実装振り返り資料

Stage 1〜5 の実装フロー・つまずいた点・その修正と根拠を、次に自分ひとりで一から実装できるようになることを目的にまとめた資料。

---

## 0. 全体像

### 何をやったか

MIT-BIH 心電図データセットの波形を「正常 / 異常」の2値に分類する機械学習パイプラインを、前処理からモデル評価まで一気通貫で構築した。

### パイプラインの流れ

```
load_ecg_dataset       データ読み込み（train/test）
      ↓
data_extraction        クラスごとにサンプリング（1:1に調整）
      ↓
preprocess_pipeline    バンドパスフィルタ + ビート単位正規化
      ↓
extract_all_features   時間領域 + 周波数領域の特徴量抽出
      ↓
remove_outliers_iqr    IQRベースの外れ値除去
      ↓
grid_search_svm        SVMのハイパーパラメータ探索（CV）
      ↓
_analysis              混同行列・ROC曲線・誤分類波形の確認
```

### ファイル構成

| ファイル | 役割 |
|---|---|
| `ECGloader.py` | データ読み込み・クラス別サンプリング |
| `_preprocess.py` | バンドパスフィルタ・正規化 |
| `_features.py` | 時間領域・周波数領域の特徴量抽出 |
| `_models.py` | 比較用モデルの定義（Pipeline） |
| `_evaluate.py` | 評価指標の計算・表示 |
| `_search.py` | グリッドサーチ（交差検証つき） |
| `_experiment.py` | 実験記録（JSON保存・サマリー表示） |
| `_analysis.py` | 誤差分析（混同行列・ROC・誤分類波形） |
| `raw.py` | 上記を束ねる実行スクリプト |

### 最終結果

```
最良モデル : SVM（RBFカーネル, C=10.0）
CV F1      : 0.92（train内部の交差検証）
test F1    : 0.83（未知データでの最終評価）
```

CV と test のギャップ（約0.09）は軽度の過学習を示す。特徴量ベースのSVMではこのあたりが改善の限界だった。

---

## Stage 1: 前処理

### 目的

生波形にはノイズが乗っている。分類に使える状態に整える。

### 心電図に乗る3種類のノイズ

| ノイズ | 周波数帯 | 原因 |
|---|---|---|
| ベースラインワンダー | < 0.5Hz | 呼吸による低周波のうねり |
| 筋電ノイズ | > 40Hz | 体動による高周波ノイズ |
| 電源ノイズ | 50/60Hz | 電源のハム音 |

心電図の有効成分は 0.5〜40Hz に収まるので、この帯域だけ通すバンドパスフィルタをかける。

### 実装したコード

```python
from scipy.signal import butter, filtfilt

def bandpass_filter(x, fs=360, low=0.5, high=40.0, order=3):
    nyq = fs / 2.0                                   # ナイキスト周波数
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, x, axis=1)

def normalize_per_beat(x, eps=1e-8):
    mean = x.mean(axis=1, keepdims=True)
    std  = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + eps)

def preprocess_pipeline(x, fs=360):
    x = bandpass_filter(x, fs=fs)
    x = normalize_per_beat(x)
    return x
```

### 重要なポイントと根拠

**なぜ `filtfilt` を使うのか（`lfilter` ではなく）**
通常のフィルタは信号に位相ずれ（時間的なずれ）を生じさせる。心電図分類ではP波・QRS・T波の位置関係が分類の根拠になるため、位相ずれは致命的。`filtfilt` は前向き・後ろ向きの両方向にフィルタをかけることで位相ずれをゼロにする。

**`keepdims=True` の意味**
`x.mean(axis=1)` は形状 `(n_samples,)` を返すが、`keepdims=True` をつけると `(n_samples, 1)` になる。これがないと元の `(n_samples, 720)` とブロードキャストできずエラーになる。

**`eps`（微小値）の役割**
標準偏差が0のサンプル（平坦な波形）があると `0で割る` エラーになる。`std + eps` とすることでゼロ除算を防ぐ。

### つまずき①：filter order に小数を入れてしまった

```python
# 誤り
order: int = 0.3   # ← リーク率(lr)の値と混同した

# エラー: ValueError: Filter order must be a nonnegative integer
```

**原因**：フィルタ次数（order）は「フィルタの急峻さ」を決める整数パラメータ。ここに別の概念（リザバーのリーク率0.3）の値を誤って入れた。

**修正**：`order = 3`（整数）に。

**教訓**：エラーメッセージは一番下の行から読む。「Filter order must be a nonnegative integer」がそのまま原因を示していた。

### つまずき②：サンプリングレートの誤解

```python
# 誤り
fs = 720   # ← これはビートあたりのサンプル点数

# 正しい
fs = 360   # ← MIT-BIHのサンプリングレート（1秒あたりの点数）
```

**原因**：720点は「1ビートの長さ（サンプル数）」であって、「1秒あたりの点数（サンプリングレート）」ではない。この2つは別物。

**なぜ重要か**：`fs` はバンドパスフィルタのカット周波数の計算に使われる（`low/nyq`, `high/nyq`）。`fs` を間違えると通す周波数帯がずれて、意図した帯域を通せなくなる。

**用語整理**
- サンプリングレート（fs）: 1秒あたり何点サンプリングするか。MIT-BIHは360Hz。
- サンプル点数: 1つの波形が何点で構成されるか。今回は720点。
- 720点 ÷ 360Hz = 2秒 → 1ビートは2秒分の波形。

---

## Stage 2: 特徴量設計

### 目的と根拠

生波形（720次元）をそのまま線形モデルに渡すと「次元数 >> サンプル数」になり汎化しない。また、波形のどこを見て分類しているかが分からず改善もできない。特徴量に落とすことで次元削減・解釈性・モデル選択の自由度を得る。

### 実装した2系統の特徴量

**時間領域特徴量（波形の統計的性質）**

```python
def extract_time_features(x):
    features = np.column_stack([
        x.mean(axis=1),                  # 平均
        x.std(axis=1),                   # 標準偏差
        x.max(axis=1),                   # 最大値（R波振幅に相当）
        x.min(axis=1),                   # 最小値
        x.max(axis=1) - x.min(axis=1),   # 振幅範囲
        np.percentile(x, 25, axis=1),    # 第1四分位数
        np.percentile(x, 75, axis=1),    # 第3四分位数
        _rms(x),                         # RMS（信号のエネルギー）
    ])
    return features   # ← returnを忘れやすいので注意

def _rms(x):
    return np.sqrt(np.mean(x ** 2, axis=1))
```

**周波数領域特徴量（FFTによる周波数成分）**

```python
def extract_freq_features(x, fs=360, n_bands=5):
    n_timesteps = x.shape[1]
    fft_vals = np.abs(np.fft.rfft(x, axis=1)) ** 2   # パワースペクトル
    freqs    = np.fft.rfftfreq(n_timesteps, d=1.0/fs)

    band_edges = np.linspace(0.5, 40.0, n_bands + 1)
    band_energies = []
    for i in range(n_bands):
        low, high = band_edges[i], band_edges[i+1]
        mask = (freqs >= low) & (freqs < high)
        energy = fft_vals[:, mask].sum(axis=1)
        band_energies.append(energy)

    features = np.column_stack(band_energies)
    total = features.sum(axis=1, keepdims=True) + 1e-8
    return features / total   # 比率に変換（スケール不変）
```

### FFTの理論（つまずいた部分の整理）

**FFTが何をしているか**
波形（時間 vs 振幅）を、周波数成分（周波数 vs パワー）に変換する。「この波形の中に何Hzの成分がどれだけ含まれているか」を分解する操作。

**理論の出発点**：どんな波形も正弦波の足し合わせで表現できる（フーリエ級数）。逆に分解すれば、どの周波数の正弦波が何倍混ざっているかが分かる。

**コードの3ステップ分解**

```python
np.fft.rfft(x, axis=1)   # ① 実数信号専用のFFT → 複素数配列
np.abs(...)              # ② 複素数の絶対値 = 振幅スペクトル
... ** 2                 # ③ 2乗 = パワースペクトル（エネルギー）
```

**なぜ `rfft`（`fft` ではなく）**
実数信号のFFT出力は対称になり後半が冗長。`rfft` は前半だけ返すので効率的。
- `fft`: 720点入力 → 720点出力（後半は前半の鏡像で無駄）
- `rfft`: 720点入力 → 361点出力（`n//2 + 1`）

**周波数軸の意味**

```python
freqs = np.fft.rfftfreq(720, d=1.0/360)
# freqs[k] = k × (fs/N) = k × 0.5Hz
# → [0.0, 0.5, 1.0, ..., 180.0]
```

最大周波数180Hzはナイキスト周波数（fs/2）。標本化定理により、サンプリングレートの半分より高い周波数は復元できない。

### データ形状の推移（FFT処理の追跡）

サンプル3つ・720点で追うと：

```
x              (3, 720)   波形
    ↓ rfft
fft_vals       (3, 361)   各周波数のパワー
    ↓ mask（バンドごと）× 5回
energy × 5     (3,) × 5    バンドごとのエネルギー合計
    ↓ column_stack
features       (3, 5)     モデルへの入力特徴量
```

**なぜ `column_stack` を使うのか**
`band_energies` は `(3,)` の配列が5個入ったリスト。

```python
np.array(band_energies).shape        # (5, 3) ← バンドが行になり転置が必要
np.column_stack(band_energies).shape # (3, 5) ← サンプルが行、バンドが列（正しい向き）
```

モデルは `(n_samples, n_features)` を期待するので `column_stack` で最初から正しい向きに揃える。`np.array(...).T` でも同じだが、意図が直接伝わる `column_stack` の方が読みやすい。

### つまずき③：return忘れ

```python
def extract_time_features(x):
    features = np.column_stack([...])
    # ← returnがない → 関数がNoneを返す

# エラー: hstackで「1次元と2次元を結合できない」
# （None扱いの1次元 と freq_feats の2次元が合わない）
```

**教訓**：`np.column_stack` で組み立てたら必ず `return features`。

### 特徴量の分布確認（PCA）

特徴量を作ったら必ず可視化して、正常/異常が分離できているか確認する。

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_feat)
pca = PCA(n_components=2, random_state=42)
x_2d = pca.fit_transform(x_scaled)
```

**PCA前にStandardScalerが必須な理由**：時間領域特徴量（振幅値、数十のスケール）と周波数領域特徴量（比率、0〜1）ではスケールが全く違う。PCAは分散の大きい方向を主成分にするので、スケールを揃えないと振幅特徴量ばかりが主成分になってしまう。

---

## Stage 3 & 外れ値除去: モデル構築

### 外れ値除去（Stage 2とStage 3の間で実施）

PCAの散布図で、一部の正常サンプルが大きく外れて分布していた。波形を確認すると、QRSの鋭いピークがなくベースラインが激しくうねる「壊れた波形」だった。

```python
def remove_outliers_iqr(x_feat, x_wave, y, k=3.0):
    Q1  = np.percentile(x_feat, 25, axis=0)
    Q3  = np.percentile(x_feat, 75, axis=0)
    IQR = Q3 - Q1
    lower = Q1 - k * IQR
    upper = Q3 + k * IQR
    mask  = np.all((x_feat >= lower) & (x_feat <= upper), axis=1)
    return x_feat[mask], x_wave[mask], y[mask]
```

**IQR（四分位範囲）とは**：Q3（75パーセンタイル）とQ1（25パーセンタイル）の差。データの中央50%が収まる幅。`Q1 - k*IQR 〜 Q3 + k*IQR` の外を外れ値とみなす。`k=3.0` は緩め、`k=1.5` は厳しめ。

**効果**：外れ値除去でPCAの説明力が向上（PC1+PC2で55%→58%）。外れ値が主成分の方向を歪めていたことが確認できた。

### モデル定義（Pipeline）

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    SVC(kernel="rbf", class_weight="balanced",
                   probability=True, random_state=42)),
])
```

**なぜPipelineを使うのか（最重要）**
スケーリングとモデルを一体化することで、`scaler.fit` は train のみで行われ、その基準が test に正しく適用されることが保証される。手動で `transform` を管理すると、誤って test でfitしてしまうデータリークが起きやすい。

```
Pipelineあり:
  pipe.fit(x_train, y_train)   # scaler.fit + clf.fit を自動実行
  pipe.predict(x_test)         # trainのscalerでtransform + predict
```

**主要パラメータの意味**
- `C`: マージンの硬さ。小さいと誤分類を許容（緩い境界）、大きいと厳密（過学習しやすい）。
- `gamma`: RBFカーネルの広がり。小さいと広域的、大きいと局所的な境界。
- `class_weight="balanced"`: クラス比率の逆数で重み付け。不均衡データの補正。
- `probability=True`: `predict_proba` を使えるようにする（AUC計算・閾値調整に必要）。

### つまずき④：クラス不均衡でモデルが機能しない

最初は元データの比率（正常:異常 ≒ 11:1）のまま学習した結果：

```
LogisticRegression  Recall=0.87  F1=0.33  ← 何でも異常と判定
SVM_RBF             Recall=0.94  F1=0.34  ← 同上
RandomForest        Recall=0.11  F1=0.17  ← ほぼ全部正常と判定
```

**原因**：11:1の極端な不均衡では、`class_weight="balanced"` だけでは足りない。特にRandomForestは多数派（正常）に引きずられ、ほぼ全部を正常と判定していた。AUC-ROCは3モデルとも0.86〜0.90と近く、「潜在的な分離能力は同程度で、違いは判定閾値だけ」という状態だった。

**修正**：`data_extraction` でサンプリング段階から正常:異常を1:1に調整。

```python
"n_normal_train"   : 1000,
"n_abnormal_train" : 1000,   # 1:1
```

**結果**：F1が0.34 → 0.83へ劇的改善。Recallをほぼ維持しつつPrecisionとSpecificityが大幅改善した。

**教訓**：不均衡データではモデルのパラメータをいじる前に、まずデータの比率を見る。`class_weight` は万能ではない。

### サンプリング量の決め方

- 異常クラスの総数（train 3688件、test 3187件）が上限。
- ESN導入時にメモリ不足が起きたため、最終的に train 1000:1000、test 500:500 に落ち着いた。
- 1:1にする根拠：多数派に引きずられるのを防ぐ、かつ学習時間を現実的に抑える。

---

## Stage 4: 学習・実験管理

### 目的

「どのパラメータで何の結果が出たか」を追跡可能にする。散らばった実験を記録・比較・再現できる形にする。

### 実験ロガー（自前実装）

MLflow等を使わず、仕組みを理解するためJSON保存で自作。

```python
class ExperimentLogger:
    def log(self, model_name, params, metrics):
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "params": params,
            "metrics": metrics,
        }
        # タイムスタンプ付きファイル名で保存
        ...
    def summary(self):
        # F1スコア順にソートして表示
        ...
```

### グリッドサーチ + 交差検証

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
from itertools import product

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for combo in product(*param_values):
    params = dict(zip(param_keys, combo))
    model = Pipeline([...])
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1")
    # ...
best = max(results, key=lambda r: r["cv_f1"])
```

**`product` の役割**：`itertools.product` は複数リストの直積（全組み合わせ）を作る。`C=[0.1,1,10]` と `gamma=[scale,auto]` なら 3×2=6通りを生成。

**`StratifiedKFold` の役割**：交差検証で分割するとき、各foldのクラス比率を元データと同じに保つ。通常の `KFold` だと、あるfoldに異常が偏る危険がある。

### つまずき⑤：testデータでパラメータを選んではいけない

当初はグリッドサーチの各条件を「testで評価してF1最大を選ぶ」実装だった。これは誤り。

**なぜダメか**
testは「本番で初めて出会う未知データの代わり」で、一切見てはいけない。6通りの実験でtestを6回参照すると、「たまたまtestに合っていた」パラメータを選んでしまう（testへの過学習＝情報漏洩）。報告したF1が本番で再現しない。

**正しい方法**：trainだけで交差検証（CV）してパラメータを選び、testは最後に1回だけ触る。

```
全データ
├── train        → 交差検証でパラメータ選択
└── test         → 最終評価のみ・1回だけ
```

**修正の効果（数字で確認）**

```
testで選んだ場合:  C=1.0  → test F1=0.837（過大評価）
CVで選んだ場合:    C=10.0 → CV F1=0.92, test F1=0.83
```

CV F1（0.92）と test F1（0.83）のギャップ0.09が、過学習の正直な指標。testで直接選ぶとこのギャップが見えなくなる。

**教訓**：CV F1はモデルの汎化性能の推定値。test F1は本番性能の最終確認。CV > test になるのは正常で、差が大きいほど過学習を疑う。

---

## Stage 5: 評価・誤差分析

### 目的

数字（F1, Recall）だけでは「どのサンプルをなぜ間違えたか」が分からない。間違えたサンプルを目で見て、次の改善方針を得る。

### 混同行列

```python
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()   # [[TN, FP], [FN, TP]] の順
```

**医療文脈での各指標の意味**
- FN（偽陰性）: 異常を正常と判定 = 見逃し。医療的に最も危険。
- FP（偽陽性）: 正常を異常と判定 = 誤報。精密検査で発見できる。
- 心電図分類ではRecall（見逃しの少なさ）をPrecisionより重視する。

### ROC曲線とYouden指数

```python
from sklearn.metrics import roc_curve, auc
fpr, tpr, thresholds = roc_curve(y_true, y_prob)
youden_idx = np.argmax(tpr - fpr)      # Youden指数が最大の点
best_threshold = thresholds[youden_idx]
```

**ROC曲線とは**：判定閾値を0〜1で動かしたときの、FPR（誤報率）とTPR（感度）の軌跡。AUC（曲線下面積）が1に近いほど分離能力が高い。閾値に依存しない指標。

**Youden指数**：`TPR - FPR` が最大になる点。感度と特異度のバランスが最も良い閾値を与える。

### 誤分類波形の分析（最も重要な学び）

FN（見逃した異常）の波形を6つ表示して観察した結果：

```
・R波が鋭く高い波形が多い（振幅4〜6）
・複数のQRSピークを持つ波形
・R波直後に深い陰性波を持つ波形
・ベースラインがうねる波形
```

**なぜ見逃したか（根本原因）**
今の13次元特徴量（統計量+FFT）は「R波の高さ」「エネルギー」といった大局的な特徴しか捉えていない。これらの値は正常波形でも似た値を取るため、分類の根拠にならない。

本当に異常を示す情報（QRS幅、ピーク数、R波後の陰性波の深さ、波形の非対称性）を特徴量が捉えられていない。

**試した改善**：歪度（skew）と尖度（kurtosis）を追加。

```python
from scipy.stats import skew, kurtosis
skew(x, axis=1)       # 波形の左右非対称性
kurtosis(x, axis=1)   # ピークの鋭さ
```

**結果**：ほぼ改善せず（F1: 0.8295 → 0.8267）。これは「特徴量ベースのSVMでの改善余地はほぼ尽きた」ことを意味する。次のステップは生波形を直接扱うモデル（ESN・LSTM）への移行。

---

## まとめ：つまずきと教訓の一覧

| # | つまずき | 原因 | 教訓 |
|---|---|---|---|
| ① | filter orderに小数 | 別概念の値と混同 | エラーは下から読む |
| ② | fs=720 と誤設定 | サンプル点数とレートの混同 | 用語の定義を確認 |
| ③ | return忘れ | 記述漏れ | 関数は戻り値を確認 |
| ④ | クラス不均衡で機能不全 | 11:1のデータをそのまま学習 | パラメータより先にデータ比率を見る |
| ⑤ | testでパラメータ選択 | データリーク | パラメータ選択はCV、testは最後に1回 |

### 一貫して効いた設計原則

1. **各処理を関数・ファイルに分離する**（前処理・特徴量・モデル・評価を別ファイルに）。再利用と修正が楽になる。
2. **数値を信じず必ず可視化する**（前処理前後の波形、PCA散布図、混同行列、誤分類波形）。数字だけでは間違いに気づけない。
3. **Pipelineでスケーリングとモデルを一体化する**。データリークを構造的に防ぐ。
4. **trainとtestの境界を厳守する**。testは最後に1回だけ。
5. **不均衡データはまずデータの比率を見る**。モデルのパラメータ調整は後。

---

## 使用ライブラリ早見表

| ライブラリ | 用途 | 主な関数 |
|---|---|---|
| numpy | 数値計算全般 | `mean`, `std`, `percentile`, `column_stack`, `hstack`, `where` |
| scipy.signal | 信号処理 | `butter`（フィルタ設計）, `filtfilt`（ゼロ位相フィルタ） |
| scipy.stats | 統計量 | `skew`, `kurtosis` |
| numpy.fft | 周波数解析 | `rfft`, `rfftfreq` |
| scikit-learn | 機械学習 | `SVC`, `Pipeline`, `StandardScaler`, `PCA`, `cross_val_score`, `StratifiedKFold`, 各種metrics |
| matplotlib | 可視化 | `subplots`, `plot`, `scatter` |

---

## 次にやること（Stage 6以降のメモ）

- **Stage 6（MLOps）**：推論API化（FastAPI/ONNX）、データドリフト監視、定期再学習、バージョン管理。今回は概念のみ。
- **ESNへの移行**：生波形を直接扱うことで、特徴量では捉えられなかった形状パターンを学習させる。メモリ管理（サンプル数・リザバーサイズ）と教師信号の形状（全タイムステップに同じラベルを並べる）に注意。
- **特徴量の追加**：NeuroKit2でQRS幅・PR間隔などの形態的特徴量を追加する余地。
