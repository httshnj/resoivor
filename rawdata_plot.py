import os
import random
import numpy as np
#import chainer
import scipy
import pandas as pd
import matplotlib.pyplot as plt
#import seaborn as sn
import wfdb
#import sklearn
#import imblearn

# ダウンロードしたフォルダのパスを指定
# あなたの環境に合わせて 'g:/マイドライブ/lab/Rate_simulation/dataset/download' などに変更してください
download_dir = './dataset/download' 
record_name = '230'
full_path = os.path.join(download_dir, record_name)

# 1. データの読み込み
# sampto=1800 は 360Hz * 5秒 = 1800サンプル分を読み込む指定

sampto=1800
record = wfdb.rdrecord(full_path, sampto=sampto)
annotation = wfdb.rdann(full_path, 'atr', sampto=sampto)

# 2. プロット（wfdbの標準機能を使用）
wfdb.plot_wfdb(record=record, 
               annotation=annotation, 
               title=f'MIT-BIH Record {record_name} (First 5s)',
               time_units='seconds')

# アノテーションの中身をテキストで確認
print("アノテーションの記号:", annotation.symbol)
print("各記号のサンプル位置:", annotation.sample)

plt.show()