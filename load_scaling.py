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

"""
npのdatasetをロード

"""

dataset_root=r'dataset'

X_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'X.npy'))
y_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'y.npy'))
X_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'X.npy'))
y_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'y.npy'))



#サンプリング周波数360Hzの2秒間のデータが47738個存在、ラベル付き
print("X_train.shape = ", X_train.shape, " \t y_train.shape = ", y_train.shape)
print("X_test.shape = ", X_test.shape, " \t y_test.shape = ", y_test.shape)

#ラベル0が正常拍動:N,ラベル1が心室異所性拍動:VEB
#テストデータ
uniq_train, counts_train = np.unique(y_train, return_counts=True)
print("y_train count each labels: ", dict(zip(uniq_train, counts_train)))

#訓練データ
uniq_test, counts_test = np.unique(y_test, return_counts=True)
print("y_test count each labels: ", dict(zip(uniq_test, counts_test)))


"""
訓練データラベルのうち1であるものを全部取り出して、0番目のデータを取り出す
"""


I_target_avg = 95e-3 
#I_target_avg = 0

# 信号の強さ（標準偏差）を調整したい場合のスケーリング係数
gain = 1e-3
#gain=1

# 変換: (元の信号 * 係数) + ターゲット平均
X_train = (X_train * gain) + I_target_avg

print(y_train[499])
idx_n = np.where(y_train == 0)[0]
plt.plot(X_train[idx_n[0]])
plt.show()


