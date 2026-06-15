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
40000越えの全データから正常異常それぞれ
"""

dataset_root=r'dataset'

X_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'X.npy'))
y_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'y.npy'))
X_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'X.npy'))
y_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'y.npy'))

# インデックスを取得
#[0]を指定しなければ返り血がタプル

idx_0_train = np.where(y_train == 0)[0]#[0,2,4,5,6,8...] (43395,)
idx_1_train = np.where(y_train == 1)[0]#[1,3,7,9,10,11...] (3743,)

idx_0_test = np.where(y_test == 0)[0]#[0,2,4,5,6,8...] (42149,)
idx_1_test = np.where(y_test == 1)[0]#[1,3,7,9,10,11...] (3200,)

# それぞれから100個ずつランダムに選択
np.random.seed(42)
sample_idx_0_train = np.random.choice(idx_0_train, 100, replace=False)#正常１００個
sample_idx_1_train = np.random.choice(idx_1_train, 100, replace=False)#異常１００個

sample_idx_0_test = np.random.choice(idx_0_test, 100, replace=False)#正常１００個
sample_idx_1_test = np.random.choice(idx_1_test, 100, replace=False)#異常１００個


# 結合してシャッフル
final_indices_train = np.concatenate([sample_idx_0_train, sample_idx_1_train])
final_indices_test = np.concatenate([sample_idx_0_test, sample_idx_1_test])


np.random.shuffle(final_indices_train)
np.random.shuffle(final_indices_test)

X_sampled_train = X_train[final_indices_train]
y_sampled_train = y_train[final_indices_train]

X_sampled_test = X_test[final_indices_test]
y_sampled_test = y_test[final_indices_test]

print("X_train.shape = ", X_sampled_train.shape)
print("X_test.shape = ", X_sampled_test.shape)