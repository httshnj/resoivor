import numpy as np
import os
import random

def load_ecg_dataset(root_path,gain, bias):
    """
    NPZファイルから心電図データを読み込み、スケーリングとバイアス付与を行う
    """
    # パスの構築
    train_x_path = os.path.join(root_path, 'preprocessed', 'train', 'X.npy')
    train_y_path = os.path.join(root_path, 'preprocessed', 'train', 'y.npy')

    test_x_path = os.path.join(root_path, 'preprocessed', 'test', 'X.npy')
    test_y_path = os.path.join(root_path, 'preprocessed', 'test', 'y.npy')

    
    # データのロード
    X_train = np.load(train_x_path)
    y_train = np.load(train_y_path)

    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)


    X_scaled_train = (X_train * gain) + bias
    X_scaled_test  = (X_test  * gain) + bias

    
    return X_scaled_train,y_train,X_scaled_test,y_test


#npファイルから指定したデータ分だけ抽出し、シャッフル→結合
def data_extraction(x,y,ex_a_num ,ex_b_num):
    idx_0 = np.where(y == 0)[0]#[0,2,4,5,6,8...] (43395,)
    idx_1 = np.where(y == 1)[0]#[1,3,7,9,10,11...] (3743,)

    rng = np.random.default_rng(seed=1)  # ローカルなGeneratorを使う

    sample_idx_0 = rng.choice(idx_0, ex_a_num, replace=False)#正常
    sample_idx_1 = rng.choice(idx_1, ex_b_num, replace=False)#異常
    
    final_indices_train = np.concatenate([sample_idx_0, sample_idx_1])#結合
    rng.shuffle(final_indices_train) #シャッフル

    x_sampled = x[final_indices_train]
    y_sampled = y[final_indices_train]
    
    return x_sampled, y_sampled
    


