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

    test_x_path = os.path.join(root_path, 'preprocessed', 'train', 'X.npy')
    test_y_path = os.path.join(root_path, 'preprocessed', 'train', 'y.npy')

    
    # データのロード
    X_train = np.load(train_x_path)
    y_train = np.load(train_y_path)

    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)


    X_scaled_train = (X_train * gain) + bias
    X_scaled_test  = (X_test  * gain) + bias

    
    return X_scaled_train,y_train,X_scaled_test,y_test


#npファイルから指定したデータ分だけ抽出し、シャッフル→結合
def data_extraction(x_train,y_train,extract_num_normal,extract_num_abnormal):
    idx_0_train = np.where(y_train == 0)[0]#[0,2,4,5,6,8...] (43395,)
    idx_1_train = np.where(y_train == 1)[0]#[1,3,7,9,10,11...] (3743,)

    np.random.seed(1)

    sample_idx_0_train = np.random.choice(idx_0_train, extract_num_normal, replace=False)#正常
    sample_idx_1_train = np.random.choice(idx_1_train, extract_num_abnormal, replace=False)#異常
    
    final_indices_train = np.concatenate([sample_idx_0_train, sample_idx_1_train])#結合
    np.random.shuffle(final_indices_train) #シャッフル

    x_sampled_train = x_train[final_indices_train]
    y_sampled_train = y_train[final_indices_train]
    
    return x_sampled_train,y_sampled_train
    


