import numpy as np
from common.simulator import *
from common.ECGloader import load_ecg_dataset
from common.csv_util import *
import matplotlib.pyplot as plt
import pandas as pd


# 1. データの準備 (ECG001.py のロジック)
# X_train[0] は 720 点のデータ (元は 2秒分)

dataset_root=r'dataset'

savepath_fig=r'saves/ECGreslt/fig'
savepath_csv=r'saves/ECGreslt/csv'

gain=1e-3
bias=np.arange(25e-3,26e-3,0.2e-3)


# 2. 時間軸の圧縮
total_time = 20e-9 
t_original = np.linspace(0, total_time, 720)
t_fine = np.linspace(0, total_time, 5000)

dev_num=2

for i in range(len(bias)):
    x_train, y_train,x_test, y_test=load_ecg_dataset(dataset_root,gain,bias[i])
    I_signal_original = x_train[0] 
    I_signal_fine = np.interp(t_fine, t_original, I_signal_original)

    # 3. シミュレータの実行
    sim = Basic()
    sim.material(dev_num) # GaAs
    r_edg=np.array(np.sqrt([0.99,0.99]))
    sim.device(dev_num, r_edg)
    N, Np = sim.rate_simurate(t_fine, I_signal_fine, I_bias=bias[i], r_edg=r_edg)
    #data_to_save = np.column_stack([t, I_signal, Np])
    #save(filename=savepath_csv+"/20260417"+"/I_Np_bias"+str(1000*bias[i])+".csv",data=data_to_save)



    # 1行2列のグラフを作成
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # 1つ目のグラフ (左)
    ax[0].plot(t_fine, I_signal_fine, color='blue')
    ax[0].set_title(f"Input Current (Bias={1000*bias[i]:.2f} mA)")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Current (A)")

    # 2つ目のグラフ (右)
    ax[1].plot(t_fine, Np, color='red')
    ax[1].set_title("Photon Density")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Np")

    plt.tight_layout() # ラベルの重なりを自動調整
    plt.show() 