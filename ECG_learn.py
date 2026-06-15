import numpy as np
import matplotlib.pyplot as plt
from common.simulator import *
from common.csv_util import *
from common.signal_generator import *
from common.filter import *
from learn.OneLayer import *
from common.ECGloader import *

#simulation setting
GaAs=2
sim = Basic()
sim.material(GaAs) 
r_edg=np.array(np.sqrt([0.99,0.99]))
sim.device(GaAs, r_edg)

#data setting 
dataset_root=r'dataset'
gain=1e-3
bias=16e-3

extract_num_normal_train  =1000      #正常データを100個用意
extract_num_abnormal_train=300      #異常データを100個用意
extract_num_normal_test=  250       #正常データを250個用意
extract_num_abnormal_test=400       #異常データを250個用意

num_train=extract_num_normal_train + extract_num_abnormal_train
num_test =extract_num_normal_test  + extract_num_abnormal_test

num_data=num_train+num_test

x_train, y_train, x_test, y_test= load_ecg_dataset(dataset_root,gain,bias)
x_train, y_train = data_extraction(x_train,y_train,extract_num_normal_train,extract_num_abnormal_train)
x_test , y_test  = data_extraction(x_test ,y_test ,extract_num_normal_test ,extract_num_abnormal_test )

def to_one_hot(y, num_classes):
    one_hot = np.zeros((y.size, num_classes))
    one_hot[np.arange(y.size), y.astype(int)] = 1
    return one_hot

# 抽出した後のラベルを変換
y_train_onehot = to_one_hot(y_train, 2)
y_test_onehot  = to_one_hot(y_test, 2)


#time generate
total_time = 20e-9 
t = np.linspace(0, total_time, 720)

#learning setting
iters_num  = 10000
batch_size = 20

parameter=np.arange(0,6)
repeat_num=1



acc_list=np.zeros_like(parameter,dtype=float)

#ratesimulation and learning
for ii in range(len(parameter)):

    num_event=parameter[ii]

    N_train,Np_train=sim.rate_simurate(t,I_signal=x_train, I_bias=bias, r_edg=r_edg)
    N_test, Np_test =sim.rate_simurate(t,I_signal=x_test , I_bias=bias, r_edg=r_edg)

    train_acc,test_acc=get_metrics(Np_train, Np_test, y_train_onehot, y_test_onehot, iters_num, batch_size, threshold=0.5)
    acc_list[ii] = np.average(test_acc[-3:-1])

    print(str(ii+1)+"/"+str(len(parameter)),parameter[ii],test_acc[-1])
    #plt.plot(range(len(train_acc)),train_acc)
    #plt.plot(range(len(train_acc)),test_acc)    
    #plt.show()

acc_list=acc_list.reshape(-1, repeat_num).mean(axis=1)

plt.plot(parameter[0::repeat_num],acc_list)
plt.show()







