import numpy as np
import matplotlib.pyplot as plt
import os

from common.simulator import *
from common.csv_util import *
from common.signal_generator import *
from common.filter import *
from learn.OneLayer import *

#dataset loading
dataset_root=r'dataset'

X_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'X.npy'))
y_train = np.load(os.path.join(dataset_root, 'preprocessed', 'train', 'y.npy'))
X_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'X.npy'))
y_test = np.load(os.path.join(dataset_root, 'preprocessed', 'test', 'y.npy'))

#simulation setting
sim=Basic()
sim.material(1)
r_edg=np.array(np.sqrt([0.99,0.99]))
sim.device(1,r_edg)

#signal current setting
I_bias=95e-3
gain=1e-3

#time
dt=1e-11
t_end=10e-9
t=np.linspace(0,t_end,dt)

#dataset setting
num_train=200#正常異常半々でわける？
num_test=500#上と同じく
num_data=num_train+num_test

iters_num=10000
batch_size=20

parameter=np.arange(0,1)
repeat_num=1


#-----------------------------------------
eter=np.repeat(parameter,repeat_num)
acc_list=np.zeros_like(parameter,dtype=float)

for ii in range(len(parameter)):

    X_train = Np[:]