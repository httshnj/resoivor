#利得モデルによるしきい値物理量計算
#---------------------------------------------- 

import numpy as np
import matplotlib.pyplot as plt
from common.simulator import *
from common.csv_util import *
from common.signal_generator import *
from common.filter import *
from learn.OneLayer import *

g0=2400 #
Ntr=2.2e18
Ns=1.3e18

g01=2900
Ntr1=1.7e18
Ns1=0.6e18


w=50e-4
L=500e-4
dqw=40e-7
S=w*L
V=w*L*dqw

N=np.arange(0.1e18,10e18,1e17)

g=g0*np.log((N+Ns)/(Ntr+Ns))
g1=g01*np.log((N+Ns1)/(Ntr1+Ns1))
plt.plot(N,g)
plt.plot(N,g1)
plt.show()

R=0.32
Gamma=0.08
vg=7.89e9
ai=10
am=1/L*np.log(1/R)
taup=vg/(am+ai)
gth=(ai+am)/Gamma

# 最も近い値のインデックスを取得
idx = np.abs(g - gth).argmin()
# インデックスを使って値を取得
Nth = N[idx]#しきい値やキャリア密度を取得

#以下レート方程式定式によるしきい値物理量計算
#----------------------------------------------
B=1e-10
beta=1.43e-5
Npth=-Gamma*beta*B*Nth**2/(Gamma*vg*gth-1/taup)#しきい値フォトン密度➤フォトン密度時間変化ゼロ

q=1.602e-19
eff_i=0.8
C=4.55e-29
Ith=(q*V)*(B*Nth**2+C*Nth**3+vg*gth*Npth)/eff_i#しきい値電流
Jth=Ith/S
print(gth,Nth,Ith,Jth)
save("out/20260130/gain.csv",np.vstack((N,g,g1)).T)

