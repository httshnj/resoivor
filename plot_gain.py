from common.csv_util import *
import numpy as np
import matplotlib.pyplot as plt

#gain
# g0=2400
# Ntr=2.2e18
# Ns=1.3e18
# N=np.arange(1e17,1000e17,1e17)
# g=g0*np.log((N+Ntr)/(Ntr+Ns))

# plt.plot(N/1E18,g,label="gain",color="black")
# plt.show()
# save("out/20251216/gain.csv",np.vstack((N,g)).T)

#XOR
# f=np.arange(-0.1,1.1,0.05)
# x=np.zeros(len(f)**2)
# y=np.zeros_like(x)
# z=np.zeros_like(x)
# for i in range(len(f)):
#     for j in range (len(f)) :
#         x[i*len(f)+j]=f[i]
#         y[i*len(f)+j]=f[j]
#         z[i*len(f)+j]=(f[i]-0.5)*(f[j]-0.5)

# save("out/20251224/xor.csv",np.vstack((x,y,z)).T)

f=np.arange(-10,10,0.01)
Step=np.zeros_like(f)
Sigmoid=np.zeros_like(f)

for i in range(len(f)):
    Sigmoid[i]=1/(1+np.exp(-1*f[i]))
    if f[i]>=0:
        Step[i]=1
save("out/20251224/Sigmoid.csv",np.vstack((f,Step,Sigmoid)).T)