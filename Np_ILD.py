import numpy as np
import matplotlib.pyplot as plt
from common.simulator import *
from common.csv_util import *


#simulation setting
sim=Basic()
sim.material(1)
r_edg=np.array(np.sqrt([0.99,0.99]))
sim.device(1,r_edg)

#signal current setting
dt=1e-11
t_end=10e-9      #95mA=10e-9
t=np.arange(0,t_end+dt/2,dt)

parameter=np.arange(0e-3,71e-3,1e-3)
rr=np.arange(0.7,0.96,0.05)
r_edg=np.array(np.sqrt([rr,rr]))
sim.device(1,r_edg)
N=np.zeros_like(parameter)
Np=np.zeros_like(parameter)
#-----------------------------------------
for jj in range(len(rr)):
    r_edg=np.array(np.sqrt([rr[jj],rr[jj]]))
    sim.device(1,r_edg)

    for ii in range(len(parameter)):
        N[ii],Np[ii]= sim.steady_states(t,parameter[ii],lastonly=True)  
    Np=Np*(1-rr[jj])
    # plt.plot(parameter,N,label=rr[jj].astype(str))
    plt.plot(parameter,Np,label=rr[jj].astype(str))
    #save("out/20260114_additionals/I_rrnp_"+rr[jj].astype(str)+".csv",np.vstack((parameter,Np,N)).T)
plt.legend()
plt.show()


#save("out/20251227_waves/0805_2p_120_wave_N.csv",np.vstack((t,N,Np)).T)


