import numpy as np

def gen_sin(t,fq,a=1,b=0,phase=0):   #fq[Hz],phase[°]
    return a/2*np.sin(2*np.pi*(fq*t+phase/360))+b

def gen_tri(t,fq,a=1,b=0,phase=0):
    return a/np.pi*np.arcsin(np.sin(2*np.pi*(fq*t+phase/360)))+b

def gen_sq(t,fq,a=1,b=0,phase=0):
    signal=np.sin(2*np.pi*(fq*t+phase/360))
    signal[signal>=0]=1/2
    signal[signal<0]=-1/2
    return a*signal+b