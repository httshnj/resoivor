import numpy as np

def filter_no(input,a=0,b=0):
    return input

def filter_01(input,threshold,b=0):
    out=np.zeros_like(input)
    out[np.where(threshold<input)]=1.0
    return out

def filter_01_clock(input,threshold,bit_long):
        out=np.zeros_like(input)
        data=input[:,::bit_long]
        data=np.repeat(data,bit_long,axis=1)
        out=data[:,:out.shape[1]]
        out=np.where(out>threshold,1.0,0.0)
        return out

def filter_01_clock_norep(input,threshold,bit_long):
        data=input[:,::bit_long]
        out=np.zeros_like(data)
        out=np.where(data>threshold,1.0,0.0)
        return out
