import numpy as np
import pandas as pd

def save(filename,data):
    df=pd.DataFrame(data)
    df.to_csv(filename,header=None,index=None)
    return

def load(filename):
    data=np.loadtxt(filename,delimiter=',')
    return data