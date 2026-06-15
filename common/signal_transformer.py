import numpy as np

def normedECG_to_current(I_bias,gain):
    X_train = np.load('X.npy')