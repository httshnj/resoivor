import numpy as np
import matplotlib.pyplot as plt
from common.wave_generator import *

rng = np.random.default_rng()

#正弦波（Sin）と三角波（Tri）の2種類をセットで生成。
def gen_2wave(t,I_bias,I_amp,fq, phase):
    I=np.zeros([2,len(t)])
    I[0,:]=gen_sin(t,fq,I_amp,I_bias,phase)
    I[1,:]=gen_tri(t,fq,I_amp,I_bias,phase)
    return I

#正弦波か三角波をランダムに選択し、指定したデータ数分生成。周波数(fq)、振幅(I_amp)、位相(phase)にランダムな揺らぎ(var_XXX)を加える

def gen_wave(t,I_bias,I_amp,fq, num_data, var_fq=0,var_pha=0,var_amp=0):
    I=np.zeros([num_data,len(t)])
    ans=rng.choice([[1,0],[0,1]],num_data)

    for ii in range(num_data):
        if ans[ii,0]==1:
            I[ii,:]=gen_sin(t,fq*(1+var_fq*rng.uniform(-1,1)),I_amp*(1+var_amp*rng.uniform(-1,1)),I_bias,var_pha*rng.uniform(-1,1))
        else:
            I[ii,:]=gen_tri(t,fq*(1+var_fq*rng.uniform(-1,1)),I_amp*(1+var_amp*rng.uniform(-1,1)),I_bias,var_pha*rng.uniform(-1,1))

    return I,ans

#基本の波形（正弦波か三角波）の途中に、「イベント」として別の波形を一定確率（per_event）で混入させます
def gen_wave_event(t,I_bias,I_amp,fq, num_data, num_event,per_event, var_fq=0,var_pha=0,var_amp=0):
    
    fqs=fq*(1+var_fq*rng.uniform(-1,1,num_data))
    phs=var_pha*rng.uniform(-1,1,num_data)

    num_wave=np.array(t[-1]*fqs,dtype=int)
    index_period=np.array(len(t)/(t[-1]*fqs))#まだ小数あり(float)

    sin=gen_sin(t,fqs[:,np.newaxis],I_amp,I_bias,phs[:,np.newaxis])
    tri=gen_tri(t,fqs[:,np.newaxis],I_amp,I_bias,phs[:,np.newaxis])

    c_waveform=rng.choice([0,1],size=num_data)
    c_event=rng.choice([0,1],size=num_data,p=[1-per_event,per_event])

    I=np.zeros([num_data,len(t)])
    I[np.where(c_waveform==0)]=sin[np.where(c_waveform==0)]
    I[np.where(c_waveform==1)]=tri[np.where(c_waveform==1)]

    event_wave = np.sort(np.array([rng.choice(x, size=num_event, replace=False)for x in num_wave]),axis=1)
    event_start=np.array(np.ravel((event_wave-phs[:,np.newaxis]/360)*index_period[:,np.newaxis]),dtype=int)
    event_start[np.where(event_start<0)]=0
    event_end=np.array(np.ravel((event_wave+1-phs[:,np.newaxis]/360)*index_period[:,np.newaxis]),dtype=int)
    cols=np.repeat(np.arange(num_data),num_event)

    mask_event=c_event[cols].astype(bool)
    mask_sin=~(c_waveform[cols].astype(bool))

    for c,s,e in zip(cols[mask_event&mask_sin],event_start[mask_event&mask_sin],event_end[mask_event&mask_sin]):
        I[c,s:e] = tri[c,s:e]

    for c,s,e in zip(cols[mask_event&~mask_sin],event_start[mask_event&~mask_sin],event_end[mask_event&~mask_sin]):
        I[c,s:e] = sin[c,s:e]

    ans_wave=np.zeros([num_data,2],dtype=int)
    ans_wave[np.where(c_waveform==0),0]=1
    ans_wave[np.where(c_waveform==1),1]=1

    ans_event=c_event

    return I,ans_wave,ans_event

#degital signals
#10進数の数値を、指定されたビット数の2進数配列に変換
def de2bi(sig,bit):
    bsig=np.zeros([len(sig),bit],dtype=int)
    for ii in range(bit):
        bsig[:,-(ii+1)]=np.mod(sig,2)
        sig=np.floor(sig/2)
    return bsig

#ビット列の間に「0」を挿入し、実質的なデータ密度を半分にしたビット配列を作ります。
def de2bi_half(sig,bit):
    bsig=np.zeros([len(sig),2*bit],dtype=int)
    for ii in range(bit):
        bsig[:,-(2*(ii+1))]=np.mod(sig,2)
        sig=np.floor(sig/2)
    return bsig

#ビットの反転値（NOT）を隣接させるなどの特殊なエンコードを行います。
def de2bi_half_flip(sig,bit):
    bsig=np.zeros([len(sig),2*bit],dtype=int)
    for ii in range(bit):
        bsig[:,-(2*(ii+1))]=np.mod(sig,2)
        bsig[:,-(2*ii+1)]=np.abs(np.mod(sig,2)-1)
        sig=np.floor(sig/2)
    return bsig

#一般的なデジタル信号波形です。1ビットの長さを bit_long で指定して時間軸に展開します
def gen_binary(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig=rng.integers(2**bit,size=num_data)
    bsig=de2bi(dsig,bit)

    bsig=np.repeat(bsig,bit_long,axis=1)

    sig=np.zeros([len(dsig),len(t)])
    sig[:,:bsig.shape[1]]=bsig
    sig=np.where(sig==1,It,Ib)
    return sig,dsig

#上記の half 系エンコードを用いた時間波形を生成
def gen_binary_half(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig=rng.integers(2**bit,size=num_data)
    bsig=de2bi_half(dsig,bit)
    bsig=np.repeat(bsig,np.round(bit_long/2),axis=1)

    sig=np.zeros([len(dsig),len(t)])
    sig[:,:bsig.shape[1]]=bsig
    sig=np.where(sig==1,It,Ib)
    return sig,dsig
        
#上記の half 系エンコードを用いた時間波形を生成します。
def gen_binary_half_flip(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig=rng.integers(2**bit,size=num_data)
    bsig=de2bi_half_flip(dsig,bit)

    bsig=np.repeat(bsig,np.round(bit_long/2),axis=1)

    sig=np.zeros([len(dsig),len(t)])
    sig[:,:bsig.shape[1]]=bsig
    sig=np.where(sig==1,It,Ib)
    return sig,dsig

#
def gen_binary_input(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig=rng.integers(2**bit,size=num_data)
    bsig=de2bi(dsig,bit)
    print(dsig[0],bsig[0])
    return bsig,dsig

#1ビットの期間の中で、「オン」になっている時間（Duty比）を調整できる信号を生成します
def gen_binary_half_allflip(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig=rng.integers(2**bit,size=num_data)
    bsig=de2bi(dsig,bit)

    bsig=np.repeat(bsig,bit_long,axis=1)

    clock_num=np.array(100,dtype=int)
    base=np.zeros(clock_num)
    base[1::2]=1
    base=np.repeat(base,np.round(bit_long/2))

    sig=np.zeros([len(dsig),len(t)])
    sig[:,:]=base[:sig.shape[1]]

    sig[:,:bsig.shape[1]]=np.abs(sig[:,:bsig.shape[1]]-bsig)
    sig=np.where(sig==1,It,Ib)
    return sig,dsig

#
def gen_binary_add_half(t,It,Ib,bit_long,num_data,bit=4):        #It:top, Ib:bottom sig_long:tの何個分が1bitに相当するか
    dsig1=rng.integers(2**(bit),size=num_data)
    dsig2=rng.integers(2**(bit),size=num_data)
    bsig1=de2bi_half(dsig1,bit)
    bsig2=de2bi_half(dsig2,bit)
    bsig=np.hstack((bsig1,bsig2))

    bsig=np.repeat(bsig,np.round(bit_long/2),axis=1)

    sig=np.zeros([len(dsig1),len(t)])
    sig[:,:bsig.shape[1]]=bsig
    sig=np.where(sig==1,It,Ib)
    return sig,dsig1+dsig2

#1ビットの期間の中で、「オン」になっている時間（Duty比）を調整できる信号を生成します
def gen_binary_duty(t,It,Ib,clock_long,num_data,bit=4,out_clock=5,in_on_clock=2): #io_ratioは出力何clock分が1ビットに相当するか、in_longはin_longのうち、何clock分1の信号を送るか
    dsig=rng.integers(2**bit,size=num_data)
    csig=dsig
    bsig=np.zeros([num_data,bit,1],dtype=int)
    for ii in range(bit):
        bsig[:,-(ii+1),0]=np.mod(csig,2)
        csig=np.floor(csig/2)

    bsig=np.repeat(bsig,in_on_clock,axis=2)
    zeros=np.zeros([num_data,bit,out_clock-in_on_clock],dtype=int)
    bsig=np.append(bsig,zeros,axis=2)
    bsig=bsig.reshape([len(dsig),bit*out_clock])

    bsig=np.repeat(bsig,clock_long,axis=1)

    sig=np.zeros([len(dsig),len(t)])
    sig[:,:bsig.shape[1]]=bsig
    sig=np.where(sig==1,It,Ib)
    return sig,dsig

