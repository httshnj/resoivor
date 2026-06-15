import numpy as np
from common.csv_util import *

class Basic:
    def __init__(self):#コンストラクタ、メソッド内で self を使わずに定義した変数は、そのメソッドが終わると消えてしまうローカル変数、これを入れないと次のdefで変数が保持されない使えない
        self.c=             2.9979e10 #光速
        self.ep0=           8.854E-14 #真空の誘電率
        self.q=             1.602e-19 #電子の電荷

        self.r_edg=         None
        self.I_bias=        None

    def material(self,mat_num):
        if mat_num==1:
            self.Eg=        0.8 *self.q #バンド幅
            self.epr=       13.75 *self.ep0 #誘電率
            
            self.eff_i=     0.8 #電流注入効率➤固定？
            self.loss_i=    10  #内部損失

            self.ng=        3.8 #群屈折率
            self.vg=        self.c /self.ng #群速度

            self.g0=        2400    #利得係数
            self.Ntr=       2.2e18  #透明化キャリア密度
            self.Ns=        1.3e18  #利得モデルにおけるシフト
            self.epsg=      1.5e-17 #利得抑圧定数

            self.A=         0
            self.B=         1e-10
            self.C=         self.B /self.Ntr
            pass

        elif mat_num==2:
            self.Eg =        1.424 * self.q     # バンドギャップ(eV)
            self.epr =       12.9  * self.ep0   # 誘電率

            self.eff_i =     0.8             # 電流注入効率
            self.loss_i =    5               # 内部損失 (GaAsは比較的低い)
            
            self.ng =        4.5             # 群屈折率
            self.vg =        self.c / self.ng

            self.g0 =        1800            # 利得係数 (GaAsはInPより高い傾向)
            self.Ntr =       1.8e18          # 透明化キャリア密度
            self.Ns =        -0.4e18         # 利得シフト 
            self.epsg =      1.0e-17         # 利得抑圧

            self.A =         0             # 非輻射再結合 (GaAsでは無視できない場合がある)
            self.B =         1.0e-10           # 自発放出係数
            self.C =         0           # オージェ再結合 (GaAsはInPより小さい)

    def device(self,dev_num,r_edg):
        um=1e-4
        nm=1e-7

        if dev_num==1:
            self.lam0=      1550*nm

            self.L=         100*um
            self.w=         100*um
            self.d_qw=      8*nm *5

            self.neq=       3.25
            self.gamma_qw=  0.1
            self.Va=        self.L *self.d_qw *self.w
            self.Vp=        self.Va /self.gamma_qw

            BandWidth=      100*nm
            self.b_sp=      self.lam0**4 /(8*np.pi*self.Vp *self.neq**2 *self.ng *BandWidth)
            print(self.b_sp)
            pass

        elif dev_num==2:
            self.lam0=      980*nm

            self.L=         100*um
            self.w=         100*um
            self.d_qw=      5.5*nm *3 #活性層(量子井戸+バリア)

            self.neq=       3.35
            self.gamma_qw=  0.1
            self.Va=        self.L *self.d_qw *self.w
            self.Vp=        self.Va /self.gamma_qw

            BandWidth=      100*nm
            self.b_sp=      self.lam0**4 /(8*np.pi*self.Vp *self.neq**2 *self.ng *BandWidth)
            #print(self.b_sp)


        self.r_edg=         r_edg
        self.loss_r=        1/self.L* np.log(1/ (self.r_edg[0]* self.r_edg[1]))
        self.g_th=(self.loss_i + self.loss_r)/self.gamma_qw
        self.N_th=(self.Ntr + self.Ns)*np.exp(self.g_th/self.g0) - self.Ns
        self.Ith = self.q * self.Va * self.B * (self.N_th**2) / self.eff_i
        print(f"Threshold Current (Ith): {self.Ith * 1000:.2f} mA")
        

    def steady_states(self,t,I_bias,log=False,lastonly=False):    #I_biasの行列を受け取り、それぞれのt_end[s]後のN,Npを配列で返す
        dt=t[1]#ｔはメソッド生成時に取得
        n_start = np.abs(self.Ns) * 1.01 

        N = np.full_like(t, n_start) if lastonly else np.zeros_like(t)
        if not lastonly:
            N[0] = n_start

        Np=np.zeros_like(t)

        if self.I_bias!=I_bias:
            self.I_bias=I_bias#入力されたIbiasがクラス内の者と異なれば更新し再計算

            for ii in range(len(t)-1):
                log_arg = (N[ii] + self.Ns) / (self.Ntr + self.Ns)
                g=          self.g0/(1+self.epsg*Np[ii])* np.log((N[ii]+self.Ns)/(self.Ntr+self.Ns))
                #g = self.g0 / (1 + self.epsg * Np[ii]) * np.log(np.maximum(1e-10, log_arg))#Ns負の場合の拡張版（対数部が負になるのを防ぐ）
                N_gen=      self.eff_i *I_bias/(self.q*self.Va) *dt#電流注入による微小時間のキャリア生成
                N_red=      (self.A*N[ii] +self.B*N[ii]**2 +self.C*N[ii]**3 +self.vg*g*Np[ii]) *dt#放出によるキャリア吸収
                N[ii+1]=    np.max([0,N[ii]+N_gen-N_red],axis=0)#キャリアが増えていれば更新、ゼロ以下にはならない

                Np_gen=     (self.gamma_qw*self.vg*g*Np[ii] +self.gamma_qw*self.b_sp*self.B*N[ii]**2) *dt
                Np_red=     self.vg*(self.loss_i+self.loss_r)*Np[ii] *dt
                Np[ii+1]=   np.max([0,Np[ii]+Np_gen-Np_red],axis=0)

            self.Nst=N
            self.Npst=Np

            if log==True:#計算結果の外部保存フラグです。True に設定すると、計算された時系列データ（$t, N, Np$）を save 関数（csv_util.py 由来）を使って CSV ファイルとして書き出します。
                save("out/1_steady"+str(I_bias)+".csv",np.vstack((t*1e9,N,Np)).T)    
        
        if lastonly==True:#戻り値の範囲指定フラグです。True の場合は計算の最終ステップ（定常状態に達した値）のみを返し、False の場合は開始から終了までの全時系列データを配列で返します。
            return self.Nst[-1],self.Npst[-1]
        else:
            return self.Nst,self.Npst

    def rate_simurate(self,t,I_signal,I_bias,r_edg,log=False):    #tと信号I_signalを受け取り、初期値で定常化させた後の信号によるN,Np変化を計算
        if (self.r_edg!=r_edg).any():#入力されたr_edgがクラス内の者と異なれば更新し再計算
            self.r_edg=         r_edg
            self.loss_r=        1/self.L* np.log(1/ (self.r_edg[0]* self.r_edg[1]))
        if np.ndim(I_signal)==1:#入力電流チャネル数が一なら、以降一次元ベクトルに変換？？
            I_signal=I_signal.reshape(1,-1)
        
        N=np.zeros_like(I_signal)
        Np=np.zeros_like(I_signal)

        dt_steady=1e-11
        t_steady_end=10e-9
        t_steady=np.arange(0,t_steady_end+dt_steady/2,dt_steady)

        N[:,0],Np[:,0]= self.steady_states(t_steady,I_bias,lastonly=True)  # 複数の信号を一括処理

        dt=t[1]
        for ii in range(len(t)-1):
            g=          self.g0/(1+self.epsg*Np[:,ii]) *np.log((N[:,ii]+self.Ns)/(self.Ntr+self.Ns))
            N_gen=      self.eff_i*I_signal[:,ii]/(self.q*self.Va) *dt 
            N_red=      (self.A*N[:,ii] +self.B*N[:,ii]**2 +self.C*N[:,ii]**3 +self.vg*g*Np[:,ii]) *dt
            N[:,ii+1]=  np.max([np.zeros(len(N)),N[:,ii]+N_gen-N_red],axis=0)

            Np_gen=     (self.gamma_qw*self.vg*g*Np[:,ii]+ self.gamma_qw*self.b_sp*self.B*N[:,ii]**2)*dt
            Np_red=     self.vg*(self.loss_i+self.loss_r)*Np[:,ii] *dt
            Np[:,ii+1]= np.max([np.zeros(len(N)),Np[:,ii]+Np_gen-Np_red],axis=0)

        if log==True:#保存フラグ
            save("out/2_sim_in.csv",np.vstack((t*1e9,I_signal)).T)
            save("out/2_sim_N.csv",np.vstack((t*1e9,N)).T)
            save("out/2_sim_Np.csv",np.vstack((t*1e9,Np)).T)

        if len(I_signal)==1:
            N=N.reshape(-1)
            Np=Np.reshape(-1)
        return N,Np

