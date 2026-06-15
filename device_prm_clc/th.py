import numpy as np
import matplotlib.pyplot as plt

"""
Ith-L特性をプロット。各wについて
準パラメータとして、反射率、閉じ込め係数、量子井戸数
"""

# 単位の定義 (cm基準)
um = 1e-4
nm = 1e-7

# 固定パラメータ
a_i = 5            # 内部損失 [cm^-1]
R = 0.99           # 反射率
gamma_xy = 0.1     # 閉じ込め係数
d_qw = 5 * 8 * nm  # 活性層全厚 [cm]
g0 = 1800          # 利得係数 [cm^-1]
N_tr = 1.8e18      # 透明化キャリア密度 [cm^-3]
N_s = -0.4e18      # パラメータ [cm^-3]
q = 1.602e-19      # 電子電荷 [C]
ita_i = 0.9        # 内部量子効率
B = 1e-10          # 再結合係数 [cm^3/s]

# 計算範囲の設定
Lmin=100*um
Lmax=500*um
L_list = np.linspace(Lmin, Lmax, 200)  # 共振器長 L: 200um から 1500um
w_values = [2 * um, 5 * um, 10 * um, 100 * um]   # 離散的なストライプ幅 w

# プロットの作成
plt.figure(figsize=(8, 6))

for w in w_values:
    # 鏡面損失 a_m と 閾値利得 g_th の計算
    a_m = (1 / L_list) * np.log(1 / R)
    g_th = (a_i + a_m) / gamma_xy
    
    # 閾値キャリア密度 N_th の計算
    N_th = (N_tr + N_s) * np.exp(g_th / g0) - N_s
    
    # 体積 V と 閾値電流 I_th の計算
    V = L_list * w * d_qw
    I_th = q * V * B * (N_th**2) / ita_i
    
    # プロット (単位を mA に変換)
    plt.plot(L_list / um, I_th * 1000, label=f'w = {w/um:.0f} $\mu$m')

# グラフ装飾
plt.xlabel('Cavity Length $L$ [$\mu$m]')
plt.ylabel('Threshold Current $I_{th}$ [mA]')
plt.title('$I_{th} - L$ Characteristics for various $w$')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.xlim(Lmin/um, Lmax/um)
plt.ylim(0, None)
plt.show()