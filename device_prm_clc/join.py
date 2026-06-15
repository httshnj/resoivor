import numpy as np
import matplotlib.pyplot as plt

# --- パラメータ設定 ---
L = 1200e-9          # デバイス長 (1um)
N = 200              # 分割数
dx = L / N           # メッシュ間隔
x = np.linspace(0, L, N)

# 材料定数 (GaAsに近い値)
eps = 13.1 * 8.854e-12  # 誘電率
q = 1.602e-19           # 電荷素量
ni = 2.1e6 * 1e6        # 真性キャリア密度 [m^-3] (GaAs @300K)
Eg = 1.42               # バンドギャップ [eV]

# ドーピング分布 (左半分p型、右半分n型)
Na = 1e17 * 1e6      # 1e17 cm^-3 を m^-3 に変換
Nd = 1e17 * 1e6
Doping = np.where(x < L/2, -Na, Nd)

# --- ポアソン方程式の数値計算 (反復法) ---
phi = np.zeros(N)    # 電位の初期化
# 境界条件 (平衡状態のフェルミ準位を基準とした電位)
Vt = 0.0259          # 熱電圧 (kT/q)
phi_p = -Vt * np.log(Na / ni)
phi_n = Vt * np.log(Nd / ni)
phi[0], phi[-1] = phi_p, phi_n

# ガウス＝ザイデル法による収束計算
for iteration in range(2000):
    for i in range(1, N-1):
        # キャリア密度 (ボルツマン近似)
        rho = q * (ni * np.exp(-phi[i]/Vt) - ni * np.exp(phi[i]/Vt) + Doping[i])
        # 差分法による電位更新
        phi[i] = 0.5 * (phi[i+1] + phi[i-1] + (dx**2 * rho / eps))

# --- バンド図への変換 ---
Ec = -phi + Eg/2
Ev = -phi - Eg/2
Ef = np.zeros(N) # 平衡状態なのでフェルミ準位は0で一定

# --- 描画 ---
plt.figure(figsize=(8, 5))
plt.plot(x*1e9, Ec, 'b', label='Ec (Conduction Band)')
plt.plot(x*1e9, Ev, 'r', label='Ev (Valence Band)')
plt.plot(x*1e9, Ef, 'k--', label='Ef (Fermi Level)')
plt.title("Calculated Energy Band Diagram (GaAs pn-junction)")
plt.xlabel("Position [nm]")
plt.ylabel("Energy [eV]")
plt.grid(True)
plt.legend()
plt.show()