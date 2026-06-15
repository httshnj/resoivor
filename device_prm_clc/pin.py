import numpy as np
import matplotlib.pyplot as plt


def calculate_algaas_fermi(x, T, concentration, dopant_type='n'):
    """
    Al(x)Ga(1-x)As のフェルミ準位を計算する (ボルツマン近似)
    
    Parameters:
    x : float (0.0 - 1.0) - Al組成比
    T : float - 温度 [K]
    concentration : float - ドーピング濃度 [cm^-3]
    dopant_type : str - 'n' (電子) または 'p' (正孔)
    
    Returns:
    dict : 計算結果 (Eg, Ef_relative_to_band_edge)
    """
    # 定数
    k_B = 8.617333262145e-5  # ボルツマン定数 [eV/K]
    m0 = 9.10938356e-31      # 電子静止質量 [kg]
    h = 6.62607015e-34       # プランク定数 [J*s]
    k_B_SI = 1.380649e-23    # ボルツマン定数 [J/K]

    # 1. バンドギャップ Eg [eV] の計算 (300K近似)
    # 直接遷移(Gamma)と間接遷移(X)のうち小さい方
    Eg_gamma = 1.424 + 1.247 * x
    Eg_x = 1.900 + 0.125 * x + 0.143 * (x**2)
    Eg = min(Eg_gamma, Eg_x)

    # 2. 有効質量の計算 (m*/m0)
    # 組成 x による変化を考慮 (一般的な近似式)
    me_star = (0.063 + 0.083 * x)  # Gamma谷の電子
    mh_star = (0.51 + 0.25 * x)    # 重い正孔の寄与が支配的とする近似

    # 3. 有効状態密度 Nc, Nv [cm^-3] の計算
    # 式: 2 * (2 * pi * m* * kB * T / h^2)^(3/2)
    def calculate_N(m_star, temp):
        N_m3 = 2 * ((2 * np.pi * (m_star * m0) * k_B_SI * temp) / (h**2))**(1.5)
        return N_m3 * 1e-6 # m^-3 -> cm^-3 変換

    Nc = calculate_N(me_star, T)
    Nv = calculate_N(mh_star, T)

    # 4. フェルミ準位 Ef の計算
    # バンド端 (Ec または Ev) からの相対距離を計算
    if dopant_type == 'n':
        # Ef = Ec - kT * ln(Nc/n)
        dist_from_ec = k_B * T * np.log(Nc / concentration)
        Ef_from_ev = Eg - dist_from_ec
        label = "Ec - Ef"
        value = dist_from_ec
    else:
        # Ef = Ev + kT * ln(Nv/p)
        dist_from_ev = k_B * T * np.log(Nv / concentration)
        Ef_from_ev = dist_from_ev
        label = "Ef - Ev"
        value = dist_from_ev

    return {
        "x": x,
        "Eg": round(Eg, 4),
        "Nc": f"{Nc:.2e}",
        "Nv": f"{Nv:.2e}",
        "Ef_from_Ev": round(Ef_from_ev, 4),
        "Band_Edge_Dist_Label": label,
        "Band_Edge_Dist_Value": round(value, 4)
    }

# --- 実行例 ---
x_value = 0.3      # Al組成 30%
temp_k = 300       # 室温
n_conc = 0.5e18      # 10^18 cm^-3 (n型)
p_conc = 0.5e18      # 10^18 cm^-3 (p型)

res_n = calculate_algaas_fermi(x_value, temp_k, n_conc, 'n')
res_p = calculate_algaas_fermi(x_value, temp_k, p_conc, 'p')

print(f"--- AlGaAs (x={x_value}) @ {temp_k}K ---")
print(f"Bandgap Eg: {res_n['Eg']} eV")
print(f"n型 (1e18): {res_n['Band_Edge_Dist_Label']} = {res_n['Band_Edge_Dist_Value']} eV")
print(f"p型 (1e18): {res_p['Band_Edge_Dist_Label']} = {res_p['Band_Edge_Dist_Value']} eV")