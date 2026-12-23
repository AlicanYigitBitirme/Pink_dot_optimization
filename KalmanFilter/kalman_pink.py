import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent        # ...\Bitirme\KalmanFilter
PROJECT_DIR = BASE_DIR.parent                   # ...\Bitirme

# Data file locations
IMU_CSV   = PROJECT_DIR / "Data" / "imu_sim_lci1.csv"
AVL_CSV   = PROJECT_DIR / "Data" / "results_sp_lg.csv"     # SARI nokta (SP+LG)
QUERY_CSV = PROJECT_DIR / "Data" / "query.csv"              # irtifa (AGL için)
OUT_CSV   = BASE_DIR / "KF_pink_results.csv"

SIGMA_A    = 0.05     # ivme girdisinin beyaz gürültüsü (m/s²)
SIGMA_B_RW = 0.002    # bias rastgele yürüyüşü (m/s² /√s)
SIGMA_Z    = 6.0      # pembe nokta ölçüm hatası (m, 1σ)
KAPI       = 13.8
KURTARMA_S = 10.0
P0_POS, P0_VEL, P0_BIAS = 1.0, 0.1, 0.02

# --- pembe nokta / bias yönelimi (RLS) ---
ZEMIN0_M     = 250.0         # zemin yüksekliği başlangıç tahmini (m); RLS ile güncellenir
P0_ZEMIN_M   = 100.0         # zemin başlangıç belirsizliği (m, 1σ)
P0_DELTA_DEG = 3.0           # bias yönelimi başlangıç belirsizliği (derece, 1σ)
TAU_RLS      = 20.0          # RLS unutma zaman sabiti (s)
LAMBDA_MIN   = 0.90          # P_theta şişmesini sınırlamak için alt sınır
PINK_INIT    = "sari"        # "sari": p0 = s0 (kamera başta tam aşağı bakıyor sayılır)
                             # "sifir": δ0 = 0 (sadece uçağın yönelimi)
REFERANS     = "oncesi"      # "oncesi": x̂⁻ (ölçümden önce, IMU tahmini)  |  "sonrasi": x̂⁺ (ölçümden sonra)

T_ENU_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
EZ = np.array([0.0, 0.0, 1.0])

def R_euler(roll, pitch, yaw):
    return T_ENU_NED @ Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()


def pink_dot(s, R, alt, theta):
    """Pembe nokta: sarı − kayma. θ = (δx, δy, zemin): kamera ekseni = R · R_b(δ) · e_z, AGL = irtifa − zemin."""
    c = R @ Rot.from_rotvec([theta[0], theta[1], 0.0]).as_matrix() @ EZ
    return s - (alt - theta[2]) * np.array([c[0] / -c[2], c[1] / -c[2]])


def pink_jacobian(s, R, alt, theta, h=(1e-5, 1e-5, 0.1)):
    """∂p/∂θ (2x3), sayısal türev."""
    p0 = pink_dot(s, R, alt, theta)
    J = np.zeros((2, 3))
    for i in range(3):
        tt = theta.copy(); tt[i] += h[i]
        J[:, i] = (pink_dot(s, R, alt, tt) - p0) / h[i]
    return J


def main():
    imu_csv   = sys.argv[1] if len(sys.argv) > 1 else IMU_CSV
    avl_csv   = sys.argv[2] if len(sys.argv) > 2 else AVL_CSV
    query_csv = sys.argv[3] if len(sys.argv) > 3 else QUERY_CSV
    out_csv   = sys.argv[4] if len(sys.argv) > 4 else OUT_CSV

    d = pd.read_csv(imu_csv)
    T = float(np.median(np.diff(d.t)))
    n = len(d)
    f = d[["ax", "ay", "az"]].values # imu data
    w = d[["gx", "gy", "gz"]].values # gyro data
    alt = pd.read_csv(query_csv).set_index("name").loc[d.name, "altitude"].values

    avl = pd.read_csv(avl_csv)
    avl = avl[avl.status == "SUCCESS"][["name", "pred_easting", "pred_northing"]]
    avl = d[["name"]].merge(avl, on="name", how="left")
    s_all = avl[["pred_easting", "pred_northing"]].values      # SARI noktalar
    has_z = ~np.isnan(s_all[:, 0])

    # uçağın yönelimi (jiroskop entegrasyonu) ve dünya ekseninde ivme
    R = R_euler(d.roll[0], d.pitch[0], d.yaw[0])
    a_h = np.zeros((n, 2)); R_all = np.zeros((n, 3, 3))
    for k in range(n):
        R_all[k] = R
        a_h[k] = (R @ f[k])[:2]
        R = R @ Rot.from_rotvec(w[k] * T).as_matrix()

    # System Model
    # x = [E, N, vE, vN, bE, bN]
    F = np.array([[1, 0, T, 0, -0.5 * T**2, 0],
                  [0, 1, 0, T, 0, -0.5 * T**2],
                  [0, 0, 1, 0, -T, 0],
                  [0, 0, 0, 1, 0, -T],
                  [0, 0, 0, 0, 1, 0],
                  [0, 0, 0, 0, 0, 1]], dtype=float)
    B = np.array([[0.5 * T**2, 0],
                  [0, 0.5 * T**2],
                  [T, 0],
                  [0, T],
                  [0, 0],
                  [0, 0]], dtype=float)
    H = np.zeros((2, 6))
    H[0, 0] = H[1, 1] = 1

    # Noise covariance matrices
    G = np.zeros((6, 2))
    G[0, 0] = G[1, 1] = 0.5 * T**2
    G[2, 0] = G[3, 1] = T
    Q = G @ G.T * SIGMA_A**2
    Q[4, 4] = Q[5, 5] = SIGMA_B_RW**2 * T
    Rz = np.eye(2) * SIGMA_Z**2
    P = np.diag([P0_POS**2] * 2 + [P0_VEL**2] * 2 + [P0_BIAS**2] * 2)

    x = np.array([d.E[0], d.N[0], d.vE[0], d.vN[0], 0.0, 0.0]) # initial state (bias = 0)

    # --- θ = (δx, δy, zemin): bias yönelimi (gövdeye göre küçük dönme, rad) + zemin yüksekliği (m) ---
    k0 = int(np.argmax(has_z))                     # ilk sarı nokta
    if PINK_INIT == "sari":
        # p0 = s0 olacak şekilde: kamera ekseni tam aşağı (−U) baksın → R0·R_b(δ0)·e_z = (0,0,−1)
        v = R_all[k0].T @ np.array([0.0, 0.0, -1.0])           # aşağı yön, gövde ekseninde
        rv = Rot.align_vectors([v], [EZ])[0].as_rotvec()
        theta = np.array([rv[0], rv[1], ZEMIN0_M])
    else:
        theta = np.array([0.0, 0.0, ZEMIN0_M])
    P_theta = np.diag([np.radians(P0_DELTA_DEG)**2] * 2 + [P0_ZEMIN_M**2])

    # dead reckoning (for plotting)
    x_dr = x[:4].copy()

    data_log = []
    n_kabul = n_red = 0
    son_kabul = d.t[0]
    son_rls_t = d.t[0]
    for k in range(n):
        state = "only_prediction"
        rls_updated = False
        pink = np.array([np.nan, np.nan])
        if has_z[k]:  # if AVL measurement is available
            # (1) pembe nokta: o ana kadarki bias yönelimiyle
            pink = pink_dot(s_all[k], R_all[k], alt[k], theta)
            x_once = x[:2].copy(); P_once = P[:2, :2].copy()

            # (2) Kalman güncellemesi, ölçüm = pembe nokta
            nu = pink - H @ x
            S = H @ P @ H.T + Rz
            d2 = float(nu @ np.linalg.solve(S, nu))
            if KURTARMA_S is not None and d2 > KAPI and d.t[k] - son_kabul > KURTARMA_S:
                P[0, 0] += nu[0]**2; P[1, 1] += nu[1]**2
                P[2, 2] += 1.0;      P[3, 3] += 1.0
                S = H @ P @ H.T + Rz
                d2 = float(nu @ np.linalg.solve(S, nu))
            if d2 <= KAPI:
                K = P @ H.T @ np.linalg.inv(S)
                x = x + K @ nu
                P = (np.eye(6) - K @ H) @ P
                state, n_kabul = "measurement", n_kabul + 1
                son_kabul = d.t[k]

                # (3) θ = (δx, δy, zemin): zaman tabanlı unutma (10 s) + RLS adımı
                if REFERANS == "oncesi":
                    x_ref, P_ref = x_once, P_once            # x̂⁻: bu ölçümü görmemiş
                else:
                    x_ref, P_ref = x[:2].copy(), P[:2, :2]   # x̂⁺: bu ölçümü görmüş
                dt_rls = max(float(d.t[k] - son_rls_t), T)
                lam = float(np.clip(np.exp(-dt_rls / TAU_RLS), LAMBDA_MIN, 1.0))
                P_theta = P_theta / lam
                son_rls_t = d.t[k]

                eps = x_ref - pink                            # amaç: x̂ − pembe nokta
                Jd = pink_jacobian(s_all[k], R_all[k], alt[k], theta)
                Sd = Jd @ P_theta @ Jd.T + Rz + P_ref         # artık gürültüsü: ölçüm + Kalman belirsizliği
                Gd = P_theta @ Jd.T @ np.linalg.inv(Sd)
                theta = theta + Gd @ eps                      # (4) bias yönelimi ve zemin güncellendi
                P_theta = (np.eye(3) - Gd @ Jd) @ P_theta
                rls_updated = True
            else:
                state, n_red = "rejected", n_red + 1

        sigma_theta_deg = np.degrees(np.sqrt(np.diag(P_theta[:2, :2])))
        data_log.append([
            d.name[k], d.t[k], x[0], x[1], x[2], x[3], x[4], x[5],
            x_dr[0], x_dr[1], np.sqrt(P[0, 0] + P[1, 1]),
            pink[0], pink[1],
            np.degrees(theta[0]), np.degrees(theta[1]), theta[2],
            sigma_theta_deg[0], sigma_theta_deg[1], np.sqrt(P_theta[2, 2]),
            rls_updated, state,
        ])
        # prediction
        x = F @ x + B @ a_h[k]
        P = F @ P @ F.T + Q
        x_dr = np.array([x_dr[0] + x_dr[2] * T + 0.5 * a_h[k, 0] * T**2,
                         x_dr[1] + x_dr[3] * T + 0.5 * a_h[k, 1] * T**2,
                         x_dr[2] + a_h[k, 0] * T, x_dr[3] + a_h[k, 1] * T])

    o = pd.DataFrame(data_log, columns=[
        "name", "t", "E_fuz", "N_fuz", "vE_fuz", "vN_fuz", "bE_fuz", "bN_fuz",
        "E_imu", "N_imu", "sigma_pos", "E_pink", "N_pink",
        "delta_x_deg", "delta_y_deg", "zemin_m",
        "sigma_delta_x_deg", "sigma_delta_y_deg", "sigma_zemin_m",
        "rls_updated", "state",
    ])
    o["E_real"], o["N_real"] = d.E.values, d.N.values
    o["E_sari"], o["N_sari"] = s_all[:, 0], s_all[:, 1]
    o["err_fuz"]  = np.hypot(o.E_fuz - o.E_real, o.N_fuz - o.N_real)
    o["err_imu"]  = np.hypot(o.E_imu - o.E_real, o.N_imu - o.N_real)
    o["err_sari"] = np.hypot(o.E_sari - o.E_real, o.N_sari - o.N_real)
    o["err_pink"] = np.hypot(o.E_pink - o.E_real, o.N_pink - o.N_real)
    o.to_csv(out_csv, index=False, encoding="utf-8-sig")

    def logger(e):
        e = e.dropna()
        return f"medyan {e.median():7.2f} m | RMSE {np.sqrt((e**2).mean()):8.2f} m | %95 {e.quantile(.95):8.2f} m | max {e.max():8.2f} m"

    print(f"IMU: {imu_csv}\nAVL (sarı): {avl_csv}\nPINK_INIT={PINK_INIT}, REFERANS={REFERANS}, TAU_RLS={TAU_RLS}s")
    print(f"{n} frame ({n * T:.0f} s). Frames with AVL measurements: {has_z.sum()} (%{100 * has_z.mean():.1f})"
          f" → AVL_measurement {n_kabul}, not_AVL_measurement {n_red}")
    print(f"Only sarı      : {logger(o.err_sari)}")
    print(f"Pembe nokta    : {logger(o.err_pink)}")
    print(f"Only IMU       : {logger(o.err_imu)}")
    print(f"Fusion         : {logger(o.err_fuz)}")
    print(f"Son kestirim: δx {np.degrees(theta[0]):+.2f}°, δy {np.degrees(theta[1]):+.2f}°, zemin {theta[2]:.1f} m (σ {np.sqrt(P_theta[2,2]):.1f} m)")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()