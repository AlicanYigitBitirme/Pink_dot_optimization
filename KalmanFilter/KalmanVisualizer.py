import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "KF_pink_results.csv"


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Eski/yeni kolon adı uyumu
    e_meas_col = "E_sari" if "E_sari" in df.columns else "E_avl"
    n_meas_col = "N_sari" if "N_sari" in df.columns else "N_avl"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Kalman Fusion & RLS Parameter Results", fontsize=14, fontweight="bold")

    # 1. 2D Trajectory (Easting - Northing)
    ax = axes[0, 0]
    ax.plot(df["E_real"], df["N_real"], label="Ground Truth (Real)", color="black", linewidth=2)
    ax.plot(df["E_imu"], df["N_imu"], label="IMU Only (DR)", color="tab:orange", linestyle="--", alpha=0.85)
    ax.plot(df["E_fuz"], df["N_fuz"], label="Fusion (KF)", color="tab:blue", linewidth=1.8)

    if "E_pink" in df.columns and "N_pink" in df.columns:
        pink_valid = df.dropna(subset=["E_pink", "N_pink"])
        if not pink_valid.empty:
            ax.plot(pink_valid["E_pink"], pink_valid["N_pink"], ".", markersize=3, color="tab:pink", alpha=0.6, label="Pink Dot")

    avl_valid = df.dropna(subset=[e_meas_col, n_meas_col])
    if not avl_valid.empty:
        ax.scatter(
            avl_valid[e_meas_col],
            avl_valid[n_meas_col],
            s=14,
            color="tab:green",
            alpha=0.55,
            label="AVL Measurements (Yellow dot)",
        )

    rej = df[df["state"] == "rejected"].dropna(subset=[e_meas_col, n_meas_col])
    if not rej.empty:
        ax.scatter(
            rej[e_meas_col],
            rej[n_meas_col],
            s=26,
            facecolors="none",
            edgecolors="tab:red",
            linewidths=1.2,
            label="Rejected AVL (Gating)",
        )

    ax.set_title("2D Trajectory Comparison")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.axis("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    # 2. RLS Parameters Over Time (delta_x_deg, delta_y_deg, zemin_m)
    ax = axes[0, 1]
    t = df["t"]
    ax_z = ax.twinx()

    l1, = ax.plot(t, df["delta_x_deg"], label="delta_x (deg)", color="tab:purple", linewidth=1.6)
    l2, = ax.plot(t, df["delta_y_deg"], label="delta_y (deg)", color="tab:cyan", linewidth=1.6)
    l3, = ax_z.plot(t, df["zemin_m"], label="zemin (m)", color="tab:brown", linestyle="--", linewidth=1.7)

    if {"sigma_delta_x_deg", "sigma_delta_y_deg"}.issubset(df.columns):
        ax.fill_between(
            t,
            df["delta_x_deg"] - df["sigma_delta_x_deg"],
            df["delta_x_deg"] + df["sigma_delta_x_deg"],
            color="tab:purple",
            alpha=0.14,
        )
        ax.fill_between(
            t,
            df["delta_y_deg"] - df["sigma_delta_y_deg"],
            df["delta_y_deg"] + df["sigma_delta_y_deg"],
            color="tab:cyan",
            alpha=0.14,
        )
    if "sigma_zemin_m" in df.columns:
        ax_z.fill_between(
            t,
            df["zemin_m"] - df["sigma_zemin_m"],
            df["zemin_m"] + df["sigma_zemin_m"],
            color="tab:brown",
            alpha=0.14,
        )

    ax.set_title("RLS Parameters Over Time")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Bias Orientation (deg)")
    ax_z.set_ylabel("Ground Elevation zemin (m)")
    ax.grid(True, linestyle=":", alpha=0.6)

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=8)

    # 3. Fusion Error vs. Filter Uncertainty (1-sigma)
    ax = axes[1, 0]
    ax.plot(t, df["err_fuz"], label="Actual Fusion Error (m)", color="tab:blue", linewidth=1.5)
    if "sigma_pos" in df.columns:
        ax.plot(t, df["sigma_pos"], label="KF Position Sigma (m)", color="tab:purple", linestyle="--", linewidth=1.4)
    ax.set_title("Fusion Error vs. Filter Uncertainty")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Meters (m)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    # 4. Measurement Gating States
    ax = axes[1, 1]
    upd = df[df["state"] == "measurement"]
    rej_t = df[df["state"] == "rejected"]
    only_pred = df[df["state"] == "only_prediction"]

    if len(upd) > 0:
        ax.eventplot([upd["t"].values], lineoffsets=1.0, linelengths=0.4, colors="tab:green", label=f"Measurement ({len(upd)})")
    if len(rej_t) > 0:
        ax.eventplot([rej_t["t"].values], lineoffsets=0.0, linelengths=0.4, colors="tab:red", label=f"Rejected ({len(rej_t)})")
    if len(only_pred) > 0:
        ax.eventplot([only_pred["t"].values], lineoffsets=-0.6, linelengths=0.25, colors="gray", alpha=0.45, label=f"Only Prediction ({len(only_pred)})")

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Rejected", "Update"])
    ax.set_ylim(-1.1, 1.7)
    ax.set_xlabel("Time t (s)")
    ax.set_title("Chi-Square Gating Decisions")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    out_img = csv_path.with_suffix(".png")
    plt.savefig(out_img, dpi=150)
    print(f"Plot saved to: {out_img}")
    plt.show()


if __name__ == "__main__":
    main()