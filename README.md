# 2D Kalman Filter for IMU and AVL Sensor Fusion

This module implements a **Kalman Filter (KF)** that fuses **IMU** (accelerometer and gyroscope) measurements with **AVL** (`pred_easting`, `pred_northing`) position estimates in a 2D (**Easting / Northing**) plane. It applies a **chi-square gating test** to reject outlier measurements and exports a comparison against dead reckoning (IMU-only) and AVL-only positioning to `KF_results.csv`.

---

## System Architecture and Workflow

1. **Orientation and Horizontal Acceleration:**
   - Computes the initial rotation matrix `R` from initial `roll`, `pitch`, and `yaw` angles using the `T_ENU_NED` transformation matrix.
   - Projects acceleration (`f`) onto the horizontal plane (`E`, `N`) as `a_h`.
2. **State-Space Model:**
   - Uses a 4-dimensional state vector:
     ```text
      x_k = [ E_k,  N_k,  vE_k,  vN ]
   - Runs a discrete-time prediction step (`prediction`) using state transition matrix `F` and control input matrix `B`.
<img width="2100" height="1500" alt="KF_results" src="https://github.com/user-attachments/assets/4d106ccd-04a1-45cd-bc67-386f9e564e82" />

> **Note:** Although `SIGMA_B_RW` and `P0_BIAS` are defined as constants at the top of the script, bias is not yet included as a state variable in the current 4-state (`[E, N, vE, vN]`) model.

---

