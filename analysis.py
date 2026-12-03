"""Post-processing: sanity checks and performance metrics."""
import numpy as np


def constraint_drift(X):
    """How far q leaves the unit sphere and R leaves SO(3) during integration."""
    q = X[:, 6:9]
    R = X[:, 12:21].reshape(-1, 3, 3)
    q_err = np.abs(np.linalg.norm(q, axis=1) - 1.0)
    R_err = np.linalg.norm(np.einsum("nji,njk->nik", R, R) - np.eye(3), axis=(1, 2))
    return {"q_norm_err_max": q_err.max(), "R_orth_err_max": R_err.max()}


def summarize(res, name=""):
    drift = constraint_drift(res["X"])
    print(f"--- {name} ---")
    print("solver success:      ", res["success"])
    print("min cable tension:   ", f"{res['TL'].min():.4f} N (must be > 0)")
    print("max | |q| - 1 |:     ", f"{drift['q_norm_err_max']:.2e}")
    print("max ||R^T R - I||:   ", f"{drift['R_orth_err_max']:.2e}")