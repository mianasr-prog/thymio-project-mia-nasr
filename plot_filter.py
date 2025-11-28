import numpy as np
import matplotlib.pyplot as plt

data = np.load("traj_test_ekf.npz")

cam = data["cam"]
ekf = data["ekf"]

plt.figure()

if cam.size > 0:
    plt.plot(cam[:, 0], cam[:, 1], "--", label="Caméra (sans filtre)")

if ekf.size > 0:
    plt.plot(ekf[:, 0], ekf[:, 1], label="EKF (filtré)")

plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.title("Trajectoire caméra vs EKF")
plt.legend()
plt.axis("equal")
plt.grid(True)
plt.show()