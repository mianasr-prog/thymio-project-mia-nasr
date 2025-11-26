# localization_filter.py

import numpy as np
from ekf_localization import EKFLocalization

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

class LocalizationFilter:
    """
    Wrapper to combine:
        - EKF prediction using wheel speeds
        - EKF update using camera
        - Kidnapping detection
    """

    def __init__(self, axle_length,
                 dist_threshold=0.4,
                 angle_threshold=0.7,
                 x0=0.0, y0=0.0, theta0=0.0):

        self.ekf = EKFLocalization(axle_length, x0, y0, theta0)
        self.dist_th = dist_threshold
        self.angle_th = angle_threshold

    # ------------------------------------------------------------------
    def step(self, vL, vR, dt, camera_pose=None):

        # --- prediction with wheel speeds ---
        self.ekf.predict(vL, vR, dt)

        # no camera → prediction only
        if camera_pose is None:
            return self.ekf.get_state()

        # camera available
        x_cam, y_cam, th_cam = camera_pose
        x_pred, y_pred, th_pred, *_ = self.ekf.get_state()

        # kidnapping detection
        dist = np.hypot(x_pred - x_cam, y_pred - y_cam)
        dth  = abs(wrap(th_pred - th_cam))

        if dist > self.dist_th or dth > self.angle_th:
            print("\n[EKF] KIDNAPPING DETECTED → HARD RESET\n")
            # reset on camera pose
            self.ekf.mu = np.array([x_cam, y_cam, th_cam, 0, 0, 0], dtype=float)
            self.ekf.Sigma = self.ekf.R.copy()
        else:
            # EKF update
            self.ekf.update(x_cam, y_cam, th_cam)

        return self.ekf.get_state()

