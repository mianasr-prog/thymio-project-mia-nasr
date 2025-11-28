# localization_filter.py

from ekf_localization import EKFLocalization


class LocalizationFilter:
    """
    Wrapper to combine:
        - EKF prediction using wheel speeds
        - EKF update using camera
    
    Note: Kidnapping is handled externally via ground sensor lift detection in main.py
    """

    def __init__(self, axle_length, x0=0.0, y0=0.0, theta0=0.0):
        self.ekf = EKFLocalization(axle_length, x0, y0, theta0)

    # ------------------------------------------------------------------
    def step(self, vL, vR, dt, camera_pose=None):
        """
        Run one EKF cycle: predict with odometry, update with camera if available.
        """
        # Prediction with wheel speeds
        self.ekf.predict(vL, vR, dt)

        # No camera → prediction only
        if camera_pose is None:
            return self.ekf.get_state()

        # Camera available → EKF update
        x_cam, y_cam, th_cam = camera_pose
        self.ekf.update(x_cam, y_cam, th_cam)

        return self.ekf.get_state()

