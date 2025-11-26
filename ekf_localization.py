# ekf_localization.py

import numpy as np

class EKFLocalization:
    """
    EKF for a differential-drive robot.
    State vector:
        mu = [x, y, theta, vx, vy, w]

    Inputs:
        vL, vR : wheel speeds (m/s)
        dt     : time step (s)

    Measurement (camera):
        x_cam, y_cam, theta_cam
    """

    def __init__(self, axle_length, x0=0.0, y0=0.0, theta0=0.0):
        self.L = axle_length

        # Initial state: position and orientation known, velocities = 0
        self.mu = np.array([x0, y0, theta0, 0.0, 0.0, 0.0], dtype=float)

        # Initial covariance
        self.Sigma = np.diag([
            0.5, 0.5, 0.3,     # x, y, theta
            0.1, 0.1, 0.1      # vx, vy, w
        ])

        # Process noise
        self.Q = np.diag([
            1e-4, 1e-4, 1e-4,    # x, y, theta
            1e-3, 1e-3, 1e-3     # vx, vy, w
        ])

        # Measurement noise (camera: only x,y,theta)
        self.R = np.diag([
            1e-3, 1e-3, 1e-3
        ])

    @staticmethod
    def wrap(a):
        return (a + np.pi) % (2*np.pi) - np.pi

    # ----------------------------------------------------------------------
    #                            P R E D I C T
    # ----------------------------------------------------------------------
    def predict(self, vL, vR, dt):

        x, y, th, vx, vy, w = self.mu

        # Convert wheel speeds to robot frame velocity
        v  = 0.5 * (vL + vR)
        wR = (vR - vL) / self.L

        # Convert to global velocities
        vx = v * np.cos(th)
        vy = v * np.sin(th)
        w  = wR

        # --- Non-linear motion model ---
        x_p  = x + vx * dt
        y_p  = y + vy * dt
        th_p = self.wrap(th + w * dt)

        mu_bar = np.array([x_p, y_p, th_p, vx, vy, w])

        # --- Jacobian F = df/dmu ---
        F = np.array([
            [1, 0, -vx*dt*np.sin(th),   dt,     0,   0],
            [0, 1,  vy*dt*np.cos(th),    0,    dt,   0],
            [0, 0,             1,        0,     0,  dt],
            [0, 0, -v*np.sin(th),        0,     0,   0],
            [0, 0,  v*np.cos(th),        0,     0,   0],
            [0, 0,             0,        0,     0,   1]
        ])

        # Covariance update
        Sigma_bar = F @ self.Sigma @ F.T + self.Q

        # Save prediction
        self.mu = mu_bar
        self.Sigma = Sigma_bar

    # ----------------------------------------------------------------------
    #                            U P D A T E
    # ----------------------------------------------------------------------
    def update(self, x_cam, y_cam, th_cam):

        z = np.array([x_cam, y_cam, th_cam])

        # h(x) = [x, y, theta]
        H = np.array([
            [1,0,0,0,0,0],
            [0,1,0,0,0,0],
            [0,0,1,0,0,0]
        ])

        z_pred = H @ self.mu
        y = z - z_pred
        y[2] = self.wrap(y[2])

        S = H @ self.Sigma @ H.T + self.R
        K = self.Sigma @ H.T @ np.linalg.inv(S)

        self.mu = self.mu + K @ y
        self.mu[2] = self.wrap(self.mu[2])

        I = np.eye(6)
        self.Sigma = (I - K @ H) @ self.Sigma

    def get_state(self):
        return self.mu
