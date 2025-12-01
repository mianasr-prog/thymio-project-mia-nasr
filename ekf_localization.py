# ekf_localization.py

import numpy as np


class EKFLocalization:
    """
    EKF pour un robot différentiel (Thymio) en unités millimètres.

    État :
        mu = [x_mm, y_mm, theta_rad, vx_mm_s, vy_mm_s, w_rad_s]

    Entrées :
        vL, vR : vitesses roues gauche/droite en mm/s
        dt     : pas de temps en seconde

    Mesure (caméra) :
        x_cam_mm, y_cam_mm, theta_cam_rad
    """

    def __init__(self, axle_length, x0=0.0, y0=0.0, theta0=0.0):
        # L : entraxe des roues en mm
        self.L = axle_length

        # État initial
        self.mu = np.array([x0, y0, theta0, 0.0, 0.0, 0.0], dtype=float)

        # Covariance initiale (mm^2, rad^2, (mm/s)^2, (rad/s)^2)
        self.Sigma = np.diag([
            100.0,                       # x (mm^2)
            100.0,                       # y
            (np.deg2rad(10.0))**2,       # theta
            50.0,                        # vx
            50.0,                        # vy
            0.1                          # w
        ])

        # Bruit de processus Q (tunable)
        self.Q = np.diag([
            1.0,                          # x
            1.0,                          # y
            (np.deg2rad(1.0))**2,         # theta
            5.0,                          # vx
            5.0,                          # vy
            0.05                          # w
        ])

        # Bruit de mesure R (caméra)
        # On suppose env. 5 mm d'incertitude et 3° sur l'angle
        self.R = np.diag([
            25.0,                         # x (5 mm)^2
            25.0,                         # y
            (np.deg2rad(3.0))**2          # theta
        ])

    @staticmethod
    def wrap(a):
        """Normalise un angle dans [-pi, pi]."""
        return (a + np.pi) % (2 * np.pi) - np.pi

    # ------------------------------------------------------------------
    #                           PREDICT
    # ------------------------------------------------------------------
    def predict(self, vL, vR, dt):
        """
        Étape de prédiction de l'EKF.

        vL, vR : vitesses des roues en mm/s
        dt     : pas de temps en s
        """
        x, y, th, vx, vy, w = self.mu

        # Vitesse linéaire et angulaire du robot (en mm/s et rad/s)
        v = 0.5 * (vL + vR)       # mm/s
        wR = (vR - vL) / self.L   # rad/s

        # Composantes de vitesse en repère monde
        vx = v * np.cos(th)       # mm/s
        vy = v * np.sin(th)       # mm/s
        w = wR                    # rad/s

        # Intégration (modèle non-linéaire)
        x_p  = x + vx * dt
        y_p  = y + vy * dt
        th_p = self.wrap(th + w * dt)

        mu_bar = np.array([x_p, y_p, th_p, vx, vy, w], dtype=float)

        # Jacobienne F = df/dmu (linéarisation autour de l'état courant)
        F = np.zeros((6, 6))

        # x' = x + vx*dt ; vx = v*cos(th)
        F[0, 0] = 1.0
        F[0, 2] = -v * np.sin(th) * dt
        F[0, 3] = dt

        # y' = y + vy*dt ; vy = v*sin(th)
        F[1, 1] = 1.0
        F[1, 2] = v * np.cos(th) * dt
        F[1, 4] = dt

        # th' = th + w*dt
        F[2, 2] = 1.0
        F[2, 5] = dt

        # vx = v*cos(th)
        F[3, 2] = -v * np.sin(th)

        # vy = v*sin(th)
        F[4, 2] = v * np.cos(th)

        # w dépend des entrées, pas de l'état → dérivée ≈ 1 sur w
        F[5, 5] = 1.0

        # Propagation de la covariance
        Sigma_bar = F @ self.Sigma @ F.T + self.Q

        # Mise à jour de la prédiction
        self.mu = mu_bar
        self.Sigma = Sigma_bar

    # ------------------------------------------------------------------
    #                           UPDATE
    # ------------------------------------------------------------------
    def update(self, x_cam, y_cam, th_cam):
        """
        Étape de mise à jour (correction) avec la mesure caméra.

        x_cam, y_cam en mm, th_cam en rad.
        """
        z = np.array([x_cam, y_cam, th_cam])

        # h(mu) = [x, y, theta]
        H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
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
        """Retourne l'état complet [x_mm, y_mm, theta_rad, vx_mm_s, vy_mm_s, w_rad_s]."""
        return self.mu
