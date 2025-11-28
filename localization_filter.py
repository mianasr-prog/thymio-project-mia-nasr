# localization_filter.py

from ekf_localization import EKFLocalization


class LocalizationFilter:
    """
    Wrapper très simple autour de l'EKF :

      - prédiction avec les vitesses de roues (vL, vR, dt)
      - correction avec la mesure caméra si disponible

    Les unités doivent être cohérentes avec EKFLocalization :
      - positions en mm
      - vitesses en mm/s
      - angles en radians
    """

    def __init__(
        self,
        axle_length,
        x0=0.0,
        y0=0.0,
        theta0=0.0
    ):
        # EKF en mm (voir ekf_localization.py)
        self.ekf = EKFLocalization(axle_length, x0, y0, theta0)

    # ------------------------------------------------------------------
    def step(self, vL, vR, dt, camera_pose=None):
        """
        Effectue une étape de filtre :

          1) prédiction avec vL, vR, dt
          2) si camera_pose n'est pas None -> update avec caméra

        vL, vR : vitesses roues en mm/s
        dt     : pas de temps en s
        camera_pose : (x_mm, y_mm, theta_rad) ou None
        """

        # 1) PREDICTION
        self.ekf.predict(vL, vR, dt)

        # 2) CORRECTION (si on a une mesure caméra)
        if camera_pose is not None:
            x_cam, y_cam, th_cam = camera_pose
            self.ekf.update(x_cam, y_cam, th_cam)

        # 3) Retourner l'état complet
        return self.ekf.get_state()