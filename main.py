from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from tdmclient import ClientAsync

import asyncio
import time  # [EKF] utilisé pour mesurer le temps entre deux boucles (dt)

from localization_filter import LocalizationFilter  # [EKF] on importe ton filtre de localisation


class Main:

    def __init__(self):
        # Arena corner coordinates (ArUco marker positions)
        # TODO: update these when arena is defined
        self.world_points = {
            0: (0, 0),
            1: (1916, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }
        
        # Initialize vision system (blocks until arena, robot, obstacles detected)
        self.vision = Vision(self.world_points)
        self.vision.update()
        
        # Get initial positions
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose
        self.obstacles_coord = self.vision.obstacles

        # Log detected positions
        print(f"Robot: {self.robot_coord}")
        print(f"Goal: {self.goal_coord}")
        print(f"Obstacles: {len(self.obstacles_coord)} detected")

        # Validate required data
        if not self.robot_coord:
            raise RuntimeError("Robot not detected! Make sure markers 10 and 11 are visible.")
        if not self.goal_coord:
            raise RuntimeError("Goal not detected! Make sure the green goal marker is visible.")
        if not self.obstacles_coord:
            print("Warning: No obstacles detected. Proceeding with empty obstacle list.")
            self.obstacles_coord = []

        # Initialize path planner and compute global path
        self.planner = PathPlanner(
            self.obstacles_coord,
            (self.robot_coord[0], self.robot_coord[1]),
            self.goal_coord,
            self.robot_coord[2],
            self.world_points,
            robot_radius=220
        )

        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph,self.edges)
        print(f"Path computed: {len(self.path)} waypoints")
        
        self.planner.draw(self.edges, self.path)
        
        # Pass path to vision for visualization
        self.vision.set_global_path(self.path)

        # Initialize local navigator
        self.local_nav = LocalNavigator()

        # ---------------------------
        # [EKF] Initialisation du filtre de localisation
        # On utilise la pose initiale venant de la caméra comme état initial du filtre.
        # axle_length=0.15 : entraxe (distance entre les roues) en mètres.
        # ---------------------------
        self.loc_filter = LocalizationFilter(
            axle_length=0.15,
            x0=self.robot_coord[0],
            y0=self.robot_coord[1],
            theta0=self.robot_coord[2],
        )

        # [EKF] On mémorise l'instant courant pour calculer dt à chaque itération de la boucle.
        self.last_time = time.time()

    async def connect_robot(self):
        """Connect to robot via TDMclient."""
        print("Connecting to robot...")

        self.client = ClientAsync()
        self.node = await self.client.wait_for_node()

        try:
            await self.node.lock()
            print("Robot locked and ready!")
        except Exception:
            print("Robot already busy. Cannot lock.")
            return False

        # Wait for required variables
        await self.node.wait_for_variables({"prox.horizontal"})
        await self.node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
        await self.node.wait_for_variables({"prox.ground.reflected"})

        return True

    async def cleanup(self):
        """Stop motors and unlock node on exit."""
        print("\nCleaning up...")
        try:
            if hasattr(self, 'node') and self.node:
                await self.local_nav.stop_motors(self.node)
                print("Motors stopped.")
                await self.node.unlock()
                print("Node unlocked.")
        except Exception as e:
            print(f"Cleanup error: {e}")

    async def run(self):
        """Main navigation loop."""
        if not await self.connect_robot():
            return
            
        print("Starting navigation loop...")

<<<<<<< Updated upstream
        try:
            while True:
                # Update vision
                self.vision.update()
                self.robot_coord = self.vision.robot_pose
                
                if not self.robot_coord:
                    print("Lost robot tracking, waiting...")
                    await asyncio.sleep(0.1)
                    continue

                # Update visualization
                self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)
=======
        while True:
            # 1) Update vision
            self.vision.update()
            cam_pose = self.vision.robot_pose  # [EKF] on garde la pose caméra dans une variable séparée

            # 2) Calcul du dt pour le modèle de mouvement du filtre
            now = time.time()                  # [EKF] temps actuel
            dt = now - self.last_time          # [EKF] durée écoulée depuis la dernière boucle
            self.last_time = now               # [EKF] on met à jour pour la prochaine itération

            # 3) Lecture des vitesses des roues du Thymio (odométrie)
            vL = self.node.v.motor.left.speed   # [EKF] vitesse roue gauche en unités du robot
            vR = self.node.v.motor.right.speed  # [EKF] vitesse roue droite

            # 4) EKF : prédiction (avec vL, vR, dt) + correction (si caméra dispo)
            if cam_pose is not None:
                # [EKF] on fusionne odométrie + caméra
                ekf_state = self.loc_filter.step(
                    vL=vL,
                    v_R=vR if 'v_R' in self.loc_filter.step.__code__.co_varnames else vR,  # au cas où la signature soit v_R
                    dt=dt,
                    camera_pose=cam_pose,
                )
            else:
                # [EKF] pas de caméra -> on se contente de la prédiction avec les roues
                print("Camera pose missing, running on odometry only.")
                ekf_state = self.loc_filter.step(
                    vL=vL,
                    v_R=vR if 'v_R' in self.loc_filter.step.__code__.co_varnames else vR,
                    dt=dt,
                    camera_pose=None,
                )

            # 5) Récupération de l'état estimé par le filtre
            x_est, y_est, theta_est, vx_est, vy_est, w_est = ekf_state  # [EKF] état complet [x,y,θ,vx,vy,w]

            # 6) Pose que l'on donne à la local navigation
            self.robot_coord = (x_est, y_est, theta_est)  # [EKF] la nav locale utilise maintenant la pose filtrée

            # (Optionnel) si tu veux garder un check sur la caméra uniquement :
            # if cam_pose is None:
            #     print("Camera lost, but EKF still running with wheel odometry.")

            # Update visualization (inchangé)
            self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)
>>>>>>> Stashed changes

                # Check if robot is lifted - if so, recompute path when placed back
                was_lifted = await self.local_nav.wait_until_grounded(self.node, self.vision)
                
                if was_lifted:
                    # Robot was moved - wait for stabilization before recomputing path
                    print("Waiting 2 seconds for robot to stabilize...")
                    for _ in range(20):  # 20 x 0.1s = 2 seconds
                        self.vision.update()  # Keep display alive
                        await asyncio.sleep(0.1)
                    
                    # Recompute path from new position
                    self.vision.update()
                    self.robot_coord = self.vision.robot_pose
                    
                    if not self.robot_coord:
                        print("Cannot detect robot after placement, waiting...")
                        await asyncio.sleep(0.1)
                        continue
                    
                    print(f"Recomputing path from new position: {self.robot_coord}")
                    
                    # Recompute path from current position to goal
                    self.planner = PathPlanner(
                        self.obstacles_coord,
                        (self.robot_coord[0], self.robot_coord[1]),
                        self.goal_coord,
                        self.robot_coord[2],
                        self.world_points,
                        robot_radius=220
                    )
                    self.graph, self.edges = self.planner.build_visibility()
                    self.path = self.planner.astar(self.graph, self.edges)
                    print(f"New path computed: {len(self.path)} waypoints")
                    
                    self.planner.draw(self.edges, self.path)
                    self.vision.set_global_path(self.path)

<<<<<<< Updated upstream
                # Perform one navigation step
                status = await self.local_nav.navigate_step(
                    self.node,
                    self.robot_coord,
                    self.path,
                    self.goal_coord
                )
=======
            # Perform one navigation step
            status = await self.local_nav.navigate_step(
                self.node,
                self.robot_coord,   # [EKF] on transmet la pose EKF à la local navigation
                self.path,
                self.goal_coord
            )
>>>>>>> Stashed changes

                if status == 'goal_reached':
                    print("Navigation complete!")
                    break

                await asyncio.sleep(0.1)  # 100ms update rate
        
        except KeyboardInterrupt:
            print("\nCtrl+C pressed!")
        finally:
            await self.cleanup()


if __name__ == "__main__":
    app = Main()
    print("Initialization complete")
    asyncio.run(app.run())

