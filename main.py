# main.py

from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from tdmclient import ClientAsync

import numpy as np
import matplotlib.pyplot as plt

import asyncio
import time
import math
from localization_filter import LocalizationFilter


def motor_speed_to_mm_s(motor_speed: float) -> float:
    """
    Conversion unités moteur Thymio -> mm/s.
    Approx : 100 -> 32 mm/s  => 1 -> 0.32 mm/s.
    """
    return float(motor_speed) * 0.32


class Main:

    def __init__(self):
        # Arena corner coordinates (ArUco markers) in mm
        self.world_points = {
            0: (0, 0),
            1: (1916, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        # Initialize vision system
        self.vision = Vision(self.world_points)
        self.vision.update()

        # Get initial positions (mm, deg)
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose
        self.obstacles_coord = self.vision.obstacles

        print(f"Robot: {self.robot_coord}")
        print(f"Goal: {self.goal_coord}")
        print(f"Obstacles: {len(self.obstacles_coord)} detected")

        # Basic checks
        if not self.robot_coord:
            raise RuntimeError("Robot not detected! Make sure markers 10 and 11 are visible.")
        if not self.goal_coord:
            raise RuntimeError("Goal not detected! Make sure the goal marker is visible.")
        if not self.obstacles_coord:
            print("Warning: No obstacles detected. Proceeding with empty obstacle list.")
            self.obstacles_coord = []

        # ---------------------------
        # GLOBAL PATH PLANNING (mm)
        # ---------------------------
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
        self.vision.set_global_path(self.path)

        # Local navigation
        self.local_nav = LocalNavigator()

        # ---------------------------
        # EKF INITIALIZATION (mm, rad)
        # ---------------------------
        x0 = self.robot_coord[0]                  # mm
        y0 = self.robot_coord[1]                  # mm
        theta0 = math.radians(self.robot_coord[2])  # deg -> rad

        self.loc_filter = LocalizationFilter(
            axle_length=150.0,   # 15 cm -> 150 mm
            x0=x0,
            y0=y0,
            theta0=theta0,
        )

        # For dt computation
        self.last_time = time.time()

        self.cam_traj = []
        self.ekf_traj = []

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
                if hasattr(self, 'local_nav'):
                    await self.local_nav.set_motors(self.node, 0, 0)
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

        try:
            while True:
                # 1) Update vision
                self.vision.update()
                cam_pose_raw = self.vision.robot_pose   # (x_mm, y_mm, theta_deg) or None

                # 2) Compute dt
                now = time.time()
                dt = now - self.last_time
                self.last_time = now
                if dt <= 0:
                    dt = 0.001
                dt = min(dt, 0.2)   # clamp for stability

                # 3) Read wheel speeds (Thymio units -> mm/s)
                vL_raw = self.node.v.motor.left.speed
                vR_raw = self.node.v.motor.right.speed

                vL = motor_speed_to_mm_s(vL_raw)
                vR = motor_speed_to_mm_s(vR_raw)

                # 4) Camera pose for EKF (mm, rad)
                if cam_pose_raw is not None:
                    x_cam = cam_pose_raw[0]      # mm
                    y_cam = cam_pose_raw[1]      # mm
                    th_cam = math.radians(cam_pose_raw[2])  # rad
                    cam_pose = (x_cam, y_cam, th_cam)
                else:
                    cam_pose = None

                # 5) EKF step: prediction + (optionally) update
                ekf_state = self.loc_filter.step(
                    vL=vL,
                    vR=vR,
                    dt=dt,
                    camera_pose=cam_pose,
                )

                x_est, y_est, theta_est, vx_est, vy_est, w_est = ekf_state

                # 6) Pose for local navigation (mm, deg)
                self.robot_coord = (x_est, y_est, math.degrees(theta_est))

                # Visualization of current waypoint
                self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)

                # Check if robot is lifted - if so, recompute path when placed back
                was_lifted = await self.local_nav.wait_until_grounded(self.node, self.client, self.vision)
                
                if was_lifted:
                    # Robot was moved - wait for stabilization before recomputing path
                    print("Waiting 2 seconds for robot to stabilize...")
                    for _ in range(20):  # 20 x 0.1s = 2 seconds
                        self.vision.update()  # Keep display alive
                        await self.client.sleep(0.1)  # Use client.sleep to keep processing messages
                    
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

                # One navigation step

                if cam_pose_raw is not None:
                    self.cam_traj.append((x_cam, y_cam))   # mm
                self.ekf_traj.append((x_est, y_est))       # mm

                status = await self.local_nav.navigate_step(
                    self.node,
                    self.robot_coord,
                    self.path,
                    self.goal_coord
                )

                if status == 'goal_reached':
                    print("Navigation complete!")
                    break

                await asyncio.sleep(0.1)  # 100ms update rate


        except KeyboardInterrupt:
            print("\nCtrl+C pressed!")
        finally:
            await self.cleanup()
        

        #SAVE AND PLOT ------------------
    def save_and_plot(self):

        cam_arr = np.array(self.cam_traj)
        ekf_arr = np.array(self.ekf_traj)

        # Save to NPZ
        np.savez("traj_test_ekf.npz", cam=cam_arr, ekf=ekf_arr)
        print("[TEST] Trajectoires sauvegardées dans traj_test_ekf.npz")

        # Reload for plotting (optional but OK)
        data = np.load("traj_test_ekf.npz")
        cam = data["cam"]
        ekf = data["ekf"]

        # PLOT
        fig, ax = plt.subplots()
        if cam.size > 0:
            ax.plot(cam[:, 0], cam[:, 1], "--", label="Caméra (sans filtre)")

        if ekf.size > 0:
            ax.plot(ekf[:, 0], ekf[:, 1], label="EKF (filtré)")

        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("Trajectoire caméra vs EKF")
        ax.legend()
        ax.set_aspect('equal', adjustable='datalim')
        # Set y-axis with 0 at top (reversed limits)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(max(y_min, y_max), min(y_min, y_max))
        ax.grid(True)
        plt.show()
        
        

if __name__ == "__main__":
    app = Main()
    print("Initialization complete")
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        print("\nInterrupted!")
    finally:
        app.save_and_plot()


