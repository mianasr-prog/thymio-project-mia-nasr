from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from tdmclient import ClientAsync, aw

import asyncio
import math



class Main:

    def __init__(self):

        #TODO update these when arena is defined
        self.world_points = {
            0: (0, 0),
            1: (1916,0),
            2: (1916, 1000), #goal
            3: (0, 1000)
        }
        self.vision = Vision(self.world_points)
        self.vision.update()
        print('1')
        self.obstacles_coord = self.vision.obstacles
        print('2')
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose

        # Example:
        if self.robot_coord:
            print("Robot:", self.robot_coord)
        if self.goal_coord:
            print("Goal:", self.goal_coord)
        if self.obstacles_coord:
            print("Obstacles:", self.obstacles_coord)

        # Validate that we have all required data
        if not self.robot_coord:
            raise RuntimeError("Robot not detected! Make sure markers 10 and 11 are visible.")
        if not self.goal_coord:
            raise RuntimeError("Goal not detected! Make sure the blue goal marker is visible in the arena.")
        if not self.obstacles_coord:
            print("Warning: No obstacles detected. Proceeding with empty obstacle list.")
            self.obstacles_coord = []

        #all_obstacles = [
         #   [(2023, 331), (1971, 317), (1929, 284), (1905, 237), (1902, 183), (1921, 134), (1960, 97), (2010, 78), (2064, 81), (2111, 104), (2146, 146), (2160, 197), (2152, 250), (2121, 295), (2076, 323)],
         #   [(1152, 372), (1152, 316), (1152, 260), (1159, 211), (1216, 211), (1272, 211), (1328, 211), (1384, 211), (1413, 240), (1413, 296), (1413, 352), (1377, 372), (1320, 372), (1264, 372), (1208, 372)],
         #   [(559, 603), (479, 571), (438, 495), (374, 465), (317, 430), (317, 337), (378, 304), (471, 304), (564, 304), (639, 293), (723, 313), (776, 382), (772, 468), (712, 531), (642, 579)],
         #   [(1645, 961), (1571, 934), (1494, 914), (1410, 914), (1391, 849), (1391, 764), (1465, 753), (1492, 695), (1554, 672), (1639, 672), (1723, 672), (1753, 728), (1778, 802), (1773, 882), (1721, 942)],
         #   [(475, 1095), (418, 1033), (300, 1033), (260, 955), (295, 872), (413, 872), (515, 833), (616, 811), (717, 852), (748, 880), (690, 942), (678, 979), (749, 1014), (670, 1054), (593, 1095)],
         #   [(1900, 1238), (1900, 1182), (1900, 1126), (1907, 1077), (1964, 1077), (2020, 1077), (2076, 1077), (2132, 1077), (2161, 1106), (2161, 1162), (2161, 1218), (2125, 1238), (2068, 1238), (2012, 1238), (1956, 1238)]
        #]
    
        #start_pos = (1926, 0)
        #goal_pos = (1916, 1000)
                

        self.planner = PathPlanner(self.obstacles_coord,(self.robot_coord[0],self.robot_coord[1]),self.goal_coord,self.robot_coord[2],220)

        
        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph)
        print('astar done')
        self.path_rel = self.planner.relative_path(self.path)
        print('path rel done')
        self.planner.draw(self.edges, self.path)
        print('draw ok')
        
        # Pass path to vision for visualization
        self.vision.set_global_path(self.path)

        self.local_nav = LocalNavigator()

    async def connect_robot(self):
        """Connnection of the robot via TDMclient."""
        print("Connecting to robot...")

        self.client = ClientAsync()
        self.node = await self.client.wait_for_node()

        try:
            await self.node.lock()
            print("Robot locked and ready!")
        except Exception:
            print("Robot already busy. Cannot lock.")
            return False

        # wait for variables
        await self.node.wait_for_variables({"prox.horizontal"})
        await self.node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
        await self.node.wait_for_variables({"prox.ground.delta"})

        return True



    async def run(self):
        """Boucle principale de navigation."""
        ok = await self.connect_robot()
        if not ok:
            return
        print("Starting navigation loop...")

        i = 0
        while True:
            # Update current target waypoint for visualization (i+1 because we're heading to path[i])
            self.vision.set_current_waypoint(min(i, len(self.path) - 1))

            self.vision.update()
            self.robot_coord = self.vision.robot_pose
            print('vision done')

            # Récupérer les valeurs des capteurs de sol
            await self.node.wait_for_variables({"prox.ground.delta"})
            ground_sensors = self.node.v.prox.ground.delta

            # Tant que le robot est soulevé
            while all(gs == 0 for gs in ground_sensors):
                # Arrêt des moteurs
                await self.node.set_variables({
                    "motor.left.target": [0],
                    "motor.right.target": [0]
                })
                print("Robot soulevé ! Moteurs arrêtés, déconnexion du node...")

                # Déverrouillage du node pour libérer la connexion
                try:
                    await self.node.unlock()
                    print("Node déverrouillé.")
                except Exception as e:
                    print(f"Erreur lors du déverrouillage du node : {e}")

                # Attendre un court instant avant de relire les capteurs
                await asyncio.sleep(0.5)
                await self.node.wait_for_variables({"prox.ground.delta"})
                ground_sensors = self.node.v.prox.ground.delta

            # Une fois reposé
            print("Robot reposé. Prêt pour le prochain test !")

            # Verrouiller à nouveau le node pour le prochain run
            try:
                await self.node.lock()
                print("Node verrouillé, robot prêt à repartir.")
            except Exception as e:
                print(f"Impossible de verrouiller le node : {e}")
                    print('calcul si goal reached')
                    # Calcul distance au goal
                    dx = self.goal_coord[0] - self.robot_coord[0]
                    dy = self.goal_coord[1] - self.robot_coord[1]
                    dist_to_goal = (dx**2 + dy**2)**0.5

                    print('dist to goal', dist_to_goal)
                    print('vecteur_a suivre', self.path[i])

                    if dist_to_goal < 100:  # seuil de 50 mm
                        # Arrête les moteurs et reste bloqué ici
                        await self.node.set_variables({
                            "motor.left.target": [0],
                            "motor.right.target": [0]
                        })
                        print("Objectif atteint ! Vitesse à 0.")
                        break
                
            print('debut checkpoint change?')
            # distance between checkpoint and robot
            dx = self.path[i][0] - self.robot_coord[0]
            dy = self.path[i][1] - self.robot_coord[1]
            dist_to_checkpoint = (dx**2 + dy**2)**0.5

            if dist_to_checkpoint < 30:
                i = i + 1
            
            # recalculate distance to current checkpoint
            dx = self.path[i][0] - self.robot_coord[0]
            dy = self.path[i][1] - self.robot_coord[1]
            dist_to_checkpoint = (dx**2 + dy**2)**0.5
            
            goal_vector = (dx, dy)
            # Convert heading from degrees to radians for local_nav
            heading_rad = math.radians(self.robot_coord[2])
            
            # Debug output
            print(f"Robot: ({self.robot_coord[0]:.1f}, {self.robot_coord[1]:.1f}), Heading: {self.robot_coord[2]:.1f}° ({heading_rad:.3f} rad)")
            print(f"Target: ({self.path[i][0]:.1f}, {self.path[i][1]:.1f}), Vector: ({dx:.1f}, {dy:.1f}), Dist: {dist_to_checkpoint:.1f}")
            
            spLeft, spRight = await self.local_nav.compute(
                self.node,
                goal_vector,
                heading_rad
            )
            print(f"Motors: Left={spLeft}, Right={spRight}\n")
            
            await self.node.set_variables({
                "motor.left.target": [int(spLeft)],
                "motor.right.target": [int(spRight)]
            })

            await asyncio.sleep(0.1)  # 100ms update rate (was 10ms - too fast)

if __name__ == "__main__":
    app = Main()
    print('init terminé')
    asyncio.run(app.run())
