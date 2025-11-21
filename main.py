from vision import Vision
from global_navigation.visibility_graph import PathPlanner

class Main:
    def __init__(self):

        # TODO update these when arena is defined
        self.world_points = {
            0: (0, 0),
            1: (1926, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        self.vision = Vision(self.world_points)
        self.obstacles_coord = self.vision.obstacle_detection()
        self.goal_coord = self.vision.goal_detection()
        self.robot_coord = self.vision.detect_robot()
        
        self.planner = PathPlanner(self.obstacles_coord,start=self.robot_coord,
        goal=self.goal_coord)
        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph)
        self.path_rel = self.planner.relative_path(self.path)

    def run(self):
        while True:
            self.robot_coord = self.vision.detect_robot()

if __name__ == "__main__":
    app = Main()
    app.run()

