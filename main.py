from vision import Vision
from global_navigation.visibility_graph import PathPlanner

class Main:
    def __init__(self):
        self.vision = Vision()
        self.obstacles_coord = self.vision.obstacle_detection()
        self.goal_coord = self.vision.goal_detection()
        self.robot_coord = self.vision.detect_robot()
        self.planner = PathPlanner(self.obstacles_coord,start=(2250,100),
        goal=(162,1189))

    def run(self):
        while True:
            self.robot_coord = self.vision.detect_robot()

if __name__ == "__main__":
    app = Main()
    app.run()

