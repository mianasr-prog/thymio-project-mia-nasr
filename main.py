from vision import Vision

class Main:
    def __init__(self):
        self.vision = Vision()
        self.obstacles_coord = self.vision.obstacle_detection()

    def run(self):
        while True:
            robot_coord = self.vision.detect_robot()

if __name__ == "__main__":
    app = Main()
    app.run()

