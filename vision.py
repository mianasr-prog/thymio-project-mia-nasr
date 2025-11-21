import cv2
import numpy as np

class Vision:
    def __init__(self, robot_id=10):
        self.robot_id = robot_id

        # Prepare ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        # World coordinates of arena corners
        self.world_points = {
            0: (0, 0),
            1: (1926, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        print("Looking for arena markers 0–3…")

        # Keep capturing until ready
        self.H = None
        self.init_arena_homography()

        print("\nInitialization complete.")
        print("Homography matrix:\n", self.H)


    # ---------------------------------------------------------------
    #  Initialization: find markers 0–3, compute homography
    # ---------------------------------------------------------------
    def init_arena_homography(self):
        """ Wait until all 4 calibration markers are detected. """

        REQUIRED = [0, 1, 2, 3]

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)

            detected = []
            image_points = {}

            if ids is not None:
                ids_flat = ids.flatten()

                # Draw detected markers
                for i, mid in enumerate(ids_flat):
                    c = corners[i][0]
                    cx, cy = np.mean(c, axis=0)

                    # Draw marker corners
                    cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 2)

                    # Marker ID
                    cv2.putText(frame, str(mid), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if mid in REQUIRED:
                        detected.append(mid)
                        image_points[mid] = np.mean(c, axis=0)

            # Compute missing markers
            missing = [m for m in REQUIRED if m not in detected]

            # Display status text
            cv2.putText(
                frame,
                f"Found markers: {detected}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Missing markers: {missing}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            # Show initializing window
            cv2.imshow("Camera (Looking for arena markers…)", frame)

            # If all are detected → compute homography
            if len(detected) == 4:
                print("Found all arena markers.")

                img_pts = np.float32([image_points[i] for i in [0, 1, 2, 3]])
                world_pts = np.float32([self.world_points[i] for i in [0, 1, 2, 3]])

                self.H, _ = cv2.findHomography(img_pts, world_pts)

                cv2.destroyWindow("Camera (Looking for arena markers…)")
                return

            if cv2.waitKey(1) & 0xFF == ord('q'):
                exit()

    # ---------------------------------------------------------------
    #  Transform pixel → world
    # ---------------------------------------------------------------
    def img_to_world(self, pt):
        px = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        world = cv2.perspectiveTransform(px, self.H)
        return tuple(world[0][0])


    # ---------------------------------------------------------------
    #  Warp frame into top-down arena view
    # ---------------------------------------------------------------
    def warp_to_arena(self, frame):
        width  = 2000
        height = 1200
        return cv2.warpPerspective(frame, self.H, (width, height))


    # ---------------------------------------------------------------
    #  Detect the robot inside the rectified arena image
    # ---------------------------------------------------------------
    def detect_robot(self):

        gray = cv2.cvtColor(self.arena_img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is None:
            return None

        ids_flat = ids.flatten()

        if self.robot_id not in ids_flat:
            return None

        idx = np.where(ids_flat == self.robot_id)[0][0]
        rcorners = corners[idx][0]

        # Center in rectified arena pixel space
        px_center = np.mean(rcorners, axis=0)

        # Convert rectified pixel → real world coords
        world = self.img_to_world(px_center)

        return world, px_center

    def obstacle_detection(self):
        pass



# =============================================================================
# MAIN LOOP
# =============================================================================
def main():

    tracker = Vision(robot_id=10)

    print("Tracking started… Press 'q' to exit.")

    while True:
        ret, frame = tracker.cap.read()
        if not ret:
            continue

        # Get rectified top-down arena view
        self.arena_img = tracker.warp_to_arena(frame)

        # Detect robot inside rectified arena
        result = tracker.detect_robot()

        if result is not None:
            (wx, wy), (px, py) = result

            print(f"Arena coordinates: ({wx:.1f}, {wy:.1f})")

            cv2.circle(arena, (int(px), int(py)), 8, (0, 255, 0), -1)
            cv2.putText(arena, f"({int(wx)}, {int(wy)})",
                        (int(px) + 10, int(py) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

        # Display the clean, rectified arena only
        cv2.imshow("Arena View", arena)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    tracker.cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
