import cv2
import numpy as np

class Vision:
    def __init__(self):
        self.robot_id = 10

        # World coordinates of arena corners
        # TODO update these when arena is defined
        self.world_points = {
            0: (0, 0),
            1: (1926, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        # Prepare ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        print("Initializing vision…")
        self.H = None
        self._initialize_homography()   # compute H when markers are detected

        self.obstacles = []  # placeholder structure
        self.goal = []

    # ---------------------------------------------------------
    # HOMOGRAPHY INIT
    # ---------------------------------------------------------
    def _initialize_homography(self):

        REQUIRED = [0, 1, 2, 3]

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)

            detected = []
            img_points = {}

            if ids is not None:
                ids_flat = ids.flatten()

                for i, mid in enumerate(ids_flat):
                    c = corners[i][0]
                    cx, cy = np.mean(c, axis=0)

                    # Draw detected marker
                    cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 2)
                    cv2.putText(frame, str(mid), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if mid in REQUIRED:
                        detected.append(mid)
                        img_points[mid] = (cx, cy)

            missing = [m for m in REQUIRED if m not in detected]

            cv2.putText(frame, f"Found: {detected}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Missing: {missing}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Init Arena Markers", frame)

            # All markers found
            if len(detected) == 4:
                print("Arena markers detected. Computing homography…")
                img_pts = np.float32([img_points[i] for i in [0, 1, 2, 3]])
                wld_pts = np.float32([self.world_points[i] for i in [0, 1, 2, 3]])
                self.H, _ = cv2.findHomography(img_pts, wld_pts)
                cv2.destroyWindow("Init Arena Markers")
                return

            if cv2.waitKey(1) & 0xFF == ord('q'):
                exit()


    # ---------------------------------------------------------
    # UTILS
    # ---------------------------------------------------------
    def img_to_world(self, pt):
        px = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        world = cv2.perspectiveTransform(px, self.H)
        return tuple(world[0][0])

    def warp_arena(self, frame):
        width = int(max(p[0] for p in self.world_points.values()))  # same res as world
        height = int(max(p[1] for p in self.world_points.values()))
        return cv2.warpPerspective(frame, self.H, (width, height))

    # ---------------------------------------------------------
    # OBSTACLE DETECTION
    # ---------------------------------------------------------
    def obstacle_detection(self):
        """
        You can implement real obstacle detection here.
        For now, return empty list and do nothing.
        """
        self.obstacles = []   # Placeholder
        return self.obstacles

    def goal_detection(self):
        self.goal = []
        return self.goal

    def draw_obstacles(self):
        """
        Draw obstacles on the live arena view.
        """
        ret, frame = self.cap.read()
        if not ret:
            return

        arena = self.warp_arena(frame)

        for (x, y) in self.obstacles:
            cv2.circle(arena, (int(x), int(y)), 12, (0, 0, 255), -1)

        cv2.imshow("Arena View", arena)
        cv2.waitKey(1)


    # ---------------------------------------------------------
    # ROBOT DETECTION
    # ---------------------------------------------------------
    def detect_robot(self):
        ret, frame = self.cap.read()
        if not ret:
            return None

        arena = self.warp_arena(frame)

        gray = cv2.cvtColor(arena, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is None:
            return None

        ids_flat = ids.flatten()

        if self.robot_id not in ids_flat:
            return None

        idx = np.where(ids_flat == self.robot_id)[0][0]
        rcorners = corners[idx][0]

        px_center = np.mean(rcorners, axis=0)
        wx, wy = self.img_to_world(px_center)

        # Draw it
        cv2.circle(arena, (int(px_center[0]), int(px_center[1])), 8,
                   (0, 255, 0), -1)
        cv2.putText(arena, f"Robot ({int(wx)}, {int(wy)})",
                    (int(px_center[0]) + 10, int(px_center[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Arena View", arena)
        cv2.waitKey(1)
        h = 0 # placeholder heading

        return wx, wy, h
