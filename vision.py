import cv2
import numpy as np
import json

class Vision:
    def __init__(self, world_points):
        self.robot_id = 10

        # World coordinates of arena corners
        self.world_points = world_points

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
        self._initialize_color()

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

    def _initialize_color(self):
        self.HSV_COLOR_LIBRARY = {
            "white": {"lower": np.array([0, 0, 180]), "upper": np.array([180, 40, 255])},
            "grey": {"lower": np.array([0, 0, 10]), "upper": np.array([180, 40, 120])},
            "orange": {"lower": np.array([5, 150, 150]), "upper": np.array([20, 255, 255])},
            "blue": {"lower": np.array([100, 150, 50]), "upper": np.array([130, 255, 255])},
            "green": {"lower": np.array([40, 40, 40]), "upper": np.array([80, 255, 255])},
            "yellow": {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
            "black": {"lower": np.array([0, 0, 0]), "upper": np.array([50, 255, 40])},

            # Red has two ranges because HSV wraps around
            "red": {
                "lower1": np.array([0, 100, 100]), "upper1": np.array([10, 255, 255]),
                "lower2": np.array([160, 100, 100]), "upper2": np.array([180, 255, 255])
            }
        }

        # Which color belongs to what
        self.GOAL_COLOR_NAME = "blue"
        self.OBSTACLE_COLOR_NAME = "black"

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
    import json

    def obstacle_detection(self):
        """
        Detect obstacles using HSV color.
        If none found:
            → User clicks 5 times on the obstacle.
            → System automatically computes new HSV lower/upper bounds.
            → Updates HSV color library.
        """
        ret, frame = self.cap.read()
        if not ret:
            self.obstacles = []
            return self.obstacles

        arena = self.warp_arena(frame)
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)

        hsv_obs = self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME]
        if "lower1" in hsv_obs:
            # dual-range color (like red)
            mask1 = cv2.inRange(hsv, hsv_obs["lower1"], hsv_obs["upper1"])
            mask2 = cv2.inRange(hsv, hsv_obs["lower2"], hsv_obs["upper2"])
            mask = mask1 | mask2
        else:
            # normal single-range color
            mask = cv2.inRange(hsv, hsv_obs["lower"], hsv_obs["upper"])

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.obstacles = []

        # -------------------------------------------------------
        # CASE 1 — Found obstacle normally
        # -------------------------------------------------------
        if len(contours) > 0:
            for c in contours:
                if cv2.contourArea(c) < 150:
                    continue

                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue

                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                self.obstacles.append((cx, cy))

                cv2.circle(arena, (cx, cy), 12, (0, 0, 255), -1)

            cv2.imshow("Obstacle Detection", arena)
            cv2.waitKey(1)
            return self.obstacles

        # -------------------------------------------------------
        # CASE 2 — No obstacles found → start auto-calibration
        # -------------------------------------------------------
        print("\n⚠ No obstacles detected.")
        print("➡ Click 5 times on the obstacle to calibrate HSV color.")
        print("➡ Right-click or ESC to cancel.\n")

        clicks = []
        done = {"exit": False}

        def click_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                hsv_val = hsv[y, x]
                bgr_val = arena[y, x]
                clicks.append(hsv_val)

                print(f"Click #{len(clicks)} → HSV={hsv_val}, BGR={bgr_val}")

                if len(clicks) >= 5:
                    done["exit"] = True

            elif event == cv2.EVENT_RBUTTONDOWN:
                done["exit"] = True

        cv2.namedWindow("Click to Calibrate Obstacle Color")
        cv2.setMouseCallback("Click to Calibrate Obstacle Color", click_callback)

        while not done["exit"]:
            cv2.imshow("Click to Calibrate Obstacle Color", arena)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cv2.destroyWindow("Click to Calibrate Obstacle Color")

        # -------------------------------------------------------
        # Enough points collected → compute new HSV range
        # -------------------------------------------------------
        if len(clicks) > 0:
            clicks_np = np.array(clicks)

            h_vals = clicks_np[:, 0]
            s_vals = clicks_np[:, 1]
            v_vals = clicks_np[:, 2]

            lower = np.array([
                max(0, int(h_vals.min()) - 5),
                max(0, int(s_vals.min()) - 40),
                max(0, int(v_vals.min()) - 40)
            ])

            upper = np.array([
                min(180, int(h_vals.max()) + 5),
                min(255, int(s_vals.max()) + 40),
                min(255, int(v_vals.max()) + 40)
            ])

            self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME] = {
                "lower": lower,
                "upper": upper
            }

            print("\n🎯 NEW CALIBRATED HSV RANGE:")
            print(f"LOWER = {lower}")
            print(f"UPPER = {upper}")

            # Save updated configuration
            try:
                with open("calibrated_colors.json", "w") as f:
                    json.dump(self.HSV_COLOR_LIBRARY, f, indent=4, default=lambda x: x.tolist())
                print("💾 Saved calibrated colors to calibrated_colors.json\n")
            except:
                print("⚠ Could not save calibrated_colors.json")

        else:
            print("Calibration canceled.")

        return []

    def goal_detection(self):
        """
        Detect goal using HSV color.
        If not found:
            → User clicks 5 times on the goal
            → Automatic HSV calibration
        """
        ret, frame = self.cap.read()
        if not ret:
            self.goal = None
            return None

        arena = self.warp_arena(frame)
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)

        hsv_goal = self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME]

        # ----------------------------------------------------------
        # Build mask (single range OR dual range like red)
        # ----------------------------------------------------------
        if "lower2" in hsv_goal:  # red-style dual range
            mask1 = cv2.inRange(hsv, hsv_goal["lower1"], hsv_goal["upper1"])
            mask2 = cv2.inRange(hsv, hsv_goal["lower2"], hsv_goal["upper2"])
            mask = mask1 | mask2
        else:
            mask = cv2.inRange(hsv, hsv_goal["lower"], hsv_goal["upper"])

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # ----------------------------------------------------------
        # Case 1: Goal found normally
        # ----------------------------------------------------------
        if contours:
            c = max(contours, key=cv2.contourArea)
            (cx, cy), _ = cv2.minEnclosingCircle(c)
            self.goal = (int(cx), int(cy))

            # Optional: draw goal on screen
            cv2.circle(arena, (int(cx), int(cy)), 12, (255, 0, 0), -1)
            cv2.imshow("Goal Detection", arena)
            cv2.waitKey(1)

            return self.goal

        # ----------------------------------------------------------
        # Case 2: No goal found → automatic calibration
        # ----------------------------------------------------------
        print("\n⚠ Goal not detected.")
        print("➡ Click 5 times on the goal color to calibrate it.")
        print("➡ Right-click or ESC to cancel.\n")

        clicks = []
        done = {"exit": False}

        def click_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                hsv_val = hsv[y, x]
                clicks.append(hsv_val)
                print(f"Click #{len(clicks)} → HSV={hsv_val}")

                if len(clicks) >= 5:
                    done["exit"] = True

            elif event == cv2.EVENT_RBUTTONDOWN:
                done["exit"] = True

        cv2.namedWindow("Click to Calibrate Goal")
        cv2.setMouseCallback("Click to Calibrate Goal", click_callback)

        while not done["exit"]:
            cv2.imshow("Click to Calibrate Goal", arena)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cv2.destroyWindow("Click to Calibrate Goal")

        # ----------------------------------------------------------
        # Compute new HSV range
        # ----------------------------------------------------------
        if len(clicks) > 0:
            clicks_np = np.array(clicks)

            h_vals = clicks_np[:, 0]
            s_vals = clicks_np[:, 1]
            v_vals = clicks_np[:, 2]

            lower = np.array([
                max(0, int(h_vals.min()) - 5),
                max(0, int(s_vals.min()) - 40),
                max(0, int(v_vals.min()) - 40)
            ])

            upper = np.array([
                min(180, int(h_vals.max()) + 5),
                min(255, int(s_vals.max()) + 40),
                min(255, int(v_vals.max()) + 40)
            ])

            self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME] = {
                "lower": lower,
                "upper": upper
            }

            print("\n🎯 NEW GOAL HSV RANGE:")
            print(f"LOWER = {lower}")
            print(f"UPPER = {upper}")

            # Save calibration
            try:
                with open("calibrated_colors.json", "w") as f:
                    json.dump(self.HSV_COLOR_LIBRARY, f, indent=4, default=lambda x: x.tolist())
                print("💾 Saved calibrated_colors.json\n")
            except:
                print("⚠ Could not save calibrated_colors.json")

        else:
            print("Calibration canceled.\n")

        return None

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

        # --------------------------------------------------------
        # Required markers:
        #   FRONT marker  = robot_id  (10)
        #   BACK marker   = 11
        # --------------------------------------------------------
        if self.robot_id not in ids_flat or 11 not in ids_flat:
            return None

        # Get front marker
        idx_front = np.where(ids_flat == self.robot_id)[0][0]
        front_corners = corners[idx_front][0]
        front_px = np.mean(front_corners, axis=0)

        # Get back marker
        idx_back = np.where(ids_flat == 11)[0][0]
        back_corners = corners[idx_back][0]
        back_px = np.mean(back_corners, axis=0)

        # World coordinates of front marker
        wx, wy = self.img_to_world(front_px)

        # --------------------------------------------------------
        # Compute heading angle
        # --------------------------------------------------------
        dx = front_px[0] - back_px[0]
        dy = front_px[1] - back_px[1]

        # atan2 gives angle in radians, convert to degrees
        heading_rad = np.arctan2(dy, dx)
        heading_deg = (np.degrees(heading_rad) + 360) % 360

        # --------------------------------------------------------
        # Draw robot visualization
        # --------------------------------------------------------
        cv2.circle(arena, (int(front_px[0]), int(front_px[1])), 8, (0, 255, 0), -1)
        cv2.circle(arena, (int(back_px[0]), int(back_px[1])), 8, (255, 0, 0), -1)

        # Draw direction arrow
        arrow_tip = (int(front_px[0] + dx * 0.7), int(front_px[1] + dy * 0.7))
        cv2.arrowedLine(arena,
                        (int(back_px[0]), int(back_px[1])),
                        arrow_tip,
                        (0, 255, 255), 3)

        cv2.putText(arena, f"H={heading_deg:.1f}°",
                    (int(front_px[0]) + 15, int(front_px[1]) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Arena View", arena)
        cv2.waitKey(1)

        return wx, wy, heading_deg

