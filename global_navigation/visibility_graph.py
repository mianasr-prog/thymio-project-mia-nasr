from tracemalloc import start
from shapely.geometry import Polygon, LineString
import matplotlib.pyplot as plt
import heapq, math, numpy as np


class PathPlanner:

    def __init__(self, obstacles_raw, start, goal, heading, robot_radius=70):
        self.obstacles_raw = obstacles_raw
        self.start = start
        self.goal = goal
        self.heading = heading
        self.robot_radius = robot_radius

        self.obstacles = [Polygon(o) for o in obstacles_raw]
        self.inflated = [Polygon(o).buffer(robot_radius) for o in obstacles_raw]

        inflated_coords = []
        for poly in self.inflated:
            inflated_coords.extend(list(poly.exterior.coords)[:-1])

        self.points = [start] + inflated_coords + [goal]


    @staticmethod
    def dist(a,b):
        return math.dist(a,b)


    @staticmethod
    def visible(a, b, walls):
        seg = LineString([a,b])
        return not any(seg.crosses(w) or seg.within(w) for w in walls)


    def build_visibility(self):
        graph = {i: [] for i in range(len(self.points))}
        edges = []

        for i in range(len(self.points)):
            for j in range(i+1, len(self.points)):
                if self.visible(self.points[i], self.points[j], self.inflated):
                    d = self.dist(self.points[i], self.points[j])
                    graph[i].append((j, d))
                    graph[j].append((i, d))
                    edges.append((i,j,d))
        return graph, edges


    def astar(self, graph):
        start, goal = 0, len(self.points)-1
        pq = [(0, start)]
        cost = {start: 0}
        parent = {start: None}

        visited_count = 0
        total_nodes = len(graph)

        def print_progress(current, total):
                bar_length = 40
                filled = int(bar_length * current / total)
                bar = "█" * filled + "-" * (bar_length - filled)
                print(f"\rA* Search: |{bar}| {current}/{total} nodes expanded", end="", flush=True)

        while pq:
            _, cur = heapq.heappop(pq)

            visited_count += 1
            print_progress(visited_count, total_nodes)

            if cur == goal:
                break

            for nxt, w in graph[cur]:
                new_cost = cost[cur] + w
                if nxt not in cost or new_cost < cost[nxt]:
                    cost[nxt] = new_cost
                    priority = new_cost + self.dist(self.points[nxt], self.points[goal])
                    heapq.heappush(pq, (priority, nxt))
                    parent[nxt] = cur

        print()  # clean line after bar

        # Try reconstructing path
        try:
            path = []
            node = goal
            while node is not None:
                path.append(self.points[node])
                node = parent[node]

            print("✅ Path found!")
            return path[::-1]

        except KeyError:
            print("\n⚠️ No valid path found: goal is unreachable.")
            return None




    @staticmethod
    def relative_path(path):
        return [(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1]) for i in range(len(path)-1)]


    def draw(self, edges, path):
        plt.figure(figsize=(20,12))

        for poly in self.obstacles:
            x,y = poly.exterior.xy
            plt.fill(x,y,'k')

        for poly in self.inflated:
            x,y = poly.exterior.xy
            plt.plot(x,y,'gray',linestyle="--")

        px,py = zip(*path)
        plt.plot(px,py,'orange',linewidth=2)

        theta = math.radians(self.heading)

        # Compute direction vector
        dx = math.cos(theta) * self.robot_radius
        dy = math.sin(theta) * self.robot_radius

        # Draw
        plt.quiver(self.start[0], self.start[1], dx, dy, angles='xy', scale_units='xy', scale=1, 
                color='red', width=0.0031)


        plt.scatter(*self.goal, color='blue', s=200)
        plt.text(self.goal[0]+50,self.goal[1],'Goal',fontsize=12,fontweight='bold')

        plt.scatter(*self.start, color='green', s=200)
        plt.text(self.start[0]+50,self.start[1],'Start',fontsize=12,fontweight='bold')

        plt.axis('equal')
        plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates (y increases downward)
        plt.xlabel('X (mm) - Left to Right', fontsize=14, fontweight='bold')
        plt.ylabel('Y (mm) - Top to Bottom', fontsize=14, fontweight='bold')
        plt.title('Global Path Planning (Image Coordinates)', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Draw prominent coordinate axes at origin
        ax = plt.gca()
        ax.axhline(y=0, color='red', linewidth=2, alpha=0.7, label='X-axis (y=0)')
        ax.axvline(x=0, color='green', linewidth=2, alpha=0.7, label='Y-axis (x=0)')
        
        # Add coordinate system annotation
        plt.text(50, 50, '(0,0)\nOrigin', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.ion()           # turn on interactive mode
        plt.show(block=False)
        plt.pause(0.001)    # allow GUI to update
        
        return



# # ---------------------- DEMO ---------------------- #

# if __name__ == "__main__":
#     obstacles_raw = [...]  # ← keep your obstacle list here

#     planner = PathPlanner(
#         obstacles_raw,
#         start=(2250,100),
#         goal=(162,1189),
#         heading=-141.25
#     )

#     graph, edges = planner.build_visibility()
#     path = planner.astar(graph)
#     path_rel = planner.relative_path(path)

#     planner.draw(edges, path)
