"""
Visibility Graph and Optimal Path Calculation using A* Algorithm 
----------------------------------------------------------------
Requires:
    pip install shapely scipy matplotlib

This script generates a visibility graph from polygon obstacles, inflates
them to account for robot clearance, then computes the shortest collision-free
path between a start and goal position using the A* algorithm.

It finally visualizes:
    - Raw obstacles
    - Safety buffer (inflated polygons)
    - Final optimal path with heading visualization
"""
from shapely.geometry import Polygon, Point, LineString
import matplotlib.pyplot as plt
import heapq, math
import numpy as np


# ------------- CONFIG ---------------- #
ROBOT_RADIUS = 70   # Inflation radius to ensure collision-free path
LABEL_START = "S"
LABEL_GOAL = "Z"
# ------------------------------------- #


def dist(a,b): 
    """Return Euclidean distance between two points"""
    return math.dist(a,b)


def visible(a, b, walls):
    """
    Returns True if the straight-line path from point a to point b does NOT intersect
    or lie within any obstacle polygon.
    
    Parameters:
        a, b   : coordinate tuples (x,y)
        walls  : list of polygon objects representing inflated obstacles
    
    Returns:
        bool : True if connection is obstacle-free, else False
    """
    seg = LineString([a,b])
    for poly in walls:
        # If line intersects or lies inside the obstacle, visibility is blocked
        if seg.crosses(poly)  or seg.within(poly) :
            return False
    return True


def inflate_obstacles(obstacles, r):
    """
    Inflate polygon boundaries using a Minkowski sum buffer. This accounts 
    for the robot's physical size.

    Parameters:
        obstacles : list of raw polygon coordinates
        r         : inflation radius (robot clearance)

    Returns:
        list of inflated shapely.Polygon objects
    """
    inflated = [Polygon(o).buffer(r) for o in obstacles]
    return inflated


def build_visibility_graph(points, obstacles):
    """
    Construct a visibility graph where nodes are navigable coordinates 
    (start, goal, and inflated polygon boundary points).

    Edges exist between points if the connecting segment is collision-free.

    Parameters:
        points      : list of all candidate navigation nodes
        obstacles   : inflated polygons used for collision checks

    Returns:
        graph       : adjacency list {node_index: [(neighbor_index, distance), ...]}
        edges       : raw list of graph edges for visualization
    """
    graph = {i: [] for i in range(len(points))}
    edges = []

    # Check pairwise visibility between all point pairs
    for i in range(len(points)):
        for j in range(i+1, len(points)):
            if visible(points[i], points[j], obstacles):
                d = dist(points[i], points[j])
                graph[i].append((j, d))
                graph[j].append((i, d))
                edges.append((i,j,d))
    return graph, edges


def astar(graph, points, start, goal):
    """
    Perform A* pathfinding on the visibility graph.

    Parameters:
        graph : adjacency representation with weighted edges
        points: list of coordinates corresponding to graph nodes
        start : index of starting node
        goal  : index of goal node

    Returns:
        Ordered list of points representing the computed optimal path.
    """
    pq = [(0,start)]              # priority queue storing (cost, node_index)
    cost = {start:0}              # accumulated travel costs
    parent = {start:None}         # store predecessor to reconstruct path

    while pq:
        _,cur = heapq.heappop(pq)
        if cur == goal: break     # stop when goal reached

        for nxt,w in graph[cur]:
            newc = cost[cur] + w
            # If this route improves known cost, update and continue exploring
            if nxt not in cost or newc < cost[nxt]:
                cost[nxt] = newc
                heapq.heappush(
                    pq,
                    (newc + dist(points[nxt],points[goal]), nxt)  # A* heuristic (distance to goal)
                )
                parent[nxt] = cur

    # Trace back final path
    path=[]
    node=goal
    while node is not None:
        path.append(points[node])
        node=parent[node]
    return path[::-1]

def relative_path(path):
    """
    (Add docstring here)
    """
    rel = []
    for i in (len(path)-1):
        dy = path[i+1][1]-path[i][1]
        dx = path[i+1][0]-path[i][0]       
        rel.append((dx,dy))
    return rel

def draw(obstacles, inflated, edges, path):
    """
    Render the environment and computed path using Matplotlib.

    Displays:
        - Polygon obstacles (black)
        - Inflated safety boundaries (dashed gray)
        - Final optimized A* route (orange)
        - Start location with heading arrow
        - Goal marked with a filled blue circle
    """
    plt.figure(figsize=(20,12))

    # Draw original obstacles in black
    for poly in obstacles:
        x,y = poly.exterior.xy
        plt.fill(x,y,'k')

    # Draw inflated polygons indicating clearance boundary
    for poly in inflated:
        x,y = poly.exterior.xy
        plt.plot(x,y,'gray',linestyle="--")

    # Draw optimal computed path
    if len(path)>1:
        px,py=zip(*path)
        plt.plot(px,py,'orange',linewidth=2)

    # Draw nodes along path
    for i,p in enumerate(path[1:-1]):
        circle = plt.Circle(p, 1, fill=1, color="black", linewidth=1)
        plt.gca().add_patch(circle)
        plt.scatter(p[0],p[1],c='red',s=4)

    # Draw start position as green circle
    circle = plt.Circle(start, ROBOT_RADIUS , fill=1, color="green", linewidth=1)
    plt.gca().add_patch(circle)

    # Compute heading direction arrow using stored heading angle
    theta = math.radians(heading)
    dx = math.cos(theta) * ROBOT_RADIUS
    dy = math.sin(theta) * ROBOT_RADIUS

    plt.quiver(start[0], start[1], dx, dy, angles='xy', scale_units='xy', scale=1, 
            color='red', width=0.0031)

    plt.text(start[0]+20 ,start[1]+0.05,'Robot',fontsize=12,fontweight='bold')

    # Visualize the goal with a filled blue marker
    circle = plt.Circle(path[-1], 30 , fill=1, color="blue", linewidth=1)
    plt.gca().add_patch(circle)
    plt.text(path[-1][0]+ROBOT_RADIUS, path[-1][1], 'Goal',fontsize=12,fontweight='bold')

    plt.axis('equal')
    plt.title("Optimal Path with A* corrected with Voronoi")
    plt.grid(True)
    plt.show()


# ---------------- DEMO SCENE ---------------- #
if __name__=="__main__":

    # Raw obstacle definitions as lists of polygon vertex coordinates
    obstacles_raw = [
        [(2023, 331), (1971, 317), (1929, 284), (1905, 237), (1902, 183), (1921, 134), (1960, 97), (2010, 78), (2064, 81), (2111, 104), (2146, 146), (2160, 197), (2152, 250), (2121, 295), (2076, 323)], 
        [(1152, 372), (1152, 316), (1152, 260), (1159, 211), (1216, 211), (1272, 211), (1328, 211), (1384, 211), (1413, 240), (1413, 296), (1413, 352), (1377, 372), (1320, 372), (1264, 372), (1208, 372)], 
        [(559, 603), (479, 571), (438, 495), (374, 465), (317, 430), (317, 337), (378, 304), (471, 304), (564, 304), (639, 293), (723, 313), (776, 382), (772, 468), (712, 531), (642, 579)], 
        [(1645, 961), (1571, 934), (1494, 914), (1410, 914), (1391, 849), (1391, 764), (1465, 753), (1492, 695), (1554, 672), (1639, 672), (1723, 672), (1753, 728), (1778, 802), (1773, 882), (1721, 942)], 
        [(475, 1095), (418, 1033), (300, 1033), (260, 955), (295, 872), (413, 872), (515, 833), (616, 811), (717, 852), (748, 880), (690, 942), (678, 979), (749, 1014), (670, 1054), (593, 1095)], 
        [(1900, 1238), (1900, 1182), (1900, 1126), (1907, 1077), (1964, 1077), (2020, 1077), (2076, 1077), (2132, 1077), (2161, 1106), (2161, 1162), (2161, 1218), (2125, 1238), (2068, 1238), (2012, 1238), (1956, 1238)]
    ]

    # Robot start and goal positions
    start = (2250, 100)
    goal = (162, 1189)
    heading = -141.25403274391647   # robot orientation in degrees

    # Convert raw obstacle coordinates into polygon objects
    obstacles = [Polygon(o) for o in obstacles_raw]

    # Inflate obstacles using the robot radius
    inflated = inflate_obstacles(obstacles_raw, ROBOT_RADIUS )

    # Assemble list of candidate navigation points
    points_init = [start] + [tuple(v) for o in obstacles_raw for v in o] + [goal]

    # Store boundary coordinates of inflated shapes
    all_coords = []
    for poly in inflated:
        all_coords.extend(list(poly.exterior.coords)[:-1])  # avoid closing vertex duplication

    # Final navigable waypoint set includes inflated shapes
    points_inflated = [start] + all_coords + [goal]

    # Build navigation visibility graph
    graph, edges = build_visibility_graph(points_inflated, inflated)

    # Compute A* path
    path = astar(graph, points_inflated,0, len(points_inflated)-1)

    path_rel = relative_path(path)
    # Visualize results
    draw(obstacles, inflated, edges, path)
