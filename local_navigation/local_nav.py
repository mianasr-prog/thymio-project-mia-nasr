# local_nav.py
import math

class LocalNavigator:

    def __init__(self, v_nominal=100, obst_gain=[6,4,-2,-6,-8], k_angle=80):
        self.v_nominal = v_nominal
        self.obst_gain = obst_gain
        self.k_angle = k_angle
        self.theta = 0.0         # orientation estimée (CONSTANT TANT QUE FILTERING PAS IMPLEMENTER)
        self.x = 0.0             # position x estimée
        self.y = 0.0             # position y estimée

    async def compute(self, node, goal_vector):
        # attendre variables
        await node.wait_for_variables({"prox.horizontal"})
        obs = node.v.prox.horizontal[:5]

        #TEST: -> FAIT TOURNER EN ROND -- CHANGER VALEUR AVEC LES VRAIES POS DU ROBOT
        vL = node.v.motor.left.speed   
        vR = node.v.motor.right.speed
        dtheta = (vR - vL) / 0.094 * 0.01 #dt = 0.01 , wheel_dist = 0.094m
        self.theta += dtheta
        self.theta = (self.theta + math.pi) % (2*math.pi) - math.pi


   
        goal_angle = math.atan2(goal_vector[1], goal_vector[0])

        # erreur angulaire
        angle_error = (goal_angle - self.theta + math.pi) % (2*math.pi) - math.pi
        steering = self.k_angle * angle_error

        spLeft = self.v_nominal - steering
        spRight = self.v_nominal + steering

        # ajustement obstacles
        for i in range(5):
            spLeft  += self.obst_gain[i] * obs[i] // 100
            spRight += self.obst_gain[i] * obs[4-i] // 100

        spLeft  = max(-200, min(200, spLeft))
        spRight = max(-200, min(200, spRight))

        return int(spLeft), int(spRight)
