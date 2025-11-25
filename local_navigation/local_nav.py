# local_nav.py
import math

class LocalNavigator:

    def __init__(self, v_nominal=100, obst_gain=[6,4,-2,-6,-8], k_angle=80):
        self.v_nominal = v_nominal
        self.obst_gain = obst_gain
        self.k_angle = k_angle


    async def compute(self, node, goal_vector, heading):
        # attendre variables

        

        await node.wait_for_variables({"prox.horizontal"})
        obs = node.v.prox.horizontal[:5]

        goal_angle = math.atan2(goal_vector[1], goal_vector[0])

        # erreur angulaire
        angle_error = (goal_angle - heading + math.pi) % (2*math.pi) - math.pi
        steering = self.k_angle * angle_error

        print('vitesse nominal', self.v_nominal)
        print('steering', steering)
        spLeft = self.v_nominal - steering
        spRight = self.v_nominal + steering

        # ajustement obstacles
        for i in range(5):
            spLeft  += self.obst_gain[i] * obs[i] // 100
            spRight += self.obst_gain[i] * obs[4-i] // 100

        spLeft  = max(0, min(200, spLeft))
        spRight = max(0, min(200, spRight))

        return int(spLeft), int(spRight)
