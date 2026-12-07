"""Physical constants and geometric-unit conversions for GW astronomy."""

import numpy as np

# SI constants (CODATA / IAU)
G = 6.67430e-11                  # Gravitational constant [m^3 kg^-1 s^-2]
C = 2.99792458e8                 # Speed of light [m s^-1]
M_SUN = 1.98847e30               # Solar mass [kg]
MPC = 3.085677581491367e22       # Megaparsec [m]

# Geometric-unit conversions
T_SUN = G * M_SUN / C**3         # Solar mass in seconds (~4.92549e-6 s)
R_SUN_GEOM = G * M_SUN / C**2    # Solar mass in meters (~1476.625 m)

EULER_GAMMA = 0.5772156649015329  # Euler-Mascheroni constant
PI = np.pi