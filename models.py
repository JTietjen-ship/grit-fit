from memo import memo
from jax.scipy.stats.norm import pdf as normal_pdf
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Vignette Variables
Outcomes = [0, 1, 2]
PainLevels = range(11)
ObstructionLevels = [0, 1]

# Measured Variables
Competence = range(1, 11)
Grit = range(1, 11)
Stakes = range(1, 11)