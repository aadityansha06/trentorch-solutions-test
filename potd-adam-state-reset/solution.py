
from typing import Tuple
import math

def adam_state_reset(
    theta: float,
    g: float,
    m_prev: float,
    v_prev: float,
    beta1: float,
    beta2: float,
    eta: float,
    eps: float,
    t: int,
) -> Tuple[float, float, float]:

    # Update first and second moments
    m_t = beta1 * m_prev + (1 - beta1) * g
    v_t = beta2 * v_prev + (1 - beta2) * (g ** 2)

    # Bias correction using the supplied timestep
    m_hat = m_t / (1 - beta1 ** t)
    v_hat = v_t / (1 - beta2 ** t)

    # Update parameters (epsilon outside sqrt)
    theta_t = theta - eta * m_hat / (math.sqrt(v_hat) + eps)

    return (m_t, v_t, theta_t)
