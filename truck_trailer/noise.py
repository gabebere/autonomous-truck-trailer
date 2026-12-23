"""Noise and disturbance models.

Three places noise enters a real system, each modeled separately:

1. Measurement noise: the controller sees a corrupted copy of the state.
       s_measured = s_true + n,   n ~ N(0, sigma^2), fresh every control step
   The true state is unaffected; the controller just acts on bad information.

2. Process noise: random disturbances push the true state around (wheel slip, uneven
   ground, wind on the trailer). Added to the state update as a random walk:
       s_true += sigma * sqrt(dt) * N(0, 1)
   The sqrt(dt) scaling keeps the disturbance strength independent of the step size.

3. Actuator error: the steering doesn't do exactly what was commanded.
       delta_applied = delta_cmd + bias + N(0, sigma^2)

All standard deviations are 1-sigma. Noise is additive, Gaussian and white (independent each
step), which is the standard starting assumption. Real sensors can also have bias and
correlated noise; add those once the basics are understood.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class NoiseModel:
    # Measurement noise (what the controller sees)
    pos_std: float = 0.0               # trailer axle x and y [m]
    heading_std_deg: float = 0.0       # trailer heading [deg]
    beta_std_deg: float = 0.0          # hitch angle sensor [deg]
    # Process noise (what actually happens to the vehicle)
    yaw_disturbance_deg: float = 0.0   # random-walk strength on trailer heading and hitch angle [deg/sqrt(s)]
    # Actuator error
    steer_std_deg: float = 0.0         # random steering error each step [deg]
    steer_bias_deg: float = 0.0        # constant steering offset, e.g. misaligned wheels [deg]
    seed: int = 0

    def rng(self):
        return np.random.default_rng(self.seed)

    def measure(self, s, rng):
        """Noisy copy of the true state, as the controller's sensors would report it."""
        n = np.array([self.pos_std, self.pos_std,
                      np.deg2rad(self.heading_std_deg), np.deg2rad(self.beta_std_deg)])
        return s + n * rng.standard_normal(4)

    def disturb(self, s, dt, rng):
        """Apply one step of process noise to the true state."""
        sigma = np.deg2rad(self.yaw_disturbance_deg) * np.sqrt(dt)
        if sigma == 0.0:
            return s
        return s + np.array([0.0, 0.0, sigma, sigma]) * rng.standard_normal(4)

    def actuate(self, delta, rng):
        """Steering angle the wheels actually reach."""
        return (delta + np.deg2rad(self.steer_bias_deg)
                + np.deg2rad(self.steer_std_deg) * rng.standard_normal())

    def with_seed(self, seed):
        return replace(self, seed=seed)


NONE = NoiseModel()

# Rough sensor grades. "Low" is a good dual-antenna RTK GNSS plus a quality hitch-angle encoder;
# "high" is a cheap single GNSS receiver and a noisy hitch-angle estimate.
PRESETS = {
    "none": NONE,
    "low": NoiseModel(pos_std=0.02, heading_std_deg=0.2, beta_std_deg=0.2,
                      yaw_disturbance_deg=0.2, steer_std_deg=0.1),
    "medium": NoiseModel(pos_std=0.05, heading_std_deg=0.5, beta_std_deg=0.5,
                         yaw_disturbance_deg=0.5, steer_std_deg=0.3),
    "high": NoiseModel(pos_std=0.10, heading_std_deg=1.0, beta_std_deg=1.0,
                       yaw_disturbance_deg=1.0, steer_std_deg=0.5),
}

# One source at a time, at the "medium" level, to see which one hurts most.
SOURCES = {
    "position (5 cm)": NoiseModel(pos_std=0.05),
    "heading (0.5°)": NoiseModel(heading_std_deg=0.5),
    "hitch angle (0.5°)": NoiseModel(beta_std_deg=0.5),
    "yaw disturbance (0.5°/√s)": NoiseModel(yaw_disturbance_deg=0.5),
    "steering noise (0.3°)": NoiseModel(steer_std_deg=0.3),
    "steering bias (1°)": NoiseModel(steer_bias_deg=1.0),
}
