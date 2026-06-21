"""Shared defaults for the Lane Cost & Exception Intelligence Assistant."""

from dataclasses import dataclass


COST_MULT_ELEVATED = 1.5
COST_MULT_SEVERE = 2.5
MIN_LANE_SAMPLES = 5
LATE_RATE_THRESHOLD = 0.20
MIN_GROUP_VOLUME = 5
TOP_N_CONCENTRATION = 10


@dataclass(frozen=True)
class AnalysisConfig:
    cost_mult_elevated: float = COST_MULT_ELEVATED
    cost_mult_severe: float = COST_MULT_SEVERE
    min_lane_samples: int = MIN_LANE_SAMPLES
    late_rate_threshold: float = LATE_RATE_THRESHOLD
    min_group_volume: int = MIN_GROUP_VOLUME
    top_n_concentration: int = TOP_N_CONCENTRATION

