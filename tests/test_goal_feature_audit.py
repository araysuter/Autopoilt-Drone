import math

import numpy as np

from drone_nav.goal_feature_audit import goal_errors


def test_scores_current_heading_at_exposure_and_omits_unavailable_endpoint():
    truth = np.zeros((37, 20))
    truth[12, [0, 9]] = [10., math.pi]
    truth[24, 0] = 17.5
    states = np.zeros((3, 13))
    states[:2, 0] = [18., -8.]
    states[:2, 8] = 1.
    states[:2, 12] = [18., 8.]
    result = goal_errors(states, truth, [18., 0., 0.])
    assert result['vector_error_p95_m'] < 1e-12
    assert result['bearing_error_median_deg_when_beyond_1m'] < 1e-12
    assert result['available_after_launch'] == 1
    assert result['terminal_vector_error_m'] is None
    assert result['terminal_actual_range_m'] == .5
