"""Known answers of the virtual shell: a tank at the origin facing +z, one enemy 100 m ahead."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from muzzle_shot_removal import CHASSIS_HEIGHT, DECISION, PIVOT_HEIGHT, virtual_shell  # noqa: E402
from weighted_potential_replay import SPEED, low_elevation  # noqa: E402

RANGE = 100.0


def flat(x, z):
    return np.zeros(np.broadcast(x, z).shape)


def ridge(x, z):
    return np.where((z > 40) & (z < 60), 30.0, 0.0) + 0 * x


def shot(ground, turret_yaw=0.0, target_speed=0.0):
    """Passing distance (m) and blocked flag of the shell leaving the first tank at step 0."""
    elevation = np.degrees(low_elevation(np.array([RANGE]), np.array([CHASSIS_HEIGHT - PIVOT_HEIGHT]))[0])
    rows = []
    for step in (0, 1):
        rows.append(dict(episode=0, step=step, tank=0, position_x=0.0, position_z=0.0, turret_yaw=turret_yaw,
                         canon_relative_elevation=elevation))
        rows.append(dict(episode=0, step=step, tank=1, position_x=target_speed * DECISION * step, position_z=RANGE,
                         turret_yaw=0.0, canon_relative_elevation=0.0))
    d = pd.DataFrame(rows).assign(chassis_heading=0.0, chassis_pitch=0.0, chassis_roll=0.0)
    out, _, _ = virtual_shell(d, ground)
    first = out[(out.tank == 0) & (out.step == 0)].iloc[0]
    return first.miss, first.blocked


def test_clear_flat_shot_passes_through_the_target():
    miss, blocked = shot(flat)
    assert miss < 0.1 and blocked == 0


def test_hill_on_the_arc_blocks_it():
    miss, blocked = shot(ridge)
    assert miss < 0.1 and blocked == 1


def test_crossing_target_is_missed_without_lead_and_met_with_it():
    lead = 10.0 * RANGE / SPEED
    miss, _ = shot(flat, target_speed=10.0)
    assert abs(miss - lead) < 0.3
    miss, _ = shot(flat, turret_yaw=np.degrees(np.arctan2(lead, RANGE)), target_speed=10.0)
    assert miss < 0.3
