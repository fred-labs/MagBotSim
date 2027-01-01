##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import itertools

import mujoco
import numpy as np
import pytest

from magbotsim import Docking, DockingMonitor, Recorder, Recording
from magbotsim.envs_without_rl_api.magbots.sixD_platform_docking_example_env import SixDPlatformMagBotDockingExampleEnv

TAKE_OUT = 0.05  # [m] how far the movers carry the MagBot out of the station


def make_env(**kwargs) -> SixDPlatformMagBotDockingExampleEnv:
    return SixDPlatformMagBotDockingExampleEnv(render_mode=None, **kwargs)


def move(env, start: np.ndarray, end: np.ndarray, duration: float, smooth: bool = True) -> int:
    """Command the movers from ``start`` to ``end`` in ``duration`` (a cosine ramp, or at constant speed), one cycle per step; return the
    number of proxy contacts seen.
    """
    num = round(duration / env.cycle_time)
    contacts = 0
    for i in range(num):
        w = (i + 1) / num
        if smooth:
            w = 0.5 - 0.5 * np.cos(np.pi * w)
        env.step(start + (end - start) * w, num_cycles=1)
        contacts += sum(
            1
            for c in env.data.contact[: env.data.ncon]
            if env.model.geom(c.geom1).name.startswith('proxy_') or env.model.geom(c.geom2).name.startswith('proxy_')
        )
    return contacts


def dock(env, approach: np.ndarray | None = None, approach_time: float = 1.0, smooth: bool = True) -> tuple[np.ndarray, int]:
    """Dock both movers from outside the station at ``approach`` (default: the docked set poses); return where they are and the number
    of proxy contacts.
    """
    docked = env.docked_mover_setposes() if approach is None else approach
    undocked = docked.copy()
    undocked[:, :2] += env.undocked_mover_setposes()[:, :2] - env.docked_mover_setposes()[:, :2]
    contacts = move(env, undocked, undocked, 0.05)
    contacts += move(env, undocked, docked, approach_time, smooth=smooth)
    contacts += move(env, docked, docked, 0.1)
    return docked, contacts


def by_handover(dockings: list[Docking], handover: str, switched: bool = True) -> list[Docking]:
    return [d for d in dockings if d.handover == handover and d.switched == switched]


def test_a_docking_reports_its_pick_up_and_put_back():
    """Movers that dock well report a pick-up each and, after carrying the MagBot out and back, a put-back each, all on the nominal
    places; nothing collides.
    """
    env = make_env()
    docked, contacts = dock(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    contacts += move(env, docked, out, 0.5)
    contacts += move(env, out, docked, 0.5)
    undocked = env.undocked_mover_setposes()
    contacts += move(env, docked, docked, 0.05)
    contacts += move(env, docked, undocked, 0.6)
    assert contacts == 0
    dockings = env.docking_monitor.dockings
    pick_ups, put_backs = by_handover(dockings, 'pick_up'), by_handover(dockings, 'put_back')
    assert len(dockings) == 4 and len(pick_ups) == 2 and len(put_backs) == 2
    assert sorted(d.idx_mover for d in pick_ups) == [0, 1] and sorted(d.idx_c for d in pick_ups) == [0, 1]
    for d in dockings:
        assert d.distance < 1e-4 and abs(d.yaw_error) < np.deg2rad(0.05)
        assert np.linalg.norm(d.rail_mount_offset) < 1e-4 and abs(d.rail_mount_yaw_error) < np.deg2rad(0.05)
        # the movers arrive slowing down, at a few cm/s within the contact radius
        assert 0.0 < d.contact_speed < 0.08
    assert all(p.time < q.time for p in pick_ups for q in put_backs)
    assert env.handover.connections_parked.all()
    env.close()


def test_an_approach_offset_and_angle_are_reported_on_the_mover_that_has_them():
    """A mover docking 0.8 mm off sideways is picked up with that offset; one docking turned by 1.5 degrees (inside the proxies'
    clearance) with that yaw error. Neither is a parked offset.
    """
    env = make_env()
    approach = env.docked_mover_setposes()
    approach[0, 0] += 0.0008
    approach[1, 5] += np.deg2rad(1.5)
    docked, contacts = dock(env, approach=approach)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    contacts += move(env, docked, out, 0.5)
    assert contacts == 0
    pick_ups = {d.idx_mover: d for d in by_handover(env.docking_monitor.dockings, 'pick_up')}
    assert set(pick_ups) == {0, 1}
    assert pick_ups[0].offset[0] == pytest.approx(0.0008, abs=5e-5) and abs(pick_ups[0].offset[1]) < 5e-5
    assert np.allclose(pick_ups[0].approach_offset, pick_ups[0].offset, atol=2e-5)
    assert pick_ups[1].approach_yaw_error == pytest.approx(np.deg2rad(1.5), abs=np.deg2rad(0.05))
    assert abs(pick_ups[0].yaw_error) < np.deg2rad(0.05)
    assert pick_ups[1].yaw_error == pytest.approx(np.deg2rad(1.5), abs=np.deg2rad(0.05)) and pick_ups[1].distance < 5e-5
    for d in pick_ups.values():
        assert np.linalg.norm(d.rail_mount_offset) < 1e-4
    env.close()


def test_a_parked_offset_is_reported_with_the_pick_up():
    """A MagBot parked 1.5 mm off its place along the take-out axis is picked up by movers docking at the nominal place: the pick-up
    reports the rail mounts' offset and the snap of the weld.
    """
    env = make_env(parked_offset=np.array([0.0015, 0.0, 0.0]))
    docked, contacts = dock(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    contacts += move(env, docked, out, 0.5)
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(pick_ups) == 2
    for d in pick_ups:
        assert d.rail_mount_offset[0] == pytest.approx(0.0015, abs=5e-5)
        # the movers take the rail mounts once they come within switch_tol of them on their way out
        assert 0.0 < -d.offset[0] <= env.switch_tol
        # where they were driven to is the nominal place: the offset is the parked one, not the approach's
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def test_a_docking_without_a_handover_is_reported():
    """A MagBot parked 1.5 mm off along the entry axis, beyond switch_tol, is not picked up by movers docking at the nominal place:
    each mover reports a docking that did not switch, with the offset where it last stood docked, when it is commanded away.
    """
    env = make_env(parked_offset=np.array([0.0, 0.0015, 0.0]))
    docked, _ = dock(env)
    out = docked.copy()
    out[:, 0] += 0.004  # inside approach_radius: the movers try to take the MagBot out
    move(env, docked, out, 0.3)
    move(env, out, docked, 0.3)
    assert env.docking_monitor.dockings == []
    move(env, docked, env.undocked_mover_setposes(), 0.6)
    dockings = env.docking_monitor.dockings
    assert len(dockings) == 2 and not any(d.switched for d in dockings)
    assert {d.handover for d in dockings} == {'pick_up'} and sorted(d.idx_mover for d in dockings) == [0, 1]
    for d in dockings:
        assert abs(d.offset[1]) == pytest.approx(0.0015, abs=1e-4)
        assert d.rail_mount_offset[1] == pytest.approx(0.0015, abs=5e-5)
    assert env.handover.connections_parked.all()
    env.close()


def test_a_put_back_off_the_place_is_reported_and_the_next_pick_up_starts_there():
    """A MagBot put back 0.8 mm off its place (inside switch_tol) reports that offset, and the next pick-up its parked offset."""
    env = make_env()
    docked, _ = dock(env)
    out, back = docked.copy(), docked.copy()
    out[:, 0] += TAKE_OUT
    back[:, 0] += 0.0008
    move(env, docked, out, 0.5)
    move(env, out, back, 0.5)
    move(env, back, back, 0.1)
    undocked = back.copy()
    undocked[:, :2] += env.undocked_mover_setposes()[:, :2] - docked[:, :2]
    move(env, back, undocked, 0.6)
    dock(env)
    move(env, docked, out, 0.5)
    put_backs, pick_ups = by_handover(env.docking_monitor.dockings, 'put_back'), by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(put_backs) == 2 and len(pick_ups) == 4
    for d in put_backs:
        assert d.offset[0] == pytest.approx(0.0008, abs=5e-5) and np.array_equal(d.offset, d.rail_mount_offset)
        assert d.approach_offset[0] == pytest.approx(0.0008, abs=5e-5)
    for d in pick_ups[2:]:
        assert d.rail_mount_offset[0] == pytest.approx(0.0008, abs=5e-5)
    env.close()


def test_a_fast_approach_has_a_higher_contact_speed():
    """The contact speed is the mover's speed as it arrives: a mover driven in at a constant 0.15 m/s arrives faster than one that
    slows down.
    """
    speeds = []
    for smooth in (True, False):
        env = make_env()
        docked, _ = dock(env, approach_time=1.0, smooth=smooth)
        out = docked.copy()
        out[:, 0] += TAKE_OUT
        move(env, docked, out, 0.5)
        speeds.append(max(d.contact_speed for d in by_handover(env.docking_monitor.dockings, 'pick_up')))
        env.close()
    assert speeds[1] > 0.1 and speeds[1] > 1.5 * speeds[0]


def test_dockings_are_recorded_as_events(tmp_path):
    env = make_env()
    with Recorder(env, tmp_path / 'docking.npz') as rec:
        docked, _ = dock(env)
        out = docked.copy()
        out[:, 0] += TAKE_OUT
        move(env, docked, out, 0.5)
    recording = Recording(rec.path)
    events = [info for kind, info in zip(recording.event_kind, recording.event_info, strict=True) if kind == 'docking']
    assert events == [d.as_dict() for d in env.docking_monitor.dockings] and len(events) == 2
    # a handover's time is that of the first snapshot in which its weld is switched: the integrator step after the handover
    for d in env.docking_monitor.dockings:
        index = int(np.searchsorted(recording.time, d.time))
        assert recording.time[index] == d.time
        eq_id = env.handover.eq_ids_station_weld[d.idx_magbot, d.idx_c, d.idx_station]
        assert recording.snapshot(index - 1).eq_active[eq_id] == 1
        assert recording.snapshot(index).eq_active[eq_id] == 0
    env.close()


def test_a_monitor_needs_a_reset_and_valid_radii():
    env = make_env()
    with pytest.raises(AssertionError):
        DockingMonitor(env.handover, approach_radius=0.0)
    monitor = DockingMonitor(env.handover)
    with pytest.raises(AssertionError, match='reset'):
        monitor.update(env.model, env.data)
    monitor.reset(env.model, env.data)
    mujoco.mj_forward(env.model, env.data)
    monitor.update(env.model, env.data)
    assert monitor.dockings == []
    env.close()


def test_a_reload_while_the_magbot_is_carried_parks_it_again():
    """``reload_model()`` while the movers carry the MagBot parks it and frees the movers, which can dock and pick it up again."""
    env = make_env()
    docked, _ = dock(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    move(env, docked, out, 0.5)
    assert env.magbots.connections_carried.all()
    env.reload_model()
    assert env.handover.connections_parked.all() and not env.magbots.connections_carried.any()
    assert env.docking_monitor.dockings == []
    dock(env)
    move(env, docked, out, 0.5)
    assert len(by_handover(env.docking_monitor.dockings, 'pick_up')) == 2
    env.close()


def entry_dir(env) -> np.ndarray:
    """Per mover, the unit vector in the plane from its docked place out of the station along the entry axis."""
    d = env.undocked_mover_setposes()[:, :2] - env.docked_mover_setposes()[:, :2]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def drive(env, waypoints: list[np.ndarray], duration: float = 0.3) -> None:
    """Command the movers through ``waypoints`` (mover set poses), ``duration`` per leg."""
    for a, b in itertools.pairwise(waypoints):
        move(env, a, b, duration)


def sideways_then_docked(env, before: float = 0.006, dx: float = 0.0015) -> list[np.ndarray]:
    """From outside, to ``before`` ahead of the place ``dx`` off along the take-out axis, sideways onto the line, then onto the place."""
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    ahead = docked.copy()
    ahead[:, :2] += before * entry_dir(env)
    off = ahead.copy()
    off[:, 0] += dx
    start = undocked.copy()
    start[:, 0] += dx
    return [start, start, off, ahead, docked, docked]


def test_a_correction_before_the_place_is_not_the_approach():
    """Movers corrected 1.5 mm sideways 6 mm ahead of the place, then docked on it, report an approach on the place."""
    env = make_env()
    docked = env.docked_mover_setposes()
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    drive(env, [*sideways_then_docked(env), out])
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(pick_ups) == 2
    for d in pick_ups:
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def test_an_overshoot_driven_back_onto_the_place_is_not_the_approach():
    """Movers driven 1.5 mm past the place into the station and back onto it report an approach on the place."""
    env = make_env()
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    past = docked.copy()
    past[:, :2] -= 0.0015 * entry_dir(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    drive(env, [undocked, undocked], 0.05)
    move(env, undocked, past, 1.0)
    drive(env, [past, docked, docked, out])
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(pick_ups) == 2
    for d in pick_ups:
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def test_movers_that_leave_without_a_stop_report_where_they_were_driven():
    """Movers driven in at constant speed 0.8 mm off along the take-out axis and taking the MagBot out at once, without standing still at
    the place, report the approach at the end of the way in, not where they came within approach_radius.
    """
    env = make_env()
    docked = env.docked_mover_setposes()
    docked[:, 0] += 0.0008
    undocked = docked.copy()
    undocked[:, :2] += env.UNDOCKED_DIST * entry_dir(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    move(env, undocked, undocked, 0.05)
    move(env, undocked, docked, 3.0, smooth=False)
    move(env, docked, out, 0.5, smooth=False)
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(pick_ups) == 2
    for d in pick_ups:
        assert d.approach_offset[0] == pytest.approx(0.0008, abs=5e-5)
        # the movers trail their set positions, by less than the contact radius at this speed
        assert abs(d.approach_offset[1]) < env.docking_monitor.contact_radius
    env.close()


def test_a_short_carry_put_back_off_the_place_reports_where_it_was_put():
    """Movers that carry the MagBot 6 mm out, inside approach_radius, and put it back 0.8 mm off report that put-back offset."""
    env = make_env()
    docked, _ = dock(env)
    out, back = docked.copy(), docked.copy()
    out[:, 0] += 0.006
    back[:, 0] += 0.0008
    undocked = back.copy()
    undocked[:, :2] += env.undocked_mover_setposes()[:, :2] - docked[:, :2]
    drive(env, [docked, out, back, back, undocked])
    put_backs = by_handover(env.docking_monitor.dockings, 'put_back')
    assert len(put_backs) == 2
    for d in put_backs:
        assert d.approach_offset[0] == pytest.approx(0.0008, abs=5e-5) and abs(d.approach_offset[1]) < 5e-5
    env.close()


def test_a_docking_without_a_handover_reports_where_the_mover_docked():
    """Movers corrected sideways ahead of a MagBot parked 1.5 mm off along the entry axis, docked on the nominal place and commanded
    away without a handover, report the parked offset, not where they were corrected.
    """
    env = make_env(parked_offset=np.array([0.0, 0.0015, 0.0]))
    drive(env, [*sideways_then_docked(env), env.undocked_mover_setposes()])
    dockings = env.docking_monitor.dockings
    assert len(dockings) == 2 and not any(d.switched for d in dockings)
    for d in dockings:
        assert abs(d.offset[0]) < 1e-4 and abs(d.offset[1]) == pytest.approx(0.0015, abs=1e-4)
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def test_a_mover_commanded_away_slowly_does_not_stand_still():
    """Movers docked on the nominal place of a MagBot parked 1.5 mm off along the entry axis and commanded away by less than 1e-6 m per
    cycle, which ``DockingHandover`` ignores, report where they docked, not where they left approach_radius.
    """
    env = make_env(parked_offset=np.array([0.0, 0.0015, 0.0]))
    monitor = env.docking_monitor
    monitor.approach_radius = 0.003  # a shorter way out than the default
    docked, _ = dock(env)
    away = docked.copy()
    away[:, :2] += 0.005 * entry_dir(env)
    speed = 0.9e-6 / env.cycle_time
    move(env, docked, away, 0.005 / speed, smooth=False)
    assert len(monitor.dockings) == 2 and not any(d.switched for d in monitor.dockings)
    for d in monitor.dockings:
        assert abs(d.offset[1]) == pytest.approx(0.0015, abs=1e-4)
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def move_held(env, start: np.ndarray, end: np.ndarray, speed: float, num_cycles: int) -> None:
    """Command the movers from ``start`` to ``end`` at constant ``speed``, each set pose held for ``num_cycles`` control cycles."""
    dist = float(np.max(np.linalg.norm(end[:, :2] - start[:, :2], axis=1)))
    num = max(1, round(dist / (speed * num_cycles * env.cycle_time)))
    for i in range(num):
        env.step(start + (end - start) * (i + 1) / num, num_cycles=num_cycles)


@pytest.mark.parametrize('num_cycles', [10, 40])
def test_a_set_pose_held_over_several_cycles_is_no_stand_still_without_a_handover(num_cycles):
    """Movers driven at 25 mm/s with each set pose held for several cycles onto the nominal place of a MagBot parked 1.5 mm off along the
    entry axis, and away again without a handover, report where they docked, not where they left approach_radius.
    """
    env = make_env(parked_offset=np.array([0.0, 0.0015, 0.0]))
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    move_held(env, undocked, docked, 0.025, num_cycles)
    env.step(docked, num_cycles=200)
    move_held(env, docked, undocked, 0.025, num_cycles)
    dockings = env.docking_monitor.dockings
    assert len(dockings) == 2 and not any(d.switched for d in dockings)
    for d in dockings:
        assert abs(d.offset[1]) == pytest.approx(0.0015, abs=1e-4)
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


@pytest.mark.parametrize('num_cycles', [10, 40])
def test_a_set_pose_held_over_several_cycles_is_no_stand_still_at_a_pick_up(num_cycles):
    """Movers driven at 25 mm/s with each set pose held for several cycles onto the nominal place of a MagBot parked 1.5 mm off along the
    take-out axis, and out with it, report an approach on the place: the parked offset they take on the way out is no approach offset.
    """
    env = make_env(parked_offset=np.array([0.0015, 0.0, 0.0]))
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    move_held(env, undocked, docked, 0.025, num_cycles)
    env.step(docked, num_cycles=200)
    move_held(env, docked, out, 0.025, num_cycles)
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(pick_ups) == 2
    for d in pick_ups:
        assert d.rail_mount_offset[0] == pytest.approx(0.0015, abs=5e-5)
        assert np.linalg.norm(d.approach_offset) < 1e-4
    env.close()


def test_movers_staged_at_the_approach_radius_report_only_their_docking():
    """Movers staged for 1 s exactly approach_radius ahead of the place, then docked and taken out, report their pick-ups only, not a
    docking each time the set position's distance crosses approach_radius by numerical noise.
    """
    env = make_env()
    docked = env.docked_mover_setposes()
    staged = docked.copy()
    staged[:, :2] += env.docking_monitor.approach_radius * entry_dir(env)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    move(env, env.undocked_mover_setposes(), staged, 1.0)
    move(env, staged, staged, 1.0)
    drive(env, [staged, docked, docked, out])
    dockings = env.docking_monitor.dockings
    assert len(dockings) == 2 and all(d.switched and d.handover == 'pick_up' for d in dockings)
    env.close()


def test_a_put_back_right_after_a_pick_up_reports_where_the_rail_mount_was_put():
    """Movers docked 0.8 mm off along the take-out axis that step 0.1 mm farther out, which takes the rail mounts, and leave along the
    entry axis at once, which puts them back, report the rail mounts' offset at the put-back as the approach's, not the place the rail
    mounts stood at before the pick-up's weld acted.
    """
    env = make_env()
    approach = env.docked_mover_setposes()
    approach[:, 0] += 0.0008
    docked, _ = dock(env, approach=approach)
    out = docked.copy()
    out[:, 0] += 0.0001
    undocked = out.copy()
    undocked[:, :2] += env.UNDOCKED_DIST * entry_dir(env)
    move(env, docked, out, 0.1)
    move(env, out, undocked, 0.6)
    dockings = env.docking_monitor.dockings
    put_backs = by_handover(dockings, 'put_back')
    assert len(by_handover(dockings, 'pick_up')) == 2 and len(put_backs) == 2
    for d in put_backs:
        assert d.offset[0] == pytest.approx(0.0009, abs=1e-4)
        assert np.allclose(d.approach_offset, d.offset, atol=5e-5)
    env.close()


def test_a_mover_that_stays_in_contact_does_not_arrive_again():
    """Movers that stay within contact_radius of the rail mount while their set positions leave approach_radius for a few cycles and come
    back have not arrived a second time: the docking without a switch has the contact speed of the arrival, the pick-up after it none.
    """
    env = make_env(mover_stiffness=np.array([1e3, 1e3, 1e3]))
    docked, _ = dock(env)
    away = docked.copy()
    away[:, :2] += 0.0115 * entry_dir(env)
    env.step(away, num_cycles=10)
    env.step(docked, num_cycles=300)
    out = docked.copy()
    out[:, 0] += TAKE_OUT
    move(env, docked, out, 0.5)
    left = by_handover(env.docking_monitor.dockings, 'pick_up', switched=False)
    pick_ups = by_handover(env.docking_monitor.dockings, 'pick_up')
    assert len(left) == 2 and len(pick_ups) == 2
    assert all(d.contact_speed > 0.0 for d in left) and all(np.isnan(d.contact_speed) for d in pick_ups)
    env.close()


def test_a_pick_up_is_no_arrival_of_the_rail_mount_it_takes():
    """With a contact_radius smaller than the movers' offset, the rail mount that stands on its place when it is picked up does not
    count as arriving there: a put-back right after the pick-up has no contact speed.
    """
    env = make_env()
    env.docking_monitor.contact_radius = 0.0005
    approach = env.docked_mover_setposes()
    approach[:, 0] += 0.0008
    docked, _ = dock(env, approach=approach)
    out = docked.copy()
    out[:, 0] += 0.0001
    undocked = out.copy()
    undocked[:, :2] += env.UNDOCKED_DIST * entry_dir(env)
    move(env, docked, out, 0.1)
    move(env, out, undocked, 0.6)
    put_backs = by_handover(env.docking_monitor.dockings, 'put_back')
    assert len(put_backs) == 2 and all(np.isnan(d.contact_speed) for d in put_backs)
    env.close()


def test_an_explicit_pick_up_at_rest_does_not_take_the_place_before_it():
    """Movers standing 0.8 mm off that take the rail mounts by ``pick_up()`` and leave along the entry axis at once, which puts them back,
    report the rail mounts' offset at the put-back as the approach's, not an earlier one while the weld still pulls them over.
    """
    env = make_env()
    approach = env.docked_mover_setposes()
    approach[:, 0] += 0.0008
    docked, _ = dock(env, approach=approach)
    for idx_mover in range(env.num_movers):
        env.handover.pick_up(data=env.data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_mover)
    env.step(docked, num_cycles=3)
    undocked = docked.copy()
    undocked[:, :2] += env.UNDOCKED_DIST * entry_dir(env)
    move(env, docked, undocked, 0.6)
    put_backs = by_handover(env.docking_monitor.dockings, 'put_back')
    assert len(put_backs) == 2
    for d in put_backs:
        assert d.offset[0] > 1e-4  # the weld is pulling the rail mount to the mover
        assert np.array_equal(d.approach_offset, d.offset)
    env.close()
