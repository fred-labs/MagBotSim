##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import dataclasses
import shutil
import tracemalloc

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import BasicMagBotEnv, BasicMagBotMultiAgentEnv, Recorder, Recording
from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env import LongHorizonGlobalTrajectoryPlanningEnv
from magbotsim.utils import recording
from magbotsim.utils.recording import RecordingError, RecordingIncompleteError

gym.register_envs(magbotsim)

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
PHYSICS = mujoco.mjtState.mjSTATE_PHYSICS


def get_state(model: mujoco.MjModel, data: mujoco.MjData, spec: int = SPEC) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def make_planning_env(num_movers: int = 3) -> gym.Env:
    return gym.make(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        layout_tiles=np.ones((4, 4)),
        num_movers=num_movers,
        show_2D_plot=False,
        render_mode=None,
        num_cycles=10,
    ).unwrapped


def smooth_actions(env: gym.Env, num: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    actions, action = [], np.zeros(env.action_space.shape)
    for _ in range(num):
        action = np.clip(0.8 * action + rng.normal(scale=1.0, size=action.shape), -2.0, 2.0)
        actions.append(action.copy())
    return actions


@pytest.fixture
def no_viewer(monkeypatch):
    """The environments without RL API render with a window; replace the viewer so that they run without a display."""

    class NoViewer:
        def __init__(self, *args, **kwargs):
            pass

        def render(self, *args, **kwargs):
            return None

        def reload_model(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(magbotsim.basic_magbot_env.rendering, 'MujocoViewerCollection', NoViewer)


def test_round_trip_is_bit_exact(tmp_path):
    env = make_planning_env()
    env.reset(seed=1)
    with Recorder(env, tmp_path / 'run.npz', part_size=64) as rec:
        for action in smooth_actions(env, 15):
            env.step(action)
        live_last = get_state(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.complete
    assert len(rec_file) == 15 * 10 + 1  # every cycle and the state at close
    assert np.array_equal(rec_file.state(-1), live_last)

    model = rec_file.model()
    data = mujoco.MjData(model)
    for i in range(len(rec_file) - 1):
        # a restored state reads back as the recorded one, bit for bit
        mujoco.mj_setState(model, data, rec_file.state(i), SPEC)
        assert np.array_equal(get_state(model, data), rec_file.state(i))
        # and stepping it gives the next recorded state
        mujoco.mj_step(model, data)
        next_data = mujoco.MjData(model)
        mujoco.mj_setState(model, next_data, rec_file.state(i + 1), SPEC)
        assert np.array_equal(get_state(model, data, PHYSICS), get_state(model, next_data, PHYSICS))
    env.close()


def test_restored_derived_quantities_equal_the_live_ones(tmp_path):
    env = make_planning_env()
    env.reset(seed=2)
    live = []
    with Recorder(env, tmp_path / 'run.npz') as rec:
        for action in smooth_actions(env, 10):
            env.step(action)
            # after mj_step, the derived quantities in data are those of the state the step started from, i.e. of the last
            # snapshot taken
            live.append((rec._num_snapshots - 1, env.data.xpos.copy(), env.data.qacc.copy(), env.data.actuator_force.copy(), env.data.ncon))
    rec_file = Recording(rec.path)
    for index, xpos, qacc, actuator_force, ncon in live:
        data = rec_file.snapshot(index)
        assert np.array_equal(data.xpos, xpos)
        assert np.array_equal(data.qacc, qacc)
        assert np.array_equal(data.actuator_force, actuator_force)
        assert data.ncon == ncon
    env.close()


def test_recording_does_not_change_the_simulation(tmp_path):
    states = []
    for record in (False, True):
        env = make_planning_env()
        env.reset(seed=3)
        env.rng_noise = np.random.default_rng(3)
        rec = Recorder(env, tmp_path / 'run.npz') if record else None
        run = []
        for action in smooth_actions(env, 20):
            _, _, terminated, truncated, _ = env.step(action)
            run.append(get_state(env.model, env.data))
            if terminated or truncated:
                env.reset(seed=4)
                run.append(get_state(env.model, env.data))
        if rec is not None:
            rec.close()
        states.append(run)
        env.close()
    assert len(states[0]) == len(states[1])
    for off, on in zip(*states, strict=True):
        assert np.array_equal(off, on)


def test_recording_off_changes_nothing():
    env = make_planning_env()
    assert env._recorder is None
    assert mujoco.get_mjcb_control() is None
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert mujoco.get_mjcb_control() is None
    env.close()


def test_single_agent_env_records_commands_and_events(tmp_path):
    env = gym.make('StateBasedPushBoxEnv-v0', render_mode=None).unwrapped
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'push.npz') as rec:
        for episode in range(2):
            env.reset(seed=episode)
            for action in smooth_actions(env, 5, seed=episode):
                env.step(action)
    rec_file = Recording(rec.path)
    assert set(np.unique(rec_file.episode)) == {0, 1}
    assert list(rec_file.event_kind).count('reset') == 2
    assert 'action_requested' in rec_file.command_names
    assert 'action_applied' in rec_file.command_names
    requested = rec_file.command('action_requested')
    assert requested.shape == (len(rec_file), *env.action_space.shape)
    assert np.isnan(requested[0]).all()  # the snapshot of the reset, before any action
    assert not np.isnan(requested[-1]).any()
    assert rec_file.mover_qpos().shape == (len(rec_file), env.num_movers, 7)
    assert rec_file.env_class.endswith(':StateBasedPushBoxEnv')
    env.close()


def test_model_reloads_are_recorded_once_each(tmp_path):
    env = make_planning_env()
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'run.npz', part_size=50) as rec:
        for seed in (0, 1, 0):
            env.reset(seed=seed)
            for action in smooth_actions(env, 3):
                env.step(action)
    rec_file = Recording(rec.path)
    assert rec_file.num_models == 2
    assert list(np.unique(rec_file.model_index)) == [0, 1]
    assert rec_file.env_params['num_movers'] == 3
    for k in range(rec_file.num_models):
        assert rec_file.model(k).nq == mujoco.MjModel.from_xml_string(str(rec_file._npz[f'model_{k:06d}_xml'])).nq
    env.close()


def test_multi_agent_env_records(tmp_path):
    env = BasicMagBotMultiAgentEnv(layout_tiles=np.ones((2, 2)), num_movers=2, render_mode=None)
    with Recorder(env, tmp_path / 'multi.npz', part_size=10) as rec:
        for _ in range(25):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert len(rec_file) == 26
    assert rec_file.mover_qpos().shape == (26, 2, 7)
    assert np.array_equal(rec_file.cycle[:-1], np.arange(25))


def test_6d_platform_magbots_record(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv

    env = SixDPlatformMagBotExampleEnv()
    setposes = np.array([[0.56, 0.36, 0.24, 0.0, 0.0, 0.0], [1.32, 0.36, 0.2661825, 0.0, 0.0, np.deg2rad(-45.0)]])
    with Recorder(env, tmp_path / 'sixd.npz') as rec:
        env.step(platform_setposes=setposes.copy(), num_cycles=5)
    rec_file = Recording(rec.path)
    assert len(rec_file) == 6
    assert np.array_equal(rec_file.command('platform_setpose_requested')[0], setposes)
    assert rec_file.command('platform_mover_setpose').shape == (6, 2, 2, 6)
    assert rec_file.command('mover_pose_requested').shape == (6, env.num_movers, 7)
    # the impedance controllers apply x, y, z, a and b; the MagBots turn their attached movers about c with their own actuators
    wrench = rec_file.command('mover_wrench_applied')[0]
    assert not np.isnan(wrench[:, :5]).any()
    assert np.isnan(wrench[:, 5]).all()
    env.close()


def test_a_refused_6d_platform_setpose_is_not_recorded(tmp_path, no_viewer):
    """A setpose the inverse kinematics refuses leaves the recorded request and its mover setpose a pair."""
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv

    env = SixDPlatformMagBotExampleEnv(render_mode=None)
    setposes = np.array([[0.56, 0.36, 0.24, 0, 0, 0], [1.32, 0.36, 0.2661825, 0, 0, np.deg2rad(-45)]])
    refused = setposes.copy()
    refused[0, 0] = np.inf
    with Recorder(env, tmp_path / 'refused.npz') as rec:
        mover_setposes = env.magbots.platformSetPose2MoverSetPose(setposes, 0.001)
        with pytest.raises(ValueError, match='finite'):
            env.magbots.platformSetPose2MoverSetPose(refused, 0.001)
        with pytest.raises(ValueError, match='Mover heights'):
            env.magbots.platformSetPose2MoverSetPose(setposes + 0.01, np.zeros(3))
        unreachable = setposes.copy()
        unreachable[0, 2] = 5.0
        with pytest.raises(ValueError, match='linkage range'):
            env.magbots.platformSetPose2MoverSetPose(unreachable, 0.001)
    rec_file = Recording(rec.path)
    assert np.array_equal(rec_file.command('platform_setpose_requested')[-1], setposes)
    assert np.array_equal(rec_file.command('platform_mover_setpose')[-1], mover_setposes)
    env.close()


def test_gripper_magbots_record(tmp_path, no_viewer):
    from magbotsim import GripperMagBotsAPM4330Params
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    params = GripperMagBotsAPM4330Params()
    z = (params.z_p_max - 0.01 - params.z_p_min) / 2 + params.z_p_min + params.n + 0.001
    setposes = np.array([[0.56, 0.36, z, 0, 0, 0, 0.0], [1.52, 0.48, z, 0, 0, 0, 0.0]])
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, True]), num_cycles=5)
    rec_file = Recording(rec.path)
    assert np.array_equal(rec_file.command('gripper_setpose_requested')[0], setposes)
    assert rec_file.command('gripper_mover_setpose').shape == (len(rec_file), 2, 3, 6)
    assert rec_file.command('mover_pose_requested').shape == (len(rec_file), env.num_movers, 7)
    env.close()


def gripper_setposes(finger_distance: float = 0.0) -> np.ndarray:
    from magbotsim import GripperMagBotsAPM4330Params

    params = GripperMagBotsAPM4330Params()
    z = (params.z_p_max - 0.01 - params.z_p_min) / 2 + params.z_p_min + params.n + 0.001
    return np.array([[0.56, 0.36, z, 0, 0, 0, finger_distance], [1.52, 0.48, z, 0, 0, 0, finger_distance]])


def test_gripper_single_track_is_recorded_per_cycle(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    setposes = gripper_setposes()
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, True]), num_cycles=5)
        env.step(gripper_setposes=setposes.copy(), single_track=True, num_cycles=5)
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, False]), num_cycles=5)
    rec_file = Recording(rec.path)
    single_track = rec_file.command('gripper_single_track')
    assert single_track.shape == (len(rec_file), 2)
    assert np.array_equal(single_track[:5], [[0, 1]] * 5)
    assert np.array_equal(single_track[5:10], [[1, 1]] * 5)
    assert np.array_equal(single_track[10:15], [[0, 0]] * 5)
    # the mode the mover poses were computed in: in single-track mode, mover 2 stands closer to the platform's track
    mover_setpose = rec_file.command('gripper_mover_setpose')
    gap = np.abs(mover_setpose[:, 0, 2, 1] - (mover_setpose[:, 0, 0, 1] + mover_setpose[:, 0, 1, 1]) / 2)
    assert np.all(gap[5:10] < gap[:5])
    assert np.allclose(gap[10:15], gap[:5])
    env.close()


def test_gripper_mover_yaw_is_the_continuous_finger_drive(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    gripper = env.magbots
    setposes = gripper_setposes(finger_distance=0.01)
    setposes[:, 5] = np.deg2rad(20.0)
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=False, num_cycles=400)
    rec_file = Recording(rec.path)
    yaw_requested = rec_file.command('gripper_mover_setpose')[0, :, 2, 5]
    finger_angle = gripper.finger_distance_to_angle(setposes[:, 6])
    # mover 2's c-rotation is the finger angle through the ratio s_m2, plus the gripper's a- and c-rotation, unwrapped
    expected = gripper.magbot_params.s_m2 * finger_angle + setposes[:, 3] + setposes[:, 5]
    assert np.allclose(yaw_requested, expected)
    assert np.all(yaw_requested < -15 * np.pi)
    # the mover turns towards it through many turns: its yaw, unwrapped over the snapshots, passes -2 pi
    quat = rec_file.mover_qpos()[:, 2, 3:]
    yaw = np.unwrap(np.arctan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2)))
    assert yaw[-1] < -2 * np.pi
    env.close()


def test_gripper_finger_calibration_gives_back_the_inverse_kinematics_angle(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    gripper = env.magbots
    f_d_max = gripper.magbot_params.f_d_max
    # inside the calibrated range, at its ends, and past the inverse kinematics' clip on both sides
    distances = [(0.0, 0.006), (0.012, f_d_max + 0.005), (-0.01, gripper.finger_distance_min / 2), (f_d_max, 0.0105)]
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        for d in distances:
            setposes = gripper_setposes()
            setposes[:, 6] = d
            env.step(gripper_setposes=setposes, single_track=False, num_cycles=3)
    rec_file = Recording(rec.path)
    distance, angle, distance_max = rec_file.gripper_finger_calibration(0)
    assert np.array_equal(distance, gripper._finger_distance_grid)
    assert np.array_equal(angle, gripper._finger_angle_grid)
    assert distance_max == f_d_max
    # once per model, not per cycle
    assert [name for name in np.load(rec.path).files if 'gripper_finger' in name] == [
        'model_000000_gripper_finger_distance',
        'model_000000_gripper_finger_angle',
        'model_000000_gripper_finger_distance_max',
    ]

    requested = rec_file.command('gripper_setpose_requested')
    angle_read = rec_file.gripper_finger_distance_to_angle(requested[:, :, 6])
    assert angle_read.shape == requested.shape[:2]
    given = np.isfinite(requested[:, :, 6])
    assert np.array_equal(angle_read[given], gripper.finger_distance_to_angle(np.clip(requested[:, :, 6][given], 0.0, f_d_max)))
    # the angle the inverse kinematics turned the finger's mover to: c_m2 = s_m2 * f + a + c (a and c are 0 here)
    angle_ik = rec_file.command('gripper_mover_setpose')[:, :, 2, 5] / gripper.magbot_params.s_m2
    assert np.allclose(angle_read[given], angle_ik[given], rtol=0, atol=1e-12)
    assert np.isnan(rec_file.gripper_finger_distance_to_angle(np.nan))
    env.close()


def test_gripper_finger_calibration_is_recorded_with_each_model(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    start_xy = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)[:, :2]
    calibrations = []
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=gripper_setposes(0.01), single_track=False, num_cycles=2)
        calibrations.append((env.magbots._finger_distance_grid, env.magbots._finger_angle_grid))
        env.reload_model(start_xy + 0.05)
        calibrations.append((env.magbots._finger_distance_grid, env.magbots._finger_angle_grid))
        env.step(gripper_setposes=gripper_setposes(0.01) + [0.05, 0.05, 0, 0, 0, 0, 0], single_track=False, num_cycles=2)
    rec_file = Recording(rec.path)
    assert rec_file.num_models == 2
    # each model's own: the reloaded model is calibrated anew, with the MagBots built for it
    for k, (distance_k, angle_k) in enumerate(calibrations):
        distance, angle, _ = rec_file.gripper_finger_calibration(k)
        assert np.array_equal(distance, distance_k)
        assert np.array_equal(angle, angle_k)
    env.close()


def test_a_recording_does_not_keep_the_models_a_gripper_was_calibrated_on(tmp_path, no_viewer):
    import gc
    import weakref

    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    start_xy = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)[:, :2]
    with Recorder(env, tmp_path / 'gripper.npz'):
        models = [weakref.ref(env.model)]
        for i in range(2):
            env.reload_model(start_xy + 0.01 * (i + 1))
            models.append(weakref.ref(env.model))
        gc.collect()
        # only the current model is alive while recording; the hooked grippers do not hold the earlier ones
        assert [m() is not None for m in models] == [False, False, True]
    env.close()


def test_a_calibration_built_before_the_recording_switches_to_its_model_is_recorded_with_it(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    start_xy = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)[:, :2]
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=gripper_setposes(0.01), single_track=False, num_cycles=2)
        gripper = env.magbots  # the hooked gripper, which the XML callback replaces
        model_xml_str = env.generate_model_xml_string(
            mover_start_xy_pos=start_xy + 0.05,
            mover_goal_xy_pos=None,
            custom_xml_strings=env._custom_xml_string_callback(
                custom_model_xml_strings=env.custom_model_xml_strings_before_cb, mover_start_xy_pos=start_xy + 0.05
            ),
        )
        env.magbots = gripper
        # the new model is set and calibrated while the environment still holds the previous model's data, by a gripper
        # whose calibration differs from the previous model's
        env.magbots.magbot_params = dataclasses.replace(env.magbots.magbot_params, f_d_max=0.016)
        env.model = mujoco.MjModel.from_xml_string(model_xml_str)
        env.magbots.update_cached_mujoco_data(env.model)
        env.data = mujoco.MjData(env.model)
        mujoco.mj_forward(env.model, env.data)
        env.update_cached_mover_mujoco_data()
        for controller in env.impedance_controllers:
            controller.update_cached_mujoco_data(env.model)
        env.step(gripper_setposes=gripper_setposes(0.01) + [0.05, 0.05, 0, 0, 0, 0, 0], single_track=False, num_cycles=2)
    rec_file = Recording(rec.path)
    assert rec_file.num_models == 2
    assert rec_file.gripper_finger_calibration(0)[2] == 0.017
    distance, angle, distance_max = rec_file.gripper_finger_calibration(1)
    assert np.array_equal(distance, env.magbots._finger_distance_grid)
    assert np.array_equal(angle, env.magbots._finger_angle_grid)
    assert distance_max == 0.016
    env.close()


def test_a_model_switched_to_just_before_close_is_recorded_with_its_calibration(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    start_xy = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)[:, :2]
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=gripper_setposes(0.01), single_track=False, num_cycles=2)
        gripper = env.magbots  # the hooked gripper, which the XML callback replaces
        model_xml_str = env.generate_model_xml_string(
            mover_start_xy_pos=start_xy + 0.05,
            mover_goal_xy_pos=None,
            custom_xml_strings=env._custom_xml_string_callback(
                custom_model_xml_strings=env.custom_model_xml_strings_before_cb, mover_start_xy_pos=start_xy + 0.05
            ),
        )
        env.magbots = gripper
        # a new model and data, calibrated on, and the recording closed before they are evaluated
        env.model = mujoco.MjModel.from_xml_string(model_xml_str)
        env.data = mujoco.MjData(env.model)
        gripper.update_cached_mujoco_data(env.model)
    rec_file = Recording(rec.path)
    assert rec_file.num_models == 2
    assert np.array_equal(rec_file.gripper_finger_calibration(1)[0], gripper._finger_distance_grid)
    # the closed recorder holds none of the MagBots: the environment and its gripper can be recorded again
    assert gripper._recorder is None
    assert env._recorder is None
    gripper.update_cached_mujoco_data(env.model)
    env.close()


def test_a_recorder_whose_hooks_fail_leaves_the_environment_unrecorded(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()

    def fail():
        raise RecordingError('refused')

    env.magbots._record_model_arrays = fail
    with pytest.raises(RecordingError, match='refused'):
        Recorder(env, tmp_path / 'failed.npz')
    assert env._recorder is None
    assert env.magbots._recorder is None
    assert mujoco.get_mjcb_control() is None
    del env.magbots._record_model_arrays
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=gripper_setposes(0.01), single_track=False, num_cycles=2)
    Recording(rec.path).gripper_finger_calibration(0)
    env.close()


def test_a_refused_calibration_leaves_the_gripper_updated_for_its_model(tmp_path, no_viewer, monkeypatch):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    gripper = env.magbots
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=gripper_setposes(0.01), single_track=False, num_cycles=2)

        def refuse(model, arrays):
            raise RecordingError('refused')

        monkeypatch.setattr(rec, 'model_arrays', refuse)
        del gripper.magbot_masses
        with pytest.raises(RecordingError, match='refused'):
            gripper.update_cached_mujoco_data(env.model)
        assert gripper.magbot_masses.shape == (gripper.num_magbots,)
        monkeypatch.undo()
    env.close()


def test_a_model_without_a_gripper_has_no_finger_calibration(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'free.npz') as rec:
        mujoco.mj_step(env.model, env.data)
    with pytest.raises(RecordingError, match='no gripper finger calibration'):
        Recording(rec.path).gripper_finger_distance_to_angle(0.01)


def test_a_model_holds_one_value_of_an_array(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'free.npz') as rec:
        rec.model_arrays(env.model, {'calibration': np.arange(3.0)})
        rec.model_arrays(env.model, {'calibration': np.arange(3.0)})
        rec.model_arrays(mujoco.MjModel.from_xml_string('<mujoco/>'), {'calibration': np.zeros(3)})  # another model's
        mujoco.mj_step(env.model, env.data)
    assert np.array_equal(np.load(rec.path)['model_000000_calibration'], np.arange(3.0))

    # a second value fails the recording, even where the caller catches the error: the run goes on with a value it lacks
    rec = Recorder(env, tmp_path / 'refused.npz')
    rec.model_arrays(env.model, {'calibration': np.arange(3.0)})
    with pytest.raises(RecordingError, match='other values'):
        rec.model_arrays(env.model, {'calibration': np.zeros(3)})
    with pytest.raises(RecordingError, match='incomplete'):
        rec.close()


def test_a_finger_distance_bound_changed_after_the_calibration_fails_the_recording(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    with pytest.raises(RecordingError, match='incomplete'):
        with Recorder(env, tmp_path / 'gripper.npz'):
            env.step(gripper_setposes=gripper_setposes(0.016), single_track=False, num_cycles=2)
            # the inverse kinematics clips at the new bound from now on, while the recording holds the calibrated one
            env.magbots.magbot_params = dataclasses.replace(env.magbots.magbot_params, f_d_max=0.012)
            with pytest.raises(RecordingError, match='gripper_finger_distance_max'):
                env.step(gripper_setposes=gripper_setposes(0.016), single_track=False, num_cycles=2)
    env.close()


def test_rate_option(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'rate.npz', every_n_cycles=5) as rec:
        for _ in range(50):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.every_n_cycles == 5
    assert np.array_equal(rec_file.cycle[:-1], np.arange(0, 50, 5))
    with pytest.raises(ValueError):
        Recorder(env, tmp_path / 'bad.npz', every_n_cycles=0)


def test_index_at_refuses_a_time_that_restarts_within_an_episode(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'restart.npz') as rec:
        for _ in range(10):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.time[rec_file.index_at(rec_file.time[5])] == rec_file.time[5]

    with Recorder(env, tmp_path / 'restart.npz') as rec:
        for _ in range(10):
            mujoco.mj_step(env.model, env.data)
        # an environment without a single-agent reset() restarts the time within the episode
        mujoco.mj_resetData(env.model, env.data)
        for _ in range(3):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert np.unique(rec_file.episode).tolist() == [0]
    with pytest.raises(ValueError, match='restarts'):
        rec_file.index_at(rec_file.time[5])
    env.close()


def test_an_unclosed_recording_is_readable_at_any_moment(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz', part_size=10)
    copies = {}
    for step in range(1, 60):
        mujoco.mj_step(env.model, env.data)
        if step % 7 == 0:  # moments that are not right after a part is written
            copies[step] = tmp_path / f'unclosed_{step}.npz'
            shutil.copy(rec.path, copies[step])
    rec.close()
    full = Recording(rec.path).states()

    for step, unclosed in copies.items():
        with pytest.raises(RecordingIncompleteError):
            Recording(unclosed)
        partial = Recording(unclosed, allow_incomplete=True)
        assert not partial.complete
        # a part is written when the snapshot after it is taken: every complete part is read
        assert len(partial) == 10 * ((step - 1) // 10)
        if len(partial):
            assert np.array_equal(partial.states(), full[: len(partial)])


def test_a_truncated_recording_fails_loudly_or_reads_its_complete_parts(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'run.npz', part_size=10) as rec:
        for _ in range(55):
            mujoco.mj_step(env.model, env.data)
    full = Recording(rec.path).states()
    content = rec.path.read_bytes()
    truncated = tmp_path / 'truncated.npz'
    for cut in np.linspace(0, len(content) - 1, 23).astype(int):
        truncated.write_bytes(content[:cut])
        try:
            whole = Recording(truncated)
        except RecordingError:
            pass
        else:
            # cut within the ZIP directory, after every array: the recording is whole
            assert whole.complete
            assert np.array_equal(whole.states(), full)
            continue
        try:
            partial = Recording(truncated, allow_incomplete=True)
        except RecordingError:
            continue  # cut within the header or the model
        assert len(partial) % 10 == 0
        if len(partial):
            assert np.array_equal(partial.states(), full[: len(partial)])


def test_an_incomplete_recording_names_only_the_commands_it_reads(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'run.npz', part_size=10) as rec:
        for step in range(25):
            if step == 12:  # a command first given in the second part
                rec.command('setpoint', [1.0, 2.0])
            mujoco.mj_step(env.model, env.data)
    content = rec.path.read_bytes()
    truncated = tmp_path / 'truncated.npz'
    cut = content.find(b'part_000001_cmd_setpoint')
    # a cut at the end of every array of the second part: its command array may be complete while the part is not
    while (cut := content.find(b'PK\x03\x04', cut + 1)) != -1:
        truncated.write_bytes(content[:cut])
        partial = Recording(truncated, allow_incomplete=True)
        assert len(partial) in (10, 20, 26)
        if len(partial) == 10:
            assert partial.command_names == []
        else:
            assert partial.command('setpoint').shape == (len(partial), 2)


def test_a_failed_write_raises(tmp_path, monkeypatch):
    env = make_planning_env()
    env.reset(seed=0)
    rec = Recorder(env, tmp_path / 'run.npz', part_size=5)

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(recording, '_write_member', fail)
    with pytest.raises(RecordingError) as excinfo:
        for action in smooth_actions(env, 3):
            env.step(action)
        rec.close()
    assert isinstance(excinfo.value.__cause__, OSError)
    monkeypatch.undo()
    with pytest.raises(RecordingError):
        env.close()
    assert mujoco.get_mjcb_control() is None
    with pytest.raises(RecordingIncompleteError):
        Recording(rec.path)


def test_another_control_callback_is_not_replaced(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    mujoco.set_mjcb_control(recording._CALLBACK_TYPE(lambda m, d: None))
    try:
        with pytest.raises(RecordingError):
            Recorder(env, tmp_path / 'run.npz')
    finally:
        mujoco.set_mjcb_control(None)


def test_a_callback_replaced_during_the_recording_fails_it(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz')
    mujoco.mj_step(env.model, env.data)
    foreign = recording._CALLBACK_TYPE(lambda m, d: None)
    mujoco.set_mjcb_control(foreign)
    try:
        mujoco.mj_step(env.model, env.data)
        with pytest.raises(RecordingError, match='replaced'):
            rec.event('reset')
        with pytest.raises(RecordingError, match='failed'):
            rec.close()
        assert mujoco.get_mjcb_control() is foreign
    finally:
        mujoco.set_mjcb_control(None)
    with pytest.raises(RecordingError):
        Recording(rec.path)


def test_a_callback_replaced_and_restored_during_the_recording_fails_it(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz')
    mujoco.mj_step(env.model, env.data)
    saved = mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(recording._CALLBACK_TYPE(lambda m, d: None))
    try:
        mujoco.mj_step(env.model, env.data, nstep=10)
    finally:
        mujoco.set_mjcb_control(saved)
    mujoco.mj_step(env.model, env.data)
    with pytest.raises(RecordingError, match='failed') as failed:
        rec.close()
    assert 'jumped' in str(failed.value.__cause__)
    with pytest.raises(RecordingError):
        Recording(rec.path)


def test_memory_is_bounded_by_one_part(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    num_cycles, part_size = 50_000, 1000
    state_size = mujoco.mj_stateSize(env.model, SPEC)
    rec = Recorder(env, tmp_path / 'long.npz', part_size=part_size)
    tracemalloc.start()
    for _ in range(num_cycles):
        mujoco.mj_step(env.model, env.data)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rec.close()
    held_if_unbounded = num_cycles * state_size * 8
    assert peak < held_if_unbounded / 10
    assert len(Recording(rec.path)) == num_cycles + 1


def test_documented_example(tmp_path):
    # the example of docs/examples_tutorials/recording.rst, on a shorter run
    env = make_planning_env()
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'run.npz'):
        for action in smooth_actions(env, 10):
            env.step(action)
    run = Recording(tmp_path / 'run.npz')
    qpos = run.mover_qpos()
    height = qpos[:, :, 2]
    distance_01 = np.linalg.norm(qpos[:, 0, :2] - qpos[:, 1, :2], axis=1)
    i = int(np.argmin(distance_01))
    data = run.snapshot(i)
    model = run.model(run.model_index[i])
    contacts = [(model.geom(c.geom1).name, model.geom(c.geom2).name, c.dist) for c in data.contact[: data.ncon]]
    assert height.shape == (len(run), 3)
    assert np.all(np.isfinite(distance_01))
    assert isinstance(contacts, list)
    env.close()


@pytest.mark.parametrize('env_id', ['LongHorizonGlobalTrajectoryPlanningEnv-v0', 'LongHorizonGlobalTrajectoryPlanningEnvRelative-v0'])
def test_a_timed_out_episode_is_recorded_as_ended(env_id, tmp_path):
    """These environments recompute the truncation after the base class's ``step()``; the event follows what the caller gets."""
    env = gym.make(env_id, layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None, timeout_steps=3).unwrapped
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'timeout.npz') as rec:
        for seed in (1, 2):
            truncated = False
            while not truncated:
                _, _, terminated, truncated, _ = env.step(np.zeros(env.action_space.shape))
                assert not terminated
            env.reset(seed=seed)
    rec_file = Recording(rec.path)
    events = [(kind, info) for kind, info in zip(rec_file.event_kind, rec_file.event_info, strict=True) if kind in ('episode_end', 'reset')]
    assert [kind for kind, _ in events] == ['episode_end', 'reset'] * 2
    assert events[0][1] == {'terminated': False, 'truncated': True}
    env.close()


@pytest.mark.parametrize('env_id', ['LongHorizonGlobalTrajectoryPlanningEnv-v0', 'LongHorizonGlobalTrajectoryPlanningEnvRelative-v0'])
def test_the_requested_action_is_the_one_given_to_step(env_id, tmp_path):
    """The relative environment clips the action before the base class's ``step()``; the recording holds what the caller gave."""
    env = gym.make(env_id, layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None).unwrapped
    env.reset(seed=0)
    action = np.array([1000.0, -1000.0], dtype=env.action_space.dtype)
    with Recorder(env, tmp_path / 'action.npz') as rec:
        env.step(action)
        env.step(action=action)
    rec_file = Recording(rec.path)
    assert (rec_file.command('action_requested') == action).all()
    assert (np.abs(rec_file.command('action_applied')) <= env.action_space.high).all()
    env.close()


@pytest.mark.parametrize('flags', [(True, False), (False, True), (False, False)])
def test_the_end_of_an_episode_follows_an_overridden_step(flags, tmp_path):
    """Whatever the base class decided, an ``episode_end`` is recorded if and only if the environment's own ``step()`` returns one."""

    class OverriddenStepEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, action):
            observation, reward, _, _, info = super().step(action)
            return observation, reward, *flags, info

    # timeout_steps=1: the class it overrides truncates every step
    env = OverriddenStepEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None, timeout_steps=1)
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'overridden.npz') as rec:
        env.step(np.zeros(env.action_space.shape))
    assert 'step' not in vars(env)  # the recorder leaves the environment as it was
    env.step = own_step = env.step
    Recorder(env, tmp_path / 'own_step.npz').close()
    assert env.step is own_step
    rec_file = Recording(rec.path)
    expected = [{'terminated': flags[0], 'truncated': flags[1]}] if any(flags) else []
    assert [info for kind, info in zip(rec_file.event_kind, rec_file.event_info, strict=True) if kind == 'episode_end'] == expected
    env.close()


def test_a_step_with_an_interface_of_its_own_is_recorded(tmp_path):
    """A recorder passes on what the caller gives, whatever its name; an action that is no array is recorded as the base class gets it."""

    class DictActionEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, command=None, scale=1.0):
            if command is None:
                command = actions[3]
            return super().step(command['xy'] if isinstance(command, dict) else command)

    env = DictActionEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
    env.reset(seed=0)
    actions = [np.full(env.action_space.shape, value, dtype=env.action_space.dtype) for value in (0.1, 0.2, 0.3, 0.4, 0.5)]
    step_before = env.step
    with Recorder(env, tmp_path / 'interface.npz') as rec:
        env.step({'xy': actions[0]})
        env.step(command=actions[1])
        env.step(None)
        env.step(scale=2.0, command=actions[4])
        step_before(actions[2])  # not the recorder's step()
    requested = Recording(rec.path).command('action_requested')
    assert np.array_equal(np.unique(requested[~np.isnan(requested).any(axis=1)], axis=0), np.array(actions, dtype=np.float64))
    env.close()


def test_an_action_step_refuses_is_not_recorded(tmp_path):
    """An action of a wrong shape, refused before any cycle, leaves the recorded actions readable and the last accepted one last."""
    env = LongHorizonGlobalTrajectoryPlanningEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
    env.reset(seed=0)
    action = np.full(env.action_space.shape, 0.1, dtype=env.action_space.dtype)
    with Recorder(env, tmp_path / 'refused_action.npz') as rec:
        with pytest.raises(AssertionError):
            env.step(np.zeros(3))
        env.step(action)
        with pytest.raises(AssertionError):
            env.step(np.zeros(3))
    requested = Recording(rec.path).command('action_requested')
    assert (requested == action.astype(np.float64)).all()
    env.close()


def test_an_action_refused_after_a_reset_within_step_is_not_recorded(tmp_path):
    """A reset evaluates the dynamics, but no control cycle runs with the refused action."""

    class ResettingEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, action):
            self.reset(seed=1)
            return super().step(action)

    env = ResettingEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'refused_after_reset.npz') as rec:
        env.step(np.full(env.action_space.shape, 0.1))
        with pytest.raises(AssertionError):
            env.step(np.zeros(3))
    requested = Recording(rec.path).command('action_requested')
    assert requested.shape[1:] == env.action_space.shape
    assert np.isnan(requested[-1]).all()
    env.close()


def test_an_action_refused_after_it_was_clipped_is_not_recorded(tmp_path):
    class RefusingEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        refuse = False

        def _before_mujoco_step_callback(self, action):
            if self.refuse:
                raise ValueError('refused')
            return super()._before_mujoco_step_callback(action)

    env = RefusingEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'refused_late.npz') as rec:
        env.step(np.full(env.action_space.shape, 0.1))
        env.refuse = True
        with pytest.raises(ValueError, match='refused'):
            env.step(np.full(env.action_space.shape, 0.2))
    rec_file = Recording(rec.path)
    for name in ('action_requested', 'action_applied'):
        np.testing.assert_allclose(rec_file.command(name), 0.1, rtol=1e-6)
    env.close()


def test_the_requested_action_outlives_a_reset_within_step(tmp_path):
    """A ``step()`` that resets before it steps clears the commands; the action the caller gave is recorded with its cycles."""

    class ResettingEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, action):
            self.reset(seed=1)
            return super().step(action / 2)

    env = ResettingEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'reset_within_step.npz') as rec:
        env.step(np.full(env.action_space.shape, 0.2))
    rec_file = Recording(rec.path)
    requested, applied = rec_file.command('action_requested'), rec_file.command('action_applied')
    with_action = ~np.isnan(applied).any(axis=(1, 2))  # (snapshots, movers, 2)
    assert with_action.sum() >= env.num_cycles
    np.testing.assert_allclose(requested[with_action], 0.2, rtol=1e-6)
    np.testing.assert_allclose(applied[with_action], 0.1, rtol=1e-6)
    env.close()


def test_an_action_that_is_not_one_argument_is_recorded_as_the_base_class_gets_it(tmp_path):
    class ComponentsEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, *components):
            return super().step(np.array(components, dtype=self.action_space.dtype))

    class SplitActionEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, x, y=0.2):
            return super().step(np.array([x, y], dtype=self.action_space.dtype))

    class KeywordActionEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, *, scale=1.0, action):
            return super().step(action)

    class ReshapingEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        def step(self, action):
            return super().step(np.reshape(action, -1))

    action = np.array([0.1, 0.2])
    calls = [
        (ComponentsEnv, lambda env: env.step(*action)),
        (SplitActionEnv, lambda env: env.step(action[0])),
        (KeywordActionEnv, lambda env: env.step(scale=2.0, action=action)),
        (ReshapingEnv, lambda env: (env.step(action), env.step(action[None]))),
    ]
    for env_class, call in calls:
        env = env_class(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None)
        env.reset(seed=0)
        with Recorder(env, tmp_path / f'{env_class.__name__}.npz') as rec:
            call(env)
        requested = Recording(rec.path).command('action_requested')
        assert requested.shape[1:] == action.shape
        np.testing.assert_allclose(requested, np.broadcast_to(action, requested.shape), rtol=1e-6)
        env.close()


def test_a_step_that_calls_itself_is_one_step(tmp_path):
    class RepeatingEnv(LongHorizonGlobalTrajectoryPlanningEnv):
        repeats = 0

        def step(self, action):
            if self.repeats < 2:
                self.repeats += 1
                self.step(action / 2)
            return super().step(action)

    # timeout_steps=1: every step ends the episode
    env = RepeatingEnv(layout_tiles=np.ones((4, 4)), num_movers=1, show_2D_plot=False, render_mode=None, timeout_steps=1)
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'repeating.npz') as rec:
        env.step(np.full(env.action_space.shape, 0.2))
    rec_file = Recording(rec.path)
    assert list(rec_file.event_kind).count('episode_end') == 1
    np.testing.assert_allclose(rec_file.command('action_requested'), 0.2, rtol=1e-6)
    env.close()


def test_a_calibration_built_on_demand_is_not_recorded(tmp_path, no_viewer):
    """It comes from a model of the gripper's own, not from the recorded one; reading it says that the recording has none."""
    from magbotsim import GripperMagBotsAPM4330
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv(render_mode=None)
    indices = {name: getattr(env, name) for name in ('indices_mover_c0', 'indices_mover_c1', 'indices_mover_c2')}
    env.magbots = GripperMagBotsAPM4330(num_magbots=2, num_movers=env.num_movers, **indices)
    with Recorder(env, tmp_path / 'on_demand.npz') as rec:
        env.magbots.gripperSetPose2MoverSetPose(np.array([[0.48, 0.36, 0.3, 0, 0, 0, 0.01]] * 2), 0.001, single_track=False)
        mujoco.mj_step(env.model, env.data)
    assert env.magbots.finger_distance_max is not None
    rec_file = Recording(rec.path)
    assert 'gripper_mover_setpose' in rec_file.command_names
    with pytest.raises(RecordingError, match='calibration'):
        rec_file.gripper_finger_calibration()
    env.close()


def test_an_environment_without_a_model_is_refused(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((3, 3)), num_movers=1, render_mode=None, build_model=False)
    with pytest.raises(RecordingError, match='no MuJoCo model'):
        Recorder(env, tmp_path / 'no_model.npz')
    assert not (tmp_path / 'no_model.npz').exists()


def test_a_run_without_docking_records_no_equality_parameters(tmp_path):
    """A run whose model's equality parameters stay as stored records what it recorded before: no member for them, and every
    snapshot reads the stored model's.
    """
    env = make_planning_env()
    env.reset(seed=5)
    with Recorder(env, tmp_path / 'run.npz', part_size=32) as rec:
        for action in smooth_actions(env, 8):
            env.step(action)
    rec_file = Recording(rec.path)
    assert not [name for name in rec_file._npz.files if 'eq_data' in name]
    for index in (0, len(rec_file) // 2, len(rec_file) - 1):
        assert np.array_equal(rec_file.eq_data(index), env.model.eq_data)
    env.close()


def test_a_snapshot_after_a_shifted_parking_restores_the_forces_of_the_run(tmp_path):
    """Parking a rail mount moves its station weld to the pose the rail mount stands in (``DockingHandover`` writes it into the model's
    eq_data). A snapshot restored after a put-back 0.8 mm off the station's place gives the constraint forces the run had, where the
    model as stored would pull the rail mount to the pose of its first parking.
    """
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_docking_example_env import SixDPlatformMagBotDockingExampleEnv

    env = SixDPlatformMagBotDockingExampleEnv(render_mode=None)
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    out, back = docked.copy(), docked.copy()
    out[:, 0] += 0.05
    back[:, 0] += 0.0008
    back_undocked = back + (undocked - docked)

    def move(start, end, duration, live=None):
        num = round(duration / env.cycle_time)
        for i in range(num):
            w = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / num)
            env.step(start + (end - start) * w, num_cycles=1)
            if live is not None:
                # after mj_step, the derived quantities in data are those of the state the step started from, the last snapshot
                live.append((rec._num_snapshots - 1, env.data.qfrc_constraint.copy()))

    rec = Recorder(env, tmp_path / 'docking.npz', part_size=500)
    stored_eq_data = env.model.eq_data.copy()
    move(undocked, docked, 1.0)
    move(docked, out, 0.5)
    move(out, back, 0.5)
    move(back, back, 0.1)
    live = []
    move(back, back_undocked, 0.3, live=live)
    rec.close()

    put_backs = [d for d in env.docking_monitor.dockings if d.handover == 'put_back']
    assert len(put_backs) == 2 and all(abs(d.offset[0] - 0.0008) < 5e-5 for d in put_backs)
    assert not np.array_equal(env.model.eq_data, stored_eq_data)
    rec_file = Recording(rec.path)
    stale_model = rec_file._model_from_mjb(rec_file._npz['model_000000_mjb'].tobytes())
    stale_differs = 0.0
    for index, qfrc_constraint in live:
        assert np.array_equal(rec_file.eq_data(index), env.model.eq_data)
        assert np.array_equal(rec_file.snapshot(index).qfrc_constraint, qfrc_constraint)
        stale = mujoco.MjData(stale_model)
        mujoco.mj_setState(stale_model, stale, rec_file.state(index), SPEC)
        mujoco.mj_forward(stale_model, stale)
        stale_differs = max(stale_differs, float(np.abs(stale.qfrc_constraint - qfrc_constraint).max()))
    assert stale_differs > 0.1  # [N]
    # before the first put-back, the snapshots read the stored model's parameters again
    first_put_back = int(np.searchsorted(rec_file.time, put_backs[0].time))
    assert np.array_equal(rec_file.eq_data(first_put_back - 1), stored_eq_data)
    # a restored snapshot sets its parameters in the model it is restored with
    rec_file.snapshot(first_put_back - 1)
    assert np.array_equal(rec_file.model().eq_data, stored_eq_data)
    rec_file.snapshot(len(rec_file) - 1)
    assert np.array_equal(rec_file.model().eq_data, env.model.eq_data)
    env.close()
