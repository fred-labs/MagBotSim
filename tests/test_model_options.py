##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################
"""The model options ``weight_on_movers`` (the MagBots' weight on their movers) and ``mover_params['payload']`` (a payload on a
mover): both off by default, and each against a closed-form expectation.
"""

import json
import re

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import GripperMagBotsAPM4330, Recorder, Recording, SixDPlatformMagBotsAPM4330
from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv
from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv
from magbotsim.magbots import weight

from tests import default_models, test_docking_stations as docking

gym.register_envs(magbotsim)

STIFF = np.array([1e5, 1e5, 1e4])  # a translational hold that carries a MagBot's weight [N/m]
SIXD_REST = np.array([[0.56, 0.36, 0.24, 0.0, 0.0, 0.0], [1.32, 0.36, 0.266182, 0.0, 0.0, -0.785398]])
GRIPPER_Z = (0.22037 - 0.01 - 0.167732) / 2 + 0.167732 + 0.193 + 0.001
GRIPPER_REST = np.array([[0.48, 0.36, GRIPPER_Z, 0.0, 0.0, 0.0, 0.0], [1.44, 0.36, GRIPPER_Z, 0.0, 0.0, 0.0, 0.0]])
ENVS = {'sixd': (SixDPlatformMagBotExampleEnv, 'platform_pose_site_'), 'gripper': (GripperMagBotExampleEnv, 'gripper_pose_site_')}


@pytest.fixture
def no_window(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('render_mode=None must not open a viewer')

    monkeypatch.setattr('magbotsim.basic_magbot_env.rendering.MujocoViewerCollection', refuse)


def hold_rest(kind: str, seconds: float = 1.0, **kwargs):
    """An example environment holding its MagBots at rest for ``seconds``."""
    cls, _ = ENVS[kind]
    env = cls(render_mode=None, **kwargs)
    for _ in range(round(seconds / 0.1)):
        if kind == 'gripper':
            env.step(GRIPPER_REST.copy(), num_cycles=100, single_track=np.array([False, False]))
        else:
            env.step(SIXD_REST.copy(), num_cycles=100)
    return env


def mover_dof_z(model: mujoco.MjModel, body: int) -> int:
    return int(model.jnt_dofadr[model.body_jntadr[body]]) + 2


def magbot_roots(model: mujoco.MjModel) -> list[int]:
    return [b for b in range(model.nbody) if model.body_parentid[b] == 0 and 'magbot' in model.body(b).name]


#############################
# Off by default            #
#############################


def test_defaults_generate_the_models_from_before(monkeypatch):
    """With every option at its default, the environments generate the model XML they generated before the options existed."""
    assert default_models.model_digests(monkeypatch) == json.loads(default_models.FIXTURE.read_text())


def test_options_written_out_as_off_change_nothing(monkeypatch):
    expected = json.loads(default_models.FIXTURE.read_text())
    monkeypatch.setitem(
        default_models.ENVS,
        'SixDPlatformMagBotExampleEnv',
        lambda: SixDPlatformMagBotExampleEnv(render_mode=None, weight_on_movers=False, mover_stiffness=None),
    )
    monkeypatch.setitem(
        default_models.ENVS,
        'GripperMagBotExampleEnv',
        lambda: GripperMagBotExampleEnv(render_mode=None, weight_on_movers=False, mover_stiffness=np.array([150.0, 150.0, 10.0])),
    )
    monkeypatch.setitem(
        default_models.ENVS,
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        default_models._rl(
            'LongHorizonGlobalTrajectoryPlanningEnv-v0',
            layout_tiles=np.ones((3, 3)),
            num_movers=2,
            show_2D_plot=False,
            mover_params={'payload': {'mass': 0.0, 'offset': [0.02, 0.0]}},
        ),
    )
    monkeypatch.setitem(
        default_models.ENVS, 'StateBasedPushBoxEnv-v0', default_models._rl('StateBasedPushBoxEnv-v0', mover_params={'payload': {}})
    )
    assert default_models.model_digests(monkeypatch) == expected


#############################
# The MagBots' weight       #
#############################


@pytest.mark.parametrize('kind', ['sixd', 'gripper'])
def test_weight_needs_a_stiffness(kind, no_window):
    with pytest.raises(ValueError, match='mover_stiffness'):
        ENVS[kind][0](render_mode=None, weight_on_movers=True)
    with pytest.raises(ValueError, match='mover_stiffness'):
        ENVS[kind][0](render_mode=None, mover_stiffness=np.array([1e5, 1e5, 0.0]))


@pytest.mark.parametrize('kind', ['sixd', 'gripper'])
def test_weight_is_carried_by_the_movers(kind, no_window):
    """At rest, the movers carry the MagBots' whole weight through the couplings and sink by what each carries over the
    stiffness in z: sum of the couplings' vertical forces = the MagBots' mass times g, and each mover's sink = (its coupling
    force + its adapter's weight) / k_z.
    """
    off = hold_rest(kind, mover_stiffness=STIFF)
    on = hold_rest(kind, weight_on_movers=True, mover_stiffness=STIFF)
    m, d = on.model, on.data
    g = float(np.linalg.norm(m.opt.gravity))
    movers = [m.body(n).id for n in on.mover_names]
    carried = np.array([-d.qfrc_constraint[mover_dof_z(m, b)] for b in movers])  # N, the couplings' push down on each mover
    adapters = np.array([(m.body_subtreemass[b] - m.body_mass[b]) * g for b in movers])  # N, weighing on the mover itself
    magbot_mass = sum(m.body_subtreemass[r] for r in magbot_roots(m))

    np.testing.assert_allclose(carried.sum(), magbot_mass * g, rtol=1e-3)
    sink = np.array([off.data.xpos[off.model.body(n).id][2] - d.xpos[b][2] for n, b in zip(off.mover_names, movers, strict=True)])
    np.testing.assert_allclose(sink, (carried + adapters) / STIFF[2], rtol=0.02)
    # without the option, the couplings carry nothing: below 2 mN, the solver's residual at the soft welds, which a longer hold
    # does not lower (under 1e-4 of the MagBots' weight)
    m0, d0 = off.model, off.data
    carried_off = [-d0.qfrc_constraint[mover_dof_z(m0, m0.body(n).id)] for n in off.mover_names]
    np.testing.assert_allclose(carried_off, 0.0, atol=2e-3)  # N


@pytest.mark.parametrize('weight_on_movers', [False, True])
@pytest.mark.parametrize('magbot_class', [SixDPlatformMagBotsAPM4330, GripperMagBotsAPM4330])
def test_weight_acts_on_the_adapters_of_movers_attached_at_run_time(magbot_class, weight_on_movers):
    """Without mover indices every mover can be attached at run time and has an adapter, which weighs only with the option."""
    num_movers = magbot_class.NUM_CONNECTIONS + 1
    magbots = magbot_class(num_magbots=1, num_movers=num_movers, weight_on_movers=weight_on_movers)
    parts = magbots.generate_magbot_xml_strings(np.array([[0.5, 0.5, 0.001]]), {'custom_mover_body_xml_str_list': [None] * num_movers})
    adapters = parts['custom_mover_body_xml_str_list']
    gravcomp = '0' if weight_on_movers else '1'
    assert [re.findall(r'gravcomp="([^"]*)"', adapter) for adapter in adapters] == [[gravcomp]] * num_movers


def test_a_parked_gripper_with_its_weight_needs_a_larger_switch_tol(monkeypatch):
    """Its weight moves a parked gripper's rail mounts by more than the default ``switch_tol`` of the handover, which then picks up
    only some of them; the documented 3 mm picks up all.
    """

    class WeightedGripper(GripperMagBotsAPM4330):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{'weight_on_movers': True, **kwargs})

    monkeypatch.setitem(docking.NUM_MOVERS, WeightedGripper, docking.NUM_MOVERS[GripperMagBotsAPM4330])
    monkeypatch.setitem(docking.STATION_CLASSES, WeightedGripper, docking.STATION_CLASSES[GripperMagBotsAPM4330])
    handover, model = docking._make_model(WeightedGripper)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    handover.park_all(model, data, np.zeros((1, handover.num_connections), dtype=int))
    mover_dofs = np.concatenate([np.arange(6) + model.joint(f'mover_joint_{i}').dofadr[0] for i in range(handover.magbots.num_movers)])
    for _ in range(1000):
        data.qvel[mover_dofs] = 0.0  # nothing levitates the free movers of this scene
        mujoco.mj_step(model, data)

    # the movers dock at the nominal poses and leave along the take-out axis
    poses = handover.stations[0].get_mover_poses(z_m=docking.MOVER_Z)
    for i, pose in enumerate(poses):
        docking._set_mover_pose(model, data, i, pose[:2], pose[5])
    set_positions = np.array([data.qpos[model.joint(f'mover_joint_{i}').qposadr[0] :][:2] for i in range(handover.magbots.num_movers)])
    _, take_out_axis = docking._axes(handover)
    shift = np.linalg.norm(handover.get_rail_mount_xy(data)[0] - poses[:, :2], axis=1)
    assert 0.001 < shift.max() < 0.0025
    for switch_tol, all_picked_up in ((handover.switch_tol, False), (0.003, True)):
        handover.switch_tol = switch_tol
        handover.reset_handover_detection()
        handover.update(model, data, set_positions)
        handover.update(model, data, set_positions + 0.01 * take_out_axis)
        assert handover.magbots.connections_carried.all() == all_picked_up


@pytest.mark.parametrize('kind', ['sixd', 'gripper'])
def test_weight_keeps_the_mechanisms_shape(kind, no_window):
    """Under its weight, a MagBot's platform stays level (within 0.1 deg) and within 3 mm of its height without the weight."""
    _, site = ENVS[kind]
    off = hold_rest(kind, mover_stiffness=STIFF)
    on = hold_rest(kind, weight_on_movers=True, mover_stiffness=STIFF)
    for k in range(2):
        s_on, s_off = on.model.site(f'{site}{k}').id, off.model.site(f'{site}{k}').id
        tilt = np.degrees(np.arccos(np.clip(on.data.site_xmat[s_on].reshape(3, 3)[2, 2], -1.0, 1.0)))
        assert tilt < 0.1
        assert 0.0 < off.data.site_xpos[s_off][2] - on.data.site_xpos[s_on][2] < 0.003


@pytest.mark.parametrize('kind', ['sixd', 'gripper'])
def test_weight_edits_the_model(kind, no_window):
    on = ENVS[kind][0](render_mode=None, weight_on_movers=True, mover_stiffness=STIFF)
    off = ENVS[kind][0](render_mode=None)
    m = on.model
    roots = magbot_roots(m)
    assert len(roots) == 2
    for r in roots:
        bodies = [b for b in range(m.nbody) if r in _ancestors(m, b)]
        assert (m.body_gravcomp[bodies] == 0).all()
    adapters = [b for b in range(m.nbody) if m.body(b).name.endswith('_rail')]
    assert adapters and (m.body_gravcomp[adapters] == 0).all() and (off.model.body_gravcomp[adapters] == 1).all()
    movers = [m.body(n).id for n in on.mover_names]
    assert (m.body_gravcomp[movers] == 1).all()  # a mover's own weight stays with its levitation
    prefix = 'platform' if kind == 'sixd' else 'gripper'
    assert m.joint(f'{prefix}_z_0').type == mujoco.mjtJoint.mjJNT_SLIDE
    joint_eq = m.eq_type == mujoco.mjtEq.mjEQ_JOINT
    assert joint_eq.any()
    np.testing.assert_array_equal(m.eq_solref[joint_eq], [[0.002, 1.0]] * int(joint_eq.sum()))
    assert not np.allclose(off.model.eq_solref[off.model.eq_type == mujoco.mjtEq.mjEQ_JOINT], [0.002, 1.0])


def _ancestors(model: mujoco.MjModel, body: int) -> set[int]:
    out = {body}
    while body != 0:
        body = int(model.body_parentid[body])
        out.add(body)
    return out


def test_stiffen_joint_equalities_leaves_other_equalities():
    xml = '\n'.join(
        [
            '\t\t<joint joint1="a" joint2="b"/>',
            '\t\t<joint name="c" joint1="a" joint2="b" polycoef="0 -1 0 0 0"/>',
            '\t\t<joint joint1="a" joint2="b" solref="0.02 1"/>',
            '\t\t<connect site1="s" site2="t" solref="0.005 1"/>',
        ]
    )
    out = weight.stiffen_joint_equalities(xml).split('\n')
    assert out[0] == '\t\t<joint joint1="a" joint2="b" solref="0.002 1"/>'
    assert out[1] == '\t\t<joint name="c" joint1="a" joint2="b" polycoef="0 -1 0 0 0" solref="0.002 1"/>'
    assert out[2] == '\t\t<joint joint1="a" joint2="b" solref="0.002 1"/>'
    assert out[3] == '\t\t<connect site1="s" site2="t" solref="0.005 1"/>'


#############################
# A payload on a mover      #
#############################


def make_planning_env(mover_params=None, num_movers=2):
    env = gym.make(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        layout_tiles=np.ones((3, 3)),
        num_movers=num_movers,
        show_2D_plot=False,
        render_mode=None,
        mover_params=mover_params,
    ).unwrapped
    env.reset(seed=0)
    return env


def test_payload_sits_on_the_mover_and_shifts_its_centre_of_mass():
    """The payload is a body of the given mass on the mover's top, at the given offset; the centre of mass of the mover and its
    payload lies at m_p * r_p / (m_mover + m_p) from the mover's centre.
    """
    mass, offset, size = np.array([0.8, 0.3]), np.array([[0.02, -0.01], [0.0, 0.0]]), np.array([0.03, 0.02, 0.01])
    env = make_planning_env({'payload': {'mass': mass, 'offset': offset, 'size': size}})
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    for i, name in enumerate(env.mover_names):
        mover, payload = m.body(name).id, m.body(f'payload_{i}').id
        assert m.body_parentid[payload] == mover
        np.testing.assert_allclose(m.body_mass[payload], mass[i])
        r = np.array([*offset[i], env.mover_size[i, 2] + size[2]])
        np.testing.assert_allclose(m.body_pos[payload], r)
        np.testing.assert_allclose(m.geom_size[m.geom(f'payload_geom_{i}').id], size)
        m_mover = m.body_mass[mover]
        np.testing.assert_allclose(m.body_subtreemass[mover], m_mover + mass[i])
        com = d.subtree_com[mover] - d.xpos[mover]
        np.testing.assert_allclose(com, mass[i] * r / (m_mover + mass[i]), atol=1e-12)
        assert m.body_gravcomp[payload] == 1.0
        geom = m.geom(f'payload_geom_{i}').id
        assert m.geom_contype[geom] == 0 and m.geom_conaffinity[geom] == 0


def test_a_mover_without_payload_mass_has_none():
    env = make_planning_env({'payload': {'mass': np.array([0.5, 0.0])}})
    assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, 'payload_0') >= 0
    assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, 'payload_1') == -1


def test_payload_is_carried_like_the_mover():
    """Gravity-compensated as the mover is, a payload does not sink a mover at rest: after a second of zero actions the mover
    stands within 0.1 mm of the same mover without a payload (its weight alone would sink it by m_p g / k_z = 78 mm).
    """
    heights = []
    for params in (None, {'payload': {'mass': 0.8, 'offset': [0.02, 0.0]}}):
        env = make_planning_env(params, num_movers=1)
        for _ in range(25):
            env.step(np.zeros(2))
        heights.append(env.data.xpos[env.model.body(env.mover_names[0]).id][2])
    np.testing.assert_allclose(heights[1], heights[0], atol=1e-4)


@pytest.mark.parametrize(
    'payload, match',
    [
        ({'mass': -0.1}, 'mass'),
        ({'mass': np.array([0.1, 0.2, 0.3])}, 'mass'),
        ({'mass': 0.1, 'offset': [0.0, 0.0, 0.0]}, 'offset'),
        ({'mass': 0.1, 'size': [0.0, 0.01, 0.01]}, 'size'),
        ({'mass': 0.1, 'centre': [0.0, 0.0]}, 'Unknown'),
    ],
)
def test_payload_is_checked(payload, match):
    with pytest.raises(ValueError, match=match):
        make_planning_env({'payload': payload})


def test_payload_is_in_the_recorded_model(tmp_path):
    env = make_planning_env({'payload': {'mass': 0.8, 'offset': [0.02, 0.0]}}, num_movers=1)
    with Recorder(env, tmp_path / 'payload.npz') as rec:
        for _ in range(3):
            env.step(np.zeros(2))
    model = Recording(rec.path).model(0)
    payload = model.body('payload_0').id
    np.testing.assert_allclose(model.body_mass[payload], 0.8)
    np.testing.assert_allclose(model.body_pos[payload][:2], [0.02, 0.0])
