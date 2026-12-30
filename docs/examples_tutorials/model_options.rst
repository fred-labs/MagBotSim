.. _model_options:

Model Options: a MagBot's Weight and a Payload
==============================================

Two options of the model are off by default. Left at their defaults, the environments generate the same MuJoCo models
as without them.

The MagBots' Weight on Their Movers
-----------------------------------

By default, every body of a MagBot is gravity-compensated and the MagBot hangs on planar joints (x, y, yaw) to the world:
its weight never reaches its movers. ``weight_on_movers=True`` (an argument of ``SixDPlatformMagBotsAPM4330`` and
``GripperMagBotsAPM4330``, and of their example environments) lets the weight act:

- gravity acts on the mechanism and on the mover adapters; a mover's own weight stays with its levitation, as before;
- the MagBot gets a vertical slide joint beside its planar ones (``platform_z_<idx>``, ``gripper_z_<idx>``), so that the
  world no longer carries it: the movers do, through the couplings;
- the mechanism's joint equalities, which couple its joints as its gears and belts do, are made stiff
  (``solref="0.002 1"``). Their default solver reference carries nothing while the mechanism weighs nothing, but under
  its weight it gives way: the 6D platform would pitch by up to about 3 degrees and the gripper's platform tilt by about
  1 degree.

The movers' height controller then carries the weight. An impedance controller answers it with its stiffness: a mover
sinks by the weight it carries, its adapter's included, over the stiffness in z, and the mechanism pushes its movers
apart against the stiffness in x and y. At the example environments' default stiffness, (150, 150, 10) N/m for the
gripper, its movers sink about 13 mm, below the tile surface, while its platform rises about 10 mm; at (100, 100, 10)
N/m the 6D platform's movers sink as far and its platforms fall 15-18 mm. So their ``weight_on_movers=True`` requires
``mover_stiffness``, the translational stiffness (x, y, z) of the movers' impedance controllers:

.. code-block:: python

    import numpy as np
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv(render_mode=None, weight_on_movers=True, mover_stiffness=np.array([1e5, 1e5, 1e4]))

At rest, at a stiffness of (1e5, 1e5, 1e4) N/m, the movers of the example environments carry their MagBots' whole mass
(2.23 kg per gripper, 1.39 kg per 6D platform) and sink by 0.75-0.83 mm; the 6D platform stands 0.8 mm lower and stays
level within 0.1 degrees, the gripper's platform 2.3 mm lower. The weight a mover carries from its MagBot is the vertical
force of the constraints on its free joint, ``-data.qfrc_constraint[dof_z]``, which a recording's restored snapshots give;
its adapter, a body of the mover (0.065 kg on the 6D platform's movers, 0.076 kg on the gripper's), weighs on it besides.

A hold this stiff follows a jump of its pose target at once, with or without the weight: where the first setpose puts a
mover's target away from where the environment built it, or the inverse kinematics moves a target in one cycle (the
gripper's switch to single-track mode moves one mover's target by about 0.16 m at rest), the mover jumps after it, at
more than 10 m/s.

In a docking station, the station's welds carry the weight and give way under it: the rail mount of a parked gripper that
moves most settles 1.5 to 2.5 mm from its nominal position, depending on the station's yaw. This is farther than the default
``switch_tol`` (1 mm) of ``DockingHandover``, which then picks up only some of the rail mounts, without an error. Give the
handover of a gripper with ``weight_on_movers=True`` a larger one, e.g. ``switch_tol=0.003``. At a cycle time of 1 ms,
the 6D platform settles within the default.

A Payload on a Mover
--------------------

``mover_params['payload']`` puts a payload on the top of a mover: a rigid box named ``payload_<idx>``, with a ``mass``
(kg, one value or one per mover; 0, the default, is no payload), an ``offset`` (the planar offset (x, y) of its center
from the mover's center, in the mover's frame, m) and a ``size`` (half-sizes, m):

.. code-block:: python

    import gymnasium as gym
    import numpy as np
    import magbotsim

    gym.register_envs(magbotsim)
    env = gym.make(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        layout_tiles=np.ones((3, 3)),
        num_movers=2,
        show_2D_plot=False,
        render_mode=None,
        mover_params={'payload': {'mass': np.array([0.8, 0.0]), 'offset': np.array([[0.02, 0.0], [0.0, 0.0]])}},
    )

The payload's mass and inertia move with the mover, so an offset payload shifts the mover's center of mass by
:math:`m_p r_p / (m_{mover} + m_p)`. Like the mover, the payload is gravity-compensated: the levitation carries its weight.
It collides with nothing. Its mass and offset are part of the model, so a recording holds them:
``Recording(path).model(k).body('payload_0')`` gives ``mass`` and ``pos``.
