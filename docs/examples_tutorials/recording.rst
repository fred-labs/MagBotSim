.. _recording:

Recording a Run
===============

A MagBotSim environment can record its run into one file: the MuJoCo model, the integration state of every
control cycle, the commands as they were requested and applied, and what the environment detected itself
(resets, ends of episodes, collisions). Every quantity MuJoCo derives from a state, e.g. poses, velocities,
contacts and their forces, sensor values, and actuator forces, can then be computed afterwards from the
recording, without running the environment again. Recording is off by default.

Recording
---------

A :class:`magbotsim.Recorder` records an environment from its creation until ``close()``, the end of a ``with`` block,
or ``env.close()``. Without a path, it writes ``<EnvClass>_<UTC time>.npz`` in the current directory and names the file
in ``recorder.path``. Every control cycle is recorded; ``every_n_cycles`` records every n-th instead.

.. code-block:: python

    import gymnasium as gym
    import numpy as np
    import magbotsim

    gym.register_envs(magbotsim)

    env = gym.make(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        layout_tiles=np.ones((4, 4)),
        num_movers=3,
        show_2D_plot=False,
        render_mode=None,
    )
    env.reset(seed=0)
    env.action_space.seed(0)

    with magbotsim.Recorder(env, 'run.npz') as recorder:
        for _ in range(25):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
    env.close()

Any environment based on ``BasicMagBotEnv`` is recorded this way, with or without an RL API, with no change to the
environment: the recorder takes its snapshots in MuJoCo's control callback (``mjcb_control``), which MuJoCo calls in
every ``mj_step()`` and ``mj_forward()``. Recording only reads the simulation; its states are the same as without
recording. A ``reset()`` of a single-agent environment starts a new episode in the same file; the other environments
record their run as one episode.

Reading a Recording
-------------------

A :class:`magbotsim.Recording` reads the file with nothing but MagBotSim. The mover poses and velocities, times,
episodes, commands and events come directly from the file; ``snapshot(i)`` restores snapshot ``i`` into an ``MjData``
and calls ``mj_forward()``, which gives every quantity MuJoCo derives from the state. The following example computes
from the recording above what the run did not compute: the movers' heights, the distance between two movers, and the
contacts of one cycle.

.. code-block:: python

    run = magbotsim.Recording('run.npz')
    print(run)
    print(run.command_names)

    qpos = run.mover_qpos()  # (snapshots, movers, 7), no restoring needed
    height = qpos[:, :, 2]  # the height of each mover's centre above the tiles [m]
    distance_01 = np.linalg.norm(qpos[:, 0, :2] - qpos[:, 1, :2], axis=1)  # [m]
    i = int(np.argmin(distance_01))
    print(f'closest approach of movers 0 and 1: {distance_01[i]:.4f} m at t={run.time[i]:.3f} s (episode {run.episode[i]})')
    print(f'mover heights there: {np.round(height[i], 5)} m')

    data = run.snapshot(i)  # an MjData after mj_forward
    model = run.model(run.model_index[i])
    print('contacts:', data.ncon)
    for contact in data.contact[: data.ncon]:
        print(model.geom(contact.geom1).name, model.geom(contact.geom2).name, contact.dist)

Its output:

.. code-block:: text

    Recording('run.npz', magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env:LongHorizonGlobalTrajectoryPlanningEnv, 929 snapshots, 6 episodes)
    ['action_applied', 'action_requested', 'mover_pose_requested', 'mover_wrench_applied', 'mover_wrench_requested']
    closest approach of movers 0 and 1: 0.3361 m at t=0.000 s (episode 2)
    mover heights there: [0.009 0.009 0.009] m
    contacts: 0

A recording of a gripper MagBot holds the finger calibration of each model, so the finger angle the inverse kinematics
asked for can be read from the requested finger distance, without simulating the calibration again:

.. code-block:: python

    run = magbotsim.Recording('gripper.npz')  # a recording of e.g. GripperMagBotExampleEnv
    finger_distance = run.command('gripper_setpose_requested')[:, :, 6]  # (snapshots, MagBots) [m]
    finger_angle = run.gripper_finger_distance_to_angle(finger_distance, k=0)  # [rad], as the inverse kinematics did
    distance, angle, distance_max = run.gripper_finger_calibration(0)  # the samples and the largest distance

Each model has its own calibration: in a recording of several models, map the rows of model ``k`` with ``k``, e.g.
``finger_distance[run.model_index == k]``.

``run.snapshot_at(t, episode)`` restores the last snapshot at or before a time (it refuses an episode whose time
restarts, e.g. when an environment without a single-agent ``reset()`` creates new ``data``), ``run.command(name)`` gives a command
array, and ``run.event_kind``, ``run.event_time``, ``run.event_snapshot`` and ``run.event_info`` give the events.
A recording that was not closed, or is truncated, raises ``RecordingIncompleteError``;
``Recording(path, allow_incomplete=True)`` reads every part written completely, whenever the run ended. ``Recording(path, model_source='xml')`` rebuilds the models from MJCF, for a MuJoCo version that
cannot read the binary model; the derived quantities are then close to, but not exactly, those of the run.

What a Recording Does Not Hold
------------------------------

* The Python state of controllers, e.g. the integrated yaw error of the gripper MagBot or a random number generator:
  a snapshot restores the world, but continuing a run from it with the same controller is not the same run.
* The actions of multi-agent environments, whose ``step()`` is the environment's own; their states and collisions are
  recorded.
* The ends of episodes of a ``step`` method that was looked up before the recorder started (``step = env.step``): the recorder
  replaces the environment's ``step()`` while it records.
* Commands of controllers and MagBots that the environment does not hold as attributes.
* A finger calibration the gripper MagBot builds on demand, on a model of its own, because its
  ``update_cached_mujoco_data()`` was not called with the recorded model: ``gripper_finger_calibration()`` then raises an error.
* Changes to a model during the run other than to its equality parameters: each model is stored as it is when first seen.
  The equality parameters (``eq_data``) are recorded with every snapshot in which they differ from the stored model's, e.g.
  after ``DockingHandover`` has written the pose of a station weld into the model when it parked a rail mount
  (see ``part_p_eq_data``), and ``snapshot()`` restores them. The snapshots of one model share that model, so its ``eq_data``
  is that of the snapshot restored last: to step or forward a state of another snapshot, restore that snapshot first.
* Runs with the RK4 integrator, which evaluates the dynamics four times per step; a recorder refuses them.

A recorder needs MuJoCo's control callback, which is global to the process; it refuses to start when another callback is
set. Code that replaces the callback during a run, even if it restores it later, makes the recording fail: a recorder
checks the callback whenever a command, an event or ``close()`` reaches it, and the simulation time from one cycle to the
next, so that cycles stepped without it are detected. Several environments in one process can be recorded at the same time.

File Format
-----------

A recording is a ZIP file of NumPy ``.npy`` arrays, compressed with DEFLATE, i.e. the format of
``numpy.savez_compressed()``. ``numpy.load()`` opens a closed recording, and :class:`magbotsim.Recording` reads it
(see below). The file is written in parts while the simulation runs, so the memory a long run needs is bounded by one
part. Each array is complete on disk once it is written, with its size and checksum in its local ZIP header; the ZIP
directory at the end of the file is written by ``close()``. A run that ends without closing its recording therefore
leaves a file that ``numpy.load()`` cannot open, but whose parts written completely ``Recording`` reads from their
local headers (it is then incomplete, see ``end`` below).

The arrays are named as follows (``k`` is a model index, ``p`` a part index, both zero-padded to six digits).
Strings are NumPy unicode arrays (no pickled objects). Units are those of the model, i.e. m, kg, s and rad
with MagBotSim's default parameters.

**Header**, written when recording starts:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Name
     - Shape, type
     - Meaning
   * - ``format``
     - (), str
     - always ``magbotsim-recording``
   * - ``format_version``
     - (), int64
     - the version of this format, currently ``1``. A reader refuses a version it does not know.
   * - ``magbotsim_version``, ``mujoco_version``
     - (), str
     - the versions that wrote the recording
   * - ``state_spec``
     - (), int64
     - the MuJoCo state specification of the ``state`` rows, ``mjSTATE_INTEGRATION``
   * - ``every_n_cycles``
     - (), int64
     - the recording rate: one snapshot every n-th cycle (see ``part_p_cycle``)
   * - ``env_class``
     - (), str
     - the environment's class, ``module:QualifiedName``
   * - ``env_params``
     - (), str
     - JSON object of the arguments the environment was constructed with (NumPy arrays as lists, other objects
       as their ``repr``)

**Models**, written when a model is first seen. The trajectory-planning and pushing environments load a new
model at every reset; each distinct model is stored once.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Name
     - Shape, type
     - Meaning
   * - ``model_k_mjb``
     - (bytes,), uint8
     - the compiled model as MuJoCo's binary model (``mj_saveModel``). It rebuilds the model exactly, meshes
       included, with the MuJoCo version in ``mujoco_version``.
   * - ``model_k_xml``
     - (), str
     - the model as MJCF (``mj_saveLastXML``), empty if MuJoCo could not save it. It rebuilds the model with another
       MuJoCo version, but not bit for bit (numbers are written with limited precision) and its mesh files must be
       found at the paths it names.
   * - ``model_k_xml_error``
     - (), str
     - why ``model_k_xml`` is empty, otherwise empty. MuJoCo does not save a model in which a rail mount is already parked in
       a station when it is first recorded, because parking changed the station weld's pose
   * - ``model_k_nq``, ``model_k_nv``, ``model_k_state_size``
     - (), int64
     - the number of position and velocity coordinates and the length of a state row
   * - ``model_k_mover_names``
     - (movers,), str
     - the names of the mover bodies
   * - ``model_k_mover_qposadr``, ``model_k_mover_dofadr``
     - (movers,), int64
     - the addresses of the movers' free joints in ``qpos`` (7 values each) and ``qvel`` (6 values each)
   * - ``model_k_gripper_finger_distance``, ``model_k_gripper_finger_angle``
     - (samples,), float64
     - only with a gripper MagBot: its finger calibration, which it simulates when it loads the model. The distances
       between the finger pads [m], ascending, and the finger (jaw) angle [rad] at each. The inverse kinematics maps a
       finger distance to the finger angle by the cubic spline through these samples, for every gripper MagBot of the model.
   * - ``model_k_gripper_finger_distance_max``
     - (), float64
     - only with a gripper MagBot: the largest finger distance the inverse kinematics accepts (``f_d_max``) [m]. A model
       holds one value of it: a gripper whose ``f_d_max`` changes during the recording of a model fails the recording.

The arrays of a model are written in this order; the gripper's calibration follows once the gripper has computed it for the model.

**Parts**, each holding consecutive snapshots of one model. ``n`` is the number of snapshots in the part.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Name
     - Shape, type
     - Meaning
   * - ``part_p_model``
     - (), int64
     - the model index ``k`` of all snapshots in this part
   * - ``part_p_time``
     - (n,), float64
     - the simulation time ``data.time`` [s]
   * - ``part_p_cycle``
     - (n,), int64
     - the number of the cycle since recording started (counting from 0): each evaluation of the environment's
       ``data``, i.e. each control cycle and each ``mj_forward()`` the environment calls, e.g. at a reset
   * - ``part_p_episode``
     - (n,), int64
     - the episode, counting resets since recording started (from 0)
   * - ``part_p_state``
     - (n, state_size), float64
     - the MuJoCo state as given by ``mj_getState(model, data, state, mjSTATE_INTEGRATION)``: time, ``qpos``,
       ``qvel``, ``act``, ``history``, ``qacc_warmstart``, ``ctrl``, ``qfrc_applied``, ``xfrc_applied``, ``eq_active``,
       ``mocap_pos``, ``mocap_quat``, ``userdata``, plugin state, plastic state. ``eq_active`` says which welds hold, e.g.
       whether a rail mount is parked in a station or carried by a mover.
   * - ``part_p_eq_data``
     - (n, ``neq``, ``mjNEQDATA``), float64
     - only in a part in which the model's equality parameters (``eq_data``) differed from the stored model's in at least one
       snapshot: those parameters, NaN in the snapshots in which they did not differ. ``DockingHandover`` writes the relative
       pose of a station weld into ``eq_data`` when it parks a rail mount; the model is stored before. A run whose equality
       parameters stay as stored has no such array. ``Recording.eq_data(i)`` gives the parameters in effect at snapshot ``i``,
       and ``Recording.snapshot(i)`` sets them in the model before it restores the state.
   * - ``part_p_cmd_<name>``
     - (n, ...), float64
     - a command array (see below), NaN where it was not given
   * - ``part_p_event_time``
     - (e,), float64
     - the simulation time of each event of this part [s]
   * - ``part_p_event_kind``
     - (e,), str
     - the kind of each event (see below)
   * - ``part_p_event_snapshot``
     - (e,), int64
     - the index (over the whole recording) of the first snapshot after the event
   * - ``part_p_event_info``
     - (e,), str
     - a JSON object with the details of each event

**End**, written when the recording is closed:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Name
     - Shape, type
     - Meaning
   * - ``end``
     - (), str
     - JSON object with ``num_parts``, ``num_snapshots`` and ``num_models``. A file without it is incomplete: the run
       ended before the recording was closed.

When a Snapshot is Taken
^^^^^^^^^^^^^^^^^^^^^^^^

A snapshot is taken whenever MuJoCo evaluates the dynamics of the environment's ``data``, i.e. in every
``mj_step()`` and every ``mj_forward()``, after the controls were set and before the step integrates. In
MagBotSim, one control cycle is one ``mj_step()``. A snapshot therefore holds the state a step starts from together
with the controls applied during that step, and restoring it with ``mj_setState()`` and ``mj_forward()`` gives
exactly the poses, contacts, forces and sensor values the step computed. Restoring it and calling ``mj_step()``
gives the next recorded state, bit for bit. When the recording is closed, the current state is added as a last
snapshot.

Every evaluation counts as a cycle for ``every_n_cycles``, so an ``mj_forward()`` the environment calls, e.g.
at a reset, shifts which steps are recorded at a rate other than every cycle.

Commands
^^^^^^^^

What the MuJoCo state does not hold is recorded as commands. A command holds the last value given until a new one is
given, and is cleared at a reset and when a new model is loaded.

.. list-table::
   :header-rows: 1
   :widths: 32 20 48

   * - Name
     - Shape per snapshot
     - Meaning
   * - ``action_requested``
     - action shape
     - the action given to ``step()`` of a single-agent environment, before it is clipped to the action space;
       one that has not the shape of the action the environment passes to the base class's ``step()``, e.g. a dictionary or
       one component of the action, is recorded as passed there. One refused before a control cycle ran with it is not recorded
   * - ``action_applied``
     - environment-specific
     - the action after the clip and ``_step_callback()``, i.e. the action the environment applies in each cycle
   * - ``mover_pose_requested``
     - (movers, 7)
     - the pose (x, y, z [m], quaternion w, x, y, z) given to a mover's ``MoverImpedanceController.update()``
   * - ``mover_wrench_requested``
     - (movers, 6)
     - the forces [N] and torques [Nm] the impedance controller computed, before ``ctrl_callback()``
   * - ``mover_wrench_applied``
     - (movers, 6)
     - the forces and torques after ``ctrl_callback()``, as written to ``ctrl``; NaN for masked joints, e.g. the c-rotation
       of a mover attached to a MagBot, which the MagBot's own actuator turns. In the cycle of a pick-up, a
       ``DockingHandover`` updated after the controllers clears the c-torque in ``ctrl``, not in this array
   * - ``platform_setpose_requested``
     - (samples, 6)
     - the platform pose (x, y, z [m], Euler angles xyz [rad]) given to the 6D-platform MagBot's inverse kinematics
       ``platformSetPose2MoverSetPose()``, before its limits
   * - ``platform_mover_setpose``
     - (samples, 2, 6)
     - the mover poses that inverse kinematics returned (Euler angles xyz)
   * - ``gripper_setpose_requested``
     - (samples, 7)
     - the gripper pose (x, y, z [m], Euler angles xyz [rad], finger distance [m]) given to the gripper MagBot's
       ``gripperSetPose2MoverSetPose()``
   * - ``gripper_single_track``
     - (samples,)
     - whether the gripper MagBot's inverse kinematics computed the mover poses in single-track mode: 1 if it did, 0 if not,
       as given to ``gripperSetPose2MoverSetPose()`` in that cycle
   * - ``gripper_mover_setpose``
     - (samples, 3, 6)
     - the mover poses that inverse kinematics returned (Euler angles). Their c-rotation is the continuous angle each mover
       is to turn to, not wrapped to [-pi, pi]: the mover attached to connection 2 drives the fingers and turns ``s_m2``
       (about -182) rad per rad of finger angle, e.g. about -61 rad for a finger distance of 0.01 m

The controllers, MagBots and docking monitors recorded are those held by the environment as attributes (directly or in a list).
The mover index of a ``MoverImpedanceController`` is the index of its mover in ``mover_names``.

Events
^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Kind
     - When, and the keys of its info
   * - ``reset``
     - ``reset()`` of a single-agent environment is called; a new episode begins. It is recorded when ``reset()``
       begins, so its time is that of the previous episode's last state; its snapshot is the new episode's first.
       ``seed``
   * - ``episode_end``
     - ``step()`` of a single-agent environment returns ``terminated`` or ``truncated``. ``terminated``, ``truncated``.
       A truncation by a Gymnasium wrapper, e.g. the ``TimeLimit`` of ``gym.make()``, happens outside the environment and
       is not recorded; the episode's end is then the following ``reset``. The event of an environment that calls ``reset()``
       within its own ``step()`` follows that ``reset``
   * - ``mover_collision``
     - ``check_mover_collision()`` detects a collision in the current state (no ``mover_qpos`` given); ``movers``: the
       names of the movers checked
   * - ``wall_collision``
     - ``check_wall_collision()`` detects a collision in the current state; ``movers``: the names of the movers that
       collide with a wall
   * - ``other_collision``
     - ``_check_for_other_collisions_callback()`` of a single-agent environment detects a collision; ``info``
   * - ``model``
     - a new model was loaded; ``model``: its index
   * - ``docking``
     - a ``DockingMonitor`` held by the environment as an attribute reports a docking: a pick-up or put-back, or a docking in
       which nothing switched. The keys are the fields of ``Docking``: ``handover``, ``switched``, ``time``, ``idx_mover``,
       ``idx_magbot``, ``idx_c``, ``idx_station``, ``offset``, ``yaw_error``, ``rail_mount_offset``, ``rail_mount_yaw_error``,
       ``approach_offset``, ``approach_yaw_error``, ``speed``, ``contact_speed``
       (see :ref:`reconfigurability_api_reference`). A handover's snapshot is the first in which its welds are switched
