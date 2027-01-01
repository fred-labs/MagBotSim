Changelog
=========

Fork additions (on v1.6.0a7)
----------------------------

The additions of this fork, on upstream's v1.6.0a7; the fork's version is ``1.6.0a7+fork.1``. Upstream's own releases follow
unchanged.

General
^^^^^^^
1. Added recording of runs (off by default): ``Recorder`` records any environment, without a change to it, into one
   compressed ``.npz`` file with the MuJoCo model, the integration state of every control cycle, the commands as requested
   and applied (actions, mover poses and wrenches, MagBot setposes and their inverse kinematics), and events (resets, ends
   of episodes, collisions). ``Recording`` reads it back and restores any snapshot. See :ref:`recording`.
2. Added ``render_mode`` to the MagBot example environments (``SixDPlatformMagBotExampleEnv``, ``GripperMagBotExampleEnv``,
   ``SixDPlatformMagBotApplicationExampleEnv``, ``GripperMagBotApplicationExampleEnv``). It defaults to ``'human'`` as
   before; ``render_mode=None`` runs them without a viewer, e.g. without a display.
3. Added the command array ``gripper_single_track`` to recordings: the gripper MagBot's single-track mode per cycle and
   MagBot, so that a switch of the mode during a run can be read from the recording. See :ref:`recording`.
4. Documented that the c-rotations returned by ``GripperMagBotsAPM4330.gripperSetPose2MoverSetPose()`` (and recorded as
   ``gripper_mover_setpose``) are continuous angles, not wrapped: the finger's mover turns about -182 rad per rad of finger
   angle, i.e. about -61 rad at a finger distance of 0.01 m and about -125 rad when fully open.
5. Added the gripper MagBot's finger calibration to recordings, once per model: the finger distances and angles it samples
   when it loads the model, and the largest finger distance its inverse kinematics accepts.
   ``Recording.gripper_finger_distance_to_angle()`` maps a requested finger distance to the finger angle as the inverse
   kinematics did, and ``Recording.gripper_finger_calibration()`` returns the samples. A MagBot stores such arrays with the
   model they were computed from through ``Recorder.model_arrays()``; a model holds one value of each, so a gripper whose
   ``f_d_max`` changes while its model is recorded fails the recording. See :ref:`recording`.
6. Added the model option ``weight_on_movers`` (off by default) to ``SixDPlatformMagBotsAPM4330``,
   ``GripperMagBotsAPM4330`` and their example environments: gravity acts on the mechanism and the mover adapters, the
   MagBot slides vertically, so its movers carry its weight through the couplings, and the mechanism's joint equalities are
   made stiff so that it keeps its shape under the weight. The adapters of all movers that can carry a rail mount weigh,
   whether they are attached at initialization or at run time. The example environments take ``mover_stiffness``, the
   translational stiffness of their movers' impedance controllers, which ``weight_on_movers=True`` requires.
   See :ref:`model_options`.
7. Added a payload on a mover (off by default): ``mover_params['payload']`` with its ``mass``, its planar ``offset`` from
   the mover's center and its ``size``. The payload is a gravity-compensated box ``payload_<idx>`` on the mover's top that
   collides with nothing; its mass and offset are part of the model, and so of a recording. See :ref:`model_options`.
8. The recorded command ``platform_mover_setpose`` holds the movers' poses with Euler angles (xyz), shape
   (num_samples, 2, 6), as ``SixDPlatformMagBotsAPM4330.platformSetPose2MoverSetPose()`` returns them. It replaces the
   poses with quaternions, shape (num_samples, 2, 7), that recordings of the fork's version 1.4.0a5 hold under this name,
   and their separate command ``platform_mover_setpose_euler``.

9. Added ``DockingMonitor``, which reports each docking of a ``DockingHandover`` as a ``Docking``: at a pick-up or put-back,
   how far the mover was off the rail mount (the weld's snap), how far the parked rail mount and the place where the mover last
   stood docked were each off the station's nominal place, the yaw errors, the mover's speed and its speed at contact, and a
   docking in which the mover left without a handover. A set position that stays where it is for ``still_time`` counts as
   standing still, not one held for a few cycles between steps. ``DockingHandover`` itself is unchanged.
   See :ref:`reconfigurability_api_reference`.
10. Added ``SixDPlatformMagBotDockingExampleEnv``, an example environment in which two movers dock with a 6D-Platform MagBot
    parked in a station, pick it up and put it back by their set poses; ``parked_offset`` parks the MagBot off its place.
    Run as a script, it docks, carries and puts back in a loop and prints each docking.
11. Recordings hold the models' equality parameters (``part_p_eq_data``) in every snapshot in which they differ from the stored
    model's, e.g. the pose of a station weld that ``DockingHandover`` writes into the model when it parks a rail mount, and
    ``Recording.snapshot()`` restores them, so that a snapshot after a parking gives the forces of the run. A run whose
    equality parameters stay as stored records what it recorded before. ``Recording.eq_data()`` gives them per snapshot.
    Recordings hold each ``DockingMonitor``'s dockings as ``docking`` events. See :ref:`recording`.

Bug Fixes
^^^^^^^^^
1. MagBotSim imports and runs with NumPy 1.26, which lacks ``np.bool`` as 1.24 and 1.25 do: it is replaced by
   ``np.bool_`` and ``bool``. The dependencies now say ``numpy>=1.26``.
2. The recording docs list the history and plastic state that ``mjSTATE_INTEGRATION`` holds in MuJoCo 4.1.

Pre-Release v1.6.0a7 (2026-12-18)
---------------------------------

General
^^^^^^^
1. Reuse object coverage across observation, info and reward calculations in ``StateBasedGlobalPushingEnv`` and its
   derived environments when the object pose, goal and geometry are unchanged.
2. Added ``LongHorizonGlobalTrajectoryPlanningEnvRelative``, which provides one relative observation block per mover 
   for a shared actor. See :ref:`lh_global_trajectory_planning_relative_env`.

Bug Fixes
^^^^^^^^^
1. Fixed inconsistent pose and velocity feedback in mover impedance control by updating MuJoCo kinematics before each control cycle. 
   This also improves reproducibility when restoring simulation states.
2. Fixed joint state access for hinge, slide, ball and free joints by consistently using ``get_joint_addrs_and_ndims()``. 
   Updated the Panda Box example and tutorials accordingly.
3. Unified goal hold duration and success timing in global pushing environments using ``early_termination_steps``.
4. Fixed energy tracking and jerk estimation in ``LongHorizonGlobalTrajectoryPlanningEnv``.
5. Fixed stale goal positions in observations after goal resampling.
6. Aligned the table top with the bottom of the tiles and added supports beneath the optional profile frame
   to keep its top 65 mm above the tile surface across different tile thicknesses.
7. Fixed incorrect dynamics limiting after physical contacts by using measured velocities and commanded accelerations for 
   XY motion and C-axis rotation. Retained analytical C-axis braking.
8. Optimized boundary ray computation by caching static tile geometry and ray directions.

Release v1.5.0 (2026-12-15)
---------------------------

General
^^^^^^^
1. Updated ``StateBasedGlobalPushingEnv`` and its derived environments:
    - Added ``get_mover_set_acc()`` to retrieve commanded mover accelerations.
    - Updated observations to include desired accelerations when ``learn_jerk=True``.
    - Updated dynamics limiting to use commanded velocities and accelerations.
    - Implemented analytical braking distance calculations for C-axis rotation.
    - Added ``get_boundary_rays()`` to expose unscaled, unclipped boundary distances in meters while preserving existing object-centric observations.
2. Updated ``StateBasedStaticObstaclePushingEnv`` and ``LongHorizonGlobalTrajectoryPlanningEnv``:
    - Use commanded velocities and accelerations for dynamics limiting.
    - Include desired accelerations in observations when ``learn_jerk=True``.
    - Added ``get_mover_set_acc()`` to retrieve commanded XY accelerations.

Bug Fixes
^^^^^^^^^
1. Fixed bugs in ``StateBasedGlobalPushingEnv`` and its derived environments:
    - Fixed incorrect C-axis actuator scaling and jerk integration in pushing environments.
    - Fixed mover instability during C-axis rotation by decoupling yaw from the impedance controller.
    - Fixed inconsistent object orientation measurements by applying the same yaw noise to both sine and cosine components.

Release v1.4.0 (2026-12-14)
---------------------------

General
^^^^^^^
1. Added optional, collision-enabled profile frames around exposed tile edges,
   including inner holes, through ``use_profile_frame``. The profile and cover tops are 0.065 m (6.5 cm) above the tile surface.
2. Updated ``StateBasedGlobalPushingEnv``:
    - Added H-, E-, and O-shaped objects and equilateral triangular prisms with configurable dimensions and mass.
    - Added random object type selection on reset from a configured list, with explicit reset overrides taking precedence.
    - Fixed pose reward calculations to use the geometry stored with each transition, independently of the current episode’s object type.
3. Added ``check_mover_rotation()`` and ``full_rotation_possible()`` to ``BasicMagBotEnv`` to check rotation limitations that some
   MagLev systems may have: a full 360° rotation is only possible within a tolerance ``tol`` around configurable rotation points
   (``rotation_points``). At all other positions, the yaw may deviate at most ``max_yaw_deviation`` (default: ±10°) from the nearest
   multiple of 90°. By default, ``get_default_tile_rotation_points()`` provides one possible variant of such a limitation 
   (Beckhoff XPlanar APS4322-0000-0000 tiles): the center, corners, and edge midpoints of a tile, if the mover fully covers existing tiles 
   there, i.e. not at the border of the tile layout or next to absent tiles. The rotation points can be specified via the 
   ``rotation_points`` parameter of ``BasicMagBotEnv``, ``BasicMagBotSingleAgentEnv``, and ``BasicMagBotMultiAgentEnv``.
4. Improved the stability of 6D-Platform MagBots during platform C-axis rotation.
5. Unified the coupling between mover rotation and end-effector motion across 6D-Platform and Gripper MagBots. Updated MagBot tutorial accordingly.
6. Gripper MagBot: Improve integral windup and mover actuator assignment. Add validation for non-finite pose inputs and unequal connection gear ratios.
7. Improve pushing environments:
    - Add optional object-centric observations and precision bonuses
    - Add HER-compatible goal-feature relabeling and a usage tutorial.
    - Optimize mover control, collision checks, rectangle vertex calculations, and dynamics limiting.
    - Prevent unintended changes to MuJoCo body positions.
    - Fix object coverage calculations and reset goal initialization.
    - Added ``require_mover_clearance`` to pushing environments. By default, sampled object start and goal poses leave conservative room for movers to pass. 
      Disabling it allows poses closer to outer boundaries and holes while keeping the full object footprint inside the system.
    - Explicit reset poses supplied through ``options`` override the additional clearance requirement while preserving collision checks, boundary containment, 
      and the minimum object–goal distance.
    - Added `mover_boundary_distances`, `object_boundary_distance`, and `object_goal_boundary_distance` to the info dictionary. 
      Values measure the minimum footprint-to-boundary distance, including holes, and return zero at contact or beyond the boundary.
    - Add ``precision_ramp_start`` (default: 0.8) and ``max_reset_attempts`` (default: 1000) as constructor arguments across pushing
      environments and their benchmark variants.
8. Added forward kinematics (purely geometric, assuming an ideal, rigid mechanism) for the Gripper and 6D-Platform MagBots:
    - ``GripperMagBotsAPM4330.moverSetPose2GripperSetPose()`` calculates the gripper pose, including finger distance, from mover poses
      with continuous (unwrapped) mover c-rotations. ``c_turns`` specifies full turns relative to the raw angle from the mover positions.
      ``finger_angle_to_distance()`` provides an approximate inverse of ``finger_distance_to_angle()`` using the finger calibration.
    - ``SixDPlatformMagBotsAPM4330.moverSetPose2PlatformSetPose()`` calculates the platform pose from the mover poses.
      ``moverDist2PlatformZPos()`` calculates platform heights from mover distances and heights. It clips distances to the allowed
      range and requires both input arrays to have the same shape.
9. Added flexible mover coupling for Gripper and 6D-Platform MagBots through the shared ``CouplableMagBots`` base class:
    - Movers can now be attached to or detached from a MagBot's rail mounts during the simulation using ``attach_mover()`` and
      ``detach_mover()``. Enable this dynamic mode by creating the MagBot without assigning movers. For a fixed assignment (static mode),
      specify the mover indices when creating the MagBot, as before. Only attached movers control the MagBot's end-effector motion.
    - Both MagBot constructors now require ``num_movers`` as their second argument.
    - Mover yaw actuators and welds are now named ``magbot_mover_actuator_c_{idx_mover}`` and
      ``mover_weld_m{idx_mover}_c{idx_c}_{idx_magbot}``; controller integral terms are stored per mover.

   See :ref:`mover_coupling_api_reference` for coupling modes and yaw conventions.
10. ``MoverImpedanceController.set_joint_mask()`` optionally sets the controls of disabled DoFs to zero (``data``)
11. 6D-Platform MagBot: Standardize platform connection order to A=0 and B=1
12. Added docking stations for MagBot pick-up and put-back (``GripperMagBotAPM4330DockingStation``, ``SixDPlatformMagBotAPM4330DockingStation``),
    handover between stations and movers via ``DockingHandover``, and optional collision proxies via ``station_proxies``.
    See :ref:`reconfigurability_api_reference`.
13. Enable forward and inverse kinematics without creating a ``BasicMagBotEnv`` instance using the existing MagBot classes, with automatic Gripper finger calibration.
14. Add model-free collision and rotation checks to ``BasicMagBotEnv``

Bug Fixes
^^^^^^^^^
1. Fixed initialization of ``BasicMagBotMultiAgentEnv``.
2. Fixed some minor discontinuity issues in edge cases:
    - Numerical rounding issue for z_p_min (in ``GripperMagBotsAPM4330Params``)
    - Finger distance to angle calculation now became c2 smooth (in ``GripperMagBotsAPM4330``)
3. Fixed stale rendering resources in ``MujocoViewerCollection`` after model reloads, which could
   cause missing objects or incorrectly displayed meshes.
4. Fix damping calculation for rotational component together with corresponding env examples (in ``MoverImpedanceController``)

Release v1.3.0 (2026-09-11)
---------------------------

General
^^^^^^^
1. Add Gripper MagBot including inverse kinematics controller
2. Update mujoco utils for compatibility with latest MuJoCo versions (3.12.0 and 3.13.0)

Release v1.2.0 (2026-07-18)
---------------------------

Bug Fixes
^^^^^^^^^
1. Fixed wrong joint position in 6D-Platform MagBot model.
2. Fixed wrong offset in 6D-Platform MagBot model.
3. Updated stl files for 6D-Platform MagBot model.

Release v1.1.0 (2026-05-08)
---------------------------

General
^^^^^^^
1. The ``_step_callback`` of the ``BasicMagBotSingleAgentEnv`` now returns the possibly modified action instead of None.
2. Added support for Python 3.14
3. The ``StateBasedGlobalPushingEnv`` and all related pushing environments, such as ``StateBasedPushBoxEnv``, ``StateBasedPushTEnv``,
   ``StateBasedPushLEnv``, and ``StateBasedPushXEnv`` now also support the rotation of the movers around the 
   z-axis (:math:`\gamma`-rotation) to establish more stable contacts with the object. It is possible, but not necessary, to specify 
   a limit for the :math:`\gamma`-rotation.

Performance
^^^^^^^^^^^
1. Added spatial hashing for mover-mover collision detection.
2. Precompute per-tile wall-segment lookup table for wall collision checks.
3. Added fast paths for uniform mover sizes and complete tile layouts in ``qpos_is_valid``.
4. Cached episode-level Shapely polygons in ``StateBasedGlobalPushingEnv`` to avoid rebuilding them on every step.
5. Removed ``scipy`` dependency and optimize rectangle vertex calculation in ``geometry_2D_utils``.

Bug Fixes
^^^^^^^^^
1. Fixed wrong mover bumper mass and corresponding examples in the documentation
2. Fixed wrong gainprm in all RL environments
3. Ensured correct maximum dynamics of the actions (RL environments). This is fixed by using the ``_step_callback``.

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.3 (2026-03-25)
---------------------------

General
^^^^^^^
1. Fixed bug in ``StateBasedGlobalPushingEnv-v0``
2. Updated RL examples

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.2 (2026-02-27)
---------------------------

General
^^^^^^^
1. Added the 6D-Platform MagBot (``SixDPlatformMagBotsAPM4330``)
2. Added tutorial on how to add MagBots to custom environments
3. Added example environments with MagBots (``SixDPlatformMagBotApplicationExampleEnv`` and ``SixDPlatformMagBotExampleEnv``)

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.1 (2025-11-24)
---------------------------

General
^^^^^^^
1. Used MuJoCo functions in ``MoverImpedanceController`` instead of ``scipy.spatial.transform.Rotation`` (better performance, but ``scipy.spatial.transform.Rotation`` is not completely replaced)
2. Added benchmark environments
3. Added ``StateBasedPushXEnv-v0`` and ``StateBasedPushLEnv-v0``
4. Updated throughput calculation in pushing environments and update benchmark results accordingly

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.0 (2025-11-08)
---------------------------

General
^^^^^^^
1.  Added the basic environments: ``BasicMagBotEnv``, ``BasicMagBotSingleAgentEnv``, ``BasicMagBotMultiAgentEnv``
2.  Added the following example environments for trajectory planning and object manipulation:
    ``LongHorizonGlobalTrajectoryPlanningEnv-v0``, ``StateBasedStaticObstaclePushingEnv-v0``, ``StateBasedGlobalPushingEnv-v0``,
    ``StateBasedPushBoxEnv-v0``, ``StateBasedPushTEnv-v0``
3.  Added a ``MoverImpedanceController`` that solves a position and orientation task
4.  Added the ``MujocoOffScreenViewer``: an extension of the Gymnasium OffScreenViewer that allows to also specify the groups
    of geoms to be rendered by the off-screen renderer
5.  Added the ``MujocoViewerCollection``: a manager for all renderers in a MuJoCo environment
6.  Added the ``Matplotlib2DViewer``: a simple viewer that displays the tile and mover configuration together with the mover
    collision offsets for debugging and analyzing planning tasks
7.  Added auxiliary functions for MuJoCo, collision checking and rotations
8.  Added benchmarks and latest results for trajectory planning and object pushing
9.  Added tutorials and examples on how to use MagBotSim
