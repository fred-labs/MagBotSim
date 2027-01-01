.. _reconfigurability_api_reference:

Reconfigurability
=================

A docking station holds the rail mounts of a parked MagBot while its movers undock and leave. Movers can dock again to pick up the
MagBot and carry it away. Each rail mount is called a **connection**: a Gripper MagBot has three connections, and a 6D-Platform MagBot
has two.

Class responsibilities
----------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Responsibility
   * - ``DockingStationAPM4330``
     - Base class for station geometry. Stores the station's position and orientation, computes nominal mover poses with
       ``get_mover_poses()``, and generates station body and weld XML. Subclasses supply the layout and meshes for a specific MagBot.
   * - ``GripperMagBotAPM4330DockingStation``
     - Concrete station for the three rail mounts of a Gripper MagBot in its default configuration. Defines the three station parts,
       their mounting geometry, and the entry side and mover pose for each connection.
   * - ``SixDPlatformMagBotAPM4330DockingStation``
     - Concrete station for the two rail mounts of a 6D-Platform MagBot in its default configuration. Defines two station parts at the
       platform's default rail mount spacing, together with the entry sides and mover poses.
   * - ``DockingCollisionProxiesAPM4330``
     - Generates hidden collision geometry for mover adapter rails, rail mounts and station pins. The geometry models the channels,
       holes and stops that guide docking and removal. Its ``tol`` parameter sets the mechanical clearance.
   * - ``DockingHandover``
     - Tracks which station holds each parked connection and switches its weld between station and mover. Provides explicit
       ``pick_up()`` and ``put_back()`` calls, or automatic detection through ``update()``. When mover impedance controllers are
       supplied, it also switches responsibility for mover rotation control.
   * - ``DockingMonitor``
     - Reports each docking of a ``DockingHandover`` as a ``Docking``: at a pick-up or put-back, the offset and yaw error of the
       mover and of the rail mount against the station's nominal place, the mover's speed, and its speed at contact; and a docking
       in which nothing switched. It only reads the simulation and leaves tolerances to the caller.

Create an instance of the concrete station class for each station in the environment. The station meshes provide the visual model;
``DockingCollisionProxiesAPM4330`` supplies the contact geometry. Pass the same proxy configuration to the MagBots through
``station_proxies`` and to the station's ``generate_body_xml_str()`` through ``proxies`` so that both sides of the interface match.

``DockingHandover`` manages the attachment state during the simulation. Its ``switch_tol`` is the distance threshold for automatic
handover detection, separate from the mechanical clearance ``DockingCollisionProxiesAPM4330.tol``. The environment supplies the mover
motion commands; the handover class switches attachments as those commands are executed.

When passing impedance controllers to ``DockingHandover``, generate their actuator XML with all six axes enabled. A free mover needs
impedance yaw control; for a carried mover, the MagBot takes over yaw. The handover handler switches the control masks accordingly.
Changing a mask does not create missing actuators. ``park_all()``, ``pick_up()`` and ``put_back()`` reject incompatible masks before
changing welds, assignments or controller state.

Reading a docking
-----------------

``DockingHandover`` switches a rail mount when its conditions are met and skips silently otherwise. Whether a docking went as
intended is read with a ``DockingMonitor``: call its ``update()`` in each control cycle after ``DockingHandover.update()``, before
the integrator step. Each entry of ``monitor.dockings`` keeps the causes apart, so that each can be held against a tolerance of its
own:

* ``offset`` and ``yaw_error``: how far the mover stood from the rail mount it took (pick-up), or the rail mount from its nominal
  place in the station (put-back), in the station frame (along the take-out axis, along the entry axis);
* ``rail_mount_offset`` and ``rail_mount_yaw_error``: how far the rail mount stood from its nominal place, i.e. where a MagBot was
  parked off its place;
* ``approach_offset`` and ``approach_yaw_error``: how far from the nominal place the mover (at a put-back: the rail mount it carries)
  last stood docked before it left, i.e. how far off it was driven, whatever the parked rail mount's offset. The values are taken
  while the set position steps into the station or has stood still for the monitor's ``still_time`` (0.05 s by default), and
  held while it steps out or sideways, so a correction on the way in, an overshoot driven back or a short carry ends with where
  the mover docked. A set pose held for a few cycles between steps, as by ``num_cycles``, is no stand-still; one held for
  ``still_time`` or longer on the way out is, and the values are taken again there. A mover that has neither stepped in nor stood
  still since its last handover there has the values at the handover;
* ``speed``: the mover's speed at the handover, and ``contact_speed``: its speed when it came within ``contact_radius`` of the
  place, NaN if it did not arrive from outside, e.g. if it stayed there while its set position left and came back;
* ``switched=False``: the mover's set position came within ``approach_radius`` of the place and left it without a handover
  (moved farther than ``approach_radius`` plus ``DockingMonitor.LEAVE_MARGIN`` of it, so a mover staged at the radius does not
  enter and leave by numerical noise),
  e.g. because the parked rail mount stood farther than ``switch_tol`` from it; its values are those where it last stood docked.
  A mover that starts within ``approach_radius`` or has just switched a rail mount there is reported only once its set position has
  left ``approach_radius`` and come back, so a put-back that fails after a shorter carry is not reported.

``SixDPlatformMagBotDockingExampleEnv`` (``magbotsim.envs_without_rl_api.magbots.sixD_platform_docking_example_env``) parks a
6D-Platform MagBot in a station, and its two movers dock, pick it up and put it back by their set poses alone. Its
``parked_offset`` parks the MagBot off its nominal place. A recording of an environment that holds a ``DockingMonitor`` holds each
docking as an event, and the station welds' poses that parking writes into the model (:ref:`recording`).

Movement and attachment terms
-----------------------------

The following terms distinguish the mechanical movement from the simulated connections:

* **Docking / undocking:** A mover adapter mechanically engages with or disengages from a parked rail mount along the station's entry
  axis.
* **Pick-up / put-back:** Movers take the MagBot out of the station or return it along the station's take-out axis.
* **Handover:** A rail mount's weld changes from station to mover at pick-up, or from mover to station at put-back. Each connection is
  handed over individually.
* **Parked / carried:** A rail mount is welded to a station or to a mover adapter, respectively. A connection can also be neither
  parked nor carried.

Class reference
---------------

.. autoclass:: magbotsim.reconfigurability.docking_station.DockingStationAPM4330
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.gripper_magbot_docking_station.GripperMagBotAPM4330DockingStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.reconfigurability.sixD_platform_magbot_docking_station.SixDPlatformMagBotAPM4330DockingStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.reconfigurability.docking_collision_proxies.DockingCollisionProxiesAPM4330
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.docking_handover.DockingHandover
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.docking_monitor.DockingMonitor
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.docking_monitor.Docking
  :members:
  :no-index:

.. autoclass:: magbotsim.envs_without_rl_api.magbots.sixD_platform_docking_example_env.SixDPlatformMagBotDockingExampleEnv
  :members:
  :no-index:
