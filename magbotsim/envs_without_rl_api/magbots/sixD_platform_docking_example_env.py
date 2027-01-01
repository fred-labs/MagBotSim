##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import mujoco
import numpy as np

from magbotsim import (
    BasicMagBotEnv,
    DockingCollisionProxiesAPM4330,
    DockingHandover,
    DockingMonitor,
    MoverImpedanceController,
    SixDPlatformMagBotAPM4330DockingStation,
    SixDPlatformMagBotsAPM4330,
)


class SixDPlatformMagBotDockingExampleEnv(BasicMagBotEnv):
    """Example environment with one 6D-Platform MagBot that is parked in a docking station and picked up and put back by two movers.

    The MagBot starts parked in a ``SixDPlatformMagBotAPM4330DockingStation`` at the left edge of the field, its two movers free and
    undocked, outside the station on the entry axis of the rail mount each docks at (``undocked_mover_setposes()``). The movers are
    commanded by their set poses only (``step()``): the handover (``DockingHandover``) switches a rail mount from the station to a mover
    when the mover leaves the station along the take-out axis (+x of the station, here +x of the world), and back when the mover leaves
    along the entry axis (y of the station). A ``DockingMonitor`` (``docking_monitor``) reports each docking: where the mover and the
    rail mount stood and how fast the mover was when the rail mount switched, and a docking in which nothing switched.

    The MagBot uses the dynamic mover coupling and the station's collision proxies, i.e. a mover that enters the station misaligned by more
    than the proxies' clearance collides with the station or the rail mount.

    :param render_mode: the mode that is used to render the frames ('human', 'rgb_array' or None), defaults to 'human'. If set to None,
        no viewer is initialized, e.g. to run without a display.
    :param switch_tol: ``switch_tol`` of the handover [m], defaults to 0.001
    :param proxy_tol: ``tol`` of the station's collision proxies, the sideways clearance of a mover in the station [m], defaults to 0.002
    :param parked_offset: the offset of the parked MagBot from its nominal place in the station at the start, (x, y, yaw) in the station
        frame [m, m, rad], defaults to None, i.e. no offset. The rail mounts are parked where the MagBot stands, i.e. a mover docking at
        the nominal place is off by this offset.
    :param mover_stiffness: the translational stiffness (x, y, z) of the movers' impedance controllers [N/m], defaults to None, i.e.
        (1e4, 1e4, 1e3)
    """

    STATION_POS_XY = np.array([0.0, 0.48])  # [m] anchor of the station, at the left edge of the field
    STATION_YAW = 0.0  # [rad]
    UNDOCKED_DIST = 0.15  # [m] distance of an undocked mover from its docked position along the entry axis (rail rod out of the jaws)

    def __init__(
        self,
        render_mode: str | None = 'human',
        switch_tol: float = 0.001,
        proxy_tol: float = 0.002,
        parked_offset: np.ndarray | None = None,
        mover_stiffness: np.ndarray | None = None,
    ) -> None:
        self.switch_tol = float(switch_tol)
        self.proxies = DockingCollisionProxiesAPM4330(tol=proxy_tol)
        self.parked_offset = np.zeros(3) if parked_offset is None else np.asarray(parked_offset, dtype=float)
        if self.parked_offset.shape != (3,) or not np.isfinite(self.parked_offset).all():
            raise ValueError(f'parked_offset must be three finite values (x, y, yaw), got {parked_offset!r}.')
        self.mover_stiffness = np.array([1e4, 1e4, 1e3]) if mover_stiffness is None else np.asarray(mover_stiffness, dtype=float)
        if self.mover_stiffness.shape != (3,) or not (self.mover_stiffness > 0).all() or not np.isfinite(self.mover_stiffness).all():
            raise ValueError(f'mover_stiffness must be three finite values > 0 (x, y, z), got {mover_stiffness!r}.')

        self.num_magbots = 1
        num_movers = 2
        mover_mass = np.array([1.264] * num_movers)
        bumper_mass = np.array([0.05] * num_movers)
        mover_params = {
            'shape': 'mesh',
            'mesh': {
                'mover_stl_path': ['beckhoff_apm4330_mover'] * num_movers,
                'bumper_stl_path': ['beckhoff_apm4330_bumper'] * num_movers,
            },
            'mass': mover_mass - bumper_mass,
            'bumper_mass': bumper_mass,
        }
        collision_params = {'shape': 'box', 'size': np.array([[0.155 / 2, 0.155 / 2]] * num_movers) + 0.001}
        self.station = SixDPlatformMagBotAPM4330DockingStation(
            pos=np.array([*self.STATION_POS_XY, 0.0]), yaw=self.STATION_YAW, name='station'
        )
        self.initial_mover_z_pos = 0.001
        # the movers start undocked, outside the station on the entry axis of their connections
        self.initial_mover_start_xy_pos = self.undocked_mover_setposes()[:, :2]

        super().__init__(
            layout_tiles=np.ones((5, 4)),
            num_movers=num_movers,
            mover_params=mover_params,
            initial_mover_zpos=self.initial_mover_z_pos,
            table_height=0.2,
            collision_params=collision_params,
            initial_mover_start_xy_pos=self.initial_mover_start_xy_pos,
            custom_model_xml_strings=None,
            render_mode=render_mode,
            use_mj_passive_viewer=True,
        )

        self.impedance_controllers = [
            MoverImpedanceController(
                model=self.model,
                mover_joint_name=self.mover_joint_names[idx_mover],
                mover_half_height=self.mover_size[idx_mover, 2],
                joint_mask=DockingHandover.JOINT_MASK_FREE.copy(),
                translational_stiffness=self.mover_stiffness,
                rotational_stiffness=np.array([1.0, 1.0, 5.0]),
            )
            for idx_mover in range(self.num_movers)
        ]
        # z-pos of the rail mount origin of the parked MagBot (= z-pos of the mover adapter): mover z-pos + mover half height + 0.006 m
        self.rail_mount_z = float(self.initial_mover_z_pos + self.mover_size[0, 2] + 0.006)
        self.reload_model()

    def _custom_xml_string_callback(self, custom_model_xml_strings: dict[str, str] | None = None) -> dict[str, str]:
        """Add the MagBot, the station, the station welds and the actuators to the MuJoCo model (once the movers exist)."""
        if custom_model_xml_strings is None:
            custom_model_xml_strings = {'custom_mover_body_xml_str_list': [None] * self.num_movers}
        if not hasattr(self, 'impedance_controllers'):
            return custom_model_xml_strings

        self.magbots = SixDPlatformMagBotsAPM4330(
            num_magbots=self.num_magbots, num_movers=self.num_movers, cycle_time=self.cycle_time, station_proxies=self.proxies
        )
        self.handover = DockingHandover(
            stations=[self.station], magbots=self.magbots, switch_tol=self.switch_tol, impedance_controllers=self.impedance_controllers
        )
        self.docking_monitor = DockingMonitor(self.handover)

        # the MagBot where it is parked: the nominal place in the station plus parked_offset (station frame)
        nominal_xy = self.station.get_mover_poses(z_m=self.initial_mover_z_pos)[:, :2]
        rot = self.station.rotation_matrix_xy()
        dyaw = self.parked_offset[2]
        rot_offset = np.array([[np.cos(dyaw), -np.sin(dyaw)], [np.sin(dyaw), np.cos(dyaw)]])
        center = nominal_xy.mean(axis=0)
        parked_xy = center + rot @ self.parked_offset[:2] + (nominal_xy - center) @ rot_offset.T
        magbot_yaw = np.arctan2(*(parked_xy[1] - parked_xy[0])[::-1])
        custom_model_xml_strings = self.magbots.generate_magbot_xml_strings(
            initial_pos_xyz_mover_b=np.array([[parked_xy[1, 0], parked_xy[1, 1], self.initial_mover_z_pos]]),
            custom_model_xml_strings=custom_model_xml_strings,
            initial_yaw=np.array([magbot_yaw]),
        )
        custom_model_xml_strings['custom_assets_xml_str'] += type(self.station).generate_assets_xml_str()
        custom_model_xml_strings['custom_worldbody_xml_str'] = custom_model_xml_strings.get(
            'custom_worldbody_xml_str', ''
        ) + self.station.generate_body_xml_str(proxies=self.proxies, rail_mount_z=self.rail_mount_z)

        lines = ['\n\n\t<equality>', self.handover.generate_equality_xml_str(), '\t</equality>', '\n\t<actuator>']
        for idx_mover in range(self.num_movers):
            lines.append(self.impedance_controllers[idx_mover].generate_actuator_xml_string(idx_mover=idx_mover))
        lines.append(self.magbots.generate_actuator_xml_strings())
        lines.append('\n\t</actuator>')
        custom_model_xml_strings['custom_outworldbody_xml_str'] = (custom_model_xml_strings.get('custom_outworldbody_xml_str') or '') + (
            '\n'.join(lines)
        )
        return custom_model_xml_strings

    def reload_model(self) -> None:
        """Rebuild the MuJoCo model and data with the MagBot parked in the station and the movers undocked, and refresh the cached
        IDs.
        """
        # the movers are free in the new model, also if they carry the MagBot in the current one: actuators for all DoFs
        for controller in self.impedance_controllers:
            controller.set_joint_mask(DockingHandover.JOINT_MASK_FREE.copy())
        custom_model_xml_strings = self._custom_xml_string_callback(custom_model_xml_strings=self.custom_model_xml_strings_before_cb)
        model_xml_str = self.generate_model_xml_string(
            mover_start_xy_pos=self.initial_mover_start_xy_pos, mover_goal_xy_pos=None, custom_xml_strings=custom_model_xml_strings
        )
        self.model = mujoco.MjModel.from_xml_string(model_xml_str)
        self.data = mujoco.MjData(self.model)
        # the movers' yaws: the docking yaws at the nominal places of the rail mounts
        docked_yaws = self.docked_mover_setposes()[:, 5]
        for idx_mover, name in enumerate(self.mover_joint_names):
            adr = self.model.joint(name).qposadr[0]
            self.data.qpos[adr + 3 : adr + 7] = [np.cos(docked_yaws[idx_mover] / 2), 0.0, 0.0, np.sin(docked_yaws[idx_mover] / 2)]
        mujoco.mj_forward(self.model, self.data)

        self.update_cached_mover_mujoco_data()
        for controller in self.impedance_controllers:
            controller.update_cached_mujoco_data(self.model)
        self.magbots.update_cached_mujoco_data(self.model)
        self.handover.update_cached_mujoco_data(self.model)
        self.handover.park_all(
            model=self.model, data=self.data, connection_station_indices=np.zeros((1, self.magbots.NUM_CONNECTIONS), dtype=int)
        )
        mujoco.mj_forward(self.model, self.data)
        self.docking_monitor.reset(self.model, self.data)
        if self.render_mode is not None:
            self.viewer_collection.reload_model(self.model, self.data)
        self.render()

    def docked_mover_setposes(self) -> np.ndarray:
        """Return the mover set poses at which the movers are docked at the nominal places of the rail mounts in the station.

        :return: a numpy array of shape (num_movers, 6) (x, y, z, Euler angles xyz) [m, rad]
        """
        return self.station.get_mover_poses(z_m=self.initial_mover_z_pos)

    def undocked_mover_setposes(self, distance: float | None = None) -> np.ndarray:
        """Return the mover set poses outside the station, on the entry axis of the rail mount each mover docks at (the docked set
        poses moved out of the station by ``distance``).

        :param distance: the distance from the docked set poses along the entry axis [m], defaults to None, i.e. ``UNDOCKED_DIST``
        :return: a numpy array of shape (num_movers, 6) (x, y, z, Euler angles xyz) [m, rad]
        """
        distance = self.UNDOCKED_DIST if distance is None else distance
        poses = self.docked_mover_setposes()
        entry_axis = self.station.rotation_matrix_xy() @ np.array([0.0, 1.0])
        poses[:, :2] += distance * self.station.MOVER_ENTRY_SIGNS[:, np.newaxis] * entry_axis
        return poses

    def step(self, mover_setposes: np.ndarray, num_cycles: int = 40, render_every_cycle: bool = False) -> bool:
        """Perform one or multiple control cycles with the same mover set poses: handover, monitor, mover and MagBot controls, MuJoCo
        integrator step, rendering, and collision checking.

        :param mover_setposes: the set poses of the movers (numpy array of shape (num_movers, 6), x, y, z and Euler angles xyz) [m, rad].
            The yaw of a free mover is its set yaw; that of a mover attached to the MagBot is controlled by the MagBot and must be
            continuous (see ``SixDPlatformMagBotsAPM4330.control_platform()``)
        :param num_cycles: the number of control cycles, defaults to 40. ``docking_monitor`` counts set poses held for
            ``DockingMonitor.still_time`` (0.05 s by default) or longer as a stand-still, where it takes a docking's values again: a
            drive that holds its set poses for that long while a mover is still docking reads as stopping there
        :param render_every_cycle: whether to call ``render()`` after each integrator step, defaults to False
        :return: whether a wall or mover collision has occurred
        """
        mover_setposes = np.asarray(mover_setposes, dtype=float)
        assert mover_setposes.shape == (self.num_movers, 6)
        for _ in range(num_cycles):
            self._update_kinematics()
            self.handover.update(model=self.model, data=self.data, mover_pos_d=mover_setposes[:, :2])
            self.docking_monitor.update(model=self.model, data=self.data)
            attachments = self.magbots.get_mover_attachments()
            for idx_mover in range(self.num_movers):
                yaw = mover_setposes[idx_mover, 5]
                self.impedance_controllers[idx_mover].update(
                    model=self.model,
                    data=self.data,
                    pos_d=mover_setposes[idx_mover, :3],
                    quat_d=np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
                    additional_mass=0.0 if attachments[idx_mover] is None else self.magbots.magbot_masses[0] / 2,
                )
            self.magbots.control_platform(
                model=self.model,
                data=self.data,
                mover_poses_d=mover_setposes,
                current_mover_qpos=self.get_mover_qpos(mover_names=self.mover_names, add_noise=False),
                current_mover_qvels=self.get_mover_qvel(mover_names=self.mover_names, add_noise=False),
            )
            mujoco.mj_step(self.model, self.data, nstep=1)
            if render_every_cycle:
                self.render()
            wall_collision = self.check_wall_collision(
                mover_names=self.mover_names, c_size=self.c_size, add_safety_offset=False, mover_qpos=None, add_qpos_noise=True
            ).any()
            mover_collision = self.check_mover_collision(
                mover_names=self.mover_names, c_size=self.c_size, add_safety_offset=False, mover_qpos=None, add_qpos_noise=True
            )
            if wall_collision or mover_collision:
                return True
        self.render()
        return False


if __name__ == '__main__':
    env = SixDPlatformMagBotDockingExampleEnv()
    docked, undocked = env.docked_mover_setposes(), env.undocked_mover_setposes()
    carried = docked.copy()
    carried[:, 0] += 0.1  # out of the station along its take-out axis
    # dock, pick the MagBot up, carry it out and back, put it back and undock, then again; keyframes, each held for one step
    keyframes = [(undocked, 0.3), (docked, 1.5), (docked, 0.3), (carried, 1.0), (docked, 1.0), (docked, 0.3), (undocked, 1.0)]
    num_cycles = 10
    try:
        while True:
            start = undocked
            for goal, duration in keyframes:
                num_steps = max(1, round(duration / (num_cycles * env.cycle_time)))
                for i in range(num_steps):
                    w = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / num_steps)
                    if env.step(start + (goal - start) * w, num_cycles=num_cycles):
                        raise RuntimeError('collision')
                start = goal
            for d in env.docking_monitor.dockings:
                print(
                    f'{d.handover:8s} mover {d.idx_mover} switched={d.switched} at {d.time:.3f} s: approach offset '
                    f'{np.round(1e3 * d.approach_offset, 2)} mm, contact speed {1e3 * d.contact_speed:.1f} mm/s'
                )
            env.docking_monitor.dockings.clear()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
