from dataclasses import asdict, dataclass

import numpy as np
from mujoco import MjData, MjModel

from magbotsim.magbots.mover_coupling import NO_INDEX, wrap_angle
from magbotsim.reconfigurability.docking_handover import DockingHandover


@dataclass(frozen=True)
class Docking:
    """One docking of a mover at a station, as reported by ``DockingMonitor``: a handover (pick-up or put-back) with where the mover and
    the rail mount stood and how fast the mover was when the rail mount switched, or a docking in which nothing switched.

    Offsets are given in the station body frame: ``[0]`` along the take-out axis (x of the station), ``[1]`` along the entry axis (y of
    the station). Yaws are wrapped to (-pi, pi].

    :param handover: ``'pick_up'`` (a free mover at a parked rail mount) or ``'put_back'`` (a mover carrying a rail mount to its place
        in a station)
    :param switched: whether the rail mount was switched; False: the mover's set position came within ``approach_radius`` of the place
        and left it again without a handover
    :param time: the simulation time of the handover (a recording's snapshot at this time is the first in which the rail mount's welds
        are switched), or the time at which the set position left ``approach_radius`` (not switched) [s]
    :param idx_mover: the index of the mover
    :param idx_magbot: the index of the MagBot
    :param idx_c: the index of the connection
    :param idx_station: the index of the station
    :param offset: pick-up: the mover's position minus the rail mount's, i.e. how far the weld snaps the rail mount to the mover;
        put-back: the rail mount's position minus its nominal place in the station; not switched: the same where the mover last stood
        docked (see ``DockingMonitor``) [m]
    :param yaw_error: pick-up: the mover's yaw minus its docking yaw at the rail mount; put-back: the mover's yaw minus the yaw of a
        mover docked at the nominal place; not switched: the same where the mover last stood docked [rad]
    :param rail_mount_offset: the rail mount's position minus its nominal place in the station (pick-up: where the parked rail mount
        stood when it was taken) [m]
    :param rail_mount_yaw_error: the docking yaw at the rail mount minus the yaw of a mover docked at the nominal place [rad]
    :param approach_offset: where the mover last stood docked before it left the place (see ``DockingMonitor``), minus the
        nominal place: the mover's position (pick-up) or the rail mount's it carries (put-back), i.e. how far off the place it was
        driven, whatever the parked rail mount's offset; the values at the handover if the mover has not stood docked since it started
        there or last switched a rail mount there [m]
    :param approach_yaw_error: the mover's yaw minus the yaw of a mover docked at the nominal place, where it last stood docked
        [rad]
    :param speed: the mover's speed in the plane at the handover (not switched: where it last stood docked) [m/s]
    :param contact_speed: the mover's speed in the plane in the cycle in which it came within ``contact_radius`` of the rail mount
        (pick-up) or the rail mount it carries came within ``contact_radius`` of its nominal place (put-back), the last time before the
        handover (not switched: before the set position left ``approach_radius``); NaN if it did not come within ``contact_radius``
        from outside, e.g. a mover docked at the start or one that stayed there while its set position left and came back [m/s]
    """

    handover: str
    switched: bool
    time: float
    idx_mover: int
    idx_magbot: int
    idx_c: int
    idx_station: int
    offset: np.ndarray
    yaw_error: float
    rail_mount_offset: np.ndarray
    rail_mount_yaw_error: float
    approach_offset: np.ndarray
    approach_yaw_error: float
    speed: float
    contact_speed: float

    @property
    def distance(self) -> float:
        """The length of ``offset`` [m]."""
        return float(np.linalg.norm(self.offset))

    def as_dict(self) -> dict:
        """Return the docking as a dictionary of plain Python values (lists for the offsets)."""
        out = asdict(self)
        out['offset'] = [float(v) for v in self.offset]
        out['rail_mount_offset'] = [float(v) for v in self.rail_mount_offset]
        out['approach_offset'] = [float(v) for v in self.approach_offset]
        return out


class DockingMonitor:
    """Report each docking of a ``DockingHandover``: the offset, yaw error and speed of the mover when a rail mount is switched (pick-up,
    put-back), the speed at contact, and a docking in which nothing switched. The monitor only reads the simulation; it neither changes
    the handover nor decides whether a docking is good enough, which is left to the caller and its tolerances.

    ``update()`` must be called in each control cycle after ``DockingHandover.update()`` (and after any explicit ``pick_up()`` or
    ``put_back()``), before the integrator step, so that a handover is reported with the poses and velocities at which it happened. If the
    environment is recorded (see ``Recorder``) and holds the monitor as an attribute, each docking is also recorded as an event of kind
    ``'docking'`` with the fields of ``Docking``.

    A docking in which nothing switched (``switched=False``) is reported when the set position of a free mover enters
    ``approach_radius`` of a parked rail mount, or that of a carrying mover enters ``approach_radius`` of the nominal place of its rail
    mount in a station, and leaves it again without a handover: its set position moves farther than ``approach_radius`` plus
    ``LEAVE_MARGIN`` of it from the place, so that a mover staged at ``approach_radius`` does not enter and leave by numerical noise.
    The set position is the last one ``DockingHandover.update()`` got (otherwise the mover's position), so a mover held back by a
    contact still leaves when it is commanded away. A mover that starts inside, e.g. docked at the start or after a handover, has not
    entered.

    The values of a docking that did not switch, and the approach values of a handover, are those where the mover last stood docked
    before it left: they are taken in each cycle in which its set position steps into the station (along the entry axis for a free
    mover, in along the take-out axis for a carrying one), also past the place, or has stood still for ``still_time``, and held while
    it steps any other way. A set pose held for less than ``still_time`` between two steps, as by ``num_cycles`` of an environment's
    ``step()``, is no stand-still; one held for ``still_time`` or longer on the way out is, and the values are taken again there.
    A correction on the way in, an overshoot driven back onto the place or a short carry inside ``approach_radius`` thus ends with
    where the mover came to rest or last moved in, and a free mover that takes a parked rail mount on its way out along the take-out
    axis reports the place it was driven to, not the rail mount's offset. A mover that stops outside the place and leaves from there
    reports where it stopped. After a handover, the values are taken anew once the mover steps in or has stood still for ``still_time``
    since; if it leaves before that, the next handover's approach values are those at that handover.

    :param handover: the handover to monitor (its cached IDs must be up to date before ``reset()``)
    :param approach_radius: the distance within which a mover counts as docking [m], defaults to 0.01
    :param contact_radius: the distance within which a mover counts as in contact, for ``contact_speed`` [m], defaults to 0.002 (the
        default sideways clearance of ``DockingCollisionProxiesAPM4330``)
    :param still_time: how long the set position must stay where it is to count as standing still [s], defaults to 0.05; it must be
        longer than the time a set pose is held between two steps of a drive
    """

    #: the set position must move this far past approach_radius to leave the place, as a fraction of approach_radius, so that a mover
    #: staged at approach_radius does not enter and leave with every cycle
    LEAVE_MARGIN = 0.1

    def __init__(
        self, handover: DockingHandover, approach_radius: float = 0.01, contact_radius: float = 0.002, still_time: float = 0.05
    ) -> None:
        assert approach_radius > 0.0 and contact_radius > 0.0 and still_time > 0.0
        self.handover = handover
        self.approach_radius = float(approach_radius)
        self.contact_radius = float(contact_radius)
        self.still_time = float(still_time)
        self._recorder = None
        #: the dockings reported since the last ``reset()``
        self.dockings: list[Docking] = []
        self._ready = False

    def reset(self, model: MjModel, data: MjData) -> None:
        """Forget all dockings and take the current state as the start, e.g. after a reset or ``DockingHandover.park_all()``.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        """
        h = self.handover
        mover_body_ids = model.body_parentid[h.body_ids_mover_adapter]
        self._mover_dofadr = model.body_dofadr[mover_body_ids]
        self._mover_qposadr = model.jnt_qposadr[model.body_jntadr[mover_body_ids]]
        self.dockings = []
        n_movers, n_magbots, n_c = h.magbots.num_movers, h.num_magbots, h.num_connections
        # the connection (idx_magbot, idx_c) a mover is near, or None, and while near: its values where it stands, held
        # while its set position steps out of the station
        self._near: list[tuple[int, int] | None] = [None] * n_movers
        self._entered = np.zeros(n_movers, dtype=bool)
        self._closest: list[tuple[int, int, int, dict, str] | None] = [None] * n_movers
        self._held = np.zeros(n_movers, dtype=bool)
        self._last_set_xy = np.zeros((n_movers, 2))  # the set position where it last moved
        self._moved_at = np.full(n_movers, float(data.time))  # the time at which it last moved
        self._in_contact = np.zeros(n_movers, dtype=bool)
        self._contact_speed = np.full(n_movers, np.nan)
        self._parked = h.connection_station_indices.copy()
        self._carried = h.magbots.connection_mover_indices.copy()
        assert self._parked.shape == (n_magbots, n_c)
        self._ready = True
        self._observe(data, first=True)

    def _station_frame(self, idx_station: int, xy: np.ndarray) -> np.ndarray:
        return self.handover.stations[idx_station].rotation_matrix_xy().T @ xy

    def _values(self, data: MjData, idx_mover: int, idx_magbot: int, idx_c: int, idx_station: int, carried: bool) -> dict:
        """The offsets, yaw errors and speed of a mover at a connection in a station, in the current state."""
        h = self.handover
        rail_xy = h.get_rail_mount_xy(data)[idx_magbot, idx_c]
        nominal_xy = h.station_mover_xy_pos[idx_station, idx_c]
        dof = self._mover_dofadr[idx_mover]
        mover_xy = data.qpos[self._mover_qposadr[idx_mover] : self._mover_qposadr[idx_mover] + 2]
        station_yaw = h.stations[idx_station].get_mover_poses(z_m=0.0)[idx_c, 5]
        docking_yaw = h.magbots.get_docking_mover_yaws(data)[idx_magbot, idx_c]
        mover_yaw = h.get_mover_yaw(data=data, idx_mover=idx_mover)
        rail_mount_offset = self._station_frame(idx_station, rail_xy - nominal_xy)
        # where the mover (or the rail mount it carries) stands against the nominal place, whatever the parked rail mount's offset
        approach_offset = rail_mount_offset if carried else self._station_frame(idx_station, mover_xy - nominal_xy)
        if carried:
            offset, yaw_error = rail_mount_offset, float(wrap_angle(mover_yaw - station_yaw))
        else:
            mover_docking_yaw = h.magbots.get_docking_mover_yaw(data=data, idx_mover=idx_mover, idx_magbot=idx_magbot, idx_c=idx_c)
            offset = self._station_frame(idx_station, mover_xy - rail_xy)
            yaw_error = float(wrap_angle(mover_yaw - mover_docking_yaw))
        return {
            'offset': offset,
            'yaw_error': yaw_error,
            'rail_mount_offset': rail_mount_offset,
            'rail_mount_yaw_error': float(wrap_angle(docking_yaw - station_yaw)),
            'approach_offset': approach_offset,
            'approach_yaw_error': float(wrap_angle(mover_yaw - station_yaw)),
            'speed': float(np.linalg.norm(data.qvel[dof : dof + 2])),
        }

    def update(self, model: MjModel, data: MjData) -> None:
        """Report the handovers of this cycle and the dockings in which nothing switched. Call it after ``DockingHandover.update()`` and
        before the integrator step.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        """
        assert self._ready, 'call reset() first'
        self._observe(data, first=False)

    def _report(
        self,
        data: MjData,
        handover: str,
        switched: bool,
        idx_mover: int,
        idx_magbot: int,
        idx_c: int,
        idx_station: int,
        values: dict,
        approach: dict,
    ) -> None:
        docking = Docking(
            handover=handover,
            switched=bool(switched),
            time=float(data.time),
            idx_mover=int(idx_mover),
            idx_magbot=int(idx_magbot),
            idx_c=int(idx_c),
            idx_station=int(idx_station),
            offset=np.asarray(values['offset'], dtype=float).copy(),
            yaw_error=float(values['yaw_error']),
            rail_mount_offset=np.asarray(values['rail_mount_offset'], dtype=float).copy(),
            rail_mount_yaw_error=float(values['rail_mount_yaw_error']),
            approach_offset=np.asarray(approach['approach_offset'], dtype=float).copy(),
            approach_yaw_error=float(approach['approach_yaw_error']),
            speed=float(values['speed']),
            contact_speed=float(self._contact_speed[idx_mover]),
        )
        self.dockings.append(docking)
        if self._recorder is not None:
            self._recorder.event('docking', **docking.as_dict())

    def _observe(self, data: MjData, first: bool) -> None:
        h = self.handover
        parked, carried = h.connection_station_indices, h.magbots.connection_mover_indices
        # handovers since the last cycle, reported with the values of the state in which they happened (the welds switch only in the
        # integrator step that follows)
        switched = np.zeros(len(self._near), dtype=bool)
        if not first:
            for idx_magbot, idx_c in zip(*np.nonzero((parked != self._parked) | (carried != self._carried)), strict=True):
                was_parked, now_parked = self._parked[idx_magbot, idx_c], parked[idx_magbot, idx_c]
                if was_parked != NO_INDEX and carried[idx_magbot, idx_c] != NO_INDEX:
                    kind, idx_mover, idx_station = 'pick_up', carried[idx_magbot, idx_c], was_parked
                    values = self._values(data, idx_mover, idx_magbot, idx_c, idx_station, carried=False)
                elif now_parked != NO_INDEX and self._carried[idx_magbot, idx_c] != NO_INDEX:
                    kind, idx_mover, idx_station = 'put_back', self._carried[idx_magbot, idx_c], now_parked
                    values = self._values(data, idx_mover, idx_magbot, idx_c, idx_station, carried=True)
                else:
                    continue
                # the approach: where the mover last stood docked (the values taken for this place), or now
                closest = self._closest[idx_mover]
                approach = closest[3] if closest is not None and closest[:3] == (idx_magbot, idx_c, idx_station) else values
                self._report(data, kind, True, idx_mover, idx_magbot, idx_c, idx_station, values, approach)
                # the mover is inside the place it is at now, without having entered it; held until it steps in or stands still from now
                # on, since the weld that has just switched has not acted yet: the rail mount stands where it was before the handover
                switched[idx_mover] = True
                self._moved_at[idx_mover] = float(data.time)
                self._near[idx_mover] = (int(idx_magbot), int(idx_c))
                self._entered[idx_mover] = False
                self._closest[idx_mover] = None
                self._held[idx_mover] = True
                self._contact_speed[idx_mover] = np.nan
        self._parked = parked.copy()
        self._carried = carried.copy()

        rail_xy = h.get_rail_mount_xy(data)
        attachments = h.magbots.get_mover_attachments()
        for idx_mover, attachment in enumerate(attachments):
            mover_xy = data.qpos[self._mover_qposadr[idx_mover] : self._mover_qposadr[idx_mover] + 2]
            # where the mover is commanded to: its last set position given to the handover, otherwise where it is
            set_xy = (mover_xy if h.last_mover_pos_d is None else h.last_mover_pos_d[idx_mover, :2]).copy()
            # a step of the set position: from where it last moved; numerical noise is no step, and a mover's own position, used
            # without set positions, settles with small steps
            step = set_xy - self._last_set_xy[idx_mover]
            moved = bool(np.linalg.norm(step) >= (1e-6 if h.last_mover_pos_d is None else 1e-9))
            if first or moved:
                self._last_set_xy[idx_mover] = set_xy
                self._moved_at[idx_mover] = float(data.time)
            # the place this mover docks at, if any: the nearest parked rail mount (free mover), or the nominal place of the rail mount
            # it carries in the nearest station
            if attachment is None:
                indices_magbot, indices_c = np.nonzero(parked != NO_INDEX)
                if len(indices_c) == 0:
                    target = None
                else:
                    dists = np.linalg.norm(rail_xy[indices_magbot, indices_c] - set_xy, axis=1)
                    k = int(np.argmin(dists))
                    idx_magbot, idx_c = int(indices_magbot[k]), int(indices_c[k])
                    place_xy = rail_xy[idx_magbot, idx_c]
                    target = (idx_magbot, idx_c, int(parked[idx_magbot, idx_c]), place_xy, False)
            else:
                idx_magbot, idx_c = attachment
                dists = np.linalg.norm(h.station_mover_xy_pos[:, idx_c] - set_xy, axis=1)
                idx_station = int(np.argmin(dists))
                target = (idx_magbot, idx_c, idx_station, h.station_mover_xy_pos[idx_station, idx_c], True)

            # contact: the mover (or the rail mount it carries) itself within contact_radius of a place, wherever it is commanded to; a
            # mover that stays there while its set position leaves and returns, or switches a rail mount there, does not arrive again
            if attachment is None:
                contact_dists = np.linalg.norm(rail_xy[parked != NO_INDEX] - mover_xy, axis=1)
            else:
                contact_dists = np.linalg.norm(h.station_mover_xy_pos[:, attachment[1]] - rail_xy[attachment], axis=1)
            in_contact = bool((contact_dists < self.contact_radius).any())
            arrived = in_contact and not self._in_contact[idx_mover] and not first and not switched[idx_mover]
            self._in_contact[idx_mover] = in_contact

            # near: the set position within approach_radius of the place (a mover held back by a contact is still commanded away)
            if target is None:
                near, key = False, None
            else:
                set_dist = float(np.linalg.norm(set_xy - target[3]))
                key = (target[0], target[1])
                radius = self.approach_radius * (1.0 + self.LEAVE_MARGIN if self._near[idx_mover] == key else 1.0)
                near = set_dist < radius
            if self._near[idx_mover] is not None and (not near or key != self._near[idx_mover]):
                # left the place without a handover
                if self._entered[idx_mover] and self._closest[idx_mover] is not None:
                    idx_magbot_l, idx_c_l, idx_station_l, values, kind_l = self._closest[idx_mover]
                    self._report(data, kind_l, False, idx_mover, idx_magbot_l, idx_c_l, idx_station_l, values, values)
                self._near[idx_mover] = None
                self._entered[idx_mover] = False
                self._closest[idx_mover] = None
                self._held[idx_mover] = False
                self._contact_speed[idx_mover] = np.nan
            if arrived:
                dof = self._mover_dofadr[idx_mover]
                self._contact_speed[idx_mover] = float(np.linalg.norm(data.qvel[dof : dof + 2]))
            if not near:
                if not in_contact:
                    self._contact_speed[idx_mover] = np.nan
                continue
            idx_magbot, idx_c, idx_station, _, is_carried = target
            if self._near[idx_mover] is None:
                self._near[idx_mover] = key
                self._entered[idx_mover] = not first
                self._closest[idx_mover] = None
                self._held[idx_mover] = False
                entering = True
            else:
                entering = False
            # the values where the mover last stood docked: taken while its set position steps into the station or stands still for
            # still_time (a set pose held for a few cycles between steps is no stand-still, nor is a slow drive away), held while it steps
            # any other way, i.e. out of the station along the entry axis, sideways, or (free mover) along the take-out axis, and taken
            # again once it steps in or comes to rest; so a correction on the way in, an overshoot driven back or a short carry ends
            # with where the mover docked, and a parked rail mount taken on the way out does not show in the approach
            if entering or switched[idx_mover]:
                pass  # taken at once when it enters, held in the cycle of a handover
            elif moved:
                station = h.stations[idx_station]
                step_station = station.rotation_matrix_xy().T @ step
                if is_carried:
                    inward = -step_station[0] > abs(step_station[1])
                else:
                    inward = -station.MOVER_ENTRY_SIGNS[idx_c] * step_station[1] > abs(step_station[0])
                self._held[idx_mover] = not inward
            elif float(data.time) - self._moved_at[idx_mover] >= self.still_time - 1e-9:
                self._held[idx_mover] = False
            if not self._held[idx_mover]:
                values = self._values(data, idx_mover, idx_magbot, idx_c, idx_station, carried=is_carried)
                self._closest[idx_mover] = (idx_magbot, idx_c, idx_station, values, 'put_back' if is_carried else 'pick_up')
