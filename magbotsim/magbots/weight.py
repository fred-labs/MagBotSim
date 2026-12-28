##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################
"""The ``weight_on_movers`` option of the MagBots: the XML edits that let a MagBot's weight act on its movers."""

import re

#: The solver reference of a MagBot's joint equalities when its weight acts: a time constant of 2 ms, critically damped.
#: The joint equalities couple the mechanism's joints as its gears and belts do. Soft, they carry nothing while the mechanism
#: weighs nothing, but under its weight they give way and twist the mechanism; this keeps its shape.
WEIGHT_COUPLING_SOLREF = '0.002 1'

_JOINT_EQUALITY = re.compile(r'^(\s*<joint\b(?=[^>]*\bjoint1=)[^>]*?)\s*/>\s*$')


def weigh_bodies(xml: str) -> str:
    """Let gravity act on every body of a MagBot's XML string (``gravcomp="0"``)."""
    return xml.replace('gravcomp="1"', 'gravcomp="0"')


def add_vertical_slide(xml: str, after_joint: str, joint_name: str) -> str:
    """Add a vertical slide joint ``joint_name`` to the MagBot's root body, on the line after its joint ``after_joint``, so that
    the world no longer carries the MagBot: its movers do, through the couplings.
    """
    lines = xml.split('\n')
    for i, line in enumerate(lines):
        if f'name="{after_joint}"' in line and '<joint' in line:
            indent = line[: len(line) - len(line.lstrip())]
            lines.insert(i + 1, f'{indent}<joint name="{joint_name}" type="slide" axis="0 0 1"/>')
            return '\n'.join(lines)
    raise ValueError(f'the MagBot has no joint {after_joint!r}')


def stiffen_joint_equalities(xml: str) -> str:
    """Give every joint equality of an ``<equality>`` XML string the solver reference ``WEIGHT_COUPLING_SOLREF``."""
    out = []
    for line in xml.split('\n'):
        m = _JOINT_EQUALITY.match(line)
        if m is not None:
            head = re.sub(r'\s+solref="[^"]*"', '', m.group(1))
            line = f'{head} solref="{WEIGHT_COUPLING_SOLREF}"/>'
        out.append(line)
    return '\n'.join(out)
