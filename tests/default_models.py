##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################
"""The MuJoCo model XML that MagBotSim generates for a few environments with their default arguments, as sha256 digests.

``test_model_options.py`` compares them with ``fixtures/default_models.json``, which this module writes
(``python -m tests.default_models``): the fixture pins the models these environments generate with every model option off,
so that an option left at its default is shown to change none of them. A deliberate change to a default model, ours or
upstream's, rewrites it.
"""

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import magbotsim
from magbotsim import BasicMagBotEnv

gym.register_envs(magbotsim)

FIXTURE = Path(__file__).parent / 'fixtures' / 'default_models.json'
PACKAGE_DIR = str(Path(magbotsim.__file__).resolve().parent)


def _example(name: str):
    from magbotsim.envs_without_rl_api.magbots import gripper_example_env, sixD_platform_example_env

    cls = {
        'SixDPlatformMagBotExampleEnv': sixD_platform_example_env.SixDPlatformMagBotExampleEnv,
        'GripperMagBotExampleEnv': gripper_example_env.GripperMagBotExampleEnv,
    }[name]
    return lambda: cls(render_mode=None)


def _rl(env_id: str, **kwargs):
    def make():
        env = gym.make(env_id, render_mode=None, **kwargs)
        env.reset(seed=0)
        return env

    return make


ENVS = {
    'SixDPlatformMagBotExampleEnv': _example('SixDPlatformMagBotExampleEnv'),
    'GripperMagBotExampleEnv': _example('GripperMagBotExampleEnv'),
    'LongHorizonGlobalTrajectoryPlanningEnv-v0': _rl(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0', layout_tiles=np.ones((3, 3)), num_movers=2, show_2D_plot=False
    ),
    'StateBasedPushBoxEnv-v0': _rl('StateBasedPushBoxEnv-v0'),
}


def model_digests(monkeypatch=None) -> dict[str, str]:
    """The sha256 of the last model XML each environment of ``ENVS`` generates, with MagBotSim's install directory replaced
    by a placeholder (the mesh paths name it).
    """
    generated = []
    original = BasicMagBotEnv.generate_model_xml_string

    def capture(self, *args, **kwargs):
        xml = original(self, *args, **kwargs)
        generated.append(xml)
        return xml

    if monkeypatch is not None:
        monkeypatch.setattr(BasicMagBotEnv, 'generate_model_xml_string', capture)
    else:
        BasicMagBotEnv.generate_model_xml_string = capture
    try:
        out = {}
        for name, make in ENVS.items():
            generated.clear()
            env = make()
            env.close()
            out[name] = hashlib.sha256(generated[-1].replace(PACKAGE_DIR, '<magbotsim>').encode()).hexdigest()
        return out
    finally:
        if monkeypatch is None:
            BasicMagBotEnv.generate_model_xml_string = original


if __name__ == '__main__':
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps(model_digests(), indent=2) + '\n')
