"""Isaac Lab scene for 2v2 soccer: four Go2s on the soccer field.

Extends the single-robot direct-joint scene (``direct_env_cfg``, position
control) to four robots: ``robot`` (prim ``Robot``) and ``robot_1`` to
``robot_3`` (prims ``Robot_1`` to ``Robot_3``), the same asset, actuators
and startup randomization (friction, base mass) each.  Each robot has

- its own joint-position action term (``joint_pos``, ``joint_pos_1``, ...),
  so the scene takes ``[N, 48]`` actions, 12 per robot in robot order;
- its own copy of the stock 48-D proprioceptive observation group
  (``policy``, ``robot_1``, ...), noise included, with its own last action;
- a contact sensor on all its bodies, filtered by the ball: its net forces
  tell when the base is on the ground (falls), its filtered forces when the
  robot touches the ball.

One filter per robot body replaces the single-robot scene's ball sensor
filtered by every robot body (76 filters per environment with four
robots), under which Isaac Sim 4.5 often hung or crashed at startup.  The
scene keeps no reward terms: the 2v2 environment (``team_env``) computes
the stock motion regularizers per robot itself.

Importing this module needs Isaac Lab (launch the app first).
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from .direct_env_cfg import DirectSoccerEnvCfg
from .team_env import ACTION_TERMS, CONTACT_SENSORS, OBSERVATION_GROUPS, ROBOT_ASSETS, ROBOT_PRIMS

# Where each robot spawns before the first reset moves it (apart, so that
# nothing overlaps when physics starts).
SPAWN_XY = ((-1.5, 1.0), (-1.5, -1.0), (1.5, 1.0), (1.5, -1.0))
# Stock observation terms that read the robot asset.
_ASSET_TERMS = ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")


@configclass
class TeamSoccerEnvCfg(DirectSoccerEnvCfg):
    """Four position-controlled Go2s, a ball and the soccer field."""

    control: str = "position"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.control != "position":
            raise ValueError("the 2v2 scene uses position control")
        base_robot = self.scene.robot
        base_group = self.observations.policy
        for index, (asset, prim, action, group, sensor) in enumerate(
            zip(ROBOT_ASSETS, ROBOT_PRIMS, ACTION_TERMS, OBSERVATION_GROUPS, CONTACT_SENSORS)
        ):
            x, y = SPAWN_XY[index]
            robot = base_robot.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{prim}",
                init_state=base_robot.init_state.replace(pos=(x, y, base_robot.init_state.pos[2])),
            )
            setattr(self.scene, asset, robot)
            setattr(
                self.scene,
                sensor,
                ContactSensorCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{prim}/.*",
                    history_length=3,
                    update_period=self.sim.dt,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/SoccerBall"],
                ),
            )
            if index:
                setattr(self.actions, action, self.actions.joint_pos.replace(asset_name=asset))
                setattr(self.observations, group, deepcopy(base_group))
                for name in ("physics_material", "add_base_mass"):
                    term = deepcopy(getattr(self.events, name))
                    term.params["asset_cfg"] = SceneEntityCfg(asset, body_names=term.params["asset_cfg"].body_names)
                    setattr(self.events, f"{name}_{index}", term)
            observations = getattr(self.observations, group)
            for name in _ASSET_TERMS:
                getattr(observations, name).params = {"asset_cfg": SceneEntityCfg(asset)}
            observations.actions.params = {"action_name": action}

        self.scene.robot_ball_contact = None
        # The environment computes the motion regularizers per robot.
        for name in self.rewards.__dataclass_fields__:
            setattr(self.rewards, name, None)
        # Four robots per environment: room for four times the contacts.
        self.sim.physx.gpu_max_rigid_patch_count = 4 * 10 * 2**15


def team_soccer_env_cfg(*, num_envs: int, seed: int, device: str) -> TeamSoccerEnvCfg:
    """The 2v2 scene config for one training run."""

    cfg = TeamSoccerEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.seed = int(seed)
    cfg.sim.device = device
    return cfg
