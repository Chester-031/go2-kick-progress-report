"""Isaac Lab scene for 2v2 soccer: four Go2s on the soccer field.

Extends the single-robot direct-joint scene (``direct_env_cfg``, position
or velocity control) to four robots: ``robot`` (prim ``Robot``) and
``robot_1`` to ``robot_3`` (prims ``Robot_1`` to ``Robot_3``), the same
asset, actuators and startup randomization (friction, base mass) each.
Each robot has

- its own copy of the control's joint action term (``joint_pos`` or
  ``joint_vel``, then ``..._1`` to ``..._3``), so the scene takes
  ``[N, 48]`` actions, 12 per robot in robot order;
- its own copy of the stock 48-D proprioceptive observation group
  (``policy``, ``robot_1``, ...), noise included, with its own last action;
- a contact sensor on every one of its links, unfiltered (net force per
  link over the step's ``decimation`` physics substeps): the base's is the
  fall signal;
- except the last robot, one more contact sensor per link
  (``team_env.ROBOT_CONTACT_SENSORS``), filtered against every link of the
  later robots: the contact force between that link and each of theirs,
  read at the step's last physics substep, so ``team_env`` knows which
  robots touch (each pair once: the force is equal and opposite).  PhysX
  filters one sensor body against many bodies, not several against
  several, hence one sensor per link (57 per environment).

There is no ball contact sensor: the single-robot scene's sensor on the
ball, filtered by every robot body (76 filters per environment with four
robots), hung or crashed Isaac Sim 4.5 at startup in 4 of 9 launches (0 of
4 without it), and PhysX refuses a robot-side sensor over several bodies
with one ball filter.  ``team_env`` tells ball touches from geometry
instead.
The scene keeps no reward terms: the 2v2 environment computes its rewards
(and the logged motion cost) per robot itself.

Importing this module needs Isaac Lab (launch the app first).
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from .contact import ROBOT_BODY_NAMES
from .direct_env_cfg import DirectSoccerEnvCfg
from .team_env import CONTACT_SENSORS, OBSERVATION_GROUPS, ROBOT_ASSETS, ROBOT_CONTACT_SENSORS, ROBOT_PRIMS

# Where each robot spawns before the first reset moves it (apart, so that
# nothing overlaps when physics starts).
SPAWN_XY = ((-1.5, 1.0), (-1.5, -1.0), (1.5, 1.0), (1.5, -1.0))
# Room for contact patches, per environment (``team_soccer_env_cfg``).
PATCHES_PER_ENV = 80
# Stock observation terms that read the robot asset.
_ASSET_TERMS = ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")


@configclass
class TeamSoccerEnvCfg(DirectSoccerEnvCfg):
    """Four Go2s, a ball and the soccer field; ``control`` (position or
    velocity joint targets) as in the single-robot scene, for every robot."""

    control: str = "position"

    def __post_init__(self) -> None:
        super().__post_init__()
        base_robot = self.scene.robot
        base_group = self.observations.policy
        # The single-robot scene's action term (its actuator gains already
        # set for the control), copied for each robot.
        base_term = "joint_pos" if self.control == "position" else "joint_vel"
        base_action = getattr(self.actions, base_term)
        action_terms = (base_term, *(f"{base_term}_{index}" for index in range(1, len(ROBOT_ASSETS))))
        for index, (asset, prim, action, group, sensor) in enumerate(
            zip(ROBOT_ASSETS, ROBOT_PRIMS, action_terms, OBSERVATION_GROUPS, CONTACT_SENSORS)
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
                    history_length=self.decimation,
                    update_period=self.sim.dt,
                ),
            )
            later = ROBOT_PRIMS[index + 1 :]
            for link, name in zip(ROBOT_BODY_NAMES, ROBOT_CONTACT_SENSORS[index]):
                setattr(
                    self.scene,
                    name,
                    ContactSensorCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/{prim}/{link}",
                        filter_prim_paths_expr=[
                            f"{{ENV_REGEX_NS}}/{other}/{other_link}"
                            for other in later
                            for other_link in ROBOT_BODY_NAMES
                        ],
                    ),
                )
            if index:
                setattr(self.actions, action, base_action.replace(asset_name=asset))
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
        # The environment computes its rewards per robot.
        for name in self.rewards.__dataclass_fields__:
            setattr(self.rewards, name, None)
        # Four robots per environment: room for four times the contacts.
        self.sim.physx.gpu_max_rigid_patch_count = 4 * 10 * 2**15


def team_soccer_env_cfg(*, control: str, num_envs: int, seed: int, device: str) -> TeamSoccerEnvCfg:
    """The 2v2 scene config for one training run."""

    cfg = TeamSoccerEnvCfg(control=control)
    cfg.scene.num_envs = int(num_envs)
    # 32768 environments overflowed the fixed buffer at about 49 patches per
    # environment within minutes of random play; a patch overflow drops contacts.
    cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, PATCHES_PER_ENV * int(num_envs))
    cfg.seed = int(seed)
    cfg.sim.device = device
    return cfg
