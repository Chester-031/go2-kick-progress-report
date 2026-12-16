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
import hashlib
import os
from pathlib import Path
import tempfile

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


def build_analytical_go2_usd(orig_usd_path: str) -> str:
    """Return a cached local USD with Go2's 17 convex-hull ``Cylinder`` colliders
    replaced by 9 matching analytical ``Capsule`` / ``Sphere`` primitives:

    - 4 calves: 3 stacked cylinders each (12 total) -> 1 matching ``Capsule``
      (``r=0.013, h=0.176`` at ``(0.012, 0, -0.101)``, same ``[-0.202, 0]`` span);
    - 4 hips: 1 cylinder each (``r=0.046, h=0.040``) -> 1 ``Sphere`` (``r=0.046``);
    - ``Head_upper``: 1 cylinder (``r=0.050, h=0.090``) -> 1 ``Capsule`` (``r=0.048, h=0.010``).

    Base box, 4 thigh boxes, 4 foot spheres, ``Head_lower`` sphere, masses,
    inertias, joints, and visual meshes are untouched.  Eliminates convex-hull
    SAT narrowphase on every Go2 (27 -> 19 colliders, 17 -> 0 convex hulls),
    cutting PhysX step time by 20-32% and VRAM by 20-36%.
    """

    key = hashlib.sha1(orig_usd_path.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(os.environ.get("ROBOT_SOCCER_USD_CACHE", tempfile.gettempdir()))
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"go2_analytical_v1_{key}.usd"
    if out_path.exists() and out_path.stat().st_size > 0:
        return str(out_path)

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    orig_stage = Usd.Stage.Open(orig_usd_path)
    for prim in list(orig_stage.Traverse()):
        if prim.IsInstanceable():
            prim.SetInstanceable(False)
    flat_layer = orig_stage.Flatten()
    stage = Usd.Stage.Open(flat_layer)

    for prim in list(stage.Traverse()):
        p = str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetTypeName() != "Cylinder":
            continue
        if "_calf/collisions/mesh_1" in p or "_calf/collisions/mesh_2" in p:
            stage.RemovePrim(prim.GetPath())
        elif "_calf/collisions/mesh_0" in p:
            path = prim.GetPath()
            stage.RemovePrim(path)
            cap = UsdGeom.Capsule.Define(stage, path)
            cap.CreateRadiusAttr(0.013)
            cap.CreateHeightAttr(0.176)
            cap.CreateAxisAttr("Z")
            UsdGeom.Xformable(cap.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.012, 0.0, -0.101))
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        elif "_hip/collisions/mesh_0" in p:
            t_attr = prim.GetAttribute("xformOp:translate")
            t_val = t_attr.Get() if (t_attr and t_attr.HasAuthoredValueOpinion()) else Gf.Vec3d(0.0, 0.0, 0.0)
            path = prim.GetPath()
            stage.RemovePrim(path)
            sph = UsdGeom.Sphere.Define(stage, path)
            sph.CreateRadiusAttr(0.046)
            UsdGeom.Xformable(sph.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(t_val))
            UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
        elif "Head_upper/collisions/mesh_0" in p:
            path = prim.GetPath()
            stage.RemovePrim(path)
            cap = UsdGeom.Capsule.Define(stage, path)
            cap.CreateRadiusAttr(0.048)
            cap.CreateHeightAttr(0.010)
            cap.CreateAxisAttr("Z")
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())

    tmp_path = cache_dir / f"go2_analytical_v1_{key}.{os.getpid()}.tmp.usd"
    stage.Export(str(tmp_path))
    os.replace(tmp_path, out_path)
    return str(out_path)


@configclass
class TeamSoccerEnvCfg(DirectSoccerEnvCfg):
    """Four Go2s, a ball and the soccer field; ``control`` (position or
    velocity joint targets) as in the single-robot scene, for every robot.

    By default (``full_sensors=False``), training omits the 57 filtered
    robot-robot contact sensors (``TeamSoccerEnv`` detects robot-robot touches
    from calibrated 3D link geometry) and narrows the 4 unfiltered link contact
    sensors to ``base`` only (bit-exact fall counts at 19x smaller buffers).
    Pass ``full_sensors=True`` when full per-link / PhysX force matrices are
    needed (e.g. trajectory recording).  ``fast_physx=True`` disables unused
    global CCD (no body enables CCD), disables stabilization, and aligns the
    ball's solver iterations (4/0) with the robots.
    """

    control: str = "position"
    full_sensors: bool = False
    fast_physx: bool = True
    simplify_colliders: bool = True
    solver_type: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        base_robot = self.scene.robot
        if self.simplify_colliders and getattr(base_robot.spawn, "usd_path", None):
            base_robot = base_robot.replace(
                spawn=base_robot.spawn.replace(usd_path=build_analytical_go2_usd(base_robot.spawn.usd_path))
            )
            self.scene.robot = base_robot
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
            sensor_prim = f"{{ENV_REGEX_NS}}/{prim}/.*" if self.full_sensors else f"{{ENV_REGEX_NS}}/{prim}/base"
            setattr(
                self.scene,
                sensor,
                ContactSensorCfg(
                    prim_path=sensor_prim,
                    history_length=self.decimation,
                    update_period=self.sim.dt,
                ),
            )
            if self.full_sensors:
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
        # TeamSoccerEnv._reset_idx immediately writes exact ADR joint and root
        # states for every robot, so the inherited reset events on robot 0 are
        # dead PhysX writes.
        self.events.reset_base = None
        self.events.reset_robot_joints = None
        # The environment computes its rewards per robot.
        for name in self.rewards.__dataclass_fields__:
            setattr(self.rewards, name, None)
        if self.fast_physx:
            self.sim.physx.enable_ccd = False
            self.sim.physx.enable_stabilization = False
            self.scene.ball.spawn.rigid_props.solver_position_iteration_count = 4
            self.scene.ball.spawn.rigid_props.solver_velocity_iteration_count = 0
        self.sim.physx.solver_type = int(self.solver_type)
        # Four robots per environment: room for four times the contacts.
        self.sim.physx.gpu_max_rigid_patch_count = 4 * 10 * 2**15


def team_soccer_env_cfg(
    *,
    control: str,
    num_envs: int,
    seed: int,
    device: str,
    full_sensors: bool = False,
    fast_physx: bool = True,
    simplify_colliders: bool = True,
    solver_type: int = 1,
) -> TeamSoccerEnvCfg:
    """The 2v2 scene config for one training run."""

    cfg = TeamSoccerEnvCfg(
        control=control,
        full_sensors=full_sensors,
        fast_physx=fast_physx,
        simplify_colliders=simplify_colliders,
        solver_type=solver_type,
    )
    n = int(num_envs)
    cfg.scene.num_envs = n
    # Scale PhysX GPU contact/patch/pair capacities so 8k-32k+ envs do not overflow.
    cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, PATCHES_PER_ENV * n)
    cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 512 * n)
    cfg.sim.physx.gpu_found_lost_pairs_capacity = max(cfg.sim.physx.gpu_found_lost_pairs_capacity, 512 * n)
    cfg.sim.physx.gpu_collision_stack_size = max(cfg.sim.physx.gpu_collision_stack_size, 16384 * n)
    cfg.seed = int(seed)
    cfg.sim.device = device
    return cfg
