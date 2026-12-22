"""Optional static bedroom set for the upstream FlyBody public demo.

Call :func:`install_scene` after importing ``mundo_abierto_env`` and before
constructing ``Cuerpo``.  The wrapper adds MJCF elements to the task's arena
before Composer compiles its physics; it does not alter the floor or controller.
"""
from __future__ import annotations

import math
from typing import Any


# The bedroom model uses metres.  FlyBody's open arena and navigation
# coordinates use centimetres. Place the room origin at x=-110 cm so that
# fly world x=0 corresponds to bedroom-local x=+110 cm.
_ORIGIN_X_CM = -110.0
_BANANA_LOCAL_CM = (24.0, -5.0, 0.1)


def _xyaxes(position: tuple[float, float, float], target: tuple[float, float, float]):
    """Return MJCF camera xyaxes pointing from position toward target."""
    forward = tuple(target[i] - position[i] for i in range(3))
    length = math.sqrt(sum(value * value for value in forward))
    forward = tuple(value / length for value in forward)
    # right = forward x world-up; camera local +x points right.
    right = (forward[1], -forward[0], 0.0)
    length = math.sqrt(sum(value * value for value in right))
    right = tuple(value / length for value in right)
    up = (
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    )
    return (*right, *up)


def _add_banana(world: Any, x: float, y: float, z: float) -> None:
    """Build a curved, collision-active yellow banana from capsule segments."""
    # Centerline runs mostly along x, with a visible upward curl at both ends.
    points = (
        (0.0, 0.0, 0.00), (0.60, -0.10, 0.20), (1.35, -0.16, 0.34),
        (2.15, -0.18, 0.40), (3.00, -0.14, 0.37), (3.80, -0.06, 0.27),
        (4.55, 0.04, 0.10), (5.15, 0.12, 0.00),
    )
    # The centerline sits above the scored point by its radius: the lowest
    # banana surface is exactly at z=0.1 cm.
    radius = 0.48
    for index, (a, b) in enumerate(zip(points, points[1:])):
        world.add(
            "geom", name=f"bedroom_banana_{index}", type="capsule",
            fromto=(x + a[0], y + a[1], z + a[2] + radius,
                    x + b[0], y + b[1], z + b[2] + radius),
            size=(radius,), rgba=(1.0, 0.78, 0.035, 1.0),
            contype=1, conaffinity=1,
        )
    # Dark stem and blossom make the fruit legible as a banana at overview scale.
    world.add("geom", name="bedroom_banana_stem", type="capsule",
              fromto=(x - 0.18, y, z + 0.54, x + 0.14, y, z + 0.50),
              size=(0.14,), rgba=(0.28, 0.19, 0.08, 1.0), contype=1, conaffinity=1)
    world.add("geom", name="bedroom_banana_blossom", type="capsule",
              fromto=(x + 5.05, y + 0.10, z + 0.42, x + 5.32, y + 0.14, z + 0.28),
              size=(0.12,), rgba=(0.31, 0.22, 0.11, 1.0), contype=1, conaffinity=1)


def _add_bedroom(arena: Any) -> None:
    world = arena.mjcf_model.worldbody
    x0 = _ORIGIN_X_CM

    # MuJoCo planes are physically unbounded; size controls the rendered
    # patch. Expand that existing plane's visual patch to cover the room while
    # leaving its collision geometry, friction and contact parameters intact.
    for ground in arena.ground_geoms:
        ground.size = (400, 400, ground.size[2])

    # Geometry follows build_bedroom_scene(4) dimensions and relative poses,
    # converted from metres to centimetres.  Floor(size=(60, 60)) uses an
    # infinite MuJoCo plane, so preserve its existing geometry and contacts.
    world.add("geom", name="bedroom_bed", type="box", size=(67.5, 95, 15),
              pos=(x0, -25, 30), rgba=(0.50, 0.55, 0.62, 1.0),
              friction=(0.8, 0.005, 0.0001), contype=1, conaffinity=1)
    world.add("geom", name="bedroom_pillow", type="box", size=(42, 24, 12),
              pos=(x0, -86, 62), rgba=(0.82, 0.83, 0.84, 1.0),
              friction=(0.8, 0.005, 0.0001), contype=1, conaffinity=1)
    world.add("geom", name="bedroom_human_surrogate", type="ellipsoid",
              size=(30, 62, 25), pos=(x0, -15, 80), rgba=(0.68, 0.59, 0.52, 1.0),
              friction=(0.8, 0.005, 0.0001), contype=1, conaffinity=1)
    world.add("geom", name="bedroom_protected_zone", type="box",
              size=(58, 93, 45), pos=(x0, -31, 79), rgba=(0.92, 0.22, 0.17, 0.16),
              contype=1, conaffinity=1, group=4)
    world.add("geom", name="bedroom_uv_trap_housing", type="cylinder",
              size=(12, 28), pos=(x0, 130, 100), rgba=(0.55, 0.20, 0.75, 1.0),
              contype=0, conaffinity=0)
    world.add("geom", name="bedroom_uv_trap_funnel", type="cylinder",
              size=(22, 4.5), pos=(x0, 130, 68), rgba=(0.63, 0.35, 0.9, 0.35),
              contype=0, conaffinity=0)
    # A light, non-colliding studio backdrop fills the overview's distant sky.
    world.add("geom", name="bedroom_backdrop", type="box", size=(1200, 1, 600),
              pos=(x0, 200, 220), rgba=(0.88, 0.89, 0.90, 1.0),
              contype=0, conaffinity=0)

    # Keep the requested second target at exactly the launcher score point;
    # food_0 and its stimulus geometry remain supplied by MundoAbierto.
    _add_banana(world, _BANANA_LOCAL_CM[0], _BANANA_LOCAL_CM[1], _BANANA_LOCAL_CM[2])

    camera_pos = (x0 + 30.0, -255.0, 245.0)
    camera_target = (x0, 0.0, 42.0)
    camera_name = "bedroom_overview"
    if arena.mjcf_model.find("camera", camera_name) is None:
        world.add("camera", name=camera_name, pos=camera_pos,
                  xyaxes=_xyaxes(camera_pos, camera_target), fovy=58)
    # FlyBody defaults to a 50 cm far plane, which clips this distant overview
    # (the camera is roughly 330 cm from the room). Keep the close tracking
    # camera's near plane unchanged and extend only the far plane.
    arena.mjcf_model.visual.map.zfar = 600.0
    # Bright neutral rendering background for the room overview.
    arena.mjcf_model.visual.rgba.haze = (0.92, 0.93, 0.94, 1.0)


def install_scene(env_module: Any) -> None:
    """Decorate ``MundoAbierto.__init__`` to add the bedroom before compile.

    Safe to call more than once.  Scene insertion happens after the upstream
    initializer has configured its floor and food, but before ``Cuerpo`` creates
    ``composer.Environment`` and compiles the MJCF model.
    """
    cls = env_module.MundoAbierto
    if getattr(cls, "_bedroom_public_scene_installed", False):
        return
    original_init = cls.__init__

    def bedroom_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        _add_bedroom(self._arena)
        # Composer uses the walker's MJCF root for model-wide render settings.
        # Configure it too; arena.visual settings alone do not override root.
        self._walker.mjcf_model.visual.map.zfar = 600.0
        self._walker.mjcf_model.visual.rgba.haze = (0.92, 0.93, 0.94, 1.0)

    cls.__init__ = bedroom_init
    cls._bedroom_public_scene_installed = True

    # dm_control resets MuJoCo's default far plane to 50 cm at compile time,
    # even when the MJCF declares a larger value. Apply the far clip after the
    # upstream controller has created and reset its Composer environment.
    cuerpo_cls = getattr(env_module, "Cuerpo", None)
    if cuerpo_cls is not None and not getattr(cuerpo_cls, "_bedroom_clip_installed", False):
        original_cuerpo_init = cuerpo_cls.__init__

        def cuerpo_init(self: Any, *args: Any, **kwargs: Any) -> None:
            original_cuerpo_init(self, *args, **kwargs)
            self.env.physics.model.vis.map.zfar = 600.0

        cuerpo_cls.__init__ = cuerpo_init
        cuerpo_cls._bedroom_clip_installed = True


__all__ = ["install_scene"]
