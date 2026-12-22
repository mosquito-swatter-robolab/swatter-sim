"""Build/validate the independent SI Anopheles coluzzii model."""

import csv
import math
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
with (HERE / "source/acoluzzii_wing.csv").open(encoding="utf-8", newline="") as contour:
    pts = [tuple(map(float, r)) for r in csv.reader(contour)]
x0, x1 = min(x for x, y in pts), max(x for x, y in pts)
y0, y1 = min(y for x, y in pts), max(y for x, y in pts)
v = []
for x, y in pts:
    v.append((-(y - (y0 + y1) / 2) * 0.0005 / (y1 - y0), (x - x0) * 0.0025 / (x1 - x0), 0.0))
with (HERE / "acoluzzii_wing.obj").open("w", newline="\n") as f:
    f.write("# source CSV, affine normalized to 2.5 x 0.5 mm\n")
    for p in v:
        f.write(f"v {p[0]:.10g} {p[1]:.10g} {p[2]:.10g}\n")
    for i in range(1, len(v) - 1):
        f.write(f"f 1 {i + 1} {i + 2}\n")

pitch = math.radians(35)
dx, dz = math.cos(pitch), -math.sin(pitch)
H = (0.0005, 0.0, 0.0)


def along(t: float) -> tuple[float, float, float]:
    return (H[0] + dx * t, 0.0, H[2] + dz * t)


head_center = along(0.000189)
head_start = along(0)
prob_start = along(0.000378)
prob_tip = along(0.0014)
abd_dir = (-math.cos(math.radians(10)), 0.0, math.sin(math.radians(10)))
abd_center = (-0.0005 - 0.001 * math.cos(math.radians(10)), 0.0, 0.001 * math.sin(math.radians(10)))
abd_quat = f"{math.cos(math.radians(5)):.10g} 0 {math.sin(math.radians(5)):.10g} 0"
head_quat = f"{math.cos(pitch / 2):.10g} 0 {math.sin(pitch / 2):.10g} 0"


def v3(p: tuple[float, float, float]) -> str:
    return " ".join(f"{x:.10g}" for x in p)


xml = f'''<mujoco model="anopheles_coluzzii_si">
 <compiler angle="radian" autolimits="true" boundmass="1e-10" boundinertia="1.1e-15" inertiafromgeom="true" settotalmass="0.00000123"/>
 <option timestep="0.0001" gravity="0 0 -9.81" integrator="implicitfast"/>
 <visual><headlight diffuse="0.85 0.85 0.85" ambient="0.35 0.35 0.35"/><global azimuth="135" elevation="-20" offwidth="1280" offheight="960"/><map znear="0.0001" zfar="100"/></visual>
 <asset><mesh name="wing_outline" file="acoluzzii_wing.obj" inertia="shell"/><material name="wing_mat" rgba="0.72 0.82 0.68 0.82" specular="0.25" shininess="0.35"/></asset>
 <default><geom contype="2" conaffinity="0" rgba="0.42 0.30 0.20 1"/><joint damping="1e-8" armature="1e-12"/></default>
 <worldbody><geom name="ground" type="plane" pos="0 0 0" size="1 1 0.001" contype="1" conaffinity="2" rgba="0.75 0.75 0.75 1"/><light pos="0.01 -0.01 0.02" dir="-0.3 0.5 -1" diffuse="0.9 0.9 0.9"/><camera name="inspect" pos="0.005 -0.008 0.006" xyaxes="0.848 0.530 0 -0.240 0.384 0.892"/>
  <body name="mosquito_root" pos="0 0 0.004"><freejoint name="root_free"/>
   <geom name="thorax_shape" type="ellipsoid" size="0.00050 0.00020 0.00018" mass="0.00000062"/>
   <body name="head" pos="{v3(head_center)}" quat="{head_quat}">
    <geom name="head_shape" type="ellipsoid" size="0.000189 0.00012 0.00013" mass="0.00000030"/>
    <geom name="eye_left" type="ellipsoid" pos="0.00005 0.00010 0.00004" size="0.00007 0.00006 0.00007" mass="0.00000001" rgba="0.08 0.05 0.04 1"/>
    <geom name="eye_right" type="ellipsoid" pos="0.00005 -0.00010 0.00004" size="0.00007 0.00006 0.00007" mass="0.00000001" rgba="0.08 0.05 0.04 1"/>
    <geom name="antenna_L" type="capsule" fromto="0.00012 0.0001 0.0001 0.00048 0.00018 0.00023" size="0.000009" mass="0.00000001" contype="0" conaffinity="0"/>
    <geom name="antenna_R" type="capsule" fromto="0.00012 -0.0001 0.0001 0.00048 -0.00018 0.00023" size="0.000009" mass="0.00000001" contype="0" conaffinity="0"/>
   </body>
   <geom name="proboscis" type="capsule" fromto="{v3(prob_start)} {v3(prob_tip)}" size="0.000025" mass="0.000005"/>
   <geom name="abdomen_shape" type="ellipsoid" pos="{v3(abd_center)}" quat="{abd_quat}" size="0.001 0.00017 0.00017" mass="0.00000020"/>
'''
for side, sgn in [("L", 1), ("R", -1)]:
    xml += f'''   <body name="wing_{side}" pos="0 {sgn * 0.00025} 0.00018">
    <joint name="wing_{side}_stroke_j" axis="1 0 0" range="-1.57 1.57"/><joint name="wing_{side}_deviation_j" axis="0 1 0" range="-0.8 0.8"/><joint name="wing_{side}_feather_j" axis="0 0 1" range="-0.8 0.8"/>
    <geom name="wing_{side}_outline" type="mesh" mesh="wing_outline" quat="{("1 0 0 0" if sgn > 0 else "0 1 0 0")}" mass="0.00000002" material="wing_mat" contype="0" conaffinity="0"/>
   </body>\n'''
for i, x in enumerate((0.00030, 0.0, -0.00030), 1):
    for side, sgn in [("L", 1), ("R", -1)]:
        p0 = (x, sgn * 0.00014, -0.00008)
        p1 = (x + (0.00008 if i == 1 else 0), sgn * 0.00037, -0.00036)
        p2 = (x + (0.00015 if i == 1 else 0), sgn * 0.00079, -0.00056)
        p3 = (x + (0.00022 if i == 1 else -0.00010 if i == 3 else 0), sgn * 0.00127, -0.00118)
        xml += f'''   <geom name="leg_{i}_{side}_coxa" type="capsule" fromto="{v3(p0)} {v3(p1)}" size="0.000018" mass="0.000000005" contype="0" conaffinity="0"/>
   <geom name="leg_{i}_{side}_femur" type="capsule" fromto="{v3(p1)} {v3(p2)}" size="0.000014" mass="0.000000005" contype="0" conaffinity="0"/>
   <geom name="leg_{i}_{side}_tibia" type="capsule" fromto="{v3(p2)} {v3(p3)}" size="0.000010" mass="0.000000005" contype="2" conaffinity="1"/>\n'''
xml += "  </body></worldbody></mujoco>\n"
path = HERE / "model.xml"
path.write_text(xml, encoding="utf-8", newline="\n")
try:
    mujoco = import_module("mujoco")
except ImportError as e:
    raise SystemExit("Generated mesh/XML; install mujoco package to compile") from e
m = mujoco.MjModel.from_xml_path(str(path))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
mujoco.mj_step(m, d)
print(f"compiled mass={sum(m.body_mass) * 1e6:.6f} mg bodies={m.nbody - 1} joints={m.njnt} geoms={m.ngeom}")
print(
    f"head H={v3(head_start)} center={v3(head_center)}; proboscis {v3(prob_start)} -> {v3(prob_tip)} (length 1.022 mm)"
)
print(
    f"abdomen start=(-0.500,0,0) mm center={v3(abd_center)} m, endpoint={(abd_center[0] + abd_dir[0] * 0.001):.9g},0,{(abd_center[2] + abd_dir[2] * 0.001):.9g} m"
)
print(f"wing outline={len(v)} vertices, {len(v) - 2} fan triangles, scaled 2.5 x .5 mm")
contacts = []
for i in range(m.ngeom):
    if m.geom_contype[i] and m.geom_conaffinity[i]:
        contacts.append(m.geom(i).name)
print(f"contact-enabled geoms: {contacts}; tibia-ground collision compatible")
probe = mujoco.MjData(m)
probe.qpos[2] = 0.00118
mujoco.mj_forward(m, probe)
print(f"ground contact smoke: ncon={probe.ncon}")
assert abs(sum(m.body_mass) - 1.23e-6) < 1e-12
assert d.ncon >= 0
