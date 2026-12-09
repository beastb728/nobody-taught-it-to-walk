"""The creature's body: a blob with four stubby legs and eight motors, as a MuJoCo model."""
import mujoco

HALF, GRID, CELL, DEPTH = 6.0, 121, 0.1, 1.0   # arena half-size (m), heightfield resolution, floor offset
NQ, NV, NU = 15, 14, 8                         # creature's share of qpos / qvel / ctrl
BOULDER_R = 0.16


def build(boulders=0):
    legs, acts = "", ""
    for k in range(4):
        legs += f"""
        <body name="hip{k}" pos="{0.17*[1,-1,-1,1][k]*.707:.4f} {0.17*[1,1,-1,-1][k]*.707:.4f} 0" euler="0 0 {45+90*k}">
          <joint name="hip{k}" axis="0 0 1" range="-0.7 0.7"/>
          <geom name="up{k}" type="capsule" fromto="0 0 0 .15 0 0" size=".045" mass=".35"/>
          <body name="knee{k}" pos=".15 0 0">
            <joint name="knee{k}" axis="0 1 0" range="-1.1 1.1"/>
            <geom name="lo{k}" type="capsule" fromto="0 0 0 .1 0 -.23" size=".04" mass=".3"/>
          </body>
        </body>"""
        acts += "".join(f'<position joint="{j}{k}" kp="40" forcerange="-14 14"/>' for j in ("hip", "knee"))
    rocks = "".join(f"""<body name="rock{i}" pos="{i} 0 -20" gravcomp="1"><freejoint/>
        <geom name="rock{i}" type="sphere" size="{BOULDER_R}" mass="2.5" contype="0" conaffinity="0"/></body>"""
                    for i in range(boulders))
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="degree" autolimits="true"/>
      <option timestep="0.005" integrator="implicitfast" iterations="6" ls_iterations="8"/>
      <default><joint limited="true" damping="1" armature=".01"/>
        <geom contype="2" conaffinity="1" friction="1 .01 .001"/></default>
      <asset><hfield name="land" nrow="{GRID}" ncol="{GRID}" size="{HALF} {HALF} {2*DEPTH} .1"/></asset>
      <worldbody>
        <geom name="land" type="hfield" hfield="land" pos="0 0 {-DEPTH}" contype="1" conaffinity="2" priority="1"/>
        <body name="torso" pos="0 0 .32"><freejoint/>
          <geom name="torso" type="ellipsoid" size=".22 .22 .13" mass="4"/>{legs}
        </body>{rocks}
      </worldbody>
      <actuator>{acts}</actuator>
    </mujoco>""".replace('range="-0.7 0.7"', 'range="-40 40"').replace('range="-1.1 1.1"', 'range="-63 63"'))
