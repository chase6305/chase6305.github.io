"""One isolated normal contact in one Euler step, using SI units.

python3 -B contact_step.py --check
python3 -B contact_step.py --mujoco

The built-in calculation solves a single active scalar constraint. The optional
comparison builds a separate MuJoCo model, takes fresh steps and calls
mjd_transitionFD. No friction, gravity, extra constraints or warm starts.
See https://mujoco.readthedocs.io/en/3.11.0/modeling.html#solver-parameters .
"""
import argparse
from math import isclose, isfinite

DT = 0.001
WIDTH = 0.001
DW = 0.95
TIME = 0.02
MIN_IMPEDANCE = 0.0001
RADII_UM = (100, 10, 1, 0.1)
CASES = ((0.9, 0.0), (0.9, -1.0), (0.0, -1.0))


def response(gap, velocity, d0):
    """Return (next upward velocity, force in N) for a one-kilogram ball."""
    if not all(isfinite(x) for x in (gap, velocity, d0)) or not 0 <= d0 <= 1:
        raise ValueError("Expected finite inputs and impedance in [0,1]")
    if gap >= 0:
        return velocity, 0.0
    # Explicit pair, midpoint=0.5 and power=2. A negative gap is penetration.
    x = min(1.0, -gap / WIDTH)
    ramp = 2 * x * x if x <= 0.5 else 1 - 2 * (1 - x)**2
    start = min(1 - MIN_IMPEDANCE, max(MIN_IMPEDANCE, d0))
    d = start + (DW - start) * ramp
    damping = 2 / (DW * TIME)
    stiffness = d / (DW * TIME)**2
    reference = -damping * velocity - stiffness * gap
    # With unit effective mass and zero free acceleration the normal force
    # is d times the requested acceleration. A floor cannot pull the ball.
    force = max(0.0, d * reference)
    return velocity + DT * force, force


def slopes(gap, velocity, d0, radius):
    """Compute left, right and centered velocity differences per metre."""
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite radius in metres")
    low, mid, high = [response(gap + side * radius, velocity, d0)[0]
                      for side in (-1, 0, 1)]
    return (mid - low) / radius, (high - mid) / radius, (high - low) / (2 * radius)


def close(a, b, tolerance=1e-9):
    if not isclose(a, b, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError((a, b))


def check():
    # At rest the right slope is exactly zero. On the left, stiffness
    # tends to d0/(DW*TIME)^2 and the force has one more factor d0.
    h = 1e-9
    left, right, centered = slopes(0, 0, 0.9, h)
    close(left, -DT * (0.9 / (DW * TIME))**2)
    close(right, 0)
    close(centered, left / 2)
    # At finite approach velocity the step change in speed has a nonzero
    # one-sided limit. The centered quotient grows like 1 / radius.
    for d0 in (0.9, 0):
        jump = 2 * DT * max(MIN_IMPEDANCE, d0) / (DW * TIME)
        close(-2 * h * slopes(0, -1, d0, h)[2], jump, 1e-8)
    # Constant impedance beyond the ramp for a persistent contact.
    close(slopes(-2 * WIDTH, -1, 0.9, 1e-5)[2], -DT / TIME**2)
    close(response(-WIDTH, 1, 0.9)[1], 0)
    close(response(WIDTH, -1, 0.9)[1], 0)
    for radius in (0, -1, float("nan"), float("inf")):
        try:
            slopes(0, -1, 0.9, radius)
        except ValueError:
            continue
        raise AssertionError(radius)
    for d0, velocity in CASES:
        for um in RADII_UM:
            a, b, c = slopes(0, velocity, d0, um * 1e-6)
            close(c, (a + b) / 2)


def compare_setting(d0):
    """Build a fresh model for one impedance and check every initial state."""
    import mujoco as mj
    import numpy as np

    close(mj.mjMINIMP, MIN_IMPEDANCE)
    close(mj.mjMAXIMP, 1 - MIN_IMPEDANCE)
    checked = 0
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0" timestep="0.001" solver="Newton"
              integrator="Euler" tolerance="1e-12">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 0.1"/>
        <body pos="0 0 0.05">
          <joint type="slide" axis="0 0 1"/>
          <geom name="ball" type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="floor" geom2="ball" condim="1" margin="0" gap="0"
              solref=".02 1" solimp="{d0} .95 .001 .5 2"/>
      </contact>
    </mujoco>
    """)

    def initial(gap, velocity):
        data = mj.MjData(model)
        data.qpos[0] = gap
        data.qvel[0] = velocity
        return data

    def step(gap, velocity):
        data = initial(gap, velocity)
        mj.mj_step(model, data)
        speed, force = response(gap, velocity, d0)
        close(data.qvel[0], speed)
        close(data.qfrc_constraint[0], force)
        close(data.qpos[0], gap + DT * speed)
        return float(data.qvel[0])

    # nefc counts constraint rows. In this one-contact setup a reported
    # contact at exactly zero separation need not supply a normal row.
    at_zero = initial(0, -1)
    mj.mj_step(model, at_zero)
    print(f"MuJoCo {mj.__version__} d0={d0:g} gap=0 ncon={at_zero.ncon} "
          f"nefc={at_zero.nefc} force={at_zero.qfrc_constraint[0]:.7g}")
    for gap in (0.0, -0.00025, -0.0005, -0.00075, -0.002, 0.002):
        for velocity in (-1, 0, 1):
            step(gap, velocity)
            for um in RADII_UM:
                h = um * 1e-6
                replay = (step(gap + h, velocity) - step(gap - h, velocity)) / (2 * h)
                a = np.empty((2, 2))
                mj.mjd_transitionFD(model, initial(gap, velocity), h, True, a, None, None, None)
                close(a[1, 0], replay, 2e-8)
                close(replay, slopes(gap, velocity, d0, h)[2], 2e-8)
                checked += 1
    return checked


def compare_mujoco():
    checked = sum(compare_setting(d0) for d0 in (0.9, 0.0))
    print(f"MuJoCo checked {checked} centered differences in position and initial velocity cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify limits and smooth branches')
    parser.add_argument('--mujoco', action='store_true', help='also compare mj_step with mjd_transitionFD')
    args = parser.parse_args()
    if args.check or args.mujoco:
        check()
    print("d0 velocity_m_s radius_um left_s-1 right_s-1 centered_s-1")
    for d0, velocity in CASES:
        for um in RADII_UM:
            values = slopes(0, velocity, d0, um * 1e-6)
            print(f"{d0:g} {velocity:g} {um:g}", *(f"{x:.6f}" for x in values))
    if args.mujoco:
        compare_mujoco()


if __name__ == "__main__":
    main()
