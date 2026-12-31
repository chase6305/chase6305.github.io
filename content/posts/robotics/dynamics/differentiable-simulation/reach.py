"""Two revolute joints, a fixed gripper point and a nearby target, in metres.

Each action is an ideal change of joint angles, in radians. This kinematic
example has no contacts, obstacles, joint limits, motors or motion timing.
Run --check first. The three optional library comparisons work independently.
"""
import argparse
from functools import partial
from math import cos, hypot, isclose, pi, sin

HOME = (0.0, pi / 2)   # shoulder and relative elbow
TARGET = (0.34, 0.24)  # point beside the cup handle
INITIAL_GAIN = 0.25    # radian per metre
RATE = 50.0            # use the numerical values in rad and m


def arm(q):
    """Gripper centre and two rows mapping changes in q to changes in x,y."""
    shoulder, elbow = q
    tip_x = 0.2 * cos(shoulder + elbow)
    tip_y = 0.2 * sin(shoulder + elbow)
    x = 0.3 * cos(shoulder) + tip_x
    y = 0.3 * sin(shoulder) + tip_y
    return (x, y), ((-y, -tip_y), (x, tip_x))


def gap(point, goal=TARGET):
    return hypot(point[0] - goal[0], point[1] - goal[1])


def gradient(point, jac, goal=TARGET):
    """Return J.T @ (point - goal) for one half the squared distance."""
    ex, ey = point[0] - goal[0], point[1] - goal[1]
    return tuple(ex*dx + ey*dy for dx, dy in zip(*jac))


def feedback(gain, model=arm):
    """Two ideal moves. Read the new point before choosing the second action.

    Shoulder change = gain * vertical gap.
    Change in absolute forearm angle = -gain * horizontal gap.
    The elbow command is relative to the shoulder.
    """
    q = HOME
    dq = (0.0, 0.0)  # derivatives of the two angles with respect to gain
    for _ in range(2):
        (x, y), jac = model(q)
        dx, dy = (a*dq[0] + b*dq[1] for a, b in jac)
        horizontal = TARGET[0] - x
        vertical = TARGET[1] - y
        direction = (vertical, -horizontal-vertical)
        change = (-dy, dx+dy)
        q = tuple(q[i] + gain*direction[i] for i in range(2))
        dq = tuple(dq[i] + direction[i] + gain*change[i] for i in range(2))
    point, jac = model(q)
    slope = sum(g*d for g, d in zip(gradient(point, jac), dq))
    return gap(point), slope


def mujoco_arm():
    """A site at the gripper centre, measured in the fixed table axes."""
    import mujoco as mj
    import numpy as np

    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <default><geom type="capsule" size="0.01" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body>
          <joint name="shoulder" type="hinge" axis="0 0 1"/>
          <geom fromto="0 0 0 0.3 0 0"/>
          <body pos="0.3 0 0">
            <joint name="elbow" type="hinge" axis="0 0 1"/>
            <geom fromto="0 0 0 0.2 0 0"/>
            <site name="tip" pos="0.2 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    tip = m.site("tip").id

    def model(q):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        linear = np.empty((3, m.nv))
        mj.mj_jacSite(m, d, linear, None, tip)
        return d.site_xpos[tip, :2].copy(), linear[:2]

    return model


def pinocchio_arm():
    """A local frame at the tip, with the Jacobian expressed along table axes."""
    import numpy as np
    import pinocchio as pin

    def translation(x):
        return pin.SE3(np.eye(3), np.array([x, 0.0, 0.0]))

    m = pin.Model()
    shoulder = m.addJoint(0, pin.JointModelRZ(), translation(0.0), "shoulder")
    elbow = m.addJoint(shoulder, pin.JointModelRZ(), translation(0.3), "elbow")
    tip = m.addFrame(pin.Frame("tip", elbow, translation(0.2), pin.FrameType.OP_FRAME))
    d = m.createData()

    def model(q):
        pin.computeJointJacobians(m, d, np.array(q, dtype=float))
        pin.updateFramePlacements(m, d)
        jac = pin.getFrameJacobian(m, d, tip, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return d.oMf[tip].translation[:2].copy(), jac[:2]

    return model


def torch_feedback(value):
    """Record both observations and actions for an independent reverse pass."""
    import torch

    gain = torch.tensor(value, dtype=torch.float64, device="cpu", requires_grad=True)
    shoulder, elbow = (gain.new_tensor(angle) for angle in HOME)
    for t in range(3):
        x = 0.3*shoulder.cos() + 0.2*(shoulder+elbow).cos()
        y = 0.3*shoulder.sin() + 0.2*(shoulder+elbow).sin()
        right, up = TARGET[0]-x, TARGET[1]-y
        if t < 2:
            shoulder = shoulder + gain*up
            elbow = elbow - gain*(right+up)
    loss = 0.5 * (right**2 + up**2)
    slope, = torch.autograd.grad(loss, gain)
    return (2*loss.item())**0.5, slope.item()


def close(actual, expected):
    if not isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10):
        raise AssertionError((actual, expected))


def compare_poses(model):
    h = 1e-5
    count = 0
    for a in (-1.0, -0.1, 0.0, 0.01, 0.5, 1.3):
        for b in (-1.4, -0.01, 0.0, pi/2, pi/2-0.02, pi):
            q = (a, b)
            p, j = model(q)
            expected, _ = arm(q)
            for x, y in zip(p, expected):
                close(x, y)
            g = gradient(p, j)
            for i, shift in enumerate(((h, 0), (0, h))):
                plus, _ = arm((a+shift[0], b+shift[1]))
                minus, _ = arm((a-shift[0], b-shift[1]))
                for k in (0, 1):
                    close(j[k][i], (plus[k]-minus[k])/(2*h))
                close(g[i], (gap(plus)**2-gap(minus)**2)/(4*h))
            count += 1
    return count


def check_control(run):
    h = 1e-5
    for gain in (0.0, INITIAL_GAIN, 0.5, 1.0, 2.0, 4.0, 6.0):
        distance, slope = run(gain)
        close(distance, feedback(gain)[0])
        plus = feedback(gain+h)[0]
        minus = feedback(gain-h)[0]
        close(slope, (plus**2-minus**2)/(4*h))
    before, g = run(INITIAL_GAIN)
    updated = INITIAL_GAIN - RATE*g
    after, _ = run(updated)
    if not after < before:
        raise AssertionError((before, after))
    print(f"gain={INITIAL_GAIN} gap_mm={1000*before:.6f} dL_dgain={g:+.9f} "
          f"new_gain={updated:.8f} new_gap_mm={1000*after:.6f}")


def examples():
    start, jac = arm(HOME)
    g = gradient(start, jac)
    close(g[0], -0.004)
    close(g[1], 0.008)
    print(f"dL_dshoulder={g[0]:+.6f} dL_delbow={g[1]:+.6f}")
    for a, b in ((0, 0), (0.01, 0), (0, 0.01), (0.01, -0.02)):
        point, _ = arm((HOME[0]+a, HOME[1]+b))
        dx = 1000*(point[0] - start[0])
        dy = 1000*(point[1] - start[1])
        print(f"shoulder={a:+.2f} elbow={b:+.2f} dx_mm={dx:+.4f} "
              f"dy_mm={dy:+.4f} gap_mm={1000*gap(point):.4f}")
    # A collinear arm can have a zero gradient even for a reachable target.
    target = (0.46, 0.0)
    straight, j = arm((0, 0))
    bent, _ = arm((0.02, -0.05))
    if gradient(straight, j, target) != (0.0, 0.0) or gap(bent, target) >= gap(straight, target):
        raise AssertionError("expected a smaller gap after bending")
    print(f"straight_mm={1000*gap(straight,target):.5f} bent_mm={1000*gap(bent,target):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check local and policy derivatives")
    parser.add_argument("--feedback", action="store_true", help="run two observations and one update")
    parser.add_argument("--mujoco", action="store_true", help="check the mj_jacSite path")
    parser.add_argument("--pinocchio", action="store_true", help="check the frame Jacobian path")
    parser.add_argument("--torch", action="store_true", help="check the CPU reverse pass")
    args = parser.parse_args()
    examples()
    if args.check or args.feedback:
        if args.check:
            print("Python poses checked:", compare_poses(arm))
        check_control(feedback)
    for name, factory in (("mujoco", mujoco_arm), ("pinocchio", pinocchio_arm)):
        if getattr(args, name):
            model = factory()
            print(name, "poses checked:", compare_poses(model))
            check_control(partial(feedback, model=model))
    if args.torch:
        print("PyTorch CPU")
        check_control(torch_feedback)


if __name__ == "__main__":
    main()
