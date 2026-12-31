"""Two seconds to a 3 m target. Run without dependencies or add --mujoco / --torch."""
import argparse
from math import isclose, sqrt


def cart(value, feedback=False):
    """Return positions, loss and its derivative. Each interval lasts one second."""
    x = dx = 0.0
    positions = []
    for _ in range(2):
        if feedback:
            # Differentiate the command as well as the changing observation.
            speed = value * (3 - x)
            dspeed = (3 - x) - value * dx
        else:
            speed, dspeed = value, 1.0
        x, dx = x + speed, dx + dspeed
        positions.append(x)
    return positions[0], positions[1], 0.5 * (x - 3)**2, (x - 3) * dx


def close(actual, expected):
    if not isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError(f"{actual} != {expected}")


def check():
    for feedback, maximum, step in [(False, 200, .01), (True, 260, .005)]:
        for index in range(maximum + 1):
            value = index * step
            _, end, loss, slope = cart(value, feedback)
            expected = 3 * (1 - (1 - value)**2) if feedback else 2 * value
            close(end, expected)
            h = 1e-5
            left, right = (cart(value + offset, feedback)[2] for offset in (-h, h))
            close(slope, (right - left) / (2*h))
    for feedback, value in [(False, 1.), (True, .5)]:
        for _ in range(2):
            first, end, loss, slope = cart(value, feedback)
            print(f"{feedback=} {value=:.4f} {first=:.6f} {end=:.6f} {loss=:.8f} {slope=:.6f}")
            value -= .1 * slope


def cue_check():
    """Constant deceleration until rest. One dial unit adds 0.01 m/s."""
    deceleration = 0.5  # magnitude of deceleration, m/s^2
    target = 1.1  # distance between the starting center and target, m

    def roll(dial):
        speed = 1.0 + 0.01 * dial
        time = speed / deceleration
        return time, 0.5 * speed * time

    _, initial = roll(0)
    # Use neighboring dial settings to estimate a slope in metres per unit.
    h = 1e-4
    slope = (roll(h)[1] - roll(-h)[1]) / (2 * h)
    close(slope, 0.02)
    exact_dial = (sqrt(2 * deceleration * target) - 1.0) / 0.01
    close(roll(exact_dial)[1], target)
    for dial in (0, 1, 4, 5, 6, exact_dial):
        time, distance = roll(dial)
        estimate = initial + slope * dial
        close(distance - estimate, 0.0001 * dial**2)
        # Replay in short, constant-acceleration intervals. The final step
        # may stop partway through an interval. Never let the ball reverse.
        x, v, elapsed = 0., 1. + 0.01 * dial, 0.
        while v > 0:
            dt = min(0.03, v / deceleration)
            x += v * dt - 0.5 * deceleration * dt**2
            v = max(0., v - deceleration * dt)
            elapsed += dt
        close(x, distance)
        close(elapsed, time)
        print(f"cue dial={dial:.4f} stop_s={time:.5f} predicted_cm={100*estimate:.3f} "
              f"actual_cm={100*distance:.3f} beyond_mm={1000*(distance-target):+.3f}")


def compare_rates():
    """Reset to the same starting parameter for each learning rate."""
    for feedback, start in [(False, 1.), (True, .5)]:
        slope = cart(start, feedback)[3]
        for i in range(61):
            rate = i / 100
            value = start - rate * slope
            first, end, loss, _ = cart(value, feedback)
            # Check against the closed form, without unrolling the two steps.
            error = -3 * (.5 - 2.25 * rate)**2 if feedback else 4 * rate - 1
            close(end, 3 + error)
            close(loss, .5 * error**2)
            if i in (0, 10, 25, 50, 60):
                mode = "gain" if feedback else "speed"
                print(f"{mode:5} {rate=:.2f} {value=:.4f} {first=:.6f} "
                      f"{end=:.8f} {loss=:.8f}")


def run_forces(first, second, model=None):
    """One kilogram, zero drag. Sample the second force once at one second."""
    if model is None:
        x = v = 0.
        for command in (lambda _: first, second):
            force = command(v)
            x += v + .5 * force
            v += force
        return x, v

    import mujoco as mj
    data = mj.MjData(model)
    count = round(1 / model.opt.timestep)
    close(count * model.opt.timestep, 1.)
    for command in (lambda _: first, second):
        data.qfrc_applied[0] = command(data.qvel[0])
        for _ in range(count):
            mj.mj_step(model, data)
    return float(data.qpos[0]), float(data.qvel[0])


def stop_check(model=None):
    """Compare exact motion and a semi-implicit Euler rollout, in SI units."""
    h = 0. if model is None else model.opt.timestep
    name = "exact" if model is None else f"Euler h={h:g}"
    for first in (1.5, 2., 2.5, 3.):
        second = 6 - 3 * first
        x, v = run_forces(first, lambda _: second, model)
        close(v, 6 - 2 * first)
        # Each step adds h/2 times its velocity change to the exact displacement.
        close(x, 3 + h * v / 2)
        print(f"{name} arrival a={first:g} b={second:g} x={x:.6f} v={v:.6f}")

    def brake(r):
        x, v = run_forces(2., lambda speed: -r * speed, model)
        return x, v, .5 * ((x - 3)**2 + v**2)

    delta = 1e-5
    for r in (0., .5, .79, .8, .81, 1.):
        x, v, loss = brake(r)
        close(x, 3 - r + h * (1 - r))
        close(v, 2 * (1 - r))
        # Differentiate the unclamped expression, including at r=0 and r=1.
        slope = (brake(r + delta)[2] - brake(r - delta)[2]) / (2 * delta)
        close(slope, -(1 + h) * (x - 3) - 2 * v)
        print(f"{name} brake r={r:g} x={x:.6f} v={v:.6f} "
              f"loss={loss:.6f} slope={slope:.6f}")


def slide_model(h):
    import mujoco as mj
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.1" gravity="0 0 0" integrator="Euler"/>
      <worldbody>
        <body>
          <joint type="slide" axis="1 0 0"/>
          <geom type="box" size="0.1 0.05 0.05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""")
    model.opt.timestep = h
    return model


def frame(force, steps):
    """Centimetres in 0.1 s, using old, average and new velocities."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    h = 0.1 / steps
    v = 1.
    old = average = new = 0.
    for _ in range(steps):
        v_next = v + (force - 1.) * h  # prescribed backward load of 1 N
        old += v * h
        average += (v + v_next) * h / 2
        new += v_next * h
        v = v_next
    return tuple(100 * x for x in (old, average, new))


def frame_engine(model, force, steps):
    import mujoco as mj
    data = mj.MjData(model)
    data.qvel[0] = 1.
    data.qfrc_applied[0] = force - 1.
    for _ in range(steps):
        mj.mj_step(model, data)
    close(data.time, 0.1)
    return 100 * float(data.qpos[0])


def frame_check(engine):
    for steps in (1, 2, 5, 10, 100):
        model = slide_model(.1 / steps) if engine else None
        for force in (3, 1):
            first = frame(force, steps)
            more = frame(force + 1, steps)
            for i, method in enumerate(("old", "average", "new")):
                # The velocity ramp is linear. Left and right sums differ
                # from its exact integral by half a step times the speed gain.
                slope = .5 * (1 + (i - 1) / steps)
                increase = more[i] - first[i]
                close(first[i], 10 + (force - 1) * slope)
                close(increase, slope)
                print(f"steps={steps} force={force} {method} cm={first[i]:.5f} extra_cm={increase:.5f}")
            if model is not None:
                delta = 1e-4
                x = frame_engine(model, force, steps)
                right = frame_engine(model, force + delta, steps)
                left = frame_engine(model, force - delta, steps)
                derivative = (right - left) / (2 * delta)
                close(x, first[2])
                close(derivative, more[2] - first[2])
                print(f"steps={steps} force={force} MuJoCo cm={x:.5f} cm_per_N={derivative:.5f}")


def mujoco_check():
    """One free slide joint. Compose finite-difference step Jacobians over 20 steps."""
    import numpy as np
    import mujoco as mj

    model = slide_model(.1)
    for feedback, value in [(False, 1.), (True, .5), (True, .725)]:
        data = mj.MjData(model)
        sensitivity = np.zeros(2)
        A = np.empty((2, 2))
        for second in range(2):
            if feedback:
                # An ideal speed override, not a force-driven actuator.
                data.qvel[0] = value * (3 - data.qpos[0])
                sensitivity[1] = (3 - data.qpos[0]) - value * sensitivity[0]
            elif second == 0:
                data.qvel[0], sensitivity[1] = value, 1.
            for _ in range(10):
                mj.mjd_transitionFD(model, data, 1e-6, True, A, None, None, None)
                np.testing.assert_allclose(A, [[1., model.opt.timestep], [0., 1.]],
                                           rtol=0., atol=1e-8)
                sensitivity = A @ sensitivity
                mj.mj_step(model, data)
            close(data.qpos[0], cart(value, feedback)[second])
            if not feedback:
                print(f"second={second+1} dx/dv={sensitivity[0]:.6f}")
        slope = (data.qpos[0] - 3) * sensitivity[0]
        close(slope, cart(value, feedback)[3])
        print(f"MuJoCo {mj.__version__} {value=:.3f} end={data.qpos[0]:.6f} slope={slope:.6f}")


def trace_readings(start, speed):
    """Both camera readings, then the terminal loss. Scalars or CPU tensors."""
    first = start + speed
    end = first + speed
    return first, end, .5 * (end - 3)**2


def trace_check(use_torch=False, use_mujoco=False):
    """One input direction versus one output weight. Distances in m, times in s."""
    base = (0., 1.)
    first, end, loss = trace_readings(*base)
    gradient = (end - 3, 2 * (end - 3))
    print(f"trace loss={loss:.6f} dL/dx={gradient[0]:.6f} dL/dv={gradient[1]:.6f}")
    if use_torch:
        import torch
        from torch.func import jvp, vjp
        torch.set_num_threads(1)

        def tensor(x):
            return torch.tensor(x, device="cpu", dtype=torch.float64)

        inputs = tuple(map(tensor, base))
        outputs, pullback = vjp(trace_readings, *inputs)
        for actual, expected in zip(outputs, (first, end, loss)):
            close(actual.item(), expected)
        for actual, expected in zip(pullback(tuple(map(tensor, (0., 0., 1.)))), gradient):
            close(actual.item(), expected)
        print("torch.func.vjp: terminal loss gradient matched")
    if use_mujoco:
        import mujoco as mj
        import numpy as np
        model = slide_model(.1)
        data = mj.MjData(model)
        data.qvel[0] = base[1]
        # Save the twenty local maps. Reverse order matters for general systems.
        maps = []
        for _ in range(20):
            matrix = np.empty((2, 2))
            mj.mjd_transitionFD(model, data, 1e-6, True, matrix, None, None, None)
            maps.append(matrix)
            mj.mj_step(model, data)
        reverse = np.array([data.qpos[0] - 3, 0.])
        for matrix in reversed(maps):
            reverse = matrix.T @ reverse
        np.testing.assert_allclose(reverse, gradient, rtol=0, atol=1e-7)
        print("MuJoCo: reverse pass through 20 transition matrices matched")

    for dx, dv in [(0., .01), (-.02, 0.), (-.02, .01), (.02, -.01)]:
        def run(scale):
            return trace_readings(base[0] + scale * dx, base[1] + scale * dv)

        change = (dx + dv, dx + 2*dv, (end - 3) * (dx + 2*dv))
        close(change[-1], gradient[0]*dx + gradient[1]*dv)
        h = .001
        for a, b, expected in zip(run(h), run(-h), change):
            close((a-b)/(2*h), expected)
        x1, x2, new_loss = run(1.)
        close(new_loss-loss, change[-1] + .5*change[1]**2)
        if use_torch:
            _, slopes = jvp(trace_readings, inputs, (tensor(dx), tensor(dv)))
            for slope, expected in zip(slopes, change):
                close(slope.item(), expected)
        if use_mujoco:
            tangent = np.array([dx, dv])
            replay = mj.MjData(model)
            replay.qpos[0], replay.qvel[0] = base[0] + dx, base[1] + dv
            for step, matrix in enumerate(maps, 1):
                tangent = matrix @ tangent
                mj.mj_step(model, replay)
                if step in (10, 20):
                    close(tangent[0], change[step//10-1])
                    close(replay.qpos[0], x1 if step == 10 else x2)
        print(f"dx={dx:+.2f} dv={dv:+.2f} first={x1:.2f} end={x2:.2f}"
              f" linear={change[-1] or 0.:+.6f} actual={new_loss-loss:+.6f}")


def torch_check():
    import torch
    torch.set_num_threads(1)
    k = torch.tensor(.5, requires_grad=True, dtype=torch.float64, device="cpu")
    # Keep the same forward trajectory and only change the derivative at t=1.
    for cut in (False, True):
        first = k * 3
        start = first.detach() if cut else first
        end = start + k * (3 - start)
        loss = .5 * (end - 3)**2
        slope, = torch.autograd.grad(loss, k)
        close(end.item(), 2.25)
        close(loss.item(), .28125)
        close(slope.item(), -1.125 if cut else -2.25)
        print(f"cut={str(cut):5} end={end.item():.6f} loss={loss.item():.6f} slope={slope.item():.6f}")

    for step in range(5):
        x = 0.
        for _ in range(2):
            x = x + k * (3 - x)
        loss = .5 * (x - 3)**2
        loss.backward()
        close(loss.item(), cart(k.item(), True)[2])
        close(k.grad.item(), cart(k.item(), True)[3])
        print(f"step={step} k={k.item():.6f} loss={loss.item():.8f} slope={k.grad.item():.6f}")
        with torch.no_grad():
            k -= .1 * k.grad
        k.grad = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mujoco", action="store_true", help="compare MuJoCo transition finite differences")
    parser.add_argument("--torch", action="store_true", help="compare CPU reverse-mode gradients")
    parser.add_argument("--rates", action="store_true", help="compare learning rates in both lessons")
    parser.add_argument("--cue", action="store_true", help="predict and replay the cue ball's stopping point")
    parser.add_argument("--stop", action="store_true", help="compare arrival and stopping under applied forces")
    parser.add_argument("--frame", action="store_true", help="split the same 0.1 s frame into shorter steps")
    parser.add_argument("--trace", action="store_true", help="compare two camera readings with a loss gradient")
    args = parser.parse_args()
    check()
    if args.trace:
        trace_check(args.torch, args.mujoco)
    if args.cue:
        cue_check()
    if args.rates:
        compare_rates()
    if args.frame:
        frame_check(args.mujoco)
    if args.stop:
        stop_check()
        if args.mujoco:
            for h in (.1, .01):
                stop_check(slide_model(h))
    elif args.mujoco and not args.frame:
        mujoco_check()
    if args.torch:
        torch_check()
