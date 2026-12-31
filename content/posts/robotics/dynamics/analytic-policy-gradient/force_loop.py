"""Two controller calls. Change physics substeps without changing the control rate.

Run without dependencies first. --torch, --mujoco, --mjx and --warp independently
check the same discrete model on CPU. Each is optional.
"""
import argparse
from dataclasses import dataclass
from math import isclose

GOAL = 3.0       # m
START = 0.5      # N/m
RATE = 0.01      # with numerical values in m, kg, s and N


@dataclass(frozen=True)
class Trial:
    x: float         # final position
    dx: float        # derivative of final position with respect to gain

    @property
    def loss(self):
        return 0.5 * (self.x - GOAL)**2

    @property
    def gradient(self):
        return (self.x - GOAL) * self.dx


def require_steps(n):
    if type(n) is not int or not 1 <= n <= 100:
        raise ValueError('Choose an integer from 1 to 100 substeps per second.')


def rollout(gain, n):
    """Hold one force for n substeps. Differentiate each state update."""
    require_steps(n)
    h = 1.0 / n
    x = v = dx = dv = 0.0
    for _ in range(2):
        force = gain * (GOAL - x)
        dforce = (GOAL - x) - gain * dx
        for _ in range(n):
            v += h * force         # mass = 1 kg
            dv += h * dforce
            x += h * v             # use the new velocity
            dx += h * dv
    return Trial(x, dx)


def replay_commands(n):
    """At START compare a recorded command sequence with fresh feedback."""
    require_steps(n)
    first = START * GOAL
    planned = START * (GOAL - first / 2)

    def advance(x, v, force):
        for _ in range(n):
            v += force / n
            x += v / n
        return x, v

    x1, v1 = advance(0., 0., first)
    second = START * (GOAL - x1)
    fixed, _ = advance(x1, v1, planned)
    feedback, _ = advance(x1, v1, second)
    return x1, second, fixed, feedback


def closed_form(gain, n=None):
    """With no n, integrate constant force exactly between controller calls."""
    if n is not None:
        require_steps(n)
    a = 0.5 if n is None else (n + 1) / (2 * n)
    x = GOAL * gain * (1 + 2*a - a*a*gain)
    dx = GOAL * (1 + 2*a - 2*a*a*gain)
    return Trial(x, dx)


def gradient_parts(gain, n):
    """Contributions of the first and second gain uses to the terminal loss."""
    require_steps(n)
    a = (n + 1) / (2 * n)
    error = closed_form(gain, n).x - GOAL
    first = GOAL * (1 + a - a*a*gain)
    second = GOAL * a * (1 - a*gain)
    return error * first, error * second


def separate_loss(first, second, n):
    """Vary either policy call, while always recomputing the intervening state."""
    x = v = 0.
    for c in (first, second):
        force = c * (GOAL - x)
        for _ in range(n):
            v += force / n
            x += v / n
    return 0.5 * (x - GOAL)**2


def verify(actual, expected, tol=1e-9):
    if not isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        raise ValueError(f'Expected {expected}, got {actual}')


def check():
    """Check all slider settings and perturb the shared parameter, not a force."""
    for n in range(1, 101):
        for c in (0.0, 0.25, START, 0.7, 1.0):
            result = rollout(c, n)
            oracle = closed_form(c, n)
            verify(result.x, oracle.x)
            verify(result.dx, oracle.dx)
            h = 1e-5
            plus, minus = rollout(c+h, n), rollout(c-h, n)
            verify(result.gradient, (plus.loss - minus.loss) / (2*h), tol=1e-7)
            first, second = gradient_parts(c, n)
            verify(first, (separate_loss(c+h, c, n) - separate_loss(c-h, c, n)) / (2*h), tol=1e-7)
            verify(second, (separate_loss(c, c+h, n) - separate_loss(c, c-h, n)) / (2*h), tol=1e-7)
            verify(result.gradient, first + second)
        before = rollout(START, n)
        x1, second, fixed, feedback = replay_commands(n)
        verify(x1, .75 * (1 + 1/n))
        verify(second, START * (GOAL - x1))
        verify(fixed, 2.8125 + 1.3125 / n)
        verify(feedback, before.x)
        verify(fixed - feedback, (1.125 - second) * (1 + 1/n) / 2)
        updated = START - RATE * before.gradient
        if not rollout(updated, n).loss < before.loss:
            raise ValueError(f'Expected the discrete training loss to fall for n={n}')
        if (closed_form(updated).loss < closed_form(START).loss) != (n >= 6):
            raise ValueError(f'Unexpected direction on the exact model for n={n}')
    verify(closed_form(START).x, 2.8125)
    verify(closed_form(START).gradient, -0.984375)
    verify(rollout(START, 5).gradient, 0.1656)
    verify(gradient_parts(START, 5)[0], 0.1278)
    verify(gradient_parts(START, 5)[1], 0.0378)
    verify(rollout(START, 6).x, 575 / 192)


def slide_model(n):
    """Both native MuJoCo and MJX use this same unbounded motor and unit mass."""
    import mujoco as mj

    require_steps(n)
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0" integrator="Euler"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="box" mass="1" size="0.1 0.05 0.05"/>
        </body>
      </worldbody>
      <actuator><motor joint="slide" gear="1"/></actuator>
    </mujoco>""")
    model.opt.timestep = 1.0 / n
    return model


def via_mujoco(gain, n):
    """Use a motor so B measures the step's sensitivity to the held force."""
    import mujoco as mj
    import numpy as np

    model = slide_model(n)
    h = model.opt.timestep
    data = mj.MjData(model)
    sensitivity = np.zeros(2)  # state order: position, velocity
    a = np.empty((2, 2))
    b = np.empty((2, 1))
    for _ in range(2):
        distance = GOAL - float(data.qpos[0])
        data.ctrl[0] = gain * distance
        dforce = distance - gain * sensitivity[0]
        for _ in range(n):
            mj.mjd_transitionFD(model, data, 1e-6, True, a, b, None, None)
            np.testing.assert_allclose(a, [[1, h], [0, 1]], rtol=0, atol=1e-8)
            np.testing.assert_allclose(b[:, 0], [h*h, h], rtol=0, atol=1e-8)
            sensitivity = a @ sensitivity + b[:, 0] * dforce
            mj.mj_step(model, data)
    verify(data.time, 2.0)
    x = float(data.qpos[0])
    return x, (x - GOAL) * float(sensitivity[0])


def mjx_runner():
    """Trace the two uses separately. Add the partials for a shared parameter."""
    from functools import lru_cache

    import jax

    jax.config.update('jax_platforms', 'cpu')
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from mujoco import mjx

    @lru_cache(maxsize=1)
    def experiment(n):
        # The step count is fixed while differentiating a given rollout.
        model = mjx.put_model(slide_model(n), impl='jax')
        initial = mjx.make_data(model)

        def step(state, _):
            return mjx.step(model, state), None

        def loss(gains):
            state = initial
            for i in range(2):
                force = gains[i] * (GOAL - state.qpos)
                state = state.replace(ctrl=force)
                state, _ = jax.lax.scan(step, state, xs=None, length=n)
            x = state.qpos[0]
            return 0.5 * (x - GOAL)**2, x

        return jax.jit(jax.value_and_grad(loss, has_aux=True))

    def via_mjx(gain, n):
        pair = jnp.array([gain, gain], dtype=jnp.float64)
        (loss, x), partials = experiment(n)(pair)
        first, second = map(float, partials)
        verify(float(loss), closed_form(gain, n).loss)
        for part, expected in zip((first, second), gradient_parts(gain, n)):
            verify(part, expected)
        return float(x), first, second

    return via_mjx


def via_torch(gain, n):
    """Reverse differentiation through both policy calls and all substeps."""
    import torch

    c = torch.tensor(gain, dtype=torch.float64, device='cpu', requires_grad=True)
    x = v = 0.0
    for _ in range(2):
        force = c * (GOAL - x)
        for _ in range(n):
            v = v + force / n
            x = x + v / n
    loss = 0.5 * (x - GOAL)**2
    gradient, = torch.autograd.grad(loss, c)
    return x.item(), gradient.item()


def warp_runner():
    """Record custom CPU kernels. This does not call the MJX-Warp backend."""
    import warp as wp

    @wp.kernel
    def control(state: wp.array(dtype=wp.vec2d), c: wp.array(dtype=wp.float64),
                force: wp.array(dtype=wp.float64)):
        force[0] = c[0] * (wp.float64(3.0) - state[0][0])

    @wp.kernel
    def advance(state: wp.array(dtype=wp.vec2d), force: wp.array(dtype=wp.float64),
                dt: wp.float64, next_state: wp.array(dtype=wp.vec2d)):
        v = state[0][1] + force[0] * dt
        next_state[0] = wp.vec2d(state[0][0] + v * dt, v)

    @wp.kernel
    def score(state: wp.array(dtype=wp.vec2d), loss: wp.array(dtype=wp.float64)):
        error = state[0][0] - wp.float64(3.0)
        loss[0] = wp.float64(0.5) * error * error

    def empty(dtype):
        return wp.zeros(1, dtype=dtype, device='cpu', requires_grad=True)

    def via_warp(gain, n):
        state = empty(wp.vec2d)
        c = wp.array([gain], dtype=wp.float64, device='cpu', requires_grad=True)
        loss = empty(wp.float64)
        with wp.Tape() as tape:
            for _ in range(2):
                force = empty(wp.float64)
                wp.launch(control, 1, inputs=[state, c], outputs=[force], device='cpu')
                for _ in range(n):
                    # Keep the old state alive for reverse differentiation.
                    next_state = empty(wp.vec2d)
                    wp.launch(advance, 1, inputs=[state, force, wp.float64(1.0/n)],
                              outputs=[next_state], device='cpu')
                    state = next_state
            wp.launch(score, 1, inputs=[state], outputs=[loss], device='cpu')
        tape.backward(loss=loss)
        return float(state.numpy()[0, 0]), float(c.grad.numpy()[0])

    return via_warp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, nargs='+', default=[1, 5, 6, 10, 100],
                        help='substeps in each one-second interval, from 1 to 100')
    parser.add_argument('--check', action='store_true', help='also check 100 settings in Python')
    parser.add_argument('--trace', action='store_true',
                        help='compare recorded commands with fresh feedback before training')
    parser.add_argument('--mujoco', action='store_true', help='compose step finite differences')
    parser.add_argument('--mjx', action='store_true', help='differentiate both calls with MJX-JAX on CPU')
    parser.add_argument('--torch', action='store_true', help='use PyTorch on CPU')
    parser.add_argument('--warp', action='store_true', help='use NVIDIA Warp on CPU')
    args = parser.parse_args()
    for n in args.steps:
        require_steps(n)
    if args.check:
        check()
    runners = {}
    if args.mujoco:
        runners['MuJoCo'] = via_mujoco
    if args.mjx:
        runners['MJX-JAX'] = mjx_runner()
    if args.torch:
        runners['PyTorch'] = via_torch
    if args.warp:
        runners['Warp'] = warp_runner()
    for n in [None, *args.steps]:
        before = rollout(START, n) if n else closed_form(START)
        gain = START - RATE * before.gradient
        after = rollout(gain, n) if n else closed_form(gain)
        print(f'n={n or "exact"} x={before.x:.8f} dx={before.dx:.8f} '
              f'grad={before.gradient:+.8f} gain={gain:.8f} '
              f'own_x={after.x:.8f} exact_x={closed_form(gain).x:.8f}')
        if n is None:
            continue
        if args.trace:
            x1, second, fixed, feedback = replay_commands(n)
            reference = closed_form(START).x
            print(f'  x1={x1:.6f} F2={second:.6f} fixed_x={fixed:.6f} '
                  f'excess_cm={100*(fixed-reference):.6f} offset_cm={100*(fixed-feedback):.6f} '
                  f'net_cm={100*(feedback-reference):.6f}')
        for name, run in runners.items():
            x, *parts = run(START, n)
            gradient = sum(parts)
            verify(x, before.x)
            verify(gradient, before.gradient, tol=1e-7)
            next_x, *next_parts = run(gain, n)
            verify(next_x, after.x)
            verify(sum(next_parts), after.gradient, tol=1e-7)
            extra = f' first={parts[0]:+.8f} second={parts[1]:+.8f}' if len(parts) == 2 else ''
            print(f'  {name}: x={x:.8f} grad={gradient:+.8f} own_x={next_x:.8f}{extra}')


if __name__ == '__main__':
    main()
