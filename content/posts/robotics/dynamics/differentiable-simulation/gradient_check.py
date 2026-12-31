"""Damping, a discrete adjoint, feedback and an elastic impact. Python 3 standard library."""
import argparse
from math import exp, isclose, log, sqrt, isfinite


def iterate(b, k, h=0.5):
    # Unit mass and initial velocity. Differentiate both factors of b*v.
    v, dv = 1.0, 0.0
    for _ in range(k):
        v, dv = 1 - h*b*v, -h*(v + b*dv)
    return v, dv


def implicit(b, h=0.5):
    v = 1 / (1 + h*b)
    return v, -h*v*v


def continuous(b, h=0.5):
    v = exp(-h*b)
    return v, -h*v


def fit(model, target=0.7):
    """Plain gradient descent from b=1, with fixed learning rate and budget."""
    b = 1.0
    for _ in range(150):
        v, dv = model(b)
        b -= 2.0*(v-target)*dv
    return b


def feedback(theta):
    v, dv = 0.0, 0.0
    for _ in range(2):
        dv = 0.5*(1-v) + (0.5-0.5*theta)*dv
        v = v + 0.5*(theta*(1-v)-v)
    return v, dv


def advance(b, k, n):
    """n implicit substeps in half a second, k fixed point iterations per step."""
    # Linearity lets us reuse a single substep multiplier.
    factor, slope = iterate(b, k, h=0.5/n)
    return factor**n, n*factor**(n-1)*slope


def wall(x, end=1.0):
    # Initial speed 1 towards the wall, no acceleration, elastic reflection.
    return abs(x - end)


def bounce(height, end):
    """Drop from rest. Return height and both derivative paths after one impact."""
    if not (isfinite(height) and height > 0 and isfinite(end)):
        raise ValueError("finite positive height and finite observation time required")
    gravity, restitution = 10.0, 0.8
    hit = sqrt(2*height/gravity)
    launch = restitution * gravity * hit
    dt = end - hit
    if not 0 < dt < 2*launch/gravity:
        raise ValueError("observe strictly between the first two impacts")
    position = launch*dt - gravity*dt**2/2
    via_speed = restitution*dt/hit
    via_time = -(launch - gravity*dt)/(gravity*hit)
    return position, via_speed, via_time


def replay_bounce(height, end, *, delay=None):
    """Independent event search and constant-acceleration replay for checks."""
    # Locate the first ground crossing numerically, without the root formula.
    lo, hi = 0., end
    if not (isfinite(height) and isfinite(end) and height > 0 and end > 0 and height < 5*end**2):
        raise ValueError("first impact must precede the observation")
    for _ in range(60):
        t = (lo+hi)/2
        if height - 5*t*t > 0:
            lo = t
        else:
            hi = t
    up = 0.8*10*hi
    flight = end-hi if delay is None else delay
    if not 0 < flight < 2*up/10:
        raise ValueError("observe strictly between the first two impacts")
    down = up - 10*flight
    return (up+down)*flight/2


def camera_pair(end):
    """Two changes in mm for a 1 mm lift. Use each camera's own clock."""
    if not 0.55 <= end <= 1.25:
        raise ValueError("choose the original shutter time between 0.55 and 1.25 seconds")
    first = replay_bounce(1.25, end)
    release = replay_bounce(1.251, end)
    ground = replay_bounce(1.251, end, delay=end-0.5)
    return 1000*(release-first), 1000*(ground-first)


def hit_probability(x, radius):
    """Starting distance is uniform on [x-radius, x+radius] (in metres)."""
    if not (x >= radius > 0):
        raise ValueError("use a positive radius and nonnegative possible distances")
    overlap = max(0.0, min(1.0, x + radius) - (x - radius))
    return min(1.0, overlap / (2*radius))


def impact_probe(distance, radius):
    """Centimetre inputs, percentage output, probability slopes per metre."""
    if type(distance) is not int or type(radius) is not int or not distance >= radius > 0:
        raise ValueError("use integer centimetres and distance >= radius > 0")
    left, right = distance-radius, distance+radius
    # A half-centimetre shift cannot cross a second knot at these integer inputs.
    def prob(x):
        return max(0, min(1, 0.5+(100-x)/(2*radius)))

    p = prob(distance)
    before = (p-prob(distance-0.5))*200
    after = (prob(distance+0.5)-p)*200
    endpoints = (int(right <= 100)-int(left <= 100))*50/radius
    return left, right, 100*p, endpoints, before, after


def central(f, x, eps=1e-5):
    return (f(x + eps) - f(x - eps)) / (2*eps)


def sweep():
    """Compare the cubic K=3 velocity with the corner of the impact curve."""
    for power in range(2, 10):
        eps = 10.0**(-power)
        slope = central(lambda b: iterate(b, 3)[0], 1.0, eps)
        left = (wall(1)-wall(1-eps))/eps
        right = (wall(1+eps)-wall(1))/eps
        yield eps, abs(slope + 0.375), left, right, central(wall, 1, eps)


def action_derivatives(a, actions, target, direction):
    """x[t+1] = a*x[t] + u[t], x[0] = 0. Final half squared error."""
    if len(actions) != len(direction):
        raise ValueError("one perturbation component per action")

    # Push the chosen action perturbation forward alongside the state.
    x = dx = 0.0
    for u, du in zip(actions, direction):
        x = a*x + u
        dx = a*dx + du
    forward = (x-target)*dx

    # Pull the terminal error back to every action.
    adjoint = x-target
    gradient = [0.0]*len(actions)
    for i in reversed(range(len(actions))):
        gradient[i] = adjoint
        adjoint *= a
    reverse = sum(g*d for g, d in zip(gradient, direction))

    # Evaluate an independently expanded terminal state for the finite difference.
    def cost(step):
        end = sum(a**i*(u+step*du)
                  for i, (u, du) in enumerate(zip(reversed(actions), reversed(direction))))
        return (end-target)**2/2

    return gradient, forward, reverse, central(cost, 0.0)


def check():
    def close(a, b):
        if not isclose(a, b, rel_tol=1e-7, abs_tol=1e-8):
            raise AssertionError((a, b))

    gradient, *results = action_derivatives(0.5, (2, 1), 3, (0.8, -0.6))
    if gradient != [-0.5, -1.0]:
        raise AssertionError(gradient)
    for result in results:
        close(result, 0.2)
    for result in action_derivatives(0.5, (2, 1), 3, (2, -1))[1:]:
        close(result, 0.)
    for gain in (-0.4, 0, 0.5, 1.1):
        for n in (1, 2, 8):
            actions = [1/(i+1) for i in range(n)]
            for j in range(n):
                axis = [int(i == j) for i in range(n)]
                grad, jvp, vjp, fd = action_derivatives(gain, actions, 3, axis)
                for result in (jvp, vjp, fd):
                    close(result, grad[j])
    for b in (0.9, 1.1):
        close(iterate(b, 2)[0], 0.7525)
    for b in (0.3, 1.0, 1.4):
        for k in (1, 2, 3, 6, 12, 24):
            v, dv = iterate(b, k)
            close(v, sum((-0.5*b)**i for i in range(k + 1)))
            close(dv, central(lambda p: iterate(p, k)[0], b))
            close((v-0.7)*dv, central(lambda p: (iterate(p, k)[0]-0.7)**2/2, b))
        for model in (implicit, continuous):
            close(model(b)[1], central(lambda p: model(p)[0], b))
    for b in (1.0, 1.4, 2.0, 2.1):
        for n in (1, 2, 4, 16, 64):
            for k in (1, 2, 3, 6, 12, 24):
                value, derivative = advance(b, k, n)
                v = 1.0
                for _ in range(n):
                    initial = v
                    for _ in range(k):
                        v = initial - b*v/(2*n)
                close(value, v)
                close(derivative, central(lambda p: advance(p, k, n)[0], b, 1e-6))
    close(feedback(0.5)[0], 0.3125)
    close(feedback(0.5)[1], 0.5)
    close(feedback(0.5)[1], central(lambda p: feedback(p)[0], 0.5))
    close(fit(continuous), -2*log(0.7))
    close(fit(implicit), 2*(1/0.7-1))
    close(fit(lambda b: iterate(b, 2)), 1)
    close(iterate(1, 2)[1], 0)
    close(iterate(1, 3)[1], -0.375)
    close(implicit(1)[1], -2/9)
    close(continuous(1)[1], -0.303265329856)
    for eps, error, left, right, middle in sweep():
        # Exact central-difference bias for the cubic is -eps**2 / 8.
        tolerance = 4e-16/eps
        if abs(error-eps**2/8) > tolerance:
            raise AssertionError((eps, error))
        if max(abs(left+1), abs(right-1), abs(middle)) > tolerance:
            raise AssertionError((eps, left, right, middle))
    for x, slope in ((0.8, -1), (1, 0), (1.2, 1)):
        close(central(wall, x), slope)
    for sign in (-1, 1):
        step = sign*1e-4
        close((wall(1+step)-wall(1))/step, sign)
    close(wall(0.95), 0.05)
    close(wall(1.05), 0.05)
    for end, expected in [(0.7, (0.6, 0.32, -0.4)), (0.8, (0.75, 0.48, -0.2))]:
        for value, reference in zip(bounce(1.25, end), expected):
            close(value, reference)
    close(camera_pair(0.7)[0], -0.0805037985)
    close(camera_pair(1.1)[0], 1.3592083166)
    for tick in range(550, 1251):
        end = tick/1000
        base, speed, timing = bounce(1.25, end)
        release, ground = camera_pair(end)
        wait = end - 0.5
        changed = sqrt(1.251/5)
        close(release, 1000*(bounce(1.251, end)[0]-base))
        close(ground, 1000*(bounce(1.251, changed+wait)[0]-base))
        close(speed, central(lambda h: replay_bounce(h, end, delay=wait), 1.25))
        close(speed+timing, central(lambda h: replay_bounce(h, end), 1.25))
    for invalid in (0.5, 1.3, float("inf"), float("nan")):
        try:
            camera_pair(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    for height in (0.2, 1.25, 5.0):
        for ratio in (1.1, 1.4, 1.6, 1.8, 2.4):
            end = ratio*sqrt(height/5)
            position, speed, time = bounce(height, end)
            close(position, replay_bounce(height, end))
            close(speed+time, central(lambda h: replay_bounce(h, end), height, 1e-6))
    for height, end in ((0, 0.8), (1.25, 0.4), (1.25, 0.5), (1.25, 1.3), (1.25, 2)):
        try:
            bounce(height, end)
        except ValueError:
            continue
        raise AssertionError((height, end))
    for radius, expected, slope in ((0.05, 0.3, -10.), (0.01, 0., 0.)):
        close(hit_probability(1.02, radius), expected)
        close(central(lambda x: float(x <= 1), 1.02, radius), slope)
        close(central(lambda x: hit_probability(x, radius), 1.02), slope)
        # Uniform midpoint samples provide an independent probability count.
        for i in range(90, 111):
            x = i/100
            count = sum(x + radius*(2*(j+0.5)/1000-1) <= 1 for j in range(1000))
            close(hit_probability(x, radius), count/1000)
    for x, s, expected in ((102, 5, (30, -10, -10, -10)), (102, 1, (0, 0, 0, 0)),
                           (102, 2, (0, -25, -25, 0)), (98, 2, (100, 0, 0, -25))):
        _, _, percent, edge, before, after = impact_probe(x, s)
        close(percent, 100*hit_probability(x/100, s/100))
        for got, want in zip((percent, edge, before, after), expected):
            close(got, want)
    for radius in (0, -0.01, 1.1):
        try:
            hit_probability(1, radius)
        except ValueError:
            continue
        raise AssertionError(radius)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="compare finite-difference steps")
    parser.add_argument("--bounce", action="store_true", help="separate impact speed and timing")
    parser.add_argument("--shutter", type=float, nargs="+",
                        help="compare two camera triggers, original times in [0.55, 1.25] s")
    parser.add_argument("--impact", action="store_true", help="compare wall threshold presets")
    args = parser.parse_args()
    if args.check:
        check()
        print("checks passed")
    print("method      v        dv/db     dLoss/db (target 0.7)")
    for name, (v, dv) in [
        *((f"K={k}", iterate(1, k)) for k in (1, 2, 3, 6, 12, 24)),
        ("root", implicit(1)), ("flow", continuous(1))
    ]:
        print(f"{name:8} {v:9.6f} {dv:10.6f} {(v-0.7)*dv:12.6f}")
    print("model    fitted b   v(0.5)    v(0.25)")
    for name, model in (("K=2", lambda b, h=0.5: iterate(b, 2, h)),
                        ("root", implicit), ("flow", continuous)):
        b = fit(model)
        print(f"{name:8} {b:.6f}   {model(b)[0]:.6f}  {model(b, 0.25)[0]:.6f}")
    grad, jvp, vjp, fd = action_derivatives(0.5, (2, 1), 3, (0.8, -0.6))
    print(f"actions: gradient={grad} forward={jvp:.6f} reverse={vjp:.6f} central={fd:.6f}")
    print("feedback velocity and derivative:", feedback(0.5))
    for x in (0.8, 1.0, 1.2):
        print(f"x={x:.1f} distance={wall(x):.1f} central={central(wall, x):.3f}")
    for radius in (0.05, 0.01):
        slope = central(lambda x: float(x <= 1), 1.02, radius)
        print(f"radius={radius} probability={hit_probability(1.02, radius):.1f} slope={slope:.1f}")
    if args.sweep:
        print("eps    K=3 abs error    wall left    wall right    wall central")
        for eps, error, left, right, middle in sweep():
            print(f"{eps:.0e}  {error:13.3e}  {left:11.6f}  {right:12.6f}  {middle:14.3e}")
    if args.bounce:
        print("end   height   speed_path  time_path  total   replay_fd")
        for end in (0.7, 0.8):
            position, speed, time = bounce(1.25, end)
            fd = central(lambda h: replay_bounce(h, end), 1.25)
            print(f"{end:.1f}   {position:.4f}   {speed:+.4f}     {time:+.4f}    {speed+time:+.4f}  {fd:+.4f}")
    if args.impact:
        print("x_cm radius_cm left_cm right_cm hit_pct edge_per_m left_per_m right_per_m")
        for x, s in ((102, 5), (102, 1), (102, 2), (98, 2)):
            left, right, percent, edge, before, after = impact_probe(x, s)
            print(f"{x:4} {s:9} {left:7} {right:8} {percent:7.2f} "
                  f"{edge:10.2f} {before:10.2f} {after:11.2f}")
    if args.shutter:
        print("time_s    first_cm    release_mm   ground_mm   estimate_mm (release)")
        for end in args.shutter:
            release, ground = camera_pair(end)
            first, speed, timing = bounce(1.25, end)
            print(f"{end:7.4f}  {100*first:10.5f}  {release:+11.6f} "
                  f" {ground:+10.6f}  {speed+timing:+10.6f}")
