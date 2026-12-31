"""A paired, one-action comparison of pathwise and PPO-Clip updates. Python 3."""
import argparse
from math import erf, exp, fsum, isclose, pi, sqrt
from random import Random
from statistics import mean, median, stdev

BATCH = 32
ROUNDS = 32
SEEDS = 32
LEFT, RIGHT = 0.5, 1.5
# (label, use path derivative, gradient steps per rollout, step size, clip ratio)
METHODS = (("APG", True, 1, 0.1, False), ("PPO1", False, 1, 0.1, True),
           ("PPO4", False, 4, 0.1, True), ("PPO4small", False, 4, 0.025, True),
           ("Ratio4", False, 4, 0.1, False))



def expected(mu, binary):
    if binary:
        return (erf((RIGHT-mu)/sqrt(2))-erf((LEFT-mu)/sqrt(2)))/2
    return -((mu-1)**2+1)/2


def reward(u, binary):
    return float(LEFT < u < RIGHT) if binary else -(u-1)**2/2


def moved_aim(u):
    """Keep the noise for APG and the old record for PPO. Old mean 0, new mean .01."""
    if not -2 <= u <= 3:
        raise ValueError("Choose a landing in the lesson range [-2, 3]")
    shift = .01
    advantage = reward(u, False) - expected(0., False)
    new_landing = u + shift
    replay = reward(new_landing, False) - reward(u, False)
    # Divide densities for the same old landing. Clipping is inactive on this range.
    weight = exp(-.5*(u-shift)**2) / exp(-.5*u**2)
    policy = weight * advantage - advantage
    population = expected(shift, False) - expected(0., False)
    return new_landing, replay, weight, policy, population


def show_move(u):
    landing, replay, weight, policy, population = moved_aim(u)
    print(f"APG new_landing={landing:+.4f} score_change={replay:+.8f}")
    print(f"PPO old_landing={u:+.4f} density_ratio={weight:.8f} policy_change={policy:+.8f}")
    print(f"expected_score_change={population:+.8f}")


def crossings(mu, shift):
    """Mass entering and leaving the gate for a positive right shift."""
    if not 0 < shift < RIGHT - LEFT:
        raise ValueError("shift must be positive and smaller than the opening")

    def strip(edge):
        top = (edge-mu)/sqrt(2)
        return (erf(top)-erf(top-shift/sqrt(2)))/2

    return strip(LEFT), strip(RIGHT)


def gate_slope(mu):
    """Each boundary contributes the old density there, with opposite signs."""
    return (exp(-0.5*(LEFT-mu)**2) - exp(-0.5*(RIGHT-mu)**2))/sqrt(2*pi)


def show_gate():
    print("mu   shift  enter/10k  leave/10k  net/10k   change/shift  slope")
    for mu in (0., 1., 2.):
        for shift in (0.01, 0.001):
            enter, leave = crossings(mu, shift)
            net = enter - leave
            print(f"{mu:g}    {shift:.3f}  {1e4*enter:9.4f}  {1e4*leave:9.4f}"
                  f"  {1e4*net:+8.4f}  {net/shift:+12.6f}  {gate_slope(mu):+.6f}")


def ratio_gradient(mu, old, samples, clip):
    # Actions and advantages are both fixed through all passes.
    total = 0.
    for u, advantage in samples:
        ratio = exp(((u-old)**2-(u-mu)**2)/2)
        if clip and ((advantage > 0 and ratio > 1.2) or (advantage < 0 and ratio < 0.8)):
            continue
        total += ratio*advantage*(u-mu)
    return total/len(samples)


def update(mu, binary, noise, method):
    _, path, steps, rate, clip = method
    if path:
        # Almost-sure derivative of the hard success indicator is zero.
        slope = 0. if binary else fsum(1-(mu+z) for z in noise)/len(noise)
        return mu + rate*slope
    old = mu
    baseline = expected(old, binary)
    samples = [(old+z, reward(old+z, binary)-baseline) for z in noise]
    for _ in range(steps):
        mu += rate*ratio_gradient(mu, old, samples, clip)
    return mu


def experiment(binary):
    results = {name: [] for name, *_ in METHODS}
    for seed in range(SEEDS):
        rng = Random(seed)
        batches = [[rng.gauss(0, 1) for _ in range(BATCH)] for _ in range(ROUNDS)]
        for method in METHODS:
            mu = 0.
            for noise in batches:
                mu = update(mu, binary, noise, method)
            results[method[0]].append(expected(mu, binary))
    return results


def check():
    def close(a, b):
        if not isclose(a, b, abs_tol=2e-8, rel_tol=2e-7):
            raise AssertionError((a, b))

    for index in range(-20, 31):
        u = index/10
        new, change, weight, policy, population = moved_aim(u)
        close(new, (10*index+1)/100)
        close(change, .01*(1-u) - .00005)
        close(weight, exp(.01*u - .00005))
        if not .8 < weight < 1.2:
            raise AssertionError(weight)
        close(policy, (1-.5*(u-1)**2)*(exp(.01*u-.00005)-1))
        close(population, .00995)
        if abs(u) <= 2:
            close((change + moved_aim(-u)[1])/2, population)
    close(expected(0, False), -1)
    close(expected(1, False), -0.5)
    close(expected(0, True), 0.2417303374571288)
    close(expected(1, True), 0.3829249225480262)
    for mu in (0., 0.7, 1., 2.):
        for step in (0.01, 0.001):
            enter, leave = crossings(mu, step)
            close(enter-leave, expected(mu+step, True)-expected(mu, True))
        h = 1e-5
        close(gate_slope(mu), (expected(mu+h, True)-expected(mu-h, True))/(2*h))

    # Independent quadrature over fixed actions. Boundaries lie on cell edges.
    width = 0.0002
    for binary in (False, True):
        for mu in (0., .01, 0.7, 1., 2.):
            integral = score = 0.
            for i in range(-50000, 50000):
                u = (i+0.5)*width
                weighted = reward(u, binary)*exp(-(u-mu)**2/2)
                integral += weighted
                score += (u-mu)*weighted
            if binary:
                close(width*score/sqrt(2*pi), gate_slope(mu))
            close(width*integral/sqrt(2*pi), expected(mu, binary))

        # Keep the finite-difference stencil away from the reward discontinuities.
        noise = [-1.2, -0.1, 0.6, 1.3]
        old = 0.1
        eps = 1e-6
        if binary:
            # At u=1.5 the central quotient diverges as the stencil shrinks.
            for h in (1e-4, 1e-6):
                close((reward(1.5+h, True)-reward(1.5-h, True))/(2*h), -0.5/h)

        def path_value(mu):
            return mean(reward(mu+z, binary) for z in noise)

        close((update(old, binary, noise, METHODS[0])-old)/METHODS[0][3],
              (path_value(old+eps)-path_value(old-eps))/(2*eps))
        samples = [(old+z, reward(old+z, binary)-expected(old, binary)) for z in noise]
        def surrogate(mu, clip):
            values = []
            for u, adv in samples:
                ratio = exp(-(u-mu)**2/2)/exp(-(u-old)**2/2)
                values.append(min(ratio*adv, min(1.2, max(0.8, ratio))*adv) if clip else ratio*adv)
            return mean(values)
        for mu in (-0.3, 0.1, 0.4):
            for clip in (False, True):
                fd = (surrogate(mu+eps, clip)-surrogate(mu-eps, clip))/(2*eps)
                close(ratio_gradient(mu, old, samples, clip), fd)


def paired(scores, first, second):
    """Compare final expected rewards at the same seed, before rounding."""
    delta = [x-y for x, y in zip(scores[first], scores[second])]
    wins = sum(d > 1e-12 for d in delta)
    losses = sum(d < -1e-12 for d in delta)
    return wins, len(delta)-wins-losses, losses, mean(delta), median(delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seeds", action="store_true", help="also print individual final returns")
    parser.add_argument("--paired", action="store_true", help="show paired differences by seed")
    examples = parser.add_mutually_exclusive_group()
    examples.add_argument("--move", type=float, metavar="LANDING", help="move aim right by .01 for one landing in [-2, 3]")
    examples.add_argument("--gate", action="store_true", help="only show expected boundary crossings per 10,000 throws")
    args = parser.parse_args()
    if args.move is not None and (args.seeds or args.paired or not -2 <= args.move <= 3):
        parser.error("--move takes one landing in [-2, 3] without --seeds or --paired")
    if args.gate and (args.seeds or args.paired):
        parser.error("--gate is a population calculation without paired seeds")
    if args.check:
        check()
    if args.move is not None:
        show_move(args.move)
        raise SystemExit
    if args.gate:
        show_gate()
        raise SystemExit
    print("reward   method     samples  updates    mean        sd")
    for binary in (False, True):
        scores = experiment(binary)
        for name, _, steps, _, _ in METHODS:
            values = scores[name]
            if args.check:
                if max(values) > expected(1., binary)+1e-12:
                    raise AssertionError("return exceeds the analytic maximum")
                if binary and name == "APG" and any(x != expected(0., True) for x in values):
                    raise AssertionError("hard-reward path changed")
            label = "window" if binary else "square"
            print(f"{label:8} {name:10} {BATCH*ROUNDS:7}  {steps*ROUNDS:7}   "
                  f"{mean(values):+.6f}  {stdev(values):.6f}")
            if args.seeds:
                for seed, value in enumerate(values):
                    print(f"  seed={seed:02} return={value:+.9f}")
        if args.paired:
            for first, second in (("APG", "PPO1"), ("PPO4", "PPO1"), ("PPO4", "Ratio4")):
                wins, ties, losses, avg, mid = paired(scores, first, second)
                print(f"{label} {first} minus {second}: higher={wins} tied={ties} lower={losses} "
                      f"mean={avg:+.8f} median={mid:+.8f}")
