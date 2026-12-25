"""CPU-only APG for a unit-mass cart. PyTorch, no data files or random initialization."""
import argparse
import csv
from math import exp, expm1, isclose, sqrt
import torch

DT = 0.1
TRAIN = ((0., 1., -0.5), (0.4, -1., 0.5), (-0.2, 0.5, 0.), (0.8, 0., 1.))
TEST = ((-0.3, 0.8, -0.7), (0.2, -0.6, 0.9))
STEPS = 30
EFFORT = 0.02
DTYPE = torch.float64


def roll(gains, scenarios, b=1.0, cut=False, starts=None, *, cuts=()):
    """Cut just before selected actions, keeping the numeric state.

    With starts supplied, replay those boundaries using fixed nominal values
    instead. The loss always takes a single mean over all 30 transitions.
    """
    # Exact velocity transition for a constant force during each sampling period.
    a = exp(-b*DT)
    c = -expm1(-b*DT)/b
    v, first, second = torch.tensor(scenarios, dtype=DTYPE).unbind(1)
    errors, efforts, states = [], [], []
    for t in range(STEPS):
        if t and (cut or t in cuts):
            v = starts[t] if starts is not None else v.detach()
        states.append(v.detach())
        ref = first if t < STEPS//2 else second
        force = gains[0]*(ref-v) + gains[1]*ref
        v = a*v + c*force
        errors.append((v-ref).square())
        efforts.append(force.square())
    mse = torch.stack(errors).mean()
    power = torch.stack(efforts).mean()
    return mse + EFFORT*power, mse.sqrt(), power.sqrt(), states


def evaluate(gains, b, scenarios=TEST):
    # Independent scalar reference. No torch graph or training-state replay.
    sq_error = sq_force = 0.0
    for v, first, second in scenarios:
        for t in range(STEPS):
            r = first if t < STEPS//2 else second
            u = gains[0]*(r-v) + gains[1]*r
            v = u/b + (v-u/b)*exp(-b*DT)
            sq_error += (v-r)**2
            sq_force += u*u
    count = len(scenarios)*STEPS
    return ((sq_error+EFFORT*sq_force)/count, sqrt(sq_error/count), sqrt(sq_force/count))


def train(cut=False, *, cuts=()):
    gains = torch.tensor([1., 0.], dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([gains], lr=0.08)
    for _ in range(150):
        opt.zero_grad()
        loss, *_ = roll(gains, TRAIN, cut=cut, cuts=cuts)
        loss.backward()
        opt.step()
    return gains.detach().tolist()


def close(a, b):
    if not isclose(a, b, abs_tol=1e-8, rel_tol=1e-7):
        raise AssertionError((a, b))


def missing_path(gains, boundary, b=1.0, scenarios=TRAIN):
    """Single-cut bias via independent scalar forward and reverse recurrences."""
    kp, kf = gains
    a = exp(-b*DT)
    c = (1-a)/b
    closed = a - c*kp
    missing = [0., 0.]
    for v, first, second in scenarios:
        # Up to the cut: sensitivity of the boundary velocity to both gains.
        sensitivity = [0., 0.]
        tail = []
        for t in range(STEPS):
            r = first if t < STEPS//2 else second
            u = kp*(r-v) + kf*r
            if t < boundary:
                sensitivity[0] = closed*sensitivity[0] + c*(r-v)
                sensitivity[1] = closed*sensitivity[1] + c*r
            v = a*v + c*u
            if t >= boundary:
                tail.append((v-r, u))
        # Back to the cut: sensitivity of all later costs to that velocity.
        adjoint = 0.
        for error, u in reversed(tail):
            adjoint = closed*(2*error + adjoint) - 2*EFFORT*kp*u
        for i in range(2):
            missing[i] += sensitivity[i]*adjoint/(len(scenarios)*STEPS)
    return missing


def check():
    for b in (0.7, 1., 1.6):
        for cut, cuts in [(False, ()), (True, ()), (False, (14,)),
                          (False, (15,)), (False, (16,)), (False, (7, 14, 21, 28))]:
            p = torch.tensor([1.2, 0.3], dtype=DTYPE, requires_grad=True)
            loss, error, force, states = roll(p, TRAIN, b, cut, cuts=cuts)
            for got, expected in zip((loss, error, force), evaluate(p.tolist(), b, TRAIN)):
                close(got.item(), expected)
            grad, = torch.autograd.grad(loss, p)
            if len(cuts) == 1:
                full, = torch.autograd.grad(roll(p, TRAIN, b)[0], p)
                correction = missing_path(p.tolist(), cuts[0], b)
                for value, expected in zip((full-grad).tolist(), correction):
                    close(value, expected)
            for i in range(2):
                def perturbed(h):
                    q = p.detach().clone()
                    q[i] += h
                    return roll(q, TRAIN, b, cut, starts=states, cuts=cuts)[0].item()
                close(grad[i].item(), (perturbed(1e-5)-perturbed(-1e-5))/2e-5)


def compare_segments(full, single):
    """Hold data, initial gains and Adam budget fixed. Only move the cuts."""
    initial = torch.tensor([1., 0.], dtype=DTYPE, requires_grad=True)
    print("Initial gains (1,0): cuts, training loss, dJ/dkp, dJ/dkf")
    for boundary in (None, 14, 15, 16):
        loss = roll(initial, TRAIN, cuts=(boundary,) if boundary else ())[0]
        grad, = torch.autograd.grad(loss, initial)
        print(f"{str(boundary):9} {loss.item():.6f} {grad[0].item():+.6f} {grad[1].item():+.6f}")
    print("cuts          kp       kff    speed_RMSE   force_RMS  objective")
    for label, cuts in (("each", None), ("every5", range(5, STEPS, 5)),
                        ("every10", (10, 20)), ("at14", (14,)), ("at15", (15,)),
                        ("at16", (16,)), ("none", ())):
        if cuts is None:
            gains = single
        elif cuts:
            gains = train(cuts=cuts)
        else:
            gains = full
        obj, velocity, force = evaluate(gains, 1.)
        print(f"{label:9} {gains[0]:8.5f} {gains[1]:9.5f} {velocity:11.6f} {force:11.6f} {obj:11.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--trace", metavar="CSV", help="create a new file for the first test trajectory")
    parser.add_argument("--segments", action="store_true", help="compare periodic and single cuts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.check:
        check()
        print("gradient and forward checks passed")
    print("PyTorch", torch.__version__, "CPU float64")
    print("policy       kp       kff      b    objective   speed_RMSE   force_RMS")
    traces = []
    full, single = train(False), train(True)
    for name, gains in (("initial", [1., 0.]), ("full", full), ("cut", single)):
        v, first, second = TEST[0]
        for t in range(STEPS):
            r = first if t < STEPS//2 else second
            u = gains[0]*(r-v) + gains[1]*r
            end = u + (v-u)*exp(-DT)
            traces.append((name, t, t*DT, r, v, u, end))
            v = end
        for b in (1., 1.6):
            result = evaluate(gains, b)
            print(f"{name:8} {gains[0]:9.5f} {gains[1]:9.5f} {b:4.1f}",
                  " ".join(f"{x:11.6f}" for x in result))
            if args.check:
                observed = roll(torch.tensor(gains, dtype=DTYPE), TEST, b)
                for ref, val in zip(result, observed[:3]):
                    close(val.item(), ref)

    if args.segments:
        compare_segments(full, single)
    if args.trace:
        with open(args.trace, "x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("policy", "step", "time_s", "reference", "v_start", "force", "v_end"))
            writer.writerows(traces)


if __name__ == "__main__":
    main()
