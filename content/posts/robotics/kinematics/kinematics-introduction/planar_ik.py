import numpy as np

L1, L2 = 1.0, 0.5

def fk(q):
    q1, q2 = np.asarray(q, dtype=float)
    return np.array([L1 * np.cos(q1) + L2 * np.cos(q1 + q2),
                     L1 * np.sin(q1) + L2 * np.sin(q1 + q2)])

def ik_position(target):
    target = np.asarray(target, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError("target must contain two finite coordinates")
    x, y = target
    c2 = (x*x + y*y - L1*L1 - L2*L2) / (2 * L1 * L2)
    if abs(c2) > 1 + 1e-12:
        return []
    c2 = np.clip(c2, -1, 1)   # 只吸收边界附近的浮点误差
    angle = np.arccos(c2)
    branches = [angle] if abs(np.sin(angle)) < 1e-12 else [angle, -angle]
    solutions = []
    for q2 in branches:
        q1 = np.arctan2(y, x) - np.arctan2(L2*np.sin(q2), L1+L2*np.cos(q2))
        q = np.array([q1, q2])
        np.testing.assert_allclose(fk(q), target, atol=1e-10)
        solutions.append(q)
    return solutions

np.testing.assert_allclose(fk([0, np.pi/2]), [1, .5], atol=1e-12)
np.testing.assert_allclose(fk([np.pi/2, 0]), [0, 1.5], atol=1e-12)
solutions = ik_position([1, .5])
assert len(solutions) == 2
assert len(ik_position([1.5, 0])) == 1
assert len(ik_position([.5, 0])) == 1
assert ik_position([2, 0]) == []
assert ik_position([0, 0]) == []
print("position IK candidates [rad]:", solutions)
