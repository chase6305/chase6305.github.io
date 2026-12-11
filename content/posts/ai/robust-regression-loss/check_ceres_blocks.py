"""Check the article's reprojection example with NumPy and pyceres 2.6."""
import numpy as np
import pyceres


class PixelResidual(pyceres.CostFunction):
    """Select pixel coordinates from a raw two-coordinate reprojection residual."""

    def __init__(self, coordinates):
        super().__init__()
        self.coordinates = coordinates
        self.set_num_residuals(len(coordinates))
        self.set_parameter_block_sizes([2])

    def Evaluate(self, parameters, residuals, jacobians):
        residuals[:] = parameters[0][self.coordinates]
        if jacobians is not None and jacobians[0] is not None:
            jacobians[0][:] = np.eye(2)[self.coordinates].ravel()
        return True


def initial_cost(blocks):
    point = np.array([3., 4.])
    problem = pyceres.Problem()
    for coordinates in blocks:
        problem.add_residual_block(PixelResidual(coordinates), pyceres.HuberLoss(2.), [point])
    options = pyceres.SolverOptions()
    options.num_threads = 1
    options.max_num_iterations = 0  # Inspect the given point before any optimization step.
    summary = pyceres.SolverSummary()
    pyceres.solve(options, problem, summary)
    np.testing.assert_array_equal(point, [3., 4.])
    return summary.initial_cost


if __name__ == "__main__":
    rho = pyceres.HuberLoss(2.).evaluate(25.)
    np.testing.assert_allclose(rho, [16., .4, -.008])
    joint, separate = initial_cost([[0, 1]]), initial_cost([[0], [1]])
    np.testing.assert_allclose([joint, separate], [8., 10.])
    print(f"rho, rho', rho'' = {rho.tolist()}")
    print(f"initial cost: joint = {joint:g}, separate = {separate:g}")
