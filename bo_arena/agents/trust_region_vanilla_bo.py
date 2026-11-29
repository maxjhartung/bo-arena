"""Trust-region (constrained) Vanilla BO agent."""

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.generation import gen_candidates_scipy
from botorch.models import ModelListGP, SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import SumMarginalLogLikelihood
from jaxtyping import Float
from torch.quasirandom import SobolEngine

from bo_arena.agents.ask_tell_agent import AskTellAgent
from bo_arena.problems.metadata import ProblemMetadata
from bo_arena.utils.dataset import Dataset


@dataclass
class TrustRegionState:
    """State used to track the recent history of the trust region.

    As in SCBO, the incumbent (best point found so far) is tracked through its
    objective value and its total constraint violation, where a total violation of
    zero means feasible. On an unconstrained problem every violation is zero, and the
    state behaves exactly like TuRBO's.
    """

    dim: int
    batch_size: int
    length: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = dataclasses.field(init=False)  # Note: Post-initialized
    success_counter: int = 0
    success_tolerance: int = 3
    best_value: float = -float("inf")
    best_violation: float = float("inf")
    restart_triggered: bool = False

    def __post_init__(self) -> None:
        """Post-initialize the state of the trust region."""
        # See: https://github.com/uber-research/TuRBO/blob/master/turbo/turbo_1.py#L106
        self.failure_tolerance = math.ceil(
            max(4.0 / self.batch_size, self.dim / self.batch_size)
        )


def get_best_index(
    y: Float[torch.Tensor, "N 1"], violation: Float[torch.Tensor, " N"]
) -> int:
    """Return the index of the best point.

    Points are ranked by total violation, with ties broken by the objective. Since
    feasible points have zero violation, this returns the best feasible point if
    there is one, and otherwise the point with the smallest total violation.

    Args:
        y: Objective values.
        violation: Total constraint violation of each point.

    Returns:
        Index of the best point.
    """
    has_min_violation = violation == violation.min()
    score = torch.where(has_min_violation, y.squeeze(-1), -torch.inf)
    return int(score.argmax())


def update_state(
    state: TrustRegionState,
    y_next: Float[torch.Tensor, "n 1"],
    violation_next: Float[torch.Tensor, " n"],
) -> TrustRegionState:
    """Update the state of the trust region based on the latest batch.

    As in TuRBO, a success is counted when the best point of the batch improves on
    the incumbent. Points are compared as in `get_best_index`: a point with a smaller
    total violation is better (so a feasible point beats any infeasible one), and
    points with equal violation (e.g. both feasible) are compared by their objective
    values, using TuRBO's relative improvement threshold.

    Note:
        This function modifies the `state` object in-place.

    Args:
        state: Current trust region state.
        y_next: Objective values from the latest batch.
        violation_next: Total constraint violation of each point in the latest batch.

    Returns:
        Updated trust region state.
    """
    best_idx = get_best_index(y_next, violation_next)
    y_best = y_next[best_idx].item()
    violation_best = violation_next[best_idx].item()

    # See: https://github.com/uber-research/TuRBO/blob/master/turbo/turbo_1.py#L138
    if violation_best < state.best_violation:
        success = True
    elif violation_best == state.best_violation:
        success = y_best > state.best_value + 1e-3 * math.fabs(state.best_value)
    else:
        success = False

    if success:
        state.success_counter += 1
        state.failure_counter = 0
    else:
        state.success_counter = 0
        state.failure_counter += 1

    if state.success_counter == state.success_tolerance:  # Expand trust region
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter == state.failure_tolerance:  # Shrink trust region
        state.length /= 2.0
        state.failure_counter = 0

    # Update the incumbent, even when the improvement is below the success threshold
    if violation_best < state.best_violation or (
        violation_best == state.best_violation and y_best > state.best_value
    ):
        state.best_value = y_best
        state.best_violation = violation_best

    if state.length < state.length_min:
        state.restart_triggered = True

    return state


class TrustRegionVanillaBO(AskTellAgent):
    """Hvarfner's (constrained) Vanilla BO within a TuRBO-1 trust region.

    The surrogate and acquisition function are those of `ConstrainedVanillaBO`: the
    objective and each constraint are modelled by independent SingleTaskGPs (with
    DSP), combined into a `ModelListGP`, and candidates are selected with the
    constrained MC-based qLogNEI, where each constraint's feasibility bounds come from
    `problem_metadata.constraints`. Rather than over the whole unit hypercube, qLogNEI
    is optimized within a trust region, which is managed as in TuRBO-1:

    - The trust region is a hyperrectangle centered at the best feasible point, or at
      the point with the smallest total constraint violation if no feasible point has
      been found (as in SCBO). Its side lengths are proportional to the objective
      GP's lengthscales, with a geometric mean equal to the base length.
    - The base length doubles after `success_tolerance` consecutive successes, and
      halves after `failure_tolerance` consecutive failures (see `update_state`).
    - When the base length falls below `length_min`, the agent restarts: its data is
      discarded, and a fresh Sobol design of the same size as the initial data is
      evaluated before the GPs are refitted.

    On an unconstrained problem, this is Vanilla BO within a TuRBO-1 trust region.

    Reference:
        Hvarfner, C., Hellsten, E. O., & Nardi, L. (2024). Vanilla Bayesian Optimization
        Performs Great in High Dimensions. International Conference on Machine Learning
        (ICML).

        Eriksson, D., et al. (2019). Scalable Global Optimization via Local Bayesian
        Optimization. Neural Information Processing Systems (NeurIPS).

        Eriksson, D., & Poloczek, M. (2021). Scalable Constrained Bayesian
        Optimization. International Conference on Artificial Intelligence and
        Statistics (AISTATS).
    """

    supports_constraints = True

    def __init__(
        self,
        problem_metadata: ProblemMetadata,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
        **kwargs: object,  # ruff: ignore[unused-method-argument]
    ) -> None:
        """Initialize the TrustRegionVanillaBO agent.

        Args:
            problem_metadata: Metadata of the problem being optimized. See
                `AskTellAgent` for which fields agents should use.
            dtype: The torch dtype to use for the model and data.
            device: The torch device to use for the model and data.
            kwargs: Additional arguments.
        """
        self.dtype = dtype
        self.device = device
        self.input_dim = problem_metadata.input_dim
        self.constraint_specs = problem_metadata.constraints
        self.n_constraints = problem_metadata.n_constraints
        # sample_around_best=True doubles effective raw_samples
        self.opt_kwargs = {
            "raw_samples": 2500,
            "num_restarts": 5,
            "retry_on_optimization_warning": False,
            "options": {
                "nonnegative": False,
                "sample_around_best": True,
                "sample_around_best_sigma": 0.1,
                "maxiter": 300,
                "batch_limit": 64,
            },
        }

        self.train_X = torch.empty(0, self.input_dim, dtype=dtype, device=device)
        self.train_y = torch.empty(0, 1, dtype=dtype, device=device)
        self.train_C = torch.empty(0, self.n_constraints, dtype=dtype, device=device)
        self.model: ModelListGP | None = None
        self.state: TrustRegionState | None = None
        self._restart_buffer = torch.empty(
            0, self.input_dim, dtype=dtype, device=device
        )

        # Feasibility bounds of the raw constraint values, where an infinite bound
        # means unbounded on that side
        self.constraint_lb = torch.tensor(
            [-math.inf if s.lower is None else s.lower for s in self.constraint_specs],
            dtype=dtype,
            device=device,
        )
        self.constraint_ub = torch.tensor(
            [math.inf if s.upper is None else s.upper for s in self.constraint_specs],
            dtype=dtype,
            device=device,
        )

        self.botorch_constraints: list[Callable[[torch.Tensor], torch.Tensor]] = []
        for i, spec in enumerate(self.constraint_specs, start=1):
            if spec.upper is not None:
                self.botorch_constraints.append(
                    lambda Z, i=i, u=spec.upper: Z[..., i] - u
                )
            if spec.lower is not None:
                self.botorch_constraints.append(
                    lambda Z, i=i, l=spec.lower: l - Z[..., i]
                )

    def __str__(self) -> str:
        """Return a string representation of the agent."""
        return "trust_region_vanilla_bo"

    def _get_constraint_values(self, data: Dataset) -> Float[torch.Tensor, "N M"]:
        """Stack the raw constraint values, with one column per constraint spec.

        Args:
            data: Observations with raw constraint values.

        Returns:
            Raw constraint values, ordered as in `problem_metadata.constraints`.
        """
        C = (
            np.stack([data.constraints[s.name] for s in self.constraint_specs], axis=-1)
            if self.constraint_specs
            else np.empty((data.n, 0))
        )
        return torch.tensor(C, dtype=self.dtype, device=self.device)

    def _violation(self, C: Float[torch.Tensor, "N M"]) -> Float[torch.Tensor, " N"]:
        """Total constraint violation, which is zero iff a point is feasible.

        Violations are summed on the raw scale of the constraints, i.e. the scale on
        which qLogNEI applies the feasibility bounds.

        Args:
            C: Raw constraint values, ordered as in `problem_metadata.constraints`.

        Returns:
            Total violation of each point.
        """
        above_ub = (C - self.constraint_ub).clamp(min=0)
        below_lb = (self.constraint_lb - C).clamp(min=0)
        return (above_ub + below_lb).sum(dim=-1)

    def _fit_model(self) -> None:
        """Fit a ModelListGP of SingleTaskGPs (with DSP) for objective and constraints.

        Output 0 models the objective, output i + 1 the i-th constraint. The sum MLL
        holds one ExactMarginalLogLikelihood per GP, and BoTorch fits each GP
        separately, exactly as in `ConstrainedVanillaBO`.
        """
        train_Y = torch.cat([self.train_y, self.train_C], dim=-1)
        self.model = ModelListGP(*[
            SingleTaskGP(self.train_X, train_Y[:, i : i + 1].contiguous())
            for i in range(train_Y.shape[-1])
        ])
        mll = SumMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)

    def _set_incumbent(self) -> None:
        """Set the incumbent of the trust region to the best point in the data."""
        violation = self._violation(self.train_C)
        best_idx = get_best_index(self.train_y, violation)
        self.state.best_value = self.train_y[best_idx].item()
        self.state.best_violation = violation[best_idx].item()

    def _get_trust_region_bounds(
        self,
        center: Float[torch.Tensor, " D"],
        length: float,
    ) -> Float[torch.Tensor, "2 D"]:
        """Get the trust region bounds centered around the incumbent.

        As in TuRBO, the side lengths are proportional to the objective GP's
        lengthscales, normalized to a geometric mean of one, so that the trust region
        has the same volume as a hypercube of side `length` (before clipping).

        Args:
            center: Center point of the trust region (best point found so far).
            length: Base side length of the trust region.

        Returns:
            A `2 x D` tensor of lower and upper bounds, within [0,1]^d.
        """
        lengthscale = self.model.models[0].covar_module.lengthscale.detach().view(-1)
        weights = lengthscale / lengthscale.log().mean().exp()
        half_width = weights * length / 2.0

        # Clip to [0,1]^d, since the Arena normalizes inputs
        return torch.stack([
            torch.clamp(center - half_width, 0.0, 1.0),
            torch.clamp(center + half_width, 0.0, 1.0),
        ])

    def tell_initial_data(self, data: Dataset, seed: int) -> None:  # ruff: ignore[unused-method-argument]
        """Provide initial observations to the agent and fit the models.

        Args:
            data: Initial observations to provide to the agent.
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.
        """
        self.train_X = torch.tensor(data.X, dtype=self.dtype, device=self.device)
        self.train_y = torch.tensor(
            data.objectives, dtype=self.dtype, device=self.device
        )
        self.train_C = self._get_constraint_values(data)

        self.n_init = self.train_X.shape[0]  # Used for trust region restarts

        self.state = TrustRegionState(
            dim=self.input_dim,
            batch_size=1,  # Will be updated on first ask
        )
        self._set_incumbent()
        self._fit_model()

    def tell(self, data: Dataset, seed: int) -> None:
        """Update the agent with new observations and refit the models.

        Args:
            data: Observations corresponding to the points requested in the previous
                `ask` call.
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.

        Raises:
            RuntimeError: If the trust region state has not been initialized with
                `tell_initial_data`.
        """
        if self.state is None:
            msg = (
                "Trust region state has not been initialized. Call tell_initial_data "
                "first."
            )
            raise RuntimeError(msg)

        new_X = torch.tensor(data.X, dtype=self.dtype, device=self.device)
        new_y = torch.tensor(data.objectives, dtype=self.dtype, device=self.device)
        new_C = self._get_constraint_values(data)

        # Don't update the trust region if the new points are still from the restart
        # buffer
        if self.model is not None:
            self.state = update_state(self.state, new_y, self._violation(new_C))

        self.train_X = torch.cat([self.train_X, new_X])
        self.train_y = torch.cat([self.train_y, new_y])
        self.train_C = torch.cat([self.train_C, new_C])

        if self.state.restart_triggered:
            # Reset state
            self.state = TrustRegionState(
                dim=self.input_dim,
                batch_size=self.state.batch_size,
            )

            # Purge local data
            self.train_X = torch.empty(
                0, self.input_dim, dtype=self.dtype, device=self.device
            )
            self.train_y = torch.empty(0, 1, dtype=self.dtype, device=self.device)
            self.train_C = torch.empty(
                0, self.n_constraints, dtype=self.dtype, device=self.device
            )
            self.model = None

            # Fill up the restart buffer
            sobol = SobolEngine(self.input_dim, scramble=True, seed=seed)
            self._restart_buffer = sobol.draw(self.n_init).to(
                dtype=self.dtype, device=self.device
            )

        # No need to fit the models while the restart buffer is still being unrolled
        elif self._restart_buffer.shape[0] == 0:
            if self.model is None:  # The restart buffer has just been used up
                self._set_incumbent()
            self._fit_model()

    def ask(self, n: int, seed: int) -> Float[np.ndarray, "M D"]:  # ruff: ignore[unused-method-argument]
        """Select the next points to evaluate using constrained qLogNEI.

        qLogNEI is optimized within a trust region centered at the best point found
        so far (see `get_best_index`), as in TuRBO.

        Args:
            n: Number of points to select (used for batch BO).
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.

        Returns:
            Points selected by the agent for evaluation.

        Raises:
            RuntimeError: If the trust region state has not been initialized with
                `tell_initial_data`.
        """
        if self.state is None:
            msg = (
                "Trust region state has not been initialized. Call tell_initial_data "
                "first."
            )
            raise RuntimeError(msg)

        # Consume buffer: Feed pre-generated points sequentially
        if self._restart_buffer.shape[0] > 0:
            batch_n = min(n, self._restart_buffer.shape[0])
            samples = self._restart_buffer[:batch_n]
            self._restart_buffer = self._restart_buffer[batch_n:]
            return samples.cpu().numpy()

        # Update batch size in state if it has changed
        if self.state.batch_size != n:
            self.state.batch_size = n
            self.state.failure_tolerance = math.ceil(
                max([4.0 / n, float(self.input_dim) / n])
            )

        # Find the best point (center of the trust region)
        best_idx = get_best_index(self.train_y, self._violation(self.train_C))
        x_center = self.train_X[best_idx].clone()
        tr_bounds = self._get_trust_region_bounds(x_center, self.state.length)

        # The incumbent of qLogNEI is taken over all data, including points outside
        # the trust region, as the GPs are fitted to all data since the last restart
        acq_func = qLogNoisyExpectedImprovement(
            model=self.model,
            X_baseline=self.train_X,
            objective=GenericMCObjective(lambda Z, X: Z[..., 0]),  # ruff: ignore[unused-lambda-argument]
            constraints=self.botorch_constraints or None,
        )

        candidates, _ = optimize_acqf(
            acq_func,
            bounds=tr_bounds,
            q=n,
            gen_candidates=gen_candidates_scipy,
            **self.opt_kwargs,
        )

        return candidates.detach().cpu().numpy()
