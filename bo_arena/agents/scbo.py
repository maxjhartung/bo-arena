"""SCBO (Scalable Constrained Bayesian Optimization) agent."""

import dataclasses
import math
from dataclasses import dataclass

import gpytorch
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.generation.sampling import (
    ConstrainedMaxPosteriorSampling,
    MaxPosteriorSampling,
)
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from jaxtyping import Float
from scipy.special import ndtri
from scipy.stats import rankdata
from torch.quasirandom import SobolEngine

from bo_arena.agents.ask_tell_agent import AskTellAgent
from bo_arena.problems.metadata import ProblemMetadata
from bo_arena.utils.dataset import Dataset
from bo_arena.utils.miscellaneous import generate_seed


@dataclass
class SCBOState:
    """SCBO state used to track the recent history of the trust region.

    The incumbent (best point found so far) is tracked through its objective value and
    its total constraint violation, where a total violation of zero means feasible.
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


def gaussian_copula(y: Float[torch.Tensor, "N 1"]) -> Float[torch.Tensor, "N 1"]:
    """Gaussian copula transform of the objective values.

    Maps the observations to quantiles using the empirical CDF, then maps the
    quantiles through the inverse standard normal CDF. Ties share their average rank,
    and the quantiles (rank - 0.5) / N lie strictly inside (0, 1), so the result is
    finite. The transform is monotone, so it preserves the ordering of the
    observations.

    Args:
        y: Objective values.

    Returns:
        Transformed objective values.
    """
    ranks = rankdata(y.squeeze(-1).cpu().numpy())
    quantiles = (ranks - 0.5) / len(ranks)
    return torch.tensor(ndtri(quantiles), dtype=y.dtype, device=y.device).unsqueeze(-1)


def bilog(C: Float[torch.Tensor, "N M"]) -> Float[torch.Tensor, "N M"]:
    """Bilog transform of constraint values.

    Computes sign(c) * log(1 + |c|), which magnifies values near zero and damps large
    values. The transform preserves the sign, so a point is feasible (c <= 0) if and
    only if its transformed value is <= 0.

    Args:
        C: Constraint values, in the form c <= 0.

    Returns:
        Transformed constraint values.
    """
    return torch.sign(C) * torch.log1p(C.abs())


def total_violation(C: Float[torch.Tensor, "N M"]) -> Float[torch.Tensor, " N"]:
    """Total constraint violation, sum_i max(c_i, 0), which is zero iff feasible.

    Args:
        C: Constraint values, in the form c <= 0.

    Returns:
        Total violation of each point.
    """
    return C.clamp(min=0).sum(dim=-1)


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
    state: SCBOState,
    y_next: Float[torch.Tensor, "n 1"],
    violation_next: Float[torch.Tensor, " n"],
) -> SCBOState:
    """Update the state of the trust region based on the latest batch.

    As in TuRBO, a success is counted when the best point of the batch improves on
    the incumbent. Points are compared as in `get_best_index`: a point with a smaller
    total violation is better (so a feasible point beats any infeasible one), and
    points with equal violation (e.g. both feasible) are compared by their objective
    values, using TuRBO's relative improvement threshold.

    Note:
        This function modifies the `state` object in-place.

    Args:
        state: Current SCBO state.
        y_next: Objective values from the latest batch.
        violation_next: Total constraint violation of each point in the latest batch.

    Returns:
        Updated SCBO state.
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


class SCBO(AskTellAgent):
    """Scalable Constrained Bayesian Optimization (SCBO) agent.

    SCBO extends TuRBO-1 to black-box constraints. The objective and each constraint
    are modelled by independent GPs, fitted to transformed observations: a Gaussian
    copula for the objective, and a bilog transform for the constraints. The trust
    region is centered at the best feasible point, or at the point with the smallest
    total constraint violation if no feasible point has been found. Candidates are
    selected with constrained Thompson sampling: for each posterior sample, the
    candidate with the best sampled objective among the sampled-feasible candidates is
    chosen, or the candidate with the smallest sampled total violation if none are
    sampled-feasible.

    SCBO expects constraints of the form c(x) <= 0, so each feasibility bound in
    `problem_metadata.constraints` becomes one such constraint (c - upper <= 0 and
    lower - c <= 0), and a two-sided constraint is modelled by two GPs. On an
    unconstrained problem, SCBO reduces to TuRBO-1 with a Gaussian copula.

    Reference:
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
        """Initialize the SCBO agent.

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
        self.n_candidates = 5000

        # Constraints in the form c(x) <= 0: one per feasibility bound
        self.n_leq_constraints = sum(
            (spec.lower is not None) + (spec.upper is not None)
            for spec in self.constraint_specs
        )

        self.train_X = torch.empty(0, self.input_dim, dtype=dtype, device=device)
        self.train_y = torch.empty(0, 1, dtype=dtype, device=device)
        self.train_C = torch.empty(
            0, self.n_leq_constraints, dtype=dtype, device=device
        )
        self.model: SingleTaskGP | None = None
        self.constraint_model: ModelListGP | None = None
        self.state: SCBOState | None = None
        self._restart_buffer = torch.empty(
            0, self.input_dim, dtype=dtype, device=device
        )

    def __str__(self) -> str:
        """Return a string representation of the agent."""
        return "scbo"

    def _to_leq_constraints(self, data: Dataset) -> Float[torch.Tensor, "N M"]:
        """Convert the raw constraint values to the form c(x) <= 0.

        Args:
            data: Observations with raw constraint values.

        Returns:
            Constraint values, with one column per feasibility bound.
        """
        columns = []
        for spec in self.constraint_specs:
            values = data.constraints[spec.name]
            if spec.upper is not None:
                columns.append(values - spec.upper)
            if spec.lower is not None:
                columns.append(spec.lower - values)
        C = np.stack(columns, axis=-1) if columns else np.empty((data.n, 0))
        return torch.tensor(C, dtype=self.dtype, device=self.device)

    @staticmethod
    def _violation(C: Float[torch.Tensor, "N M"]) -> Float[torch.Tensor, " N"]:
        """Total violation of bilog-transformed constraints.

        Violations are measured on the same (bilog) scale as the constraint GPs, so
        that the trust region center and constrained Thompson sampling agree.

        Args:
            C: Constraint values, in the form c <= 0.

        Returns:
            Total violation of each point.
        """
        return total_violation(bilog(C))

    def _fit_gp(self, train_Y: Float[torch.Tensor, "N 1"]) -> SingleTaskGP:
        """Fit a SingleTaskGP with the TuRBO Matérn kernel and constraints.

        Args:
            train_Y: (Transformed) training targets.

        Returns:
            The fitted GP.
        """
        likelihood = GaussianLikelihood(noise_constraint=Interval(5e-4, 0.2))
        covar_module = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=self.input_dim,
                lengthscale_constraint=Interval(0.005, 2.0),
            ),
            outputscale_constraint=Interval(0.05, 20.0),
        )
        model = SingleTaskGP(
            self.train_X,
            train_Y,
            covar_module=covar_module,
            likelihood=likelihood,
        )
        # Initialize model hypers
        model.initialize(**{
            "covar_module.outputscale": 1.0,
            "covar_module.base_kernel.lengthscale": 0.5,
            "likelihood.noise": 0.005,
        })

        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        with gpytorch.settings.max_cholesky_size(float("inf")):  # Always use Cholesky
            fit_gpytorch_mll(mll)
        return model

    def _fit_models(self) -> None:
        """Fit independent GPs to the transformed objective and constraints."""
        self.model = self._fit_gp(gaussian_copula(self.train_y))
        C = bilog(self.train_C)
        self.constraint_model = (
            ModelListGP(*[
                self._fit_gp(C[:, i : i + 1].contiguous())
                for i in range(self.n_leq_constraints)
            ])
            if self.n_leq_constraints > 0
            else None
        )

    def _set_incumbent(self) -> None:
        """Set the incumbent of the trust region to the best point in the data."""
        violation = self._violation(self.train_C)
        best_idx = get_best_index(self.train_y, violation)
        self.state.best_value = self.train_y[best_idx].item()
        self.state.best_violation = violation[best_idx].item()

    def tell_initial_data(self, data: Dataset, seed: int) -> None:  # ruff: ignore[unused-method-argument]
        """Provide initial observations to the agent and fit the GPs.

        Args:
            data: Initial observations to provide to the agent.
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.
        """
        self.train_X = torch.tensor(data.X, dtype=self.dtype, device=self.device)
        self.train_y = torch.tensor(
            data.objectives, dtype=self.dtype, device=self.device
        )
        self.train_C = self._to_leq_constraints(data)

        self.n_init = self.train_X.shape[0]  # Used for SCBO restarts

        self.state = SCBOState(
            dim=self.input_dim,
            batch_size=1,  # Will be updated on first ask
        )
        self._set_incumbent()
        self._fit_models()

    def tell(self, data: Dataset, seed: int) -> None:
        """Update the agent with new observations and refit the GPs.

        Args:
            data: Observations corresponding to the points requested in the previous
                `ask` call.
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.

        Raises:
            RuntimeError: If the SCBO state has not been initialized with
                `tell_initial_data`.
        """
        if self.state is None:
            msg = "SCBO state has not been initialized. Call tell_initial_data first."
            raise RuntimeError(msg)

        new_X = torch.tensor(data.X, dtype=self.dtype, device=self.device)
        new_y = torch.tensor(data.objectives, dtype=self.dtype, device=self.device)
        new_C = self._to_leq_constraints(data)

        # Don't update the trust region if the new points are still from the restart
        # buffer
        if self.model is not None:
            self.state = update_state(self.state, new_y, self._violation(new_C))

        self.train_X = torch.cat([self.train_X, new_X])
        self.train_y = torch.cat([self.train_y, new_y])
        self.train_C = torch.cat([self.train_C, new_C])

        if self.state.restart_triggered:
            # Reset state
            self.state = SCBOState(
                dim=self.input_dim,
                batch_size=self.state.batch_size,
            )

            # Purge local data
            self.train_X = torch.empty(
                0, self.input_dim, dtype=self.dtype, device=self.device
            )
            self.train_y = torch.empty(0, 1, dtype=self.dtype, device=self.device)
            self.train_C = torch.empty(
                0, self.n_leq_constraints, dtype=self.dtype, device=self.device
            )
            self.model = None
            self.constraint_model = None

            # Fill up the restart buffer
            sobol = SobolEngine(self.input_dim, scramble=True, seed=seed)
            self._restart_buffer = sobol.draw(self.n_init).to(
                dtype=self.dtype, device=self.device
            )

        # No need to fit the GPs while the restart buffer is still being unrolled
        elif self._restart_buffer.shape[0] == 0:
            if self.model is None:  # The restart buffer has just been used up
                self._set_incumbent()
            self._fit_models()

    def ask(self, n: int, seed: int) -> Float[np.ndarray, "M D"]:
        """Select the next points to evaluate with constrained Thompson sampling.

        Candidates are generated within a trust region centered at the best point
        found so far (see `get_best_index`), as in TuRBO.

        Args:
            n: Number of points to select (used for batch BO).
            seed: Random seed for reproducibility. Implementations should use this
                seed for any stochastic operations to ensure deterministic behavior.

        Returns:
            Points selected by the agent for evaluation.

        Raises:
            RuntimeError: If the SCBO state has not been initialized with
                `tell_initial_data`.
        """
        if self.state is None:
            msg = "SCBO state has not been initialized. Call tell_initial_data first."
            raise RuntimeError(msg)

        sobol_ss, mask_ss = np.random.SeedSequence(seed).spawn(2)
        sobol_seed = generate_seed(sobol_ss)
        mask_seed = generate_seed(mask_ss)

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

        # The trust region is a hypercube with side length L in [0,1]^d space
        tr_lb = torch.clamp(x_center - self.state.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(x_center + self.state.length / 2.0, 0.0, 1.0)

        # Use Sobol to generate perturbations
        sobol = SobolEngine(self.input_dim, scramble=True, seed=sobol_seed)
        sobol_samples = sobol.draw(self.n_candidates).to(
            dtype=self.dtype, device=self.device
        )
        sobol_samples = tr_lb + (tr_ub - tr_lb) * sobol_samples

        # Candidates are formed by perturbing (a subset of dimensions of) the
        # center point within the trust region.
        prob_perturb = min(20.0 / self.input_dim, 1.0)
        generator = torch.Generator(device=self.device).manual_seed(mask_seed)
        mask = (
            torch.rand(
                self.n_candidates,
                self.input_dim,
                dtype=self.dtype,
                device=self.device,
                generator=generator,
            )
            <= prob_perturb
        )
        # Ensure at least one dimension is perturbed for each candidate
        ind = torch.where(mask.sum(dim=1) == 0)[0]
        if len(ind) > 0:
            mask[
                ind,
                torch.randint(
                    0,
                    self.input_dim,
                    size=(len(ind),),
                    device=self.device,
                    generator=generator,
                ),
            ] = 1

        # Create candidate points from the center with perturbations
        X_cand = x_center.expand(self.n_candidates, self.input_dim).clone()
        X_cand[mask] = sobol_samples[mask]

        # Sample on the candidate points using (constrained) Thompson sampling
        with gpytorch.settings.max_cholesky_size(float("inf")):  # Always use Cholesky
            if self.constraint_model is None:
                thompson_sampling = MaxPosteriorSampling(
                    model=self.model, replacement=False
                )
            else:
                thompson_sampling = ConstrainedMaxPosteriorSampling(
                    model=self.model,
                    constraint_model=self.constraint_model,
                    replacement=False,
                )
            with torch.no_grad():  # We don't need gradients when using TS
                X_cand = X_cand.unsqueeze(0)
                candidates = thompson_sampling(X_cand, num_samples=n).squeeze(0)

        return candidates.detach().cpu().numpy()
