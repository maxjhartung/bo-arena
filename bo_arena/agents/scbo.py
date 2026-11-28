"""SCBO (Scalable Constrained Bayesian Optimization) agent."""

import dataclasses
import math
from dataclasses import dataclass
from typing import override

import gpytorch
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.generation.sampling import (
    ConstrainedMaxPosteriorSampling,
    MaxPosteriorSampling,
)
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import HorseshoePrior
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

    The hyperparameters follow Sect. C of the SCBO supplement: L_init = 0.8,
    L_min = 2^-7, L_max = 1.6, success tolerance max(3, ceil(d / 10)), and failure
    tolerance ceil(d / q). Note that the tolerances differ from TuRBO, which uses 3 and
    ceil(max(4, d) / q) respectively.
    """

    dim: int
    batch_size: int
    length: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = dataclasses.field(init=False)  # Note: Post-initialized
    success_counter: int = 0
    success_tolerance: int = dataclasses.field(init=False)  # Note: Post-initialized
    restart_triggered: bool = False

    def __post_init__(self) -> None:
        """Post-initialize the success and failure tolerances."""
        self.success_tolerance = max(3, math.ceil(self.dim / 10))
        self.failure_tolerance = math.ceil(self.dim / self.batch_size)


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


def bilog(C: Float[torch.Tensor, "*shape"]) -> Float[torch.Tensor, "*shape"]:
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


def total_violation(
    C: Float[torch.Tensor, "*batch M"],
) -> Float[torch.Tensor, "*batch"]:
    """Total constraint violation, sum_i max(c_i, 0), which is zero iff feasible.

    Args:
        C: Constraint values, in the form c <= 0.

    Returns:
        Total violation of each point.
    """
    return C.clamp(min=0).sum(dim=-1)


def lexicographic_scores(
    y: Float[torch.Tensor, "*batch N"], violation: Float[torch.Tensor, "*batch N"]
) -> Float[torch.Tensor, "*batch N"]:
    """Score points by SCBO's ordering, where a higher score is better.

    Points are ranked by total violation (lower is better), with ties broken by the
    objective (higher is better). Since feasible points have zero violation, the best
    point is the best feasible point if there is one, and otherwise the point with the
    smallest total violation, with ties broken by the objective (Sect. 3).

    Args:
        y: Objective values.
        violation: Total constraint violation of each point.

    Returns:
        Scores from N for the best point down to 1 for the worst point.
    """
    # Two stable sorts give the lexicographic order (violation first, then objective)
    order = torch.argsort(y, dim=-1, descending=True, stable=True)
    order = order.gather(
        -1, torch.argsort(violation.gather(-1, order), dim=-1, stable=True)
    )
    n = y.shape[-1]
    ranks = torch.arange(n, 0, -1, dtype=y.dtype, device=y.device).expand(y.shape)
    return torch.empty_like(y).scatter_(-1, order, ranks)


def get_best_index(
    y: Float[torch.Tensor, "N 1"], violation: Float[torch.Tensor, " N"]
) -> int:
    """Return the index of the best point under SCBO's ordering.

    See `lexicographic_scores` for the ordering.

    Args:
        y: Objective values.
        violation: Total constraint violation of each point.

    Returns:
        Index of the best point.
    """
    return int(lexicographic_scores(y.squeeze(-1), violation).argmax())


def is_better(y_a: float, violation_a: float, y_b: float, violation_b: float) -> bool:
    """Whether point a is strictly better than point b under SCBO's ordering.

    Args:
        y_a: Objective value of point a.
        violation_a: Total constraint violation of point a.
        y_b: Objective value of point b.
        violation_b: Total constraint violation of point b.

    Returns:
        True if a has a smaller total violation than b, or an equal total violation
        and a larger objective value.
    """
    return violation_a < violation_b or (violation_a == violation_b and y_a > y_b)


def update_state(state: SCBOState, success: bool) -> SCBOState:
    """Update the state of the trust region after a batch.

    Note:
        This function modifies the `state` object in-place.

    Args:
        state: Current SCBO state.
        success: Whether a point in the latest batch improved on the incumbent.

    Returns:
        Updated SCBO state.
    """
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

    if state.length < state.length_min:
        state.restart_triggered = True

    return state


class SCBOThompsonSampling(ConstrainedMaxPosteriorSampling):
    """Constrained Thompson sampling with SCBO's selection rule.

    In each realization, SCBO selects the best sampled-feasible candidate if there is
    one, and otherwise the candidate with the smallest sampled total violation,
    breaking ties via the sampled objective (Sect. 3). This is the ordering of
    `lexicographic_scores`. BoTorch's `ConstrainedMaxPosteriorSampling` does not break
    ties via the objective, so we score candidates by their rank under the ordering
    instead. With sampling without replacement, a realization whose best candidate is
    already in the batch then falls back to its next best candidate under the same
    ordering.
    """

    @override
    def _convert_samples_to_scores(
        self,
        Y_samples: Float[torch.Tensor, "*batch N 1"],
        C_samples: Float[torch.Tensor, "*batch N M"],
    ) -> Float[torch.Tensor, "*batch N 1"]:
        """Score candidates by their rank under SCBO's ordering.

        Args:
            Y_samples: Samples of the objective.
            C_samples: Samples of the constraints, in the form c <= 0.

        Returns:
            Scores of the candidates, where higher is better.
        """
        violation = total_violation(C_samples)
        return lexicographic_scores(Y_samples.squeeze(-1), violation).unsqueeze(-1)


class SCBO(AskTellAgent):
    """Scalable Constrained Bayesian Optimization (SCBO) agent.

    SCBO extends TuRBO-1 to black-box constraints. The objective and each constraint
    are modelled by independent GPs, fitted to transformed observations: a Gaussian
    copula for the objective, and a bilog transform for the constraints. The trust
    region is a hypercube centered at the best point, which is the best feasible point
    or, if no point is feasible, the point with the smallest total constraint
    violation (with ties broken by the objective). Candidates are selected with
    constrained Thompson sampling, using the same ordering on posterior realizations.
    For noisy (stochastic) problems, the posterior means of the GPs are used instead of
    the observed values to choose the center and to decide on successes.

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
        self.stochastic = problem_metadata.stochastic
        # Number of Thompson sampling candidates (Sect. C of the SCBO supplement)
        self.n_candidates = min(200 * self.input_dim, 5000)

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

    def _fit_gp(self, train_Y: Float[torch.Tensor, "N 1"]) -> SingleTaskGP:
        """Fit a SingleTaskGP as described in Sect. A of the SCBO supplement.

        Uses a Matérn-5/2 ARD kernel with a learned signal variance, a constant mean,
        standardized targets, and a horseshoe prior on the noise variance (following
        Snoek et al., 2012), with hyperparameters fitted by maximizing the marginal
        likelihood with L-BFGS-B. The paper does not state the horseshoe scale, so we
        use Spearmint's default of 0.1. The paper does not give hyperparameter bounds
        or initial values either, so we use the GPyTorch defaults.

        Args:
            train_Y: (Transformed) training targets.

        Returns:
            The fitted GP.
        """
        model = SingleTaskGP(
            self.train_X,
            train_Y,
            covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=self.input_dim)),
            likelihood=GaussianLikelihood(noise_prior=HorseshoePrior(0.1)),
        )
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

    def _utilities(
        self,
    ) -> tuple[Float[torch.Tensor, "N 1"], Float[torch.Tensor, " N"]]:
        """Objective values and total violations used to rank the local data.

        For noise-free problems these are the (transformed) observations, and for
        noisy problems the posterior means of the GPs (Sect. 3). Violations are
        measured on the bilog scale of the constraint GPs, so that the center and
        constrained Thompson sampling use the same scale.

        Returns:
            Objective values and total violations of the local data.
        """
        if not self.stochastic:
            return self.train_y, total_violation(bilog(self.train_C))

        with torch.no_grad(), gpytorch.settings.max_cholesky_size(float("inf")):
            y = self.model.posterior(self.train_X).mean
            C = (
                self.constraint_model.posterior(self.train_X).mean
                if self.constraint_model is not None
                else self.train_C
            )
        return y, total_violation(C)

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
        self._fit_models()

    def tell(self, data: Dataset, seed: int) -> None:
        """Update the agent with new observations and refit the GPs.

        A success occurs if the best point in the batch is better than the incumbent,
        i.e. the best previous point, where for noisy problems both are compared under
        the posterior means of the GPs refitted with the new data.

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

        n_previous = self.train_X.shape[0]
        self.train_X = torch.cat([
            self.train_X,
            torch.tensor(data.X, dtype=self.dtype, device=self.device),
        ])
        self.train_y = torch.cat([
            self.train_y,
            torch.tensor(data.objectives, dtype=self.dtype, device=self.device),
        ])
        self.train_C = torch.cat([self.train_C, self._to_leq_constraints(data)])

        # Don't update the trust region if the new points are still from the restart
        # buffer
        fitted = False
        if self.model is not None:
            if self.stochastic:  # Posterior means must account for the new points
                self._fit_models()
                fitted = True
            y, violation = self._utilities()
            incumbent = get_best_index(y[:n_previous], violation[:n_previous])
            best_new = n_previous + get_best_index(
                y[n_previous:], violation[n_previous:]
            )
            success = is_better(
                y[best_new].item(),
                violation[best_new].item(),
                y[incumbent].item(),
                violation[incumbent].item(),
            )
            self.state = update_state(self.state, success)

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
        elif self._restart_buffer.shape[0] == 0 and not fitted:
            self._fit_models()

    def ask(self, n: int, seed: int) -> Float[np.ndarray, "M D"]:
        """Select the next points to evaluate with constrained Thompson sampling.

        Candidates are generated within a trust region centered at the best point
        found so far (see `lexicographic_scores` and `_utilities`).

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
            self.state.failure_tolerance = math.ceil(self.input_dim / n)

        # Find the best point (center of the trust region)
        x_center = self.train_X[get_best_index(*self._utilities())].clone()

        # The trust region is a hypercube with side length L in [0,1]^d space
        tr_lb = torch.clamp(x_center - self.state.length / 2.0, 0.0, 1.0)
        tr_ub = torch.clamp(x_center + self.state.length / 2.0, 0.0, 1.0)

        # Use Sobol to generate perturbations
        sobol = SobolEngine(self.input_dim, scramble=True, seed=sobol_seed)
        sobol_samples = sobol.draw(self.n_candidates).to(
            dtype=self.dtype, device=self.device
        )
        sobol_samples = tr_lb + (tr_ub - tr_lb) * sobol_samples

        # Each candidate takes the Sobol value in each dimension with probability
        # p_perturb, and the value of the center otherwise (Sect. C of the supplement)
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
        X_cand = x_center.expand(self.n_candidates, self.input_dim).clone()
        X_cand[mask] = sobol_samples[mask]

        # Sample on the candidate points using (constrained) Thompson sampling
        with gpytorch.settings.max_cholesky_size(float("inf")):  # Always use Cholesky
            if self.constraint_model is None:
                thompson_sampling = MaxPosteriorSampling(
                    model=self.model, replacement=False
                )
            else:
                thompson_sampling = SCBOThompsonSampling(
                    model=self.model,
                    constraint_model=self.constraint_model,
                    replacement=False,
                )
            with torch.no_grad():  # We don't need gradients when using TS
                X_cand = X_cand.unsqueeze(0)
                candidates = thompson_sampling(X_cand, num_samples=n).squeeze(0)

        return candidates.detach().cpu().numpy()
