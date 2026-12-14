"""Pydantic models for validated simulation run payloads.

These models replace the ``dict[str, Any]`` payloads that the sweep layer
previously produced and hand-validated.  Parsing and validation is delegated
to Pydantic v2, and the discriminated union :data:`RunPayload` decides between
Taylor and Convolution runs from the ``variant`` field.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .types import (
    DEFAULT_GRADIENT_HIGH,
    DEFAULT_GRADIENT_LOW,
    ClosureType,
    Gradient,
    KernelType,
    PDFType,
    PhiType,
    Variant,
)

_DEFAULT_N = 256
_DEFAULT_WING = 30
_DEFAULT_RHO_CENTER = 1100.0
_DEFAULT_RHO_SPAN = 30.0
_DEFAULT_PSI_AVG = 0.02


class PhiParamsBase(BaseModel):
    """Parameters shared by every phi-generation distribution.

    These mirror the flat ``params`` dict emitted by :class:
    `red_patterns.sweep_jobs.PhiSweep` so existing ``runs.jsonl`` payloads
    still round-trip.  Concrete subclasses define the ``phi_type``
    discriminated-union tag.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    psi_avg: Annotated[float, Field(ge=0)]
    N: Annotated[int, Field(ge=3)] = _DEFAULT_N
    wing_z: Annotated[int, Field(ge=0)] = _DEFAULT_WING
    wing_r: Annotated[int, Field(ge=0)] = _DEFAULT_WING
    rho_center: float = _DEFAULT_RHO_CENTER
    rho_span: Annotated[float, Field(gt=0)] = _DEFAULT_RHO_SPAN
    dz: Annotated[float, Field(gt=0)] = Field(default_factory=lambda data: 0.07 / data["N"])

    @model_validator(mode="after")
    def validate_active_domain(self) -> "PhiParamsBase":
        if self.N - 2 * self.wing_z <= 0:
            raise ValueError(
                "wing_z is too large for N: the active z domain would be empty."
            )
        if self.N - 2 * self.wing_r <= 0:
            raise ValueError(
                "wing_r is too large for N: the active rho domain would be empty."
            )
        return self


class GaussianPhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.GAUSSIAN] = PhiType.GAUSSIAN
    gaussian_mu: float
    gaussian_sigma: Annotated[float, Field(gt=0)]


class GaussianBlobPhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.GAUSSIAN_BLOB] = PhiType.GAUSSIAN_BLOB
    gaussian_mu: float
    gaussian_sigma: Annotated[float, Field(gt=0)]
    gaussian_blob_mu_z: float
    gaussian_blob_sigma_z: Annotated[float, Field(gt=0)]


class HomogeneousPhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.HOMOGENEOUS] = PhiType.HOMOGENEOUS


class SmoothRhoRangePhiParamsBase(PhiParamsBase):
    rho_range: Annotated[float, Field(gt=0)]


class SmoothHomogeneousPhiParams(SmoothRhoRangePhiParamsBase):
    phi_type: Literal[PhiType.SMOOTH_HOMOGENEOUS] = PhiType.SMOOTH_HOMOGENEOUS


class PerturbedSmoothHomogeneousPhiParams(SmoothRhoRangePhiParamsBase):
    phi_type: Literal[PhiType.PERTURBED_SMOOTH_HOMOGENEOUS] = (
        PhiType.PERTURBED_SMOOTH_HOMOGENEOUS
    )
    seed: Annotated[int, Field(ge=0)]
    amplitude: Annotated[float, Field(ge=0)]


class SingleModeSmoothHomogeneousPhiParams(SmoothRhoRangePhiParamsBase):
    phi_type: Literal[PhiType.SINGLE_MODE_SMOOTH_HOMOGENEOUS] = (
        PhiType.SINGLE_MODE_SMOOTH_HOMOGENEOUS
    )
    amplitude: float
    mode_number: Annotated[int, Field(ge=0)]


class SingleBinPhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.SINGLE_BIN] = PhiType.SINGLE_BIN
    single_bin_idx: int


class LinearFullRidgePhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.LINEAR_FULL_RIDGE] = PhiType.LINEAR_FULL_RIDGE


class TwoCellLinearFullRidgePhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.TWO_CELL_LINEAR_FULL_RIDGE] = (
        PhiType.TWO_CELL_LINEAR_FULL_RIDGE
    )

    @model_validator(mode="after")
    def validate_percoll_profile(self) -> "TwoCellLinearFullRidgePhiParams":
        if (self.rho_center, self.rho_span) != (_DEFAULT_RHO_CENTER, _DEFAULT_RHO_SPAN):
            raise ValueError("The two-cell ridge requires rho_center=1100 and rho_span=30.")
        return self


class SingleModeLinearFullRidgePhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.SINGLE_MODE_LINEAR_FULL_RIDGE] = (
        PhiType.SINGLE_MODE_LINEAR_FULL_RIDGE
    )
    amplitude: Annotated[float, Field(description="Signed z-displacement amplitude in metres.")]
    mode_number: Annotated[int, Field(ge=0)]


class PerturbedLinearFullRidgePhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.PERTURBED_LINEAR_FULL_RIDGE] = (
        PhiType.PERTURBED_LINEAR_FULL_RIDGE
    )
    epsilon: Annotated[float, Field(allow_inf_nan=False, description="Signed seeded z-displacement scale in metres.")]
    seed: Annotated[int, Field(ge=0)]
    mode_min: Annotated[int, Field(ge=1)]
    mode_max: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def validate_mode_range(self) -> "PerturbedLinearFullRidgePhiParams":
        if self.mode_min > self.mode_max:
            raise ValueError("mode_min must not exceed mode_max.")
        return self


class PerturbedTwoCellLinearFullRidgePhiParams(
    PerturbedLinearFullRidgePhiParams, TwoCellLinearFullRidgePhiParams
):
    phi_type: Literal[PhiType.PERTURBED_TWO_CELL_LINEAR_FULL_RIDGE] = (
        PhiType.PERTURBED_TWO_CELL_LINEAR_FULL_RIDGE
    )


class PerturbedLinearFullGaussianRidgePhiParams(PhiParamsBase):
    phi_type: Literal[PhiType.PERTURBED_LINEAR_FULL_GAUSSIAN_RIDGE] = (
        PhiType.PERTURBED_LINEAR_FULL_GAUSSIAN_RIDGE
    )
    gaussian_mu: float
    gaussian_sigma: Annotated[float, Field(gt=0)]
    epsilon: Annotated[float, Field(allow_inf_nan=False, description="Signed seeded z-displacement scale in metres.")]
    seed: Annotated[int, Field(ge=0)]
    mode_min: Annotated[int, Field(ge=1)]
    mode_max: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def validate_mode_range(self) -> "PerturbedLinearFullGaussianRidgePhiParams":
        if self.mode_min > self.mode_max:
            raise ValueError("mode_min must not exceed mode_max.")
        return self


PhiParams = Annotated[
    GaussianPhiParams
    | GaussianBlobPhiParams
    | HomogeneousPhiParams
    | SmoothHomogeneousPhiParams
    | PerturbedSmoothHomogeneousPhiParams
    | SingleModeSmoothHomogeneousPhiParams
    | SingleBinPhiParams
    | LinearFullRidgePhiParams
    | TwoCellLinearFullRidgePhiParams
    | SingleModeLinearFullRidgePhiParams
    | PerturbedLinearFullRidgePhiParams
    | PerturbedTwoCellLinearFullRidgePhiParams
    | PerturbedLinearFullGaussianRidgePhiParams,
    Field(discriminator="phi_type"),
]

PHI_PARAMS_ADAPTER: TypeAdapter[PhiParams] = TypeAdapter(PhiParams)


class KernelParamsBase(BaseModel):
    """Common, validated parameters for a generated convolution kernel."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kernel_type: KernelType
    kernel_n: int
    dz: float
    subdiv: int


class OriginalKernelParams(KernelParamsBase):
    kernel_type: Literal[KernelType.ORIGINAL]
    closure: ClosureType
    pair_distribution: PDFType
    U: float
    sigma: float
    g0: float | None = None
    nn_d: float | None = None
    nn_sigma: float | None = None
    lambda_: float | None = None

    @model_validator(mode="after")
    def validate_distribution(self) -> "OriginalKernelParams":
        if (
            self.kernel_n < 3
            or self.kernel_n % 2 == 0
            or self.dz <= 0
            or self.subdiv <= 0
            or self.sigma <= 0
        ):
            raise ValueError(
                "kernel_n must be odd >= 3; dz, subdiv, and sigma must be positive."
            )
        if self.pair_distribution == PDFType.NEAREST_NEIGHBOR and None in (
            self.g0,
            self.nn_d,
            self.nn_sigma,
        ):
            raise ValueError(
                "nearest-neighbor distribution requires g0, nn_d, and nn_sigma."
            )
        if self.pair_distribution == PDFType.EXPONENTIAL and (
            self.lambda_ is None or self.U == 0
        ):
            raise ValueError("exponential distribution requires lambda_ and nonzero U.")
        return self


class HNCKernelParams(KernelParamsBase):
    kernel_type: Literal[KernelType.HNC]
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float

    @model_validator(mode="after")
    def validate_hnc(self) -> "HNCKernelParams":
        if (
            self.kernel_n < 3
            or self.kernel_n % 2 == 0
            or self.dz <= 0
            or self.subdiv <= 0
        ):
            raise ValueError(
                "kernel_n must be odd >= 3 and dz/subdiv must be positive."
            )
        if self.b == 0 or self.alpha <= 0 or self.beta <= 0 or self.gamma <= 0:
            raise ValueError(
                "b must be nonzero and alpha, beta, gamma must be positive."
            )
        return self


KernelParams = Annotated[
    OriginalKernelParams | HNCKernelParams, Field(discriminator="kernel_type")
]
KERNEL_PARAMS_ADAPTER: TypeAdapter[KernelParams] = TypeAdapter(KernelParams)


class GenerateParams(BaseModel):
    """Nested ``{"mode": "generate", "params": {...}}`` block (kernel / generic)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["generate"] = "generate"
    params: dict[str, Any] = Field(default_factory=dict)


class KernelGenerateParams(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["generate"] = "generate"
    params: KernelParams


class PhiGenerateParams(BaseModel):
    """Nested ``{"mode": "generate", "params": {...}}`` block for phi.

    Unlike :class:`GenerateParams`, ``params`` is validated against the
    :data:`PhiParams` discriminated union on ``phi_type``.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["generate"] = "generate"
    params: PhiParams


class BaseRun(BaseModel):
    """Fields common to every simulation run payload."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    run_id: str = ""
    variant: Variant
    N: int
    T: float
    DT: float
    storeTime: float
    gradient: Gradient
    phi: PhiGenerateParams
    store_fields: tuple[Literal["phi", "psi", "percoll", "face-flux", "face-velocity"], ...] = ("phi", "psi", "percoll")
    gradient_low: Annotated[float, Field(gt=0)] | None = None
    gradient_high: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def validate_gradient_densities(self) -> "BaseRun":
        if self.gradient_low is None and self.gradient_high is None:
            return self
        if self.gradient != Gradient.LINEAR:
            raise ValueError("Percoll density endpoints require the linear gradient.")
        low = self.gradient_low if self.gradient_low is not None else DEFAULT_GRADIENT_LOW
        high = self.gradient_high if self.gradient_high is not None else DEFAULT_GRADIENT_HIGH
        if low > high:
            raise ValueError("The upper-wall Percoll density must be at most the lower-wall density.")
        return self


class TaylorRun(BaseRun):
    """A run payload for the ``--use-taylor`` variant."""

    variant: Literal[Variant.TAYLOR] = Variant.TAYLOR
    NU: float
    MU: float
    ridge_displacement: bool = False

    @model_validator(mode="after")
    def validate_ridge_displacement(self) -> "TaylorRun":
        if self.ridge_displacement:
            params = self.phi.params
            if self.gradient != Gradient.LINEAR_FULL:
                raise ValueError("Ridge displacement requires a linear-full gradient.")
            if not isinstance(params, TwoCellLinearFullRidgePhiParams):
                raise ValueError("Ridge displacement requires a two-cell ridge.")
            if params.wing_z or params.wing_r:
                raise ValueError("Ridge displacement requires zero initial wings.")
        return self


class ConvRun(BaseRun):
    """A run payload for the ``--use-convolution`` variant."""

    variant: Literal[Variant.CONVOLUTION] = Variant.CONVOLUTION
    kernel: KernelGenerateParams


RunPayload = Annotated[TaylorRun | ConvRun, Field(discriminator="variant")]

run_payload_adapter: TypeAdapter[RunPayload] = TypeAdapter(RunPayload)
