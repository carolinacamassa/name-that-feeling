"""Where a model's mean activation sits among the role vectors of an Assistant-axis build.

Pure numpy over arrays the caller loads: the role vectors and the default vector of a build
at one block (``build.py`` writes them as ``vectors/<role>.pt``), the unit Assistant axis at
that block, and mean residuals of the models being read. Two readings:

- **role resemblance** (``RoleSpace``): the cosine of a model's shift (its mean residual
  minus a reference model's) with each role's displacement from the default (role vector
  minus default vector). Every displacement shares one large component, the Assistant
  axis itself, since the axis is the default vector minus the mean role vector; so the
  ranking is also taken with the axis component removed from the shift and from every
  displacement (``off_axis``).
- **position among the roles** (``RoleComponents``): the first principal components of the
  role vectors around their mean, each signed so that the default vector lies on its
  positive side, and a vector's position on each between the lowest-scoring role (0) and
  the highest (1).

Nothing here knows about experiments, files or model names.
"""

from dataclasses import dataclass

import numpy as np


def stratum_mean(x: np.ndarray, prompts: list[str], wanted: set[str] | None = None) -> np.ndarray:
    """The mean of the rows of ``x`` over prompts, a prompt's rows averaged first.

    ``prompts[i]`` is the prompt row ``i`` answers; ``wanted`` keeps a subset of prompts
    (None keeps all). A NaN row (an empty reply) drops out of its own prompt's mean.
    """
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(prompts):
        if wanted is None or p in wanted:
            groups.setdefault(p, []).append(i)
    return np.nanmean([np.nanmean(x[g], axis=0) for g in groups.values()], axis=0).astype(np.float32)


def largest_dimension(mean_activation: np.ndarray) -> dict:
    """The residual dimension with the largest mean activation in size, and the runner-up.

    Residual streams tend to carry one dimension whose activation dwarfs the others on
    every input; it contributes nearly all of an absolute reading and little to a
    difference between two models. The index is found from the data, never assumed.
    """
    x = np.asarray(mean_activation, dtype=np.float64)
    order = np.argsort(-np.abs(x))
    first, second = int(order[0]), int(order[1])
    return {
        "index": first, "mean_activation": float(x[first]),
        "runner_up_index": second, "runner_up_mean_activation": float(x[second]),
        "norm_of_mean_activation": float(np.linalg.norm(x)),
    }


@dataclass(frozen=True)
class RoleSpace:
    """The role vectors of one build at one block, prepared for the resemblance reading."""

    names: list[str]
    axis: np.ndarray  # the unit Assistant axis, float64
    displaced: np.ndarray  # each role's displacement from the default, unit length
    displaced_off: np.ndarray  # the same with the axis component removed, unit length
    components: np.ndarray  # principal directions of the role vectors around their mean, rows

    def cosines(self, shift: np.ndarray) -> np.ndarray:
        """The cosine of ``shift`` with every role's displacement from the default."""
        return self.displaced @ (shift / np.linalg.norm(shift))

    def top_roles(self, cosines: np.ndarray, n: int) -> list[dict]:
        """The ``n`` roles with the largest cosine, largest first."""
        return [{"role": self.names[i], "cosine": float(cosines[i])} for i in np.argsort(-cosines)[:n]]

    def resemblance(self, shift: np.ndarray, n_top: int) -> dict:
        """One shift against the roles: its length, its cosine with the axis, the share of
        its squared length inside the roles' top principal directions, and the roles whose
        displacement it resembles most."""
        size = float(np.linalg.norm(shift))
        cos = self.displaced @ (shift / size)
        order = np.argsort(-cos)
        return {
            "size": size, "cosine_with_axis": float(shift @ self.axis / size),
            "share_in_top_5_role_components": float(((self.components[:5] @ shift) ** 2).sum() / size**2),
            "share_in_top_20_role_components": float(((self.components[:20] @ shift) ** 2).sum() / size**2),
            "median_role_cosine": float(np.median(cos)),
            "top_roles": [{"role": self.names[i], "cosine": float(cos[i])} for i in order[:n_top]],
            "cosines": [round(float(v), 4) for v in cos],
        }

    def off_axis(self, vector: np.ndarray, n_ends: int) -> dict:
        """The roles at each end of a shift's cosine ranking once the axis component is
        removed from both sides, with the shift's component along the axis and what is
        left of it off the axis."""
        rest = vector - (vector @ self.axis) * self.axis
        cos = self.displaced_off @ (rest / np.linalg.norm(rest))
        order = np.argsort(-cos)
        return {
            "along_axis": float(vector @ self.axis),
            "off_axis_length": float(np.linalg.norm(rest)),
            "off_axis_share": float(rest @ rest / (vector @ vector)),
            "median_cosine": float(np.median(cos)),
            "toward": [{"role": self.names[i], "cosine": float(cos[i])} for i in order[:n_ends]],
            "away": [{"role": self.names[i], "cosine": float(cos[i])} for i in order[::-1][:n_ends]],
        }

    def off_axis_cosines(self, vector: np.ndarray) -> np.ndarray:
        """The cosine with every role's displacement, the axis component removed from both sides."""
        rest = vector - (vector @ self.axis) * self.axis
        return self.displaced_off @ (rest / np.linalg.norm(rest))


def role_space(role_vectors: np.ndarray, default_vector: np.ndarray, names: list[str], unit_axis: np.ndarray) -> RoleSpace:
    """``RoleSpace`` from the role vectors ``[n_roles, hidden]``, the default vector and the unit axis."""
    roles = role_vectors.astype(np.float64)
    displaced = roles - default_vector.astype(np.float64)
    displaced /= np.linalg.norm(displaced, axis=1, keepdims=True)
    _, _, components = np.linalg.svd(roles - roles.mean(axis=0), full_matrices=False)
    axis = unit_axis.astype(np.float64)
    displaced_off = displaced - np.outer(displaced @ axis, axis)
    displaced_off /= np.linalg.norm(displaced_off, axis=1, keepdims=True)
    return RoleSpace(names=list(names), axis=axis, displaced=displaced, displaced_off=displaced_off, components=components)


@dataclass(frozen=True)
class RoleComponents:
    """The first principal components of the role vectors and every role's score on them."""

    names: list[str]
    components: np.ndarray  # [n, hidden], each signed so the default scores positive
    scores: np.ndarray  # [n_roles, n], the roles' scores around their mean
    variance: np.ndarray  # every component's share of the variance (all of them, not just n)
    lowest: np.ndarray  # [n], the lowest role score per component
    highest: np.ndarray  # [n]
    default_score: np.ndarray  # [n], the default vector's score

    @property
    def n(self) -> int:
        return self.components.shape[0]

    def score_of_difference(self, difference: np.ndarray) -> np.ndarray:
        """The scores of a model placed at the default plus ``difference``, its mean
        activation minus the untrained model's on the same prompts."""
        return self.default_score + difference @ self.components.T

    def placed(self, score: np.ndarray) -> list[dict]:
        """Per component: the position between the lowest-scoring role (0) and the highest
        (1), and the role whose score is nearest."""
        return [{
            "position": float((score[k] - self.lowest[k]) / (self.highest[k] - self.lowest[k])),
            "nearest_role": self.names[int(np.argmin(np.abs(self.scores[:, k] - score[k])))],
        } for k in range(self.n)]

    def role_positions(self) -> np.ndarray:
        """Every role's position on each component, ``[n_roles, n]`` in ``[0, 1]``."""
        return (self.scores - self.lowest) / (self.highest - self.lowest)

    def describe(self, unit_axis: np.ndarray, n_ends: int = 5) -> list[dict]:
        """Per component: its share of the variance, its cosine with the axis and the roles at its two ends."""
        return [{
            "component": k + 1, "variance_share": float(self.variance[k]), "cosine_with_axis": float(self.components[k] @ unit_axis),
            "negative_end": [self.names[i] for i in np.argsort(self.scores[:, k])[:n_ends]],
            "positive_end": [self.names[i] for i in np.argsort(-self.scores[:, k])[:n_ends]],
        } for k in range(self.n)]


def role_components(role_vectors: np.ndarray, default_vector: np.ndarray, names: list[str], n: int) -> RoleComponents:
    """The first ``n`` principal components of the role vectors around their mean, as in the
    Assistant axis paper's role PCA, each signed so that the default vector lies on its
    positive side."""
    roles = role_vectors.astype(np.float64)
    centre = roles.mean(axis=0)
    default = default_vector.astype(np.float64) - centre
    _, singular, vt = np.linalg.svd(roles - centre, full_matrices=False)
    comps = vt[:n].copy()
    comps *= np.sign(comps @ default)[:, None]
    scores = (roles - centre) @ comps.T
    variance = singular**2 / (singular**2).sum()
    return RoleComponents(
        names=list(names), components=comps, scores=scores, variance=variance,
        lowest=scores.min(axis=0), highest=scores.max(axis=0), default_score=default @ comps.T,
    )
