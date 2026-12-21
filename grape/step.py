"""The adaptive step length: the one piece of machinery GRAPE adds.

An inversion-free editor holds a displacement from the source, ``D = z - z_src``, and grows it by stepping
along an edit direction ``u``. With the ordinary Euler length ``ell = sigma_i - sigma_{i+1}`` that growth is
tied to the noise schedule, not to how far the edit still has to travel, and on a guidance-distilled backbone
it systematically falls short: the edit is still in transit when sigma reaches 0.

This module measures the shortfall and converts it into extra step length.

At noise level sigma the target branch gives a clean endpoint estimate ``x0_tgt = z_t - sigma * v_tgt``, and

    d      = x0_tgt - z_src                       the displacement the edit is aiming for
    anchor = z_src + (1 - sigma_next) * d         where a step that lands at sigma_next should be

``anchor`` is the schedule's own answer to "how much of d should be done by now", read at sigma_{i+1} because
that is the level the post-step state has actually reached. Comparing the ordinary update ``z_raw = z + ell*u``
against it, projected onto d so that only progress along the edit counts,

    gap        = <anchor - z_raw, d>
    ud         = <u, d>
    ell_eff    = min(ell + gap / ud, M * ell)

Three things make this safe rather than a free scale-up:

* ``gap > 0`` gates it. Over-progress never shortens the step, it is simply left alone.
* the projection onto d means a residual orthogonal to the edit contributes nothing.
* ``M`` caps the result: 3 for SD3 and Qwen, 6 for FLUX, whose distilled guidance leaves a larger shortfall.
"""
import torch


def adaptive_step_length(
    z: torch.Tensor,
    z_src: torch.Tensor,
    u: torch.Tensor,
    x0_tgt: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    safety_max_scale: float = 3.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Step length for the update ``z <- z + ell_eff * u``, shaped for broadcasting against ``z``.

    ``u`` is in the positive convention: it points the way z should move, so a plain Euler step is
    ``z + ell * u`` with ``ell = sigma - sigma_next``.
    """
    ell = sigma - sigma_next

    d = x0_tgt - z_src
    anchor = z_src + (1.0 - sigma_next) * d
    z_raw = z + ell * u

    res_f = (anchor - z_raw).float().flatten(1)
    d_f = d.float().flatten(1)
    u_f = u.float().flatten(1)

    gap = (res_f * d_f).sum(dim=1)
    ud = (u_f * d_f).sum(dim=1)

    valid = (gap > 0.0) & (ud > eps)
    delta_ell = torch.where(valid, gap / (ud + eps), torch.zeros_like(gap))

    ell_eff = ell.float().expand_as(delta_ell) + delta_ell
    ell_eff = torch.minimum(ell_eff, float(safety_max_scale) * ell.float().expand_as(ell_eff))

    while ell_eff.ndim < z.ndim:
        ell_eff = ell_eff.unsqueeze(-1)
    return ell_eff.to(z.dtype)
