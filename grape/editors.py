"""GRAPE and the baselines it is compared against, on SD3.

Every method takes a source image, a source prompt and a target prompt, and returns an edited image. They
differ in three choices, and the table below is the whole taxonomy:

                    query point(s)                       state carried        network calls / step
  GRAPE (ours)      z_t                                  z (displacement)     3
  Gradient-Aligned
    Field (ours)    z_t                                  z (displacement)     3
  FlowEdit          p_t for target, q_t for source       z (displacement)     4
  FlowAlign         p_t for target, q_t for source       z (displacement)     3
  DRFS              q_t for source, shifted p_t          z (SGD variable)     4
  DNAEdit           inverted trajectory + correction     z (generation)       2-4
  SDEdit            z_t                                  z (generation)       2
  DDIB              z_t, from an inverted latent         z (generation)       2

The query point is what separates the first group from FlowEdit. FlowEdit evaluates its source branch at
``q_t = (1-sigma) z_src + sigma eps`` and its target branch at ``p_t = z + (q_t - z_src)``, two different
points, so the difference it steps along carries a mismatch term and the null branches do not cancel -- hence
four calls. GRAPE and the Gradient-Aligned Field put both branches at one point ``z_t``, where the null
prediction cancels exactly, leaving three calls and a cleaner edit signal. GRAPE then replaces the fixed
Euler length with the adaptive one in ``step.py``; that is the only difference between the two.

Guidance conventions: ``cfg_scale`` is the target branch, ``src_cfg_scale`` the source branch (3.5 in every
SD3 experiment), and the null prompt is "".

The defaults below are the CLIP-T 26.5 matched anchors on PIE-Bench at NFE 50 / n_start 33, which is where all
reported SD3 numbers are read. They are not universal -- re-match them for another dataset or schedule.
Adapted from the FlowAlign codebase (https://github.com/FlowAlign/FlowAlign), MIT License,
Copyright (c) 2026 FlowAlign. See licenses/FlowAlign_LICENSE.
"""
from typing import Optional

import torch
from tqdm import tqdm

from .backbone import SD3Euler
from .step import adaptive_step_length

__EDITOR__ = {}


def register_editor(name: str):
    def wrapper(cls):
        if name in __EDITOR__:
            raise ValueError(f"Editor {name} already registered.")
        __EDITOR__[name] = cls
        return cls
    return wrapper


def get_editor(name: str, **kwargs):
    if name not in __EDITOR__:
        raise ValueError(f"Editor {name} does not exist. Available: {sorted(__EDITOR__)}")
    return __EDITOR__[name](**kwargs)


def available_editors():
    return sorted(__EDITOR__)


class _Editor(SD3Euler):
    """Shared setup: embed the three prompts, encode the source, build the schedule."""

    def _setup(self, src_img, src_prompt, tgt_prompt, null_prompt, NFE,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb = self.prepare_embed(src_prompt, src_prompt_emb)
        tgt_emb = self.prepare_embed(tgt_prompt, tgt_prompt_emb)
        null_emb = self.prepare_embed(null_prompt, null_prompt_emb)
        z_src = self.encode_source(src_img)
        timesteps, sigmas = self.sigma_schedule(NFE)
        return src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas


# =====================================================================================================
# One query point: both branches at z_t
# =====================================================================================================

@register_editor("grape")
class GRAPE(_Editor):
    """Ours. Both branches at z_t, and an adaptive step length.

    Per step: noise the current state to ``z_t = (1-sigma) z + sigma eps``, read the source-, target- and
    null-conditioned velocities there, form the CFG'd difference, and move along it by the length
    ``step.adaptive_step_length`` returns. Because the two branches share z_t, the null term cancels inside
    ``v_tgt - v_src`` and three network calls suffice.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 5.5, src_cfg_scale: float = 3.5,
               safety_max_scale: float = 3.0,
               batch_size: int = 1, src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = z_src.clone()

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="GRAPE")):
            if i < NFE - n_start:
                continue
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else torch.zeros_like(sigma)

            z_t = (1.0 - sigma) * z + sigma * torch.randn_like(z_src)

            v_src_raw = self.predict_vector(z_t, timestep, *src_emb)
            v_tgt_raw = self.predict_vector(z_t, timestep, *tgt_emb)
            v_null = self.predict_vector(z_t, timestep, *null_emb)
            v_src = v_null + src_cfg_scale * (v_src_raw - v_null)
            v_tgt = v_null + cfg_scale * (v_tgt_raw - v_null)

            # positive convention: z moves along u, and -(v_tgt - v_src) is the descending direction
            u = -(v_tgt - v_src)
            ell_eff = adaptive_step_length(
                z=z, z_src=z_src, u=u, x0_tgt=z_t - sigma * v_tgt,
                sigma=sigma, sigma_next=sigma_next, safety_max_scale=safety_max_scale)
            z = z + ell_eff * u

        return self.decode(z)


@register_editor("ga_field")
class GradientAlignedField(_Editor):
    """Gradient-Aligned Field: GRAPE without the adaptive step.

    The same three-call edit signal, stepped by the plain Euler length.

    This is the ablation that isolates the contribution of ``step.py``; everything else is identical.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 15.0, src_cfg_scale: float = 3.5,
               batch_size: int = 1, src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = z_src.clone()

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="Gradient-Aligned Field")):
            if i < NFE - n_start:
                continue
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else 0.0

            z_t = (1.0 - sigma) * z + sigma * torch.randn_like(z_src)

            v_src_raw = self.predict_vector(z_t, timestep, *src_emb)
            v_tgt_raw = self.predict_vector(z_t, timestep, *tgt_emb)
            v_null = self.predict_vector(z_t, timestep, *null_emb)
            v_src = v_null + src_cfg_scale * (v_src_raw - v_null)
            v_tgt = v_null + cfg_scale * (v_tgt_raw - v_null)

            z = z + (sigma_next - sigma) * (v_tgt - v_src)

        return self.decode(z)


# =====================================================================================================
# Two query points
# =====================================================================================================

@register_editor("flowedit")
class FlowEdit(_Editor):
    """FlowEdit.

    The source branch is read at ``q_t = (1-sigma) z_src + sigma eps`` and the target branch at
    ``p_t = z + (q_t - z_src)``. Two evaluation points means two null predictions, so this costs four calls
    per step where the one-point methods cost three.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 7.5, src_cfg_scale: float = 3.5,
               batch_size: int = 1, src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = z_src.clone()

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="FlowEdit")):
            if i < NFE - n_start:
                continue
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else 0.0

            noise = torch.randn_like(z_src)
            q = (1.0 - sigma) * z_src + sigma * noise
            p = z + (q - z_src)

            v_tgt_raw = self.predict_vector(p, timestep, *tgt_emb)
            v_null_p = self.predict_vector(p, timestep, *null_emb)
            v_tgt = v_null_p + cfg_scale * (v_tgt_raw - v_null_p)

            v_src_raw = self.predict_vector(q, timestep, *src_emb)
            v_null_q = self.predict_vector(q, timestep, *null_emb)
            v_src = v_null_q + src_cfg_scale * (v_src_raw - v_null_q)

            z = z + (sigma_next - sigma) * (v_tgt - v_src)

        return self.decode(z)


@register_editor("flowedit_adaptive_step")
class FlowEditAdaptive(_Editor):
    """Ablation: FlowEdit's velocity and query points, GRAPE's step length.

    Shows that the adaptive step alone does not carry the method -- applied on top of FlowEdit's asymmetric
    query points it trades structure for alignment rather than moving the Pareto front.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 7.5, src_cfg_scale: float = 3.5,
               safety_max_scale: float = 3.0,
               batch_size: int = 1, src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = z_src.clone()

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="FlowEdit + adaptive step")):
            if i < NFE - n_start:
                continue
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else torch.zeros_like(sigma)

            noise = torch.randn_like(z_src)
            q = (1.0 - sigma) * z_src + sigma * noise
            p = z + (q - z_src)

            v_tgt_raw = self.predict_vector(p, timestep, *tgt_emb)
            v_null_p = self.predict_vector(p, timestep, *null_emb)
            v_tgt = v_null_p + cfg_scale * (v_tgt_raw - v_null_p)

            v_src_raw = self.predict_vector(q, timestep, *src_emb)
            v_null_q = self.predict_vector(q, timestep, *null_emb)
            v_src = v_null_q + src_cfg_scale * (v_src_raw - v_null_q)

            u = v_src - v_tgt
            ell_eff = adaptive_step_length(
                z=z, z_src=z_src, u=u, x0_tgt=p - sigma * v_tgt,
                sigma=sigma, sigma_next=sigma_next, safety_max_scale=safety_max_scale)
            z = z + ell_eff * u

        return self.decode(z)


@register_editor("flowalign")
class FlowAlign(_Editor):
    """FlowAlign.

    FlowEdit's query points with an unguided source branch (three calls) plus an alignment term that pulls the
    two clean-space estimates together. Runs the whole schedule: ``n_start`` is accepted for a uniform
    interface but not used, as in the authors' release.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 10.0, align_weight: float = 0.01,
               batch_size: int = 1, src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        del n_start
        src_emb, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = z_src.clone()

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="FlowAlign")):
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else 0.0

            noise = torch.randn_like(z_src)
            q = (1.0 - sigma) * z_src + sigma * noise
            p = z + (q - z_src)

            v_tgt_raw = self.predict_vector(p, timestep, *tgt_emb)
            v_src_at_p = self.predict_vector(p, timestep, *src_emb)
            v_tgt = v_src_at_p + cfg_scale * (v_tgt_raw - v_src_at_p)
            v_src = self.predict_vector(q, timestep, *src_emb)

            # second term aligns the two clean-space estimates x0 = x_t - sigma * v
            z = (z + (sigma_next - sigma) * (v_tgt - v_src)
                 + align_weight * (q - sigma * v_src - p + sigma * v_tgt))

        return self.decode(z)


# =====================================================================================================
# Optimisation- and inversion-based
# =====================================================================================================

def _lr_hump_beta(k: int, N: int, alpha_max: float, a: float = 3.0, b: float = 6.0) -> float:
    """Beta-shaped schedule: zero at both ends, peaking at (a-1)/(a+b-2)."""
    x = (k - 1) / (N - 1)
    pdf = x ** (a - 1) * (1 - x) ** (b - 1)
    peak = ((a - 1) / (a + b - 2)) ** (a - 1) * ((b - 1) / (a + b - 2)) ** (b - 1)
    return alpha_max * pdf / peak


def _lr_hump_tail_beta(k: int, N: int, alpha_max: float, beta: float, a: float = 3.0, b: float = 6.0) -> float:
    """The same hump with a linear tail, so the schedule ends at ``beta`` rather than zero."""
    return _lr_hump_beta(k, N, alpha_max - beta, a, b) + beta * (k - 1) / (N - 1)


@register_editor("drfs")
class DRFS(_Editor):
    """Delta Rectified Flow Sampling.

    Rather than integrating an ODE this treats the edited latent as an SGD variable whose gradient is the
    velocity delta. The source branch is read on the noised source, the target branch on the edit latent
    noised with the *same* draw plus a progressive shift, which is what keeps the two comparable.
    """

    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 50, cfg_scale: float = 10.0, src_cfg_scale: float = 6.0,
               eta: float = 1.0, batch_size: int = 1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        with torch.no_grad():
            src_emb, tgt_emb, null_emb, z_src, timesteps, _ = self._setup(
                src_img, src_prompt, tgt_prompt, null_prompt, NFE,
                src_prompt_emb, tgt_prompt_emb, null_prompt_emb)

        ntt = self.scheduler.config.num_train_timesteps
        T = len(timesteps)
        x_src = z_src.float()
        z_edit = x_src.clone().requires_grad_(True)
        opt = torch.optim.SGD([z_edit], lr=0.02)

        def delta(zt_src, zt_tgt, t):
            timestep = t.expand(batch_size)
            with torch.no_grad():
                vs_raw = self.predict_vector(zt_src.to(self.dtype), timestep, *src_emb)
                vn_s = self.predict_vector(zt_src.to(self.dtype), timestep, *null_emb)
                vt_raw = self.predict_vector(zt_tgt.to(self.dtype), timestep, *tgt_emb)
                vn_t = self.predict_vector(zt_tgt.to(self.dtype), timestep, *null_emb)
            v_src = vn_s + src_cfg_scale * (vs_raw - vn_s)
            v_tgt = vn_t + cfg_scale * (vt_raw - vn_t)
            return (v_tgt - v_src).float()

        alpha_T = float((timesteps[T - 2] / ntt - timesteps[T - 1] / ntt) / 1.6)

        for i, t in enumerate(tqdm(timesteps, total=T, desc="DRFS")):
            if T - i > n_start:
                continue
            t_i = t / ntt
            noise = torch.randn_like(x_src)
            zt_src = (1 - t_i) * x_src + t_i * noise
            zt_tgt = (1 - t_i) * z_edit.data + t_i * noise + eta * (i / T) * t_i * (z_edit.data - x_src)

            opt.param_groups[0]["lr"] = 2.2 * _lr_hump_tail_beta(
                i + 1, T + 28, alpha_T / 1.6, alpha_T / 4, a=10, b=8)
            opt.zero_grad()
            z_edit.grad = delta(zt_src, zt_tgt, t) + (1 - eta * i / T) * (z_edit.data - x_src)
            opt.step()

        with torch.no_grad():
            return self.decode(z_edit.data.to(self.dtype))


@register_editor("dnaedit")
class DNAEdit(_Editor):
    """DNAEdit: direct noise alignment.

    Phase 1 walks data -> noise with the source velocity while correcting the terminal-noise estimate so the
    straight line matches the model flow, caching the per-step correction ``dx``. Phase 2 descends with the
    target velocity queried at ``z + dx``, blended with a FlowEdit-style clean estimate.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 7.5, src_cfg_scale: float = 1.0,
               mvg: float = 0.8, batch_size: int = 1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        src_emb, tgt_emb, null_emb, z_src, _, _ = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)

        ntt = self.scheduler.config.num_train_timesteps
        T_start = NFE - n_start
        timesteps = torch.cat([self.scheduler.timesteps,
                               torch.zeros(1, device=self.transformer.device,
                                           dtype=self.scheduler.timesteps.dtype)])
        inv_timesteps = torch.flip(timesteps, dims=[0])

        def cfg_v(zt, t, emb, w):
            timestep = t.expand(batch_size)
            v_c = self.predict_vector(zt.to(self.dtype), timestep, *emb)
            if w == 1.0:
                return v_c.float()
            v_n = self.predict_vector(zt.to(self.dtype), timestep, *null_emb)
            return (v_n + w * (v_c - v_n)).float()

        last, noise_est = z_src.float(), torch.randn_like(z_src.float())
        last_lst, v_lst, dx_lst = [], [], []
        for i, (t_curr, t_prev) in enumerate(tqdm(list(zip(inv_timesteps[:-1], inv_timesteps[1:])),
                                                  desc="DNAEdit inversion")):
            if len(inv_timesteps) - 1 - i == T_start:
                break
            t_ci, t_pi = t_curr / ntt, t_prev / ntt
            x_prev = last + (t_pi - t_ci) / (1.0 - t_ci) * (noise_est - last)
            v_src = cfg_v(x_prev, t_prev, src_emb, src_cfg_scale)
            delta_v = (x_prev - last) / (t_pi - t_ci) - v_src
            last = x_prev - delta_v * (t_pi - t_ci)
            dx_lst.append(delta_v * (t_pi - t_ci))
            noise_est = noise_est - delta_v * (1.0 - t_ci)
            last_lst.append(last)
            v_lst.append(v_src)

        last_lst, v_lst, dx_lst = last_lst[::-1], v_lst[::-1], dx_lst[::-1]

        z, x_ref = last_lst[0], z_src.float()
        for i, (t_curr, t_prev) in enumerate(tqdm(list(zip(timesteps[:-1], timesteps[1:])),
                                                  desc="DNAEdit generation")):
            if i < T_start:
                continue
            t_ci, t_pi = t_curr / ntt, t_prev / ntt
            v_tgt = cfg_v(z + dx_lst[i - T_start], t_curr, tgt_emb, cfg_scale)
            x_ref = x_ref + (t_pi - t_ci) * (v_tgt - v_lst[i - T_start])
            z = z + (mvg * v_tgt + (1.0 - mvg) * (z - x_ref) / t_ci) * (t_pi - t_ci)

        return self.decode(z.to(self.dtype))


@register_editor("sdedit")
class SDEdit(_Editor):
    """Noise the source to sigma[NFE - n_start] and regenerate from the target prompt. No source branch."""

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 2.5, batch_size: int = 1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        _, tgt_emb, null_emb, z_src, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)
        z = None

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="SDEdit")):
            if i < NFE - n_start:
                continue
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else 0.0
            if z is None:
                z = (1 - sigma) * z_src + sigma * torch.randn_like(z_src)

            v_c = self.predict_vector(z, timestep, *tgt_emb)
            v_n = self.predict_vector(z, timestep, *null_emb)
            z = z + (sigma_next - sigma) * (v_n + cfg_scale * (v_c - v_n))

        return self.decode(z)


@register_editor("ddib")
class DDIB(_Editor):
    """Invert the source to noise under its own prompt, then regenerate under the target prompt.

    The round trip is exact only if the ODE is; in practice the inversion error is what the reported
    round-trip numbers measure. ``n_start`` is unused: the inversion always goes all the way.
    """

    @torch.no_grad()
    def sample(self, src_img, src_prompt: str, tgt_prompt: str, null_prompt: str = "",
               NFE: int = 50, n_start: int = 33, cfg_scale: float = 12.5, batch_size: int = 1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):
        del n_start
        src_emb, tgt_emb, null_emb, _, timesteps, sigmas = self._setup(
            src_img, src_prompt, tgt_prompt, null_prompt, NFE,
            src_prompt_emb, tgt_prompt_emb, null_prompt_emb)

        z = self.inversion(src_img, src_prompt, null_prompt, NFE, cfg_scale=0.0,
                           prompt_emb=src_emb, null_emb=null_emb)

        for i, t in enumerate(tqdm(timesteps, total=NFE, desc="DDIB")):
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < NFE else 0.0
            v_c = self.predict_vector(z, timestep, *tgt_emb)
            v_n = self.predict_vector(z, timestep, *null_emb)
            z = z + (sigma_next - sigma) * (v_n + cfg_scale * (v_c - v_n))

        return self.decode(z)
