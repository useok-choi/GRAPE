"""Stable Diffusion 3 wrapped as a rectified-flow velocity field.

Every editor in this release is a loop over sigma that calls ``predict_vector`` a few times per step, so the
only things the backbone has to provide are: encode an image to a latent, encode a prompt, evaluate the
velocity at (z, t), and decode. Nothing here is specific to GRAPE.

Conventions used throughout, stated once:

* ``sigma`` runs from 1 (noise) to 0 (data) and is ``timestep / num_train_timesteps``. The schedule comes from
  the pipeline's own ``FlowMatchEulerDiscreteScheduler``, which is shifted, so sigma is not linear in the step
  index.
* A step is ``z <- z + (sigma_next - sigma) * v``; with ``ell = sigma - sigma_next > 0`` the same step reads
  ``z <- z - ell * v``.
* ``NFE`` is the length of the schedule and ``n_start`` how many of its steps are actually used for editing:
  indices ``i < NFE - n_start`` are skipped, so editing begins at ``sigma[NFE - n_start]``. NFE 50 with
  n_start 33 -- the setting all reported numbers use -- starts at sigma = 0.850, not at 1.
Adapted from the FlowAlign codebase (https://github.com/FlowAlign/FlowAlign), MIT License,
Copyright (c) 2026 FlowAlign. See licenses/FlowAlign_LICENSE.
"""
from typing import List, Optional, Tuple

import torch
from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline

DEFAULT_MODEL = "stabilityai/stable-diffusion-3-medium-diffusers"


class StableDiffusion3Base:
    def __init__(self, model_key: str = DEFAULT_MODEL, device="cuda", dtype=torch.float16):
        self.device = device
        self.dtype = dtype

        pipe = StableDiffusion3Pipeline.from_pretrained(model_key, torch_dtype=self.dtype)
        self.scheduler = pipe.scheduler
        self.tokenizer_1, self.tokenizer_2, self.tokenizer_3 = pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3
        self.text_enc_1, self.text_enc_2, self.text_enc_3 = (
            pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3)
        self.vae = pipe.vae
        self.transformer = pipe.transformer
        self.transformer.eval()
        self.transformer.requires_grad_(False)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        del pipe

    # -- placement -------------------------------------------------------------------------------------

    def to(self, device):
        for name in ("text_enc_1", "text_enc_2", "text_enc_3", "transformer", "vae"):
            getattr(self, name).to(device)
        self.device = device
        return self

    # -- text ------------------------------------------------------------------------------------------

    def encode_prompt(self, prompt: str):
        """SD3's three encoders: two CLIPs (sequence + pooled) and T5 (sequence only).

        Both CLIP sequences are concatenated on the feature axis, zero-padded up to T5's width and stacked
        with T5 on the token axis; the pooled CLIP vectors are concatenated for adaLN modulation. Prompts are
        truncated at 77 tokens, T5 included -- PIE-Bench prompts are far shorter than that.
        """
        def clip(tok, enc):
            ids = tok(prompt, padding="max_length", max_length=77, truncation=True,
                      return_tensors="pt").input_ids
            out = enc(ids.to(enc.device), output_hidden_states=True)
            return (out.hidden_states[-2].to(self.dtype), out[0].to(self.dtype))

        seq1, pool1 = clip(self.tokenizer_1, self.text_enc_1)
        seq2, pool2 = clip(self.tokenizer_2, self.text_enc_2)
        ids3 = self.tokenizer_3(prompt, padding="max_length", max_length=77, truncation=True,
                                add_special_tokens=True, return_tensors="pt").input_ids
        seq3 = self.text_enc_3(ids3.to(self.text_enc_3.device))[0].to(self.dtype)

        clip_seq = torch.cat([seq1, seq2], dim=-1)
        clip_seq = torch.nn.functional.pad(clip_seq, (0, seq3.shape[-1] - clip_seq.shape[-1]))
        return torch.cat([clip_seq, seq3], dim=-2), torch.cat([pool1, pool2], dim=-1)

    def prepare_embed(self, prompt: str, embs=None):
        """(sequence, pooled) on the transformer's device; pass ``embs`` to reuse a cached pair."""
        seq, pooled = self.encode_prompt(prompt) if embs is None else embs
        return seq.to(self.transformer.device), pooled.to(self.transformer.device)

    # -- latents ---------------------------------------------------------------------------------------

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Image in [-1, 1] -> latent, with SD3's shift and scale applied."""
        z = self.vae.encode(image).latent_dist.sample()
        return (z - self.vae.config.shift_factor) * self.vae.config.scaling_factor

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = (z / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        return self.vae.decode(z, return_dict=False)[0]

    def predict_vector(self, z, t, prompt_emb, pooled_emb):
        return self.transformer(hidden_states=z, timestep=t, pooled_projections=pooled_emb,
                                encoder_hidden_states=prompt_emb, return_dict=False)[0]

    # -- schedule --------------------------------------------------------------------------------------

    def sigma_schedule(self, NFE: int):
        """``(timesteps, sigmas)`` for an NFE-step schedule, both descending."""
        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        return timesteps, timesteps / self.scheduler.config.num_train_timesteps

    def encode_source(self, src_img: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encode(src_img.to(device=self.vae.device, dtype=self.dtype)).to(self.transformer.device)


class SD3Euler(StableDiffusion3Base):
    """Adds the plain Euler sampler and its inversion, which only DDIB needs."""

    def inversion(self, src_img, prompt: str, null_prompt: str, NFE: int, cfg_scale: float = 1.0,
                  prompt_emb=None, null_emb=None):
        """Data -> noise along the same ODE, by running the schedule backwards."""
        with torch.no_grad():
            seq, pooled = self.prepare_embed(prompt, prompt_emb)
            nseq, npooled = self.prepare_embed(null_prompt, null_emb)
            z = self.encode_source(src_img)

            self.scheduler.set_timesteps(NFE, device=self.transformer.device)
            timesteps = torch.cat([self.scheduler.timesteps,
                                   torch.zeros(1, device=self.transformer.device)])
            timesteps = reversed(timesteps)
            sigmas = timesteps / self.scheduler.config.num_train_timesteps

            for i, t in enumerate(tqdm(timesteps[:-1], total=NFE, desc="SD3 Euler inversion")):
                timestep = t.expand(z.shape[0]).to(self.transformer.device)
                v = self.predict_vector(z, timestep, seq, pooled)
                vn = self.predict_vector(z, timestep, nseq, npooled) if cfg_scale != 1.0 else 0.0
                z = z + (sigmas[i + 1] - sigmas[i]) * (vn + cfg_scale * (v - vn))
        return z
