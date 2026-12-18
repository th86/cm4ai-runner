"""Classifier-free guidance for ProtiCelli sampling.

ProtiCelli is trained with label_dropout_prob=0.2, which replaces the protein label with index 0 (the null
token). That is the standard recipe for classifier-free guidance, but the released sampler only offers fully
conditional or fully unconditional sampling. This module adds the guided combination

    x0 = x0_uncond + w * (x0_cond - x0_uncond)

which sharpens how strongly a sample follows its protein label. w = 1 reproduces the stock sampler.

`patch(model, w)` makes Model.predict use guided sampling; it replaces only the sampling call and reuses
ProtiCelli's own preconditioning helpers and scheduler.
"""
import torch
from proticelli import _sampling as _s
from proticelli.utils.edm_utils import edm_clean_image_to_model_input, edm_model_output_to_x_0_hat


def sample_edm_cfg(model, scheduler, batch_size=1, image_size=64, num_inference_steps=50,
                   protein_labels=None, cell_line_labels=None, generator=None, unconditional_sample=False,
                   s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0,
                   device=None, weight_dtype=None, reference_channels=None, guidance=1.0):
    """EDM sampling with classifier-free guidance; mirrors proticelli._sampling.sample_edm."""
    if guidance == 1.0 or unconditional_sample or protein_labels is None:
        return _s.sample_edm(model, scheduler, batch_size, image_size, num_inference_steps, protein_labels,
                             cell_line_labels, generator, unconditional_sample, s_churn, s_tmin, s_tmax,
                             s_noise, device, weight_dtype, reference_channels)
    latent_channels = 16  # as in proticelli._sampling.sample_edm
    latents = _s.random_noise((batch_size, latent_channels, image_size, image_size), generator=generator,
                              device=device, dtype=weight_dtype)
    scheduler.set_timesteps(num_inference_steps)
    latents = latents * scheduler.sigmas[0].to(device=device, dtype=weight_dtype)
    protein_labels = protein_labels.to(device)
    null_protein = torch.zeros_like(protein_labels)
    if cell_line_labels is not None:
        cell_line_labels = cell_line_labels.to(device)
    null_cell = torch.zeros_like(cell_line_labels) if cell_line_labels is not None else None
    if reference_channels is not None:
        reference_channels = reference_channels.to(device, dtype=weight_dtype)
        if reference_channels.shape[0] != batch_size:
            reference_channels = reference_channels.expand(batch_size, -1, -1, -1)
    with torch.no_grad():
        for i in range(num_inference_steps):
            sigma = scheduler.sigmas[i].to(device=device, dtype=weight_dtype)
            sigma_next = (scheduler.sigmas[i + 1].to(device=device, dtype=weight_dtype)
                          if i < len(scheduler.sigmas) - 1
                          else torch.tensor(0.0, device=device, dtype=weight_dtype))
            gamma = min(s_churn / (len(scheduler.sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigma <= s_tmax else 0.0
            sigma_hat = (sigma * (gamma + 1)).to(device=device, dtype=weight_dtype)
            if gamma > 0:
                latents = latents + _s.random_noise(latents.shape, generator=generator, device=latents.device,
                                                    dtype=latents.dtype) * s_noise * (sigma_hat**2 - sigma**2) ** 0.5
            sigma_view = sigma_hat.view(-1, 1, 1, 1).expand(batch_size, -1, -1, -1).to(device)
            model_input, timestep_input = edm_clean_image_to_model_input(latents, sigma_view)
            if timestep_input.dim() == 0:
                timestep_input = timestep_input.unsqueeze(0).repeat(batch_size)
            elif timestep_input.dim() > 1:
                timestep_input = timestep_input.flatten()
            if timestep_input.shape[0] != batch_size:
                timestep_input = timestep_input[0:1].repeat(batch_size)
            if reference_channels is not None:
                model_input = torch.cat([model_input, reference_channels], dim=1)
            model_input = model_input.to(weight_dtype)
            timestep_input = timestep_input.to(weight_dtype)
            # one forward pass over [conditional; unconditional]
            out = model(torch.cat([model_input, model_input]), torch.cat([timestep_input, timestep_input]),
                        protein_labels=torch.cat([protein_labels, null_protein]),
                        cell_line_labels=None if cell_line_labels is None else torch.cat([cell_line_labels, null_cell]),
                        encoder_hidden_states=None).sample
            cond, uncond = out[:batch_size], out[batch_size:]
            x0_cond = edm_model_output_to_x_0_hat(latents, sigma_view, cond)
            x0_uncond = edm_model_output_to_x_0_hat(latents, sigma_view, uncond)
            predicted_x_start = x0_uncond + guidance * (x0_cond - x0_uncond)
            latents = latents + (sigma_hat - sigma_next) * (predicted_x_start - latents) / sigma_view
    return latents


def patch(guidance: float):
    """Route ProtiCelli's sampling through the guided version (idempotent)."""
    if guidance == 1.0:
        return
    original = _s.sample_edm

    def guided(*args, **kwargs):
        kwargs.pop("guidance", None)
        return sample_edm_cfg(*args, **kwargs, guidance=guidance)

    if getattr(_s.sample_edm, "_cfg_patched", False):
        return
    guided._cfg_patched = True
    guided._original = original
    _s.sample_edm = guided  # model.py imports it at call time, so this takes effect
