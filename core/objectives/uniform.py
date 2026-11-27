"""Per-token legacy diffusion objective, isolated from training orchestration."""

import torch


class UniformDiffusionObjective(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, log_x_theta, xt, x0, alpha_t, dalpha_t, low_var=False):
        assert alpha_t.ndim == 2
        assert x0.ndim == 2
        assert xt.ndim == 2
        assert not torch.is_tensor(dalpha_t) or dalpha_t.ndim == 2
        if log_x_theta.dtype in (torch.float16, torch.bfloat16):
            log_x_theta = log_x_theta.float()
        x_reconst = log_x_theta.exp()
        x_bar_theta = (
            self.vocab_size * alpha_t[:, :, None] * x_reconst + 1 - alpha_t[:, :, None]
        )
        coeff = dalpha_t / (self.vocab_size * alpha_t)
        x_eq_xt = (x0 == xt).to(x_reconst.dtype)
        x_neq_xt = 1 - x_eq_xt
        xbar_xt = 1 - alpha_t + self.vocab_size * alpha_t * x_eq_xt
        xbar_theta_xt = torch.gather(x_bar_theta, -1, xt.unsqueeze(-1)).squeeze(-1)
        xbar_theta_x = torch.gather(x_bar_theta, -1, x0.unsqueeze(-1)).squeeze(-1)
        term1 = self.vocab_size * (1 / xbar_xt - 1 / xbar_theta_xt)
        one_minus_alpha = (1 - alpha_t).clamp_min(1e-30)
        const = (1 - alpha_t) / (self.vocab_size * alpha_t + 1 - alpha_t)
        safe_const = const.clamp_min(1e-30)
        term2_coefs = x_eq_xt * const + x_neq_xt
        # Use xlogy on const * log(const) so alpha_t == 1 yields 0 instead of 0 * -inf.
        term2_offset = (
            (self.vocab_size - 1) * torch.special.xlogy(const, safe_const) * x_eq_xt
            - torch.where(x_neq_xt > 0, safe_const.log() / safe_const, 0.0)
        )
        log_x_bar_theta = x_bar_theta.clamp_min(1e-30).log()
        log_xbar_theta_xt = xbar_theta_xt.clamp_min(1e-30).log()
        log_xbar_theta_x = xbar_theta_x.clamp_min(1e-30).log()
        term2_theta = -term2_coefs * (
            log_x_bar_theta.sum(-1) - self.vocab_size * log_xbar_theta_xt
        )
        term2_theta = (
            term2_theta
            - self.vocab_size
            * alpha_t
            / one_minus_alpha
            * (log_xbar_theta_x - log_xbar_theta_xt)
            * x_neq_xt
        )
        term2 = term2_theta + term2_offset
        diffusion_loss = coeff * (term1 - term2)
        assert diffusion_loss.ndim == 2
        return diffusion_loss
