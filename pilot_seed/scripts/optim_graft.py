"""Four-arm optimizer for the registered 2x2 grafting test (card 3b2053b1).

Matrix parameters (every 2D weight inside the transformer blocks) get one of four updates; everything else
(tied embedding / LM head, RMSNorm weights, q/k/v biases) gets the same AdamW in every arm.

Per matrix W (m x n) and step t, with gradient G:
  AdamW stats (arms A, C, D): m = b1 m + (1-b1) G ; v = b2 v + (1-b2) G^2 ; u_adam = (m / (1-b1^t)) / (sqrt(v / (1-b2^t)) + eps)
  Muon stats  (arms B, C, D): M = mu M + G (classical momentum, Moonlight variant as in Can Muon) ; N = G + mu M (Nesterov)
                              u_muon = 0.2 * sqrt(max(m, n)) * NS5(N)            (Moonlight eq. 4: update RMS ~ 0.2)
  arm A (adamw):   dW = -lr * u_adam
  arm B (muon):    dW = -lr * u_muon
  arm C (graft_c): dW = -lr * ||u_adam||_F * u_muon / ||u_muon||_F   (Muon direction, AdamW per-matrix norm)
  arm D (graft_d): dW = -lr * ||u_muon||_F * u_adam / ||u_adam||_F   (AdamW direction, Muon per-matrix norm)
No weight decay on matrices (Can Muon App. E: Adam wd 0, Muon wd 0). Both moment sets of C and D are accumulated
on the same batch; only the grafted update is applied.
"""
import math

import torch

ARMS = ("adamw", "muon", "graft_c", "graft_d")
NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def newton_schulz5(g: torch.Tensor) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization in bf16 (5 steps), as in Can Muon's muon_optim_helper (Keller Jordan's version)."""
    a, b, c = NS_COEFFS
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class GraftOptimizer(torch.optim.Optimizer):
    """Group 0: matrices with arm-specific update. Group 1: auxiliary params with plain AdamW (shared setting)."""

    def __init__(self, matrix_params, aux_params, arm, lr, aux_lr, betas, eps, momentum):
        assert arm in ARMS, arm
        self.arm = arm
        super().__init__(
            [
                {"params": list(matrix_params), "lr": lr, "kind": "matrix"},
                {"params": list(aux_params), "lr": aux_lr, "kind": "aux"},
            ],
            {"betas": betas, "eps": eps, "momentum": momentum},
        )
        self.last_stats = {}
        self.record_per_matrix = False

    def _adam_dir(self, p, g, group):
        st = self.state[p]
        if "exp_avg" not in st:
            st["step"] = 0
            st["exp_avg"] = torch.zeros_like(p)
            st["exp_avg_sq"] = torch.zeros_like(p)
        st["step"] += 1
        b1, b2 = group["betas"]
        st["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
        st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
        m_hat = st["exp_avg"] / (1 - b1 ** st["step"])
        v_hat = st["exp_avg_sq"] / (1 - b2 ** st["step"])
        return m_hat / (v_hat.sqrt() + group["eps"])

    def _muon_dir(self, p, g, group):
        st = self.state[p]
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros_like(p)
        mu = group["momentum"]
        buf = st["momentum_buffer"]
        buf.mul_(mu).add_(g)
        n = g.add(buf, alpha=mu)
        return 0.2 * math.sqrt(max(p.shape[0], p.shape[1])) * newton_schulz5(n)

    @torch.no_grad()
    def step(self):
        stats = {"matrix_update_sq": 0.0, "matrix_param_sq": 0.0, "graft_norm_relerr_max": 0.0, "graft_cos_min": 1.0}
        if self.record_per_matrix:
            stats["per_matrix"] = {}  # id(param) -> [||lr*u||_F, ||W||_F] before the update
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                if group["kind"] == "aux":
                    p.add_(self._adam_dir(p, g, group), alpha=-lr)
                    continue
                assert p.ndim == 2, (p.shape,)
                if self.arm == "adamw":
                    u = self._adam_dir(p, g, group)
                elif self.arm == "muon":
                    u = self._muon_dir(p, g, group)
                else:
                    ua = self._adam_dir(p, g, group)
                    um = self._muon_dir(p, g, group)
                    na, nm = ua.norm(), um.norm()
                    if self.arm == "graft_c":
                        u, target_norm, src_dir = um * (na / nm), na, um
                    else:
                        u, target_norm, src_dir = ua * (nm / na), nm, ua
                    relerr = (u.norm() - target_norm).abs() / target_norm
                    cos = (u * src_dir).sum() / (u.norm() * src_dir.norm())
                    stats["graft_norm_relerr_max"] = max(stats["graft_norm_relerr_max"], float(relerr))
                    stats["graft_cos_min"] = min(stats["graft_cos_min"], float(cos))
                stats["matrix_update_sq"] += float((lr * u).pow(2).sum())
                stats["matrix_param_sq"] += float(p.pow(2).sum())
                if self.record_per_matrix:
                    stats["per_matrix"][id(p)] = [float((lr * u).norm()), float(p.norm())]
                p.add_(u, alpha=-lr)
        self.last_stats = stats


def split_params(model):
    """2D weights inside decoder blocks -> matrix group; embeddings / lm_head / norms / biases -> aux group."""
    matrix, aux, names_m, names_a = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_block_matrix = p.ndim == 2 and ".layers." in name and "embed" not in name and "lm_head" not in name
        (matrix if is_block_matrix else aux).append(p)
        (names_m if is_block_matrix else names_a).append(name)
    return matrix, aux, names_m, names_a
