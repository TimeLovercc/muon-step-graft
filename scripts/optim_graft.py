"""Optimizer arms for the registered 2x2 grafting test (card 3b2053b1) and its Stage 2 controls.

Matrix parameters (every 2D weight inside the transformer blocks) get one arm-specific update; everything else
(tied embedding / LM head, RMSNorm weights, q/k/v biases) gets the same AdamW in every arm.

Per matrix W (m x n) and step t, with gradient G:
  AdamW stats (arms A, C, D): m = b1 m + (1-b1) G ; v = b2 v + (1-b2) G^2 ; u_adam = (m / (1-b1^t)) / (sqrt(v / (1-b2^t)) + eps)
  Muon stats  (arms B, C, D): M = mu M + G (classical momentum, Moonlight variant as in Can Muon) ; N = G + mu M (Nesterov)
                              u_muon = 0.2 * sqrt(max(m, n)) * NS5(N)            (Moonlight eq. 4: update RMS ~ 0.2)
  arm A (adamw):   dW = -lr * u_adam
  arm B (muon):    dW = -lr * u_muon
  arm C (graft_c): dW = -lr * ||u_adam||_F * u_muon / ||u_muon||_F   (Muon direction, AdamW per-matrix norm)
  arm D (graft_d): dW = -lr * ||u_muon||_F * u_adam / ||u_adam||_F   (AdamW direction, Muon per-matrix norm)
  arm E (graft_e): dW = -lr * s_t * u_muon,  s_t = sqrt(sum_l ||u_adam,l||_F^2) / sqrt(sum_l ||u_muon,l||_F^2)
                   (Muon direction and Muon's allocation across matrices; ONE scalar per step so that the aggregate update norm
                   over all block matrices equals AdamW's. B -> E changes only the aggregate per-step magnitude over time;
                   E -> C changes only how that magnitude is allocated across matrices.)
  arm S (graft_s): steps 1..CALIB_STEPS exactly as arm C, while recording r_l,t = ||u_adam,l|| / ||u_muon,l|| on steps
                   CALIB_FROM..CALIB_STEPS; then m_l = mean_t r_l,t is frozen, the AdamW moments of matrices are freed, and
                   dW = -lr * m_l * u_muon for the rest of training (static per-matrix multipliers, no AdamW second moment).
Stage 2 arms (prereg/stage2_prereg.md; not in ARMS, which stays the Stage 1 set that the runner and smoke iterate over):
  arm S2 (graft_s2):     as graft_s with the calibration window after warmup: steps 1..S2_CALIB_STEPS (300) exactly as arm C, m_l =
                         mean of ||u_adam,l|| / ||u_muon,l|| over steps S2_CALIB_FROM..S2_CALIB_STEPS (201..300), then the AdamW
                         moments are freed and dW = -lr * m_l * u_muon (optimizer memory equals Muon's from step 301).
  arm W2 (muon_wnorm):   dW = -lr * ||W_l||_F * u_muon / ||u_muon||_F, ||W_l||_F taken before the update: every matrix moves by the
                         same relative step lr_t (stateless weight-norm rule, OrScale-type, arXiv:2605.07815; no AdamW state). lr is
                         in relative-step units and is the arm's only free scale.
  arm C' (graft_c_ema):  C with the Muon direction taken on Adam's momentum: u_muon' = 0.2 sqrt(max(m, n)) NS5(m_hat), m_hat = the
                         bias-corrected b1 = 0.9 EMA of AdamW (no Muon buffer); dW = -lr * ||u_adam|| * u_muon' / ||u_muon'||.
  arm D' (graft_d_nest): D with the AdamW direction taken on Muon's momentum: n_hat = (1 - mu) (G + mu M / (1 - mu^t)) (Muon's Nesterov
                         vector, buffer bias-corrected, in EMA units: the NAdam form), v_hat as AdamW (b2, bias-corrected), u_adam' =
                         n_hat / (sqrt(v_hat) + eps); dW = -lr * ||u_muon|| * u_adam' / ||u_adam'|| (no Adam first moment).
A zero or non-finite candidate norm is a hard failure (the direction is undefined), never a silent skip.
Matrix weight decay is the explicit argument matrix_wd, decoupled: W <- (1 - lr_t matrix_wd) W - lr_t u in every arm (the aux group never
decays). Stage 1 passes matrix_wd = 0 (Can Muon App. E: Adam wd 0, Muon wd 0), a multiplication by exactly 1.0, so its updates are
bit-identical to the code without the argument. Both moment sets of C, D, E, C', D' (and S, S2 while calibrating) are accumulated on
the same batch; only the grafted update is applied.
Reference per-matrix step (registered): ||lr_t * u_adam,l||_F, the bias-corrected AdamW update of matrix l at step t computed from
the arm's own gradient stream with the shared schedule lr_t; the relative step is that norm divided by ||W_l||_F before the update.
"""
import math

import torch

ARMS = ("adamw", "muon", "graft_c", "graft_d", "graft_e", "graft_s")
STAGE2_ARMS = ("graft_s2", "muon_wnorm", "graft_c_ema", "graft_d_nest")
ALL_ARMS = ARMS + STAGE2_ARMS
STATIC_ARMS = ("graft_s", "graft_s2")
MUON_DIRECTION_GRAFTS = ("graft_c", "graft_s", "graft_s2", "graft_c_ema")  # graft-type arms that apply a Muon direction
CALIB_STEPS = 100
CALIB_FROM = 51
S2_CALIB_STEPS = 300
S2_CALIB_FROM = 201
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


def calib_window(arm):
    """(first, last) calibration step of a static-multiplier arm, read at call time (precheck patches the module constants)."""
    return {"graft_s": (CALIB_FROM, CALIB_STEPS), "graft_s2": (S2_CALIB_FROM, S2_CALIB_STEPS)}[arm]


class GraftOptimizer(torch.optim.Optimizer):
    """Group 0: matrices with arm-specific update. Group 1: auxiliary params with plain AdamW (shared setting, frozen LR)."""

    def __init__(self, matrix_params, aux_params, arm, lr, aux_lr, betas, eps, momentum, matrix_wd):
        assert arm in ALL_ARMS, arm
        assert math.isfinite(matrix_wd) and matrix_wd >= 0, matrix_wd
        self.arm = arm
        super().__init__(
            [
                {"params": list(matrix_params), "lr": lr, "kind": "matrix", "weight_decay": matrix_wd},
                {"params": list(aux_params), "lr": aux_lr, "kind": "aux"},
            ],
            {"betas": betas, "eps": eps, "momentum": momentum},
        )
        self.last_stats = {}
        self.record_per_matrix = False
        self.t = 0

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

    def _muon_ema_dir(self, p, group):
        """Arm C': Muon's map on AdamW's bias-corrected first moment; call right after _adam_dir updated it."""
        st = self.state[p]
        m_hat = st["exp_avg"] / (1 - group["betas"][0] ** st["step"])
        return 0.2 * math.sqrt(max(p.shape[0], p.shape[1])) * newton_schulz5(m_hat)

    def _adam_nest_dir(self, p, g, group):
        """Arm D': AdamW's coordinatewise map on Muon's Nesterov vector (EMA units, buffer bias-corrected); call right after
        _muon_dir updated the momentum buffer."""
        st = self.state[p]
        if "nest_sq" not in st:
            st["nest_step"] = 0
            st["nest_sq"] = torch.zeros_like(p)
        st["nest_step"] += 1
        mu, b2 = group["momentum"], group["betas"][1]
        st["nest_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
        n_hat = (1 - mu) * (g + st["momentum_buffer"] * (mu / (1 - mu ** st["nest_step"])))
        v_hat = st["nest_sq"] / (1 - b2 ** st["nest_step"])
        return n_hat / (v_hat.sqrt() + group["eps"])

    def _candidate(self, p, g, group):
        """Graft-type arms: (update u, the norm it must have, the direction it must keep, logged reference norms or None)."""
        if self.arm == "muon_wnorm":
            um = self._muon_dir(p, g, group)
            nw, nm = self._norms(p, um)
            return um * (nw / nm), nw, um, None
        if self.arm == "graft_d_nest":
            um = self._muon_dir(p, g, group)
            ua = self._adam_nest_dir(p, g, group)
        elif self.arm == "graft_c_ema":
            ua = self._adam_dir(p, g, group)
            um = self._muon_ema_dir(p, group)
        else:
            ua = self._adam_dir(p, g, group)
            um = self._muon_dir(p, g, group)
        na, nm = self._norms(ua, um)
        if self.arm in MUON_DIRECTION_GRAFTS:
            return um * (na / nm), na, um, (na, nm)
        return ua * (nm / na), nm, ua, (na, nm)

    @staticmethod
    def _norms(ua, um):
        na, nm = float(ua.norm()), float(um.norm())
        assert math.isfinite(na) and math.isfinite(nm) and na > 0 and nm > 0, ("undefined graft direction", na, nm)
        return na, nm

    def _apply(self, p, u, lr, stats, ref=None):
        stats["matrix_update_sq"] += float((lr * u).pow(2).sum())
        stats["matrix_param_sq"] += float(p.pow(2).sum())
        if self.record_per_matrix:  # [||lr*u||, ||W||] before the update, plus [||lr*u_adam||, ||lr*u_muon||] in the graft arms
            stats["per_matrix"][id(p)] = [float((lr * u).norm()), float(p.norm())] + ([lr * ref[0], lr * ref[1]] if ref else [])
        p.mul_(1 - lr * self.param_groups[0]["weight_decay"])
        p.add_(u, alpha=-lr)

    @torch.no_grad()
    def step(self):
        stats = {"matrix_update_sq": 0.0, "matrix_param_sq": 0.0, "graft_norm_relerr_max": 0.0, "graft_cos_min": 1.0}
        if self.record_per_matrix:
            stats["per_matrix"] = {}  # id(param) -> see _apply
        self.t += 1
        mgroup, agroup = self.param_groups
        assert mgroup["kind"] == "matrix" and agroup["kind"] == "aux"
        for p in agroup["params"]:
            if p.grad is not None:
                p.add_(self._adam_dir(p, p.grad.float(), agroup), alpha=-agroup["lr"])
        lr = mgroup["lr"]
        params = [p for p in mgroup["params"] if p.grad is not None]
        for p in params:
            assert p.ndim == 2, (p.shape,)
        if self.arm == "graft_e":  # park u_muon in each matrix's dead fp32 grad buffer (bit-identical, cuts 3B peak VRAM)
            norms, sa, sm = [], 0.0, 0.0
            for p in params:
                assert p.grad.dtype == torch.float32, (p.shape, p.grad.dtype)
                g = p.grad.float()
                ua = self._adam_dir(p, g, mgroup)
                um = self._muon_dir(p, g, mgroup)
                na, nm = self._norms(ua, um)
                sa, sm = sa + na * na, sm + nm * nm
                p.grad.copy_(um)
                norms.append((na, nm))
            s = math.sqrt(sa / sm)
            applied_sq = 0.0
            for p, (na, nm) in zip(params, norms):
                u = p.grad.mul_(s)
                applied_sq += float(u.pow(2).sum())
                self._apply(p, u, lr, stats, (na, nm))
            stats["graft_norm_relerr_max"] = abs(math.sqrt(applied_sq) - math.sqrt(sa)) / math.sqrt(sa)
            stats["graft_global_scale"] = s
            self.last_stats = stats
            return
        static = self.arm in STATIC_ARMS
        if static:
            calib_from, calib_steps = calib_window(self.arm)
        for p in params:
            g = p.grad.float()
            if self.arm == "adamw":
                self._apply(p, self._adam_dir(p, g, mgroup), lr, stats)
                continue
            if self.arm == "muon":
                self._apply(p, self._muon_dir(p, g, mgroup), lr, stats)
                continue
            st = self.state[p]
            if static and self.t > calib_steps:
                um = self._muon_dir(p, g, mgroup)
                self._apply(p, um * st["mult"], lr, stats)
                continue
            u, target_norm, src_dir, ref = self._candidate(p, g, mgroup)
            relerr = abs(float(u.norm()) - target_norm) / target_norm
            cos = float((u * src_dir).sum() / (u.norm() * src_dir.norm()))
            assert math.isfinite(relerr) and math.isfinite(cos), (relerr, cos)
            stats["graft_norm_relerr_max"] = max(stats["graft_norm_relerr_max"], relerr)
            stats["graft_cos_min"] = min(stats["graft_cos_min"], cos)
            self._apply(p, u, lr, stats, ref)
            if static and self.t == calib_from:
                st["ratio_sum"] = ref[0] / ref[1]
            elif static and self.t > calib_from:
                st["ratio_sum"] += ref[0] / ref[1]
                if self.t == calib_steps:
                    st["mult"] = st.pop("ratio_sum") / (calib_steps - calib_from + 1)
                    for k in ("exp_avg", "exp_avg_sq", "step"):
                        del st[k]
        if static and self.t == calib_steps:
            stats["static_mult"] = [self.state[p]["mult"] for p in params]
        assert math.isfinite(stats["matrix_update_sq"]), stats["matrix_update_sq"]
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
