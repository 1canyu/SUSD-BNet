"""SUSD-BNet: curvature-aware shared/specific sparse unrolling and boundary-gated fusion.

Implements the operations in SUSD_BNet_SCI_Experiments_Final.tex; all solver
operations are differentiable, with inverse-BFGS curvature updates detached.
No test labels enter the forward pass. Variable input H,W must be divisible by 16.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import nullcontext
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F


@dataclass
class ModelConfig:
    widths: tuple[int, ...] = (32, 64, 128, 256, 512)
    channels: int = 64
    ks: int = 32
    kr: int = 32
    stages: int = 2
    cg_steps: int = 2
    num_domains: int = 3
    embedding: int = 16
    domain_dropout: float = 0.5
    gate_rank: int = 8
    bfgs_steps: int = 2
    bfgs_alpha: float = 0.1
    gate_rho: float = 1.0
    # architectural / solver ablations
    use_ssum: bool = True
    use_lm: bool = True
    use_mnc: bool = True
    gate: str = 'bfgs'  # bfgs, gd, feedforward, none
    use_specific: bool = True
    use_shared: bool = True
    use_conditioning: bool = True
    adaptive_threshold: bool = True
    checkpoint_ssum: bool = True  # recompute unrolled stages during backward to reduce VRAM


def inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class ConvBNAct(nn.Sequential):
    def __init__(self, ci: int, co: int, kernel: int = 3):
        super().__init__(nn.Conv2d(ci, co, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(co), nn.SiLU(inplace=False))


class DoubleConv(nn.Sequential):
    def __init__(self, ci: int, co: int):
        super().__init__(ConvBNAct(ci, co), ConvBNAct(co, co))


class Align(nn.Module):
    def __init__(self, ci: int, c: int):
        super().__init__()
        self.proj = nn.Conv2d(ci, c, 1)
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x: Tensor) -> Tensor:
        p = self.proj(x)
        return p + self.pw(F.silu(self.bn(self.dw(p))))


class LearnedThreshold(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.conv1 = nn.Conv2d(k, k, 3, padding=1)
        self.conv2 = nn.Conv2d(k, k, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.constant_(self.conv2.bias, inv_softplus(0.05))

    def forward(self, x: Tensor) -> Tensor:
        return F.softplus(self.conv2(F.relu(self.conv1(x))))


def shrink(x: Tensor, tau: Tensor) -> Tensor:
    return x.sign() * F.relu(x.abs() - tau)


def batch_cg(apply_A, rhs: Tensor, iters: int) -> Tensor:
    """Unrolled independent CG solves; dot products reduced per image."""
    x = torch.zeros_like(rhs)
    r = rhs
    p = r
    rr = (r * r).flatten(1).sum(1).reshape(-1, 1, 1, 1)
    for _ in range(iters):
        Ap = apply_A(p)
        pap = (p * Ap).flatten(1).sum(1).reshape(-1, 1, 1, 1)
        a = rr / pap.clamp_min(1e-12)
        x = x + a * p
        r_new = r - a * Ap
        rr_new = (r_new * r_new).flatten(1).sum(1).reshape(-1, 1, 1, 1)
        beta = rr_new / rr.clamp_min(1e-12)
        p = r_new + beta * p
        r, rr = r_new, rr_new
    return x


class SSUM(nn.Module):
    """Shared across encoder resolutions AND unfolding iterations."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c, ks, kr = cfg.channels, cfg.ks, cfg.kr
        self.ds = nn.Parameter(torch.randn(c, ks, 3, 3) * 0.035)
        self.dr = nn.Parameter(torch.randn(c, kr, 3, 3) * 0.035)
        self.ur = nn.Parameter(torch.randn(c, kr, 3, 3) * 0.035)
        self.emb = nn.Embedding(cfg.num_domains, cfg.embedding)
        self.modulation = nn.Sequential(nn.Linear(cfg.embedding, 32), nn.SiLU(), nn.Linear(32, 2 * kr))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.hs = nn.Conv2d(c, ks, 3, padding=1)
        self.hr = nn.Conv2d(c, kr, 3, padding=1)
        self.ths = LearnedThreshold(ks)
        self.thr = LearnedThreshold(kr)
        self.scalar_ths = nn.Parameter(torch.tensor(inv_softplus(0.05)))
        self.scalar_thr = nn.Parameter(torch.tensor(inv_softplus(0.05)))
        self.init_ths = nn.Parameter(torch.tensor(inv_softplus(0.1)))
        self.init_thr = nn.Parameter(torch.tensor(inv_softplus(0.1)))
        self.mu = nn.Parameter(torch.tensor(inv_softplus(0.5)))
        self.gamma_s = nn.Parameter(torch.tensor(inv_softplus(0.5)))
        self.gamma_r = nn.Parameter(torch.tensor(inv_softplus(0.5)))
        self.eta = nn.Parameter(torch.tensor(0.0))
        self.ista_step = nn.Parameter(torch.tensor(inv_softplus(0.1)))

    def _token(self, domain_ids: Tensor) -> Tensor:
        mean = self.emb.weight.mean(dim=0).unsqueeze(0).expand(len(domain_ids), -1)
        if not self.cfg.use_conditioning:
            return mean
        if not self.training or self.cfg.domain_dropout >= 1.:
            return mean
        tok = self.emb(domain_ids)
        use_mean = torch.rand((len(domain_ids), 1), device=tok.device) < self.cfg.domain_dropout
        return torch.where(use_mean, mean, tok)

    def weights(self, domain_ids: Tensor, token: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b = len(domain_ids)
        ws = self.ds.unsqueeze(0).expand(b, -1, -1, -1, -1)
        if self.cfg.use_conditioning:
            gb = self.modulation(token if token is not None else self._token(domain_ids))
            gamma, beta = gb.chunk(2, dim=1)
            wr = ((1 + gamma[:, None, :, None, None]) * self.dr.unsqueeze(0)
                  + beta[:, None, :, None, None] * self.ur.unsqueeze(0))
        else:
            wr = self.dr.unsqueeze(0).expand(b, -1, -1, -1, -1)
        if not self.cfg.use_shared:
            ws = torch.zeros_like(ws)
        if not self.cfg.use_specific:
            wr = torch.zeros_like(wr)
        return ws, wr

    @staticmethod
    def dictionary(z: Tensor, w: Tensor) -> Tensor:
        b, k, h, width = z.shape
        _, c, _, r, _ = w.shape
        x = F.conv2d(z.reshape(1, b*k, h, width), w.reshape(b*c, k, r, r),
                     padding=r//2, groups=b)
        return x.reshape(b, c, h, width)

    @staticmethod
    def adjoint(f: Tensor, w: Tensor) -> Tensor:
        b, c, h, width = f.shape
        _, _, k, r, _ = w.shape
        x = F.conv_transpose2d(f.reshape(1, b*c, h, width),
                               w.reshape(b*c, k, r, r), padding=r//2, groups=b)
        return x.reshape(b, k, h, width)

    @staticmethod
    def diag_gram(f: Tensor, w: Tensor) -> Tensor:
        # Exact spatial diagonal for same-padded convolution (including edges).
        return SSUM.adjoint(torch.ones_like(f), w.square())

    def orth_loss(self, domain_ids: Tensor, token: Tensor | None = None) -> Tensor:
        if not (self.cfg.use_shared and self.cfg.use_specific):
            return self.ds.new_zeros(())
        ws, wr = self.weights(domain_ids, token)
        a = F.normalize(ws.permute(0, 2, 1, 3, 4).flatten(2), dim=-1)
        b = F.normalize(wr.permute(0, 2, 1, 3, 4).flatten(2), dim=-1)
        return torch.bmm(a, b.transpose(1, 2)).square().mean()

    def forward(self, f: Tensor, domain_ids: Tensor, token: Tensor | None = None) -> tuple[Tensor, Tensor]:
        # Numerical stability: solver and dictionary always operate in FP32.
        device_type = 'cuda' if f.is_cuda else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            f = f.float()
            ws, wr = self.weights(domain_ids, token)
            ws, wr = ws.float(), wr.float()
            w = torch.cat([ws, wr], dim=2)
            def d(z): return self.dictionary(z, w)
            def adj(x): return self.adjoint(x, w)
            z = torch.cat([shrink(self.hs(f), F.softplus(self.init_ths)),
                           shrink(self.hr(f), F.softplus(self.init_thr))], dim=1)
            if self.cfg.use_mnc:
                jac_s = self.diag_gram(f, ws).clamp_min(0) + F.softplus(self.gamma_s) + 1e-6
                jac_r = self.diag_gram(f, wr).clamp_min(0) + F.softplus(self.gamma_r) + 1e-6
            for _ in range(self.cfg.stages):
                if self.cfg.use_lm:
                    mu = F.softplus(self.mu) + 1e-6
                    grad = adj(d(z) - f)
                    dz = batch_cg(lambda v: adj(d(v)) + mu*v, -grad, self.cfg.cg_steps)
                    zh = z + dz
                elif self.cfg.use_mnc:
                    zh = z
                else:
                    zh = z - F.softplus(self.ista_step) * adj(d(z) - f)
                if self.cfg.use_mnc:
                    resid = f - d(zh)
                    gs = self.adjoint(resid, ws) / jac_s
                    gr = self.adjoint(resid, wr) / jac_r
                    zh = zh + torch.sigmoid(self.eta) * torch.cat([gs, gr], dim=1)
                zs, zr = zh.split([self.cfg.ks, self.cfg.kr], dim=1)
                ts = self.ths(zs) if self.cfg.adaptive_threshold else F.softplus(self.scalar_ths)
                tr = self.thr(zr) if self.cfg.adaptive_threshold else F.softplus(self.scalar_thr)
                z = torch.cat([shrink(zs, ts), shrink(zr, tr)], dim=1)
            # Strict no-branch ablations retain zero atoms; coefficient penalty only active branches.
            sparse = (z[:, :self.cfg.ks].abs().sum(dim=(1,2,3)) / (f.shape[-1]*f.shape[-2])
                      + z[:, self.cfg.ks:].abs().sum(dim=(1,2,3)) / (f.shape[-1]*f.shape[-2])).mean()
            return d(z), sparse


def sobel_kernel(axis: str) -> Tensor:
    if axis == 'x': a = [[-1,0,1], [-2,0,2], [-1,0,1]]
    else: a = [[-1,-2,-1], [0,0,0], [1,2,1]]
    return torch.tensor(a, dtype=torch.float32).view(1,1,3,3) / 8


class BCBGF(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c, m = cfg.channels, cfg.gate_rank
        self.cfg = cfg
        self.dx = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.dy = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        with torch.no_grad():
            self.dx.weight.copy_(sobel_kernel('x').expand(c, -1, -1, -1))
            self.dy.weight.copy_(sobel_kernel('y').expand(c, -1, -1, -1))
        self.dilated = nn.ModuleList([nn.Conv2d(c,c,3,padding=d,dilation=d,groups=c)
                                      for d in (1,2,3)])
        self.proj = nn.Sequential(nn.Conv2d(2*c,c,1,bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.region = nn.Conv2d(c,c,3,padding=1)
        self.basis = nn.Conv2d(2*c,m,3,padding=1)
        self.prior = nn.Sequential(nn.Linear(3*c,32),nn.SiLU(),nn.Linear(32,m))
        self.edge_head = nn.Conv2d(c,1,1)
        self.dw = nn.Conv2d(c,c,3,padding=1,groups=c,bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c,c,1)

    def _grad(self, basis: Tensor, w: Tensor, e: Tensor, w0: Tensor) -> Tensor:
        # basis [B,m,N], w [B,m], e [B,N].
        logits = torch.bmm(w.unsqueeze(1), basis).squeeze(1)
        g = torch.sigmoid(logits)
        u = (g-e)*g*(1-g)
        return torch.bmm(basis, u.unsqueeze(2)).squeeze(2) / basis.shape[-1] + self.cfg.gate_rho*(w-w0)

    def forward(self, fdec: Tensor, fenc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Edge feature extraction and region feature projection.
        e0 = torch.sqrt(self.dx(fenc).square() + self.dy(fenc).square() + 1e-6)
        edge = sum(layer(e0) for layer in self.dilated) / 3
        region = self.region(self.proj(torch.cat([fdec,fenc],dim=1)))
        if self.cfg.gate == 'none':
            # Standard skip (A1-A4), without auxiliary boundary branch.
            return fenc, None, None
        b, _, h, width = edge.shape
        basis = torch.tanh(self.basis(torch.cat([edge, region], dim=1))).flatten(2)
        desc = torch.cat([region.mean((2,3)), edge.mean((2,3)), (region-edge).abs().mean((2,3))], dim=1)
        w0 = torch.tanh(self.prior(desc))
        ehat = torch.sigmoid(self.edge_head(edge))
        # Low-dimensional optimization is kept in fp32 for stability.
        device_type = 'cuda' if fenc.is_cuda else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            basis, w0, target = basis.float(), w0.float(), ehat.float().flatten(1)
            w = w0
            if self.cfg.gate == 'feedforward':
                pass
            elif self.cfg.gate == 'gd':
                for _ in range(self.cfg.bfgs_steps):
                    w = w - self.cfg.bfgs_alpha*self._grad(basis,w,target,w0)
            elif self.cfg.gate == 'bfgs':
                m = w.shape[1]
                eye = torch.eye(m,device=w.device,dtype=w.dtype).unsqueeze(0).expand(b,-1,-1)
                invH = eye / (self.cfg.gate_rho + 1e-6)
                for j in range(self.cfg.bfgs_steps):
                    g = self._grad(basis,w,target,w0)
                    wn = w - self.cfg.bfgs_alpha*torch.bmm(invH,g.unsqueeze(2)).squeeze(2)
                    if j < self.cfg.bfgs_steps-1:
                        # Stop-gradient ONLY on curvature estimate, NOT on w (paper specification).
                        with torch.no_grad():
                            s = (wn-w).detach()
                            y = (self._grad(basis,wn,target,w0)-g).detach()
                            sy = (s*y).sum(1)
                            valid = sy > (1e-8 * s.norm(dim=1)*y.norm(dim=1) + 1e-12)
                            sy_safe = sy.clamp_min(1e-12).view(-1,1,1)
                            I = eye
                            rho = 1/sy_safe
                            v = I - rho*torch.bmm(s.unsqueeze(2),y.unsqueeze(1))
                            cand = torch.bmm(torch.bmm(v,invH),v.transpose(1,2)) + rho*torch.bmm(s.unsqueeze(2),s.unsqueeze(1))
                            invH = torch.where(valid[:,None,None], cand, invH)
                    w = wn
            else:
                raise ValueError(f'Unknown gate variant {self.cfg.gate}')
            gate = torch.sigmoid(torch.bmm(w.unsqueeze(1),basis).reshape(b,1,h,width))
        gate = gate.to(region.dtype)
        fused = region*(1-gate) + edge*gate
        return fused + self.pw(F.silu(self.bn(self.dw(fused)))), gate, ehat


class SUSD_BNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        assert len(self.cfg.widths) == 5, 'five encoder levels required'
        self.encoder = nn.ModuleList()
        ci = 3
        for co in self.cfg.widths:
            self.encoder.append(DoubleConv(ci,co)); ci=co
        c = self.cfg.channels
        self.align = nn.ModuleList([Align(co,c) for co in self.cfg.widths])
        self.ssum = SSUM(self.cfg) if self.cfg.use_ssum else None
        self.bottleneck = DoubleConv(c,c)
        self.gates = nn.ModuleList([BCBGF(self.cfg) if self.cfg.gate != 'none' else nn.Identity() for _ in range(4)])
        self.decoders = nn.ModuleList([nn.Sequential(nn.Conv2d(c*2,c,1),DoubleConv(c,c)) for _ in range(4)])
        self.head_ref = nn.Conv2d(c,c,3,padding=1,bias=False)
        self.head_bn = nn.BatchNorm2d(c)
        self.head = nn.Conv2d(c,1,1)

    def forward(self, x: Tensor, domain_ids: Tensor | None = None, *, auxiliary: bool = False,
                token: Tensor | None = None) -> dict[str, Tensor | list]:
        # `token` is an inference-only override used for PH2 zero-shot evaluation
        # (source-mean conditioning).  It adds no parameters and does not change
        # training behaviour.
        assert x.shape[-1] % 16 == 0 and x.shape[-2] % 16 == 0
        b = x.shape[0]
        if domain_ids is None: domain_ids = torch.zeros(b,device=x.device,dtype=torch.long)
        feats = []
        for i,block in enumerate(self.encoder):
            x = block(x if i==0 else F.max_pool2d(x,2))
            feats.append(x)
        skips, sparses = [], []
        # One conditioning decision per sample, reused at every encoder scale.
        if token is None:
            token = self.ssum._token(domain_ids) if self.ssum is not None else None
        for align,feat in zip(self.align,feats):
            a = align(feat)
            if self.ssum is not None:
                if self.cfg.checkpoint_ssum and self.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    a, s = checkpoint(self.ssum, a, domain_ids, token, use_reentrant=False)
                else:
                    a, s = self.ssum(a,domain_ids,token)
                sparses.append(s)
            skips.append(a)
        g = self.bottleneck(skips[-1])
        gates, edges = [], []
        for index, level in enumerate(range(3,-1,-1)):
            up = F.interpolate(g, size=skips[level].shape[-2:], mode='bilinear', align_corners=False)
            if self.cfg.gate == 'none':
                skip = skips[level]
            else:
                skip, m, ehat = self.gates[index](up,skips[level]); gates.append(m); edges.append(ehat)
            g = self.decoders[index](torch.cat([up,skip],dim=1))
        logits = self.head(F.silu(self.head_bn(self.head_ref(g))))
        result = {'logits':logits, 'sparse': torch.stack(sparses).mean() if sparses else logits.new_zeros(()),
                  'orth': self.ssum.orth_loss(domain_ids, token) if (self.ssum is not None and self.training and auxiliary) else logits.new_zeros(())}
        if auxiliary: result.update(gates=gates, edges=edges)
        return result
