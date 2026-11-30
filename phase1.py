#!/usr/bin/env python
"""
COD10K RGB-Thermal crossover experiments (idealised & perturbed simulators).

Configs
  rgb_only        RGB backbone only
  concat          two backbones, 1x1-conv concat fusion (early-fusion baseline)
  concat_drop     concat + blank-thermal dropout (thermal zeroed, p=0.25)
  concat_drop_d0  concat + crossover dropout (delta forced to 0, p=0.25)
  concat_d0_p10   concat + crossover dropout (p=0.10)
  concat_d0_p50   concat + crossover dropout (p=0.50)
  gate_oracle     concat + oracle gate using true delta
  gate_raw        concat + unsupervised thermal gate from raw-LWIR statistics
  gate_sup        gate_raw + gate supervised by delta-derived target
  gate_sup_drop   gate_sup + blank-thermal dropout (p=0.25)

Extra modes
  --sim hard      perturbed thermal simulator (jittered mask, texture, blur, shift)
  --backbone      resnet18 | resnet50
  --rule          evaluate threshold-rule heuristic & per-image oracle switch
  --diag_rgb      zero-thermal inference probing on trained fusion checkpoints
  --report        print mean +- sample std (ddof=1) and Welch t-test p-values
  --smoke         1-epoch sanity check (uses synthetic tensors if COD10K is absent)

Usage
  python -u phase1.py --configs rgb_only,concat,concat_drop_d0,concat_d0_p50,gate_sup,gate_oracle --seeds 0,1,2,3,4 --root /path/to/COD10K-v3
  python -u phase1.py --sim hard --configs rgb_only,concat,concat_drop_d0,concat_d0_p50,gate_sup,gate_oracle --seeds 0,1,2 --root /path/to/COD10K-v3
  python -u phase1.py --backbone resnet50 --configs rgb_only,concat,concat_drop_d0,gate_oracle --seeds 0,1,2 --root /path/to/COD10K-v3
  python -u phase1.py --diag_rgb --sim hard --seeds 0,1,2 --root /path/to/COD10K-v3
  python -u phase1.py --rule --seeds 0,1,2 --root /path/to/COD10K-v3
  python -u phase1.py --report --out_dir results/phase1_resnet18_orig
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image

from sgn import gauss_blur, planck_band, simulate_lwir, smooth_noise

ROOT = os.environ.get('COD10K_ROOT', './COD10K-v3')
CACHE = './phase1_cache'
SIZE = 352
DELTAS_TEST = [8, 4, 2, 1, 0]
DELTAS_TRAIN = [0, 0.5, 1, 2, 4, 8]
EVAL_SEED = 12345
LAMBDA_SUP, K_SIG, D0_SIG = 1.0, 4.0, 0.5
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = DEV == 'cuda'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

LAST_DELTA = {}
CONFIGS = {
    'rgb_only':       dict(fusion='none'),
    'concat':         dict(fusion='concat'),
    'concat_drop':    dict(fusion='concat', drop=0.25, mode='zero'),
    'concat_drop_d0': dict(fusion='concat', drop=0.25, mode='d0'),
    'concat_d0_p10':  dict(fusion='concat', drop=0.10, mode='d0'),
    'concat_d0_p50':  dict(fusion='concat', drop=0.50, mode='d0'),
    'gate_oracle':    dict(fusion='oracle'),
    'gate_raw':       dict(fusion='gate'),
    'gate_sup':       dict(fusion='gate', sup=True),
    'gate_sup_drop':  dict(fusion='gate', sup=True, drop=0.25, mode='zero'),
}


def seed_all(s):
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- COD10K data
def load_pairs(files):
    """Load and resize RGB images and binary object masks into uint8 tensors."""
    imgs = np.empty((len(files), SIZE, SIZE, 3), np.uint8)
    msks = np.empty((len(files), SIZE, SIZE), np.uint8)
    for i, p in enumerate(files):
        im = Image.open(p).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR)
        mp = p.replace('/Image/', '/GT_Object/').replace('.jpg', '.png')
        mk = Image.open(mp).convert('L').resize((SIZE, SIZE), Image.NEAREST)
        imgs[i] = np.asarray(im)
        msks[i] = (np.asarray(mk) > 127)
        if i % 500 == 0:
            print(f'  caching {i}/{len(files)}', flush=True)
    return (
        torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(),
        torch.from_numpy(msks).unsqueeze(1).contiguous(),
    )


def get_data(root=ROOT, cache_dir=CACHE):
    """Load cached COD10K camouflaged subset or build the tensor cache from disk."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, 'cod10k_cam.pt')
    if os.path.exists(path):
        d = torch.load(path, weights_only=False)
        print('loaded cache', {k: tuple(v[0].shape) for k, v in d.items()}, flush=True)
        return d
    files = sorted(glob.glob(f'{root}/**/Image/COD10K-CAM-*.jpg', recursive=True))
    tr = [f for f in files if '/train/' in f.lower()]
    te = [f for f in files if '/test/' in f.lower()]
    print(f'camouflaged images found: train={len(tr)} test={len(te)}', flush=True)
    if len(tr) != 3040 or len(te) != 2026:
        raise RuntimeError(f'Unexpected COD10K counts ({len(tr)}, {len(te)}) under {root}. Sample: {files[:1]}')
    d = {'train': load_pairs(tr), 'test': load_pairs(te)}
    torch.save(d, path)
    return d


def make_smoke_data(n_tr=64, n_te=32):
    """Generate synthetic tensors for a fast offline --smoke check."""
    g = torch.Generator().manual_seed(0)
    def _gen(n):
        rgb = torch.randint(0, 256, (n, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
        msk = torch.zeros((n, 1, SIZE, SIZE), dtype=torch.uint8)
        msk[:, :, SIZE // 4:3 * SIZE // 4, SIZE // 4:3 * SIZE // 4] = 1
        return rgb, msk
    return {'train': _gen(n_tr), 'test': _gen(n_te)}


# ----------------------------------------------------------------------------- Simulators (orig & hard)
@torch.no_grad()
def simulate_lwir_hard(rgb, mask, delta, T0=295.0, netd=0.05):
    """Perturbed thermal simulator: boundary jitter, internal heat texture, variable blur, 1-3 px shift."""
    B, _, H, W = rgb.shape
    lum = rgb.mean(1, keepdim=True)
    T = T0 + 2.0 * smooth_noise(B, H, W, 12, rgb.device) + 2.0 * (lum - 0.5)
    tex = torch.clamp(0.85 + 0.25 * smooth_noise(B, H, W, 16, rgb.device), 0.4, 1.3)

    T_out = torch.empty_like(T)
    for b in range(B):
        mb = mask[b:b + 1]
        r = int(torch.randint(-3, 4, (1,), device=rgb.device).item())
        if r > 0:
            mb = F.max_pool2d(mb, 2 * r + 1, stride=1, padding=r)
        elif r < 0:
            mb = 1.0 - F.max_pool2d(1.0 - mb, 2 * (-r) + 1, stride=1, padding=-r)
        tb = T[b:b + 1] + delta[b].to(rgb.device) * mb * tex[b:b + 1]
        sig = float(1.5 + 2.0 * torch.rand(1, device=rgb.device).item())
        tb = gauss_blur(tb, sigma=sig, k=11)
        dx = int(torch.randint(-3, 4, (1,), device=rgb.device).item())
        dy = int(torch.randint(-3, 4, (1,), device=rgb.device).item())
        if dx != 0 or dy != 0:
            pad = 3
            tp = F.pad(tb, (pad, pad, pad, pad), mode='replicate')
            tb = tp[:, :, pad - dy:pad - dy + H, pad - dx:pad - dx + W]
        T_out[b:b + 1] = tb

    T_out = T_out + netd * torch.randn(T_out.shape, device=T_out.device)
    lo = planck_band(torch.full((1, 1, 1, 1), 280.0, device=T_out.device))
    hi = planck_band(torch.full((1, 1, 1, 1), 320.0, device=T_out.device))
    g = ((planck_band(T_out) - lo) / (hi - lo)).clamp(0, 1).float()
    return torch.round(g * 255) / 255


def make_lwir(rgb, mask, delta, sim='orig'):
    """Synthesise an 8-bit normalised LWIR channel under the idealised ('orig') or perturbed ('hard') simulator."""
    LAST_DELTA['d'] = delta
    lw = simulate_lwir(rgb, mask, delta=delta) if sim == 'orig' else simulate_lwir_hard(rgb, mask, delta=delta)
    if lw.dim() == 3:
        lw = lw.unsqueeze(1)
    lw = lw.float()
    if lw.max() > 1.5:
        lw = lw / 255.
    return lw.clamp(0, 1)


def shadow(rgb, p=0.3):
    """Apply random dappled-shadow darkening to p fraction of RGB images."""
    B = rgb.size(0)
    eta = torch.randn(B, 1, 8, 8, device=rgb.device)
    m = 0.25 + 0.75 * torch.sigmoid(2 * F.interpolate(eta, size=rgb.shape[-2:], mode='bilinear', align_corners=False))
    sel = (torch.rand(B, 1, 1, 1, device=rgb.device) < p)
    return torch.where(sel, rgb * m, rgb)


def norm_rgb(x):
    """Normalise RGB tensor with ImageNet mean/std."""
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def norm_lw(lw):
    """Replicate single-channel LWIR to 3 channels and apply ImageNet normalisation."""
    return norm_rgb(lw.repeat(1, 3, 1, 1))


# ----------------------------------------------------------------------------- Descriptors & models
def _rp(x, p):
    return F.pad(x, (p, p, p, p), mode='replicate')


def descriptors(lw):
    """Compute 4 raw-LWIR log descriptors: local std (7x7), Sobel mean, high-pass (5x5), Sobel p99."""
    x = lw.float()
    k = torch.ones(1, 1, 7, 7, device=x.device) / 49.
    m = F.conv2d(_rp(x, 3), k)
    v = (F.conv2d(_rp(x * x, 3), k) - m * m).clamp_min(1e-10)
    lstd = v.sqrt().mean((1, 2, 3))
    sx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device).view(1, 1, 3, 3)
    sy = sx.transpose(2, 3)
    xp = _rp(x, 1)
    g = torch.sqrt(F.conv2d(xp, sx) ** 2 + F.conv2d(xp, sy) ** 2 + 1e-10)
    gmean = g.mean((1, 2, 3))
    gp99 = torch.quantile(g.flatten(1), 0.99, dim=1)
    hp = (x - F.avg_pool2d(_rp(x, 2), 5, 1)).abs().mean((1, 2, 3))
    return torch.log(torch.stack([lstd, gmean, hp, gp99], 1) + 1e-5)


def feats(bb, x):
    """Extract stages {3, 4, 5} (strides 8, 16, 32) from a ResNet backbone."""
    x = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
    x = bb.layer1(x)
    f3 = bb.layer2(x)
    f4 = bb.layer3(f3)
    f5 = bb.layer4(f4)
    return [f3, f4, f5]


def make_backbone(arch='resnet18'):
    """Construct a ResNet-18 or ResNet-50 backbone and return (model, stage_channels)."""
    nopre = bool(os.environ.get('PHASE1_NOPRETRAIN'))
    if arch == 'resnet18':
        bb = tvm.resnet18(weights=None if nopre else tvm.ResNet18_Weights.DEFAULT)
        chans = [128, 256, 512]
    elif arch == 'resnet50':
        bb = tvm.resnet50(weights=None if nopre else tvm.ResNet50_Weights.DEFAULT)
        chans = [512, 1024, 2048]
    else:
        raise ValueError(arch)
    bb.fc = nn.Identity()
    return bb, chans


class Net(nn.Module):
    """Two-stream ResNet RGB-T fusion network with optional scalar reliability gating."""

    def __init__(self, fusion, arch='resnet18'):
        super().__init__()
        self.fusion = fusion
        self.rgb, chans = make_backbone(arch)
        if fusion != 'none':
            self.ir, _ = make_backbone(arch)
            self.mix = nn.ModuleList([
                nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True))
                for c in chans
            ])
        if fusion == 'gate':
            self.register_buffer('mu', torch.zeros(4))
            self.register_buffer('sd', torch.ones(4))
            self.gate = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 3))
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)
        self.lat = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in chans])
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, rgb_n, lw_n=None, lw_raw=None):
        fr = feats(self.rgb, rgb_n)
        alpha = None
        if self.fusion != 'none':
            fi = feats(self.ir, lw_n)
            if self.fusion == 'oracle':
                alpha = torch.sigmoid(K_SIG * (LAST_DELTA['d'].float() - D0_SIG)).view(-1, 1).expand(-1, 3)
            if self.fusion == 'gate':
                with torch.autocast(DEV, enabled=False):
                    z = (descriptors(lw_raw) - self.mu) / self.sd
                    alpha = torch.sigmoid(self.gate(z))
            fr = [
                self.mix[i](torch.cat([
                    fr[i],
                    fi[i] * (1. if alpha is None else alpha[:, i].view(-1, 1, 1, 1).to(fi[i].dtype)),
                ], 1))
                for i in range(3)
            ]
        s = fr[0].shape[-2:]
        y = sum(F.interpolate(l(f), size=s, mode='bilinear', align_corners=False) for l, f in zip(self.lat, fr))
        y = self.out(self.head(y))
        return F.interpolate(y, size=rgb_n.shape[-2:], mode='bilinear', align_corners=False), alpha


def seg_loss(logit, m):
    """Binary cross-entropy plus soft-IoU loss."""
    bce = F.binary_cross_entropy_with_logits(logit, m)
    p = torch.sigmoid(logit)
    inter = (p * m).sum((1, 2, 3))
    union = (p + m - p * m).sum((1, 2, 3))
    return bce + (1 - (inter + 1) / (union + 1)).mean()


def iou_per_image(logit, m):
    """Compute per-image IoU at probability threshold 0.5."""
    pred = (torch.sigmoid(logit.float()) > 0.5).float()
    inter = (pred * m).sum((1, 2, 3))
    union = (pred + m - pred * m).sum((1, 2, 3))
    return (inter + 1e-6) / (union + 1e-6)


@torch.no_grad()
def calibrate_gate(net, tr_rgb, tr_msk, sim='orig', n=256):
    """Standardise raw-thermal descriptors over a subset of training images."""
    n = min(n, len(tr_rgb))
    idx = torch.randperm(len(tr_rgb), device=tr_rgb.device)[:n]
    zs = []
    DT = torch.tensor(DELTAS_TRAIN, device=tr_rgb.device)
    for i in range(0, n, 32):
        j = idx[i:i + 32]
        d = DT[torch.randint(0, len(DT), (len(j),), device=tr_rgb.device)]
        zs.append(descriptors(make_lwir(tr_rgb[j].float() / 255, tr_msk[j].float(), d, sim=sim)))
    z = torch.cat(zs)
    net.mu.copy_(z.mean(0))
    net.sd.copy_(z.std(0) + 1e-3)


# ----------------------------------------------------------------------------- COD10K train / eval / diag
def train_one(name, seed, data, args, out):
    """Train and evaluate a single configuration/seed on COD10K."""
    cfg = CONFIGS[name]
    seed_all(seed)
    net = Net(cfg['fusion'], arch=args.backbone).to(DEV)
    tr_rgb, tr_msk = data['train'][0].to(DEV), data['train'][1].to(DEV)
    if cfg['fusion'] == 'gate':
        calibrate_gate(net, tr_rgb, tr_msk, sim=args.sim)
    B, N = min(16, len(tr_rgb)), len(tr_rgb)
    ipe = max(1, N // B)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=args.epochs * ipe)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    DT = torch.tensor(DELTAS_TRAIN, device=DEV)
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(N, device=DEV)
        run = 0.
        for it in range(ipe):
            idx = perm[it * B:(it + 1) * B]
            rgb = tr_rgb[idx].float() / 255
            msk = tr_msk[idx].float()
            flip = (torch.rand(len(idx), device=DEV) < 0.5).view(-1, 1, 1, 1)
            rgb = torch.where(flip, rgb.flip(-1), rgb)
            msk = torch.where(flip, msk.flip(-1), msk)
            delta = DT[torch.randint(0, len(DT), (len(idx),), device=DEV)]
            drop = torch.rand(len(idx), device=DEV) < cfg.get('drop', 0.0)
            delta_eff = torch.where(drop, torch.zeros_like(delta), delta)
            with torch.no_grad():
                lw = make_lwir(rgb, msk, delta_eff if cfg.get('mode') == 'd0' else delta, sim=args.sim) if cfg['fusion'] != 'none' else None
                if lw is not None and cfg.get('mode') == 'zero':
                    lw = lw * (~drop).float().view(-1, 1, 1, 1)
                rgb = shadow(rgb)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                logit, alpha = net(norm_rgb(rgb), None if lw is None else norm_lw(lw), lw)
            loss = seg_loss(logit.float(), msk)
            if cfg.get('sup') and alpha is not None:
                tgt = torch.sigmoid(K_SIG * (delta_eff - D0_SIG)).view(-1, 1).expand_as(alpha)
                loss = loss + LAMBDA_SUP * F.mse_loss(alpha, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            step += 1
            if step % 50 == 0 or step == 1:
                el = time.time() - t0
                tot = args.epochs * ipe
                print(
                    f'[{args.backbone}|{args.sim}|{name} s{seed}] ep {ep+1}/{args.epochs} it {it+1}/{ipe} '
                    f'loss {run/(it+1):.4f} {1000*el/step:.0f}ms/it {el/60:.1f}m ETA {(tot-step)*el/step/60:.1f}m',
                    flush=True,
                )
    os.makedirs(f'{out}/ckpt', exist_ok=True)
    torch.save(net.state_dict(), f'{out}/ckpt/{name}_s{seed}.pt')
    res = evaluate(net, cfg, data['test'], sim=args.sim)
    if cfg['fusion'] == 'concat':
        res['rgb_only_zero_th'] = eval_zero_thermal(net, data['test'])
    res.update(cfg=name, seed=seed, backbone=args.backbone, sim=args.sim, train_min=round((time.time() - t0) / 60, 2))
    print(
        f'[{args.backbone}|{args.sim}|{name} s{seed}] DONE mIoU',
        {k: round(v, 1) for k, v in res['miou'].items()},
        'zero_th:',
        res.get('rgb_only_zero_th'),
        flush=True,
    )
    return res


@torch.no_grad()
def evaluate(net, cfg, te, sim='orig', bs=32):
    """Sweep test thermal contrasts DELTAS_TEST and return mIoU and mean gate activations."""
    net.eval()
    te_rgb, te_msk = te
    miou, alph = {}, {}
    for d in DELTAS_TEST:
        seed_all(EVAL_SEED)
        ious, als = [], []
        for i in range(0, len(te_rgb), bs):
            rgb = te_rgb[i:i + bs].to(DEV).float() / 255
            msk = te_msk[i:i + bs].to(DEV).float()
            lw = None if cfg['fusion'] == 'none' else make_lwir(rgb, msk, torch.full((len(rgb),), float(d), device=DEV), sim=sim)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                logit, alpha = net(norm_rgb(rgb), None if lw is None else norm_lw(lw), lw)
            ious.append(iou_per_image(logit, msk).cpu())
            if alpha is not None:
                als.append(alpha.float().cpu())
        miou[str(d)] = 100 * torch.cat(ious).mean().item()
        if als:
            alph[str(d)] = torch.cat(als).mean(0).tolist()
    return dict(miou=miou, alpha=alph or None)


@torch.no_grad()
def eval_zero_thermal(net, te, bs=32):
    """Evaluate a trained fusion checkpoint with an all-zero thermal tensor."""
    net.eval()
    te_rgb, te_msk = te
    ious = []
    for i in range(0, len(te_rgb), bs):
        rgb = te_rgb[i:i + bs].to(DEV).float() / 255
        msk = te_msk[i:i + bs].to(DEV).float()
        lw_z = torch.zeros(len(rgb), 1, rgb.shape[2], rgb.shape[3], device=DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            logit, _ = net(norm_rgb(rgb), norm_lw(lw_z), lw_z)
        ious.append(iou_per_image(logit, msk).cpu())
    return round(100 * torch.cat(ious).mean().item(), 2)


@torch.no_grad()
def run_diag_rgb(seeds, data, out, arch):
    """Run zero-thermal probing across saved fusion checkpoints."""
    for c in ['concat', 'concat_drop_d0', 'concat_d0_p50']:
        vals = []
        for s in seeds:
            ckpt = f'{out}/ckpt/{c}_s{s}.pt'
            if not os.path.exists(ckpt):
                continue
            net = Net(CONFIGS[c]['fusion'], arch=arch).to(DEV)
            net.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True))
            vals.append(eval_zero_thermal(net, data['test']))
        if vals:
            a = np.array(vals)
            sd = a.std(ddof=1) if len(a) > 1 else 0.0
            print(f'[diag zero-thermal | {c}] n={len(a)} mean={a.mean():.2f} +- {sd:.2f} (vals={vals})')


def _load_net(name, seed, out, arch):
    net = Net(CONFIGS[name]['fusion'], arch=arch).to(DEV)
    net.load_state_dict(torch.load(f'{out}/ckpt/{name}_s{seed}.pt', map_location=DEV, weights_only=True))
    net.eval()
    return net


@torch.no_grad()
def run_rule(seed, data, out, arch='resnet18', sim='orig'):
    """Evaluate the 99th-percentile gradient threshold heuristic and per-image oracle switch."""
    a, b = _load_net('rgb_only', seed, out, arch), _load_net('concat', seed, out, arch)
    tr_rgb, tr_msk = data['train'][0].to(DEV), data['train'][1].to(DEV)
    seed_all(seed)
    sub = torch.randperm(len(tr_rgb), device=DEV)[:min(400, len(tr_rgb))]
    desc_vals, labels = [], []
    for d in DELTAS_TRAIN:
        for i in range(0, len(sub), 50):
            j = sub[i:i + 50]
            lw = make_lwir(tr_rgb[j].float() / 255, tr_msk[j].float(), torch.full((len(j),), float(d), device=DEV), sim=sim)
            desc_vals.append(descriptors(lw)[:, 3].cpu())
            labels.append(torch.full((len(j),), float(d >= 1)))
    s = torch.cat(desc_vals).numpy()
    y = torch.cat(labels).numpy() > 0.5

    def bacc(t):
        p = s >= t
        return 0.5 * ((p & y).sum() / max(y.sum(), 1) + ((~p) & (~y)).sum() / max((~y).sum(), 1))

    tau = max(np.quantile(s, np.linspace(0.02, 0.98, 97)), key=bacc)
    print(f'[rule s{seed}] tau={tau:.3f} balanced-acc on train subset={bacc(tau):.3f}', flush=True)

    te_rgb, te_msk = data['test']
    R = {'rule': {}, 'oracle': {}}
    frac = {}
    for d in DELTAS_TEST:
        seed_all(EVAL_SEED)
        ir, io, fr = [], [], []
        for i in range(0, len(te_rgb), 32):
            rgb = te_rgb[i:i + 32].to(DEV).float() / 255
            msk = te_msk[i:i + 32].to(DEV).float()
            lw = make_lwir(rgb, msk, torch.full((len(rgb),), float(d), device=DEV), sim=sim)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                la, _ = a(norm_rgb(rgb))
                lb, _ = b(norm_rgb(rgb), norm_lw(lw), lw)
            use_thermal = descriptors(lw)[:, 3] >= tau
            lr = torch.where(use_thermal.view(-1, 1, 1, 1), lb.float(), la.float())
            lo = lb.float() if d >= 1 else la.float()
            ir.append(iou_per_image(lr, msk).cpu())
            io.append(iou_per_image(lo, msk).cpu())
            fr.append((~use_thermal).float().cpu())
        R['rule'][str(d)] = 100 * torch.cat(ir).mean().item()
        R['oracle'][str(d)] = 100 * torch.cat(io).mean().item()
        frac[str(d)] = torch.cat(fr).mean().item()
    print(f'[rule s{seed}] rule  ', {k: round(v, 1) for k, v in R['rule'].items()}, 'routed-to-RGB', {k: round(v, 2) for k, v in frac.items()})
    print(f'[rule s{seed}] oracle', {k: round(v, 1) for k, v in R['oracle'].items()}, flush=True)
    return [
        dict(cfg='rule', seed=seed, miou=R['rule'], alpha=None, tau=float(tau), routed_rgb=frac),
        dict(cfg='oracle', seed=seed, miou=R['oracle'], alpha=None),
    ]


# ----------------------------------------------------------------------------- Report (ddof=1 + Welch p)
def report(out):
    """Print summary table (mean +- sample std, ddof=1) and Welch t-test p-values."""
    from scipy import stats

    rows = [json.loads(l) for l in open(f'{out}/results.jsonl')]
    order = list(CONFIGS) + ['rule', 'oracle']
    cfgs = [c for c in order if any(r['cfg'] == c for r in rows)]
    print(f'=== {out} | mIoU % (mean +- sample std, ddof=1) | delta: {DELTAS_TEST} ===')
    M = {}
    for c in cfgs:
        rs = [r for r in rows if r['cfg'] == c]
        A = np.array([[r['miou'][str(d)] for d in DELTAS_TEST] for r in rs])
        M[c] = A
        sd = A.std(0, ddof=1) if len(A) > 1 else np.zeros(len(DELTAS_TEST))
        zt = [r['rgb_only_zero_th'] for r in rs if r.get('rgb_only_zero_th') is not None]
        zt_s = f'  ZeroTh={np.mean(zt):.1f}+-{np.std(zt, ddof=1) if len(zt) > 1 else 0:.1f}' if zt else ''
        print(f'{c:16s} n={len(A)} ' + '  '.join(f'{m:5.1f}+-{s:3.1f}' for m, s in zip(A.mean(0), sd)) + f'  | Avg={A.mean():.1f}{zt_s}')
    if 'concat' in M and len(M['concat']) > 1:
        print('\nWelch two-sided p-values at delta=0 vs concat:')
        for c in cfgs:
            if c != 'concat' and len(M[c]) > 1:
                _, p0 = stats.ttest_ind(M[c][:, -1], M['concat'][:, -1], equal_var=False)
                print(f'  {c:16s} vs concat (d=0): p={p0:.4g}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', default='rgb_only,concat,concat_drop_d0,concat_d0_p50,gate_oracle')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--backbone', default='resnet18', choices=['resnet18', 'resnet50'])
    ap.add_argument('--sim', default='orig', choices=['orig', 'hard'])
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--out_dir', default='')
    ap.add_argument('--cache_dir', default=CACHE)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--rule', action='store_true')
    ap.add_argument('--diag_rgb', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--cache_only', action='store_true')
    args = ap.parse_args()

    out = args.out_dir or (f'./results/phase1_{args.backbone}_{args.sim}' + ('_smoke' if args.smoke else ''))
    os.makedirs(out, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if args.report:
        report(out)
        sys.exit()

    if args.smoke:
        args.epochs = 1
        os.environ.setdefault('PHASE1_NOPRETRAIN', '1')
        try:
            d = get_data(root=args.root, cache_dir=args.cache_dir)
            data = {'train': (d['train'][0][:64], d['train'][1][:64]), 'test': (d['test'][0][:32], d['test'][1][:32])}
        except RuntimeError:
            print('COD10K not found on disk; running --smoke with synthetic tensors.', flush=True)
            data = make_smoke_data()
    else:
        data = get_data(root=args.root, cache_dir=args.cache_dir)

    if args.cache_only:
        sys.exit()

    seeds = [int(s) for s in args.seeds.split(',')]
    if args.diag_rgb:
        run_diag_rgb(seeds, data, out, args.backbone)
        sys.exit()

    res_path = f'{out}/results.jsonl'

    def done():
        return {(r['cfg'], r['seed']) for r in map(json.loads, open(res_path))} if os.path.exists(res_path) else set()

    if args.rule:
        for s in seeds:
            if ('rule', s) in done():
                continue
            with open(res_path, 'a+') as f:
                f.seek(0)
                txt = f.read()
                if txt and not txt.endswith('\n'):
                    f.write('\n')
                for r in run_rule(s, data, out, arch=args.backbone, sim=args.sim):
                    f.write(json.dumps(r) + '\n')
        sys.exit()

    for s in seeds:
        for c in args.configs.split(','):
            if (c, s) in done():
                print(f'skip {c} s{s}')
                continue
            r = train_one(c, s, data, args, out)
            with open(res_path, 'a+') as f:
                f.seek(0)
                txt = f.read()
                if txt and not txt.endswith('\n'):
                    f.write('\n')
                f.write(json.dumps(r) + '\n')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
