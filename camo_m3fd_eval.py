#!/usr/bin/env python
"""
Real RGB-Thermal validation on Camo-M3FD (512x640, 35 epochs, 5 seeds).

Implements:
  1. Empirical contrast stratification (Low / Mid / High terciles via 15 px background ring)
  2. Smooth-background dropout (12x16 bicubic down-up-sampled LWIR + sigma=0.01 sensor noise)
  3. Blank-thermal dropout (all-zero thermal tensor, p=0.25)
  4. Same-scene target-erased crossover proxy (3 px-dilated TELEA inpainting + local sensor grain)

Usage
  python -u camo_m3fd_eval.py --root /path/to/Camo-M3FD --seeds 0,1,2,3,4
  python -u camo_m3fd_eval.py --report --out_dir results/phase1_camo_erased
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from phase1 import AMP, DEV, Net, descriptors, iou_per_image, norm_lw, norm_rgb, seed_all

CAMO_ROOT = os.environ.get('CAMO_M3FD_ROOT', './Camo-M3FD')
OUT_DIR = './results/phase1_camo_erased'
H_IMG, W_IMG = 512, 640  # native 4:3 aspect ratio for 1024x768

CONFIGS = {
    'rgb_only':      dict(fusion='none'),
    'concat':        dict(fusion='concat'),
    'concat_drop':   dict(fusion='concat', drop=0.25, mode='zero'),
    'concat_sm_p25': dict(fusion='concat', drop=0.25, mode='smooth'),
    'concat_sm_p50': dict(fusion='concat', drop=0.50, mode='smooth'),
    'concat_bg_p25': dict(fusion='concat', drop=0.25, mode='shuffle'),
    'concat_bg_p50': dict(fusion='concat', drop=0.50, mode='shuffle'),
    'gate_raw':      dict(fusion='gate'),
}
DEFAULT_CONFIGS = 'rgb_only,concat,concat_drop,concat_sm_p25,concat_sm_p50,gate_raw'


def tiny_seg_loss(logit, m):
    """Class-balanced 0.5 * BCE(pos_weight=25) + Dice loss for small pedestrian masks."""
    pw = torch.tensor([25.0], device=logit.device)
    bce = F.binary_cross_entropy_with_logits(logit, m, pos_weight=pw)
    p = torch.sigmoid(logit)
    inter = (p * m).sum((1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1.0)
    return 0.5 * bce + dice.mean()


def load_split(root, split):
    """Load RGB, thermal, and binary mask tensors for a Camo-M3FD split."""
    base = os.path.join(root, split)
    im_map = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(f'{base}/Imgs/*'))}
    th_map = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(f'{base}/Thermal/*'))}
    gt_map = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(f'{base}/GT/*'))}
    keys = sorted(set(im_map) & set(th_map) & set(gt_map))
    if not keys:
        raise RuntimeError(f'No matched Imgs/Thermal/GT triplets found under {base}')
    n = len(keys)
    rgb = np.empty((n, H_IMG, W_IMG, 3), np.uint8)
    th = np.empty((n, H_IMG, W_IMG), np.uint8)
    msk = np.empty((n, H_IMG, W_IMG), np.uint8)
    for i, k in enumerate(keys):
        rgb[i] = np.asarray(Image.open(im_map[k]).convert('RGB').resize((W_IMG, H_IMG), Image.BILINEAR))
        th[i] = np.asarray(Image.open(th_map[k]).convert('L').resize((W_IMG, H_IMG), Image.BILINEAR))
        ma = np.asarray(Image.open(gt_map[k]).convert('L').resize((W_IMG, H_IMG), Image.NEAREST))
        msk[i] = (ma > 127) if ma.max() > 1 else (ma > 0)
    return (
        torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous(),
        torch.from_numpy(th).unsqueeze(1).contiguous(),
        torch.from_numpy(msk).unsqueeze(1).contiguous(),
    )


def erase_targets_telea(th_tensor, msk_tensor, seed=12345):
    """Build same-scene target-erased proxy via 3 px-dilated TELEA inpainting + local sensor grain."""
    import cv2

    rng = np.random.default_rng(seed)
    th_np = th_tensor.squeeze(1).cpu().numpy()
    msk_np = msk_tensor.squeeze(1).cpu().numpy()
    erased = np.empty_like(th_np)
    k_dil = np.ones((7, 7), np.uint8)
    k_ring = np.ones((31, 31), np.uint8)
    for i in range(len(th_np)):
        th_u8 = th_np[i]
        m_u8 = (msk_np[i] > 0).astype(np.uint8)
        dil = cv2.dilate(m_u8, k_dil, iterations=1)
        inp = cv2.inpaint(th_u8, dil, inpaintRadius=5, flags=cv2.INPAINT_TELEA).astype(np.float32)
        ring = (cv2.dilate(m_u8, k_ring, iterations=1) > 0) & (dil == 0)
        hp = th_u8.astype(np.float32) - cv2.GaussianBlur(th_u8.astype(np.float32), (5, 5), 1.0)
        sig = float(np.clip(np.std(hp[ring]) if ring.sum() > 20 else 1.5, 0.5, 4.0))
        noise = rng.normal(0.0, sig, size=inp.shape).astype(np.float32)
        out_f = np.where(dil > 0, np.clip(inp + noise, 0, 255), th_u8.astype(np.float32))
        erased[i] = np.round(out_f).astype(np.uint8)
    return torch.from_numpy(erased).unsqueeze(1).contiguous()


@torch.no_grad()
def eval_split(net, cfg, data_tuple, proxy='erased', bs=16):
    """Evaluate normal thermal (stratified into Low/Mid/High contrast terciles) and crossover proxy."""
    net.eval()
    te_r, te_t, te_m = data_tuple
    ious, cons, ious_xover, alphas = [], [], [], []
    n = len(te_r)
    if proxy == 'erased':
        proxy_t = erase_targets_telea(te_t, te_m)
    else:
        perm = torch.roll(torch.arange(n), shifts=max(1, n // 3))
        proxy_t = te_t[perm]

    for i in range(0, n, bs):
        rgb = te_r[i:i + bs].to(DEV).float() / 255
        lw = te_t[i:i + bs].to(DEV).float() / 255
        lwx = proxy_t[i:i + bs].to(DEV).float() / 255
        msk = te_m[i:i + bs].to(DEV).float()
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            logit, alpha = net(norm_rgb(rgb), None if cfg['fusion'] == 'none' else norm_lw(lw), lw)
            logit_x, _ = net(norm_rgb(rgb), None if cfg['fusion'] == 'none' else norm_lw(lwx), lwx)
        ious.append(iou_per_image(logit, msk).cpu())
        ious_xover.append(iou_per_image(logit_x, msk).cpu())
        if alpha is not None:
            alphas.append(alpha.float().cpu())
        dil = (F.max_pool2d(msk, 31, 1, 15) > 0.5) & (msk < 0.5)
        for b in range(len(rgb)):
            fg = msk[b] > 0.5
            rg = dil[b]
            c = abs(lw[b][fg].mean().item() - lw[b][rg].mean().item()) * 255.0 if (fg.any() and rg.any()) else 0.0
            cons.append(c)

    ious = 100 * torch.cat(ious).numpy()
    ious_xover = 100 * torch.cat(ious_xover).numpy()
    cons = np.array(cons)
    q33, q66 = np.quantile(cons, [0.33, 0.66])
    x_key = 'erased_xover' if proxy == 'erased' else 'crossover_realbg'
    out = {
        'overall': float(ious.mean()),
        'low_c': float(ious[cons <= q33].mean()),
        'mid_c': float(ious[(cons > q33) & (cons <= q66)].mean()),
        'high_c': float(ious[cons > q66].mean()),
        x_key: float(ious_xover.mean()),
        'q33_gl': float(q33),
        'q66_gl': float(q66),
    }
    if alphas:
        al = torch.cat(alphas).numpy()
        out['alpha_low_p3'] = float(al[cons <= q33, 0].mean())
        out['alpha_high_p3'] = float(al[cons > q66, 0].mean())
    return out


def apply_dropout(lw, cfg):
    """Apply blank-zero, smooth-background (12x16 bicubic + sigma=0.01), or cross-frame shuffle dropout."""
    p_drop = cfg.get('drop', 0.0)
    if p_drop <= 0:
        return lw
    drop = (torch.rand(len(lw), device=lw.device) < p_drop).view(-1, 1, 1, 1)
    mode = cfg.get('mode')
    if mode == 'zero':
        alt = torch.zeros_like(lw)
    elif mode == 'smooth':
        coarse = F.adaptive_avg_pool2d(lw, (12, 16))
        up = F.interpolate(coarse, size=lw.shape[-2:], mode='bicubic', align_corners=False)
        alt = (up + 0.01 * torch.randn_like(up)).clamp(0.0, 1.0)
    elif mode == 'shuffle':
        alt = torch.roll(lw, shifts=1, dims=0)
    else:
        raise ValueError(f'Unknown dropout mode: {mode}')
    return torch.where(drop, alt, lw)


def train_and_eval(name, seed, tr, te, vt, epochs=35, proxy='erased'):
    """Train one Camo-M3FD configuration/seed and evaluate on test and val+test."""
    cfg = CONFIGS[name]
    seed_all(seed)
    net = Net(cfg['fusion'], arch='resnet18').to(DEV)
    tr_r, tr_t, tr_m = [x.to(DEV) for x in tr]
    if cfg['fusion'] == 'gate':
        with torch.no_grad():
            z = descriptors(tr_t[:256].float() / 255)
            net.mu.copy_(z.mean(0))
            net.sd.copy_(z.std(0) + 1e-3)
    B, N = 8, len(tr_r)
    ipe = max(1, N // B)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * ipe)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, device=DEV)
        for it in range(ipe):
            idx = perm[it * B:(it + 1) * B]
            rgb = tr_r[idx].float() / 255
            lw = tr_t[idx].float() / 255
            msk = tr_m[idx].float()
            flip = (torch.rand(len(idx), device=DEV) < 0.5).view(-1, 1, 1, 1)
            rgb = torch.where(flip, rgb.flip(-1), rgb)
            lw = torch.where(flip, lw.flip(-1), lw)
            msk = torch.where(flip, msk.flip(-1), msk)
            lw = apply_dropout(lw, cfg)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                logit, _ = net(norm_rgb(rgb), None if cfg['fusion'] == 'none' else norm_lw(lw), lw)
            loss = tiny_seg_loss(logit.float(), msk)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

    res = dict(
        cfg=name,
        seed=seed,
        min=round((time.time() - t0) / 60, 2),
        test=eval_split(net, cfg, te, proxy=proxy),
        valtest=eval_split(net, cfg, vt, proxy=proxy),
    )
    x_key = 'erased_xover' if proxy == 'erased' else 'crossover_realbg'
    print(
        f'[Camo-M3FD | {name:14s} s{seed}] test={res["test"]["overall"]:.1f} '
        f'(low={res["test"]["low_c"]:.1f}, high={res["test"]["high_c"]:.1f}, {x_key}={res["test"][x_key]:.1f})',
        flush=True,
    )
    return res


def report(out_dir):
    """Print Camo-M3FD summary tables (mean +- sample std, ddof=1) and Welch p-values."""
    from scipy import stats

    rows = [json.loads(l) for l in open(f'{out_dir}/results.jsonl')]
    x_key = 'erased_xover' if 'erased_xover' in rows[0]['test'] else 'crossover_realbg'
    for split_key in ['test', 'valtest']:
        print(
            f'\n=== Camo-M3FD ({split_key}) | Contrast grey-level q33={rows[0][split_key]["q33_gl"]:.1f}, '
            f'q66={rows[0][split_key]["q66_gl"]:.1f} ==='
        )
        M = {}
        for c in [k for k in CONFIGS if any(r['cfg'] == k for r in rows)]:
            rs = [r[split_key] for r in rows if r['cfg'] == c]
            M[c] = rs
            parts = []
            for m in ['overall', 'low_c', 'mid_c', 'high_c', x_key]:
                v = np.array([x[m] for x in rs])
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                parts.append(f'{m}={v.mean():5.1f}+-{sd:3.1f}')
            print(f'{c:15s} n={len(rs)}  ' + '  '.join(parts))
        if 'concat' in M and len(M['concat']) > 1:
            c_x = [x[x_key] for x in M['concat']]
            c_l = [x['low_c'] for x in M['concat']]
            print(f'Welch two-sided p vs concat (low_c | {x_key}):')
            for c, rs in M.items():
                if c != 'concat' and len(rs) > 1:
                    _, pl = stats.ttest_ind([x['low_c'] for x in rs], c_l, equal_var=False)
                    _, px = stats.ttest_ind([x[x_key] for x in rs], c_x, equal_var=False)
                    print(f'  {c:15s}: p_low={pl:.4g}, p_xover={px:.4g}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=CAMO_ROOT)
    ap.add_argument('--out_dir', default=OUT_DIR)
    ap.add_argument('--configs', default=DEFAULT_CONFIGS)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--proxy', default='erased', choices=['erased', 'shuffle'])
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.report:
        report(args.out_dir)
        sys.exit()

    tr, va, te = load_split(args.root, 'train'), load_split(args.root, 'val'), load_split(args.root, 'test')
    vt = tuple(torch.cat([va[i], te[i]], dim=0) for i in range(3))
    print(f'Loaded Camo-M3FD: train={len(tr[0])}, val={len(va[0])}, test={len(te[0])}', flush=True)

    res_path = f'{args.out_dir}/results.jsonl'
    done = {(r['cfg'], r['seed']) for r in map(json.loads, open(res_path))} if os.path.exists(res_path) else set()
    for s in [int(x) for x in args.seeds.split(',')]:
        for c in args.configs.split(','):
            if (c, s) in done:
                continue
            r = train_and_eval(c, s, tr, te, vt, epochs=args.epochs, proxy=args.proxy)
            with open(res_path, 'a+') as f:
                f.seek(0)
                txt = f.read()
                if txt and not txt.endswith('\n'):
                    f.write('\n')
                f.write(json.dumps(r) + '\n')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
