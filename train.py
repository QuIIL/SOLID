"""Train and evaluate SOLID (ABMIL + SOLID objective) on pre-extracted patch features.

Examples
  python train.py --dataset panda --feat_dir /data/PANDA/20x_256px_0px_overlap/features_gigapath
  python train.py --dataset bracs --feat_dir /data/BRACS/20x_256px_0px_overlap/features_gigapath
  python train.py --dataset rcc --feat_dir dhmc=/data/DHMC-RCC/20x_512px_0px_overlap/features_conch_v15 \
                                --feat_dir tcga=/data/TCGA-RCC/20x_512px_0px_overlap/features_conch_v15

Outputs in <out_dir>/<dataset>/<name>/ (finished folds are skipped when re-running with the same arguments):
  config.json     arguments of the run
  fold<k>.json    test and validation metrics, training time
  fold<k>.npz     slide ids, patient ids, labels, class probabilities, slide embeddings, anchors
  fold<k>.pt      weights (with --save_ckpt)
  summary.json    test metrics: mean and sample standard deviation over the folds
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from solid.anchors import TextAnchors
from solid.data import feature_path, full_bag_loader, packed_train_bags, parse_feat_dirs
from solid.losses import SOLIDLoss
from solid.metrics import compute_metrics
from solid.model import EMB, SOLIDModel
from solid.prompts import CLASSES, get_prompts

ROOT = os.path.dirname(os.path.abspath(__file__))
IGNORED_ARGS = {'folds', 'workers', 'out_dir', 'cache_dir', 'save_ckpt'}   # do not change the results
LR = {'panda': 3e-5}          # learning rate of Section 3.5; 1e-3 for the other datasets


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(CLASSES))
    ap.add_argument('--feat_dir', action='append', required=True,
                    help='directory of <slide_id>.h5 files; repeat as <source>=<dir> for multi-cohort splits (rcc)')
    ap.add_argument('--split', default=None, help='split CSV (default: splits/<dataset>.csv)')
    ap.add_argument('--name', default='solid')
    ap.add_argument('--out_dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--cache_dir', default=os.path.join(ROOT, 'cache'))
    ap.add_argument('--folds', default=None, help='comma list; default all folds of the split file')
    # anchors
    ap.add_argument('--text_encoder', default='roberta', choices=['roberta', 'conch'])
    ap.add_argument('--prompt', default='rank', choices=['rank', 'simple'], help='rank prompts (Table 1) or class names')
    # SOLID
    ap.add_argument('--tau', type=float, default=0.07, help='temperature of SOA and OLC')
    ap.add_argument('--margin', type=float, default=1.0, help='separation margin m of the anchor dispersion loss')
    ap.add_argument('--w_soa', type=float, default=1.0)
    ap.add_argument('--w_olc', type=float, default=1.0)
    ap.add_argument('--w_rod', type=float, default=1.0)
    # optimisation
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--bs', type=int, default=24)
    ap.add_argument('--lr', type=float, default=None, help='default: 3e-5 for PANDA, 1e-3 for BRACS, NSCLC and RCC')
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--k', type=int, default=768, help='patches per training bag')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    ap.add_argument('--allow_missing', action='store_true',
                    help='skip slides without a feature file instead of stopping (the evaluated cohort then differs from the paper)')
    a = ap.parse_args(argv)
    if a.lr is None:
        a.lr = LR.get(a.dataset, 1e-3)
    return a


def balanced_batches(labels, bs, rng):
    """Mini-batches that contain at least two samples of every label (Section 3.5): each batch first draws two slides
    of every class and is then filled up to `bs` with other slides drawn uniformly from the training set."""
    n = len(labels)
    by_class = [np.where(labels == c)[0] for c in np.unique(labels)]
    if 2 * len(by_class) > bs:
        raise SystemExit(f'--bs {bs} cannot hold two slides of each of the {len(by_class)} classes')
    batches = []
    for _ in range(max(n // bs, 1)):
        b = np.concatenate([rng.choice(idx, 2, replace=len(idx) < 2) for idx in by_class])
        rest = np.setdiff1d(np.arange(n), b)
        batches.append(np.concatenate([b, rng.choice(rest, min(bs - len(b), len(rest)), replace=False)]))
    return batches


def ce_weight(epoch, epochs):
    """Dynamic weighting (Section 3.3): lambda_CE = e / E for epochs e = 1, ..., E (`epoch` counts from 0), rising
    linearly to 1 in the last epoch; lambda_SOLID = 1 - lambda_CE."""
    return (epoch + 1) / epochs


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class Runner:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device('cuda')
        self.C = len(CLASSES[a.dataset])
        split = pd.read_csv(a.split or os.path.join(ROOT, 'splits', f'{a.dataset}.csv'))
        feat_dirs = parse_feat_dirs(a.feat_dir)
        split['path'] = [feature_path(feat_dirs, s, src) for s, src in zip(split.slide_id, split.source)]
        found = split.path.map(lambda p: p is not None and os.path.exists(p))
        if not found.all():
            missing = list(split.slide_id[~found][:5])
            msg = f'{int((~found).sum())} of {len(split)} slides have no feature file (e.g. {missing})'
            if not a.allow_missing:
                raise SystemExit(f'[data] {msg}. Check --feat_dir, or pass --allow_missing to skip them.')
            print(f'[data] {msg}; they are skipped')
        self.split = split[found].reset_index(drop=True)
        if self.split.empty:
            raise SystemExit(f'No feature files found under {feat_dirs}')
        self.bags = packed_train_bags(list(self.split.path), a.k, a.cache_dir, a.workers)
        self.dim = self.bags.shape[2]
        self.amp = not a.no_amp
        self.out = os.path.join(a.out_dir, a.dataset, a.name)
        os.makedirs(self.out, exist_ok=True)
        cfg = os.path.join(self.out, 'config.json')
        run_args = {k: v for k, v in vars(a).items() if k not in IGNORED_ARGS}
        if os.path.exists(cfg):
            old = {k: v for k, v in json.load(open(cfg)).items() if k not in IGNORED_ARGS}
            if old != run_args:
                diff = sorted(k for k in set(old) | set(run_args) if old.get(k) != run_args.get(k))
                raise SystemExit(f'{self.out} holds a run with other arguments ({", ".join(diff)}); use another --name')
        json.dump(vars(a), open(cfg, 'w'), indent=1)

    def build(self):
        a = self.a
        self.model = SOLIDModel(self.dim, self.C).to(self.dev)
        self.anchors = TextAnchors(get_prompts(a.dataset, a.prompt), a.text_encoder).to(self.dev)
        self.objective = SOLIDLoss(a.tau, a.margin, a.w_soa, a.w_olc, a.w_rod)
        params = list(self.model.parameters()) + [p for p in self.anchors.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, fused=True)

    def forward(self, x, mask=None):
        """L2-normalised slide embedding v and classifier logits."""
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
            v, logits = self.model(x, mask)
        return v.float(), logits.float()

    def step_loss(self, x, y, lam_ce):
        """lam_ce * CE + lam_solid * SOLID with lam_solid = 1 - lam_ce."""
        v, logits = self.forward(x)
        rep, logs = self.objective(v, self.anchors(self.dev), y)
        ce = F.cross_entropy(logits, y)
        return lam_ce * ce + (1 - lam_ce) * rep, {'ce': float(ce), **logs}

    @torch.no_grad()
    def evaluate(self, paths):
        self.model.eval()
        n = len(paths)
        probs, emb = np.zeros((n, self.C), dtype=np.float32), np.zeros((n, EMB), dtype=np.float32)
        for i, x in full_bag_loader(paths, self.a.workers):
            v, logits = self.forward(x[None].to(self.dev, non_blocking=True))
            probs[i] = logits.softmax(1)[0].cpu().numpy()
            emb[i] = v[0].cpu().numpy()
        self.model.train()
        return probs, emb

    def run_fold(self, fold):
        a = self.a
        jpath = os.path.join(self.out, f'fold{fold}.json')
        if os.path.exists(jpath):
            print(f'[skip] {jpath}')
            return json.load(open(jpath))
        set_seed(a.seed)
        self.build()
        col = f'fold_{fold}'
        tr = np.where(self.split[col] == 'train')[0]
        va = self.split[self.split[col] == 'val']
        te = self.split[self.split[col] == 'test']
        y_all = self.split.label.values
        rng = np.random.default_rng(a.seed + fold)
        t0 = time.time()
        for epoch in range(a.epochs):
            lam_ce = ce_weight(epoch, a.epochs)
            batches = [tr[b] for b in balanced_batches(y_all[tr], a.bs, rng)]
            tot = 0.0
            for b in batches:
                x = torch.from_numpy(np.asarray(self.bags[b])).to(self.dev, non_blocking=True)
                y = torch.from_numpy(y_all[b]).long().to(self.dev)
                loss, logs = self.step_loss(x, y, lam_ce)
                if not torch.isfinite(loss):
                    print('non-finite loss, batch skipped')
                    continue
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                tot += float(loss)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'[{a.dataset}/{a.name} fold {fold}] epoch {epoch + 1}/{a.epochs} loss {tot / max(len(batches), 1):.4f} lam_ce {lam_ce:.2f} '
                      f'({", ".join(f"{k} {v:.3f}" for k, v in logs.items())}) {time.time() - t0:.0f}s', flush=True)
        train_time = time.time() - t0
        out = {'fold': fold, 'train_time_s': train_time}
        if len(va):
            out['val'] = compute_metrics(va.label.values, self.evaluate(list(va.path))[0])
        probs, emb = self.evaluate(list(te.path))
        out['test'] = compute_metrics(te.label.values, probs)
        anchors = self.anchors(self.dev).detach().cpu().numpy()
        np.savez_compressed(os.path.join(self.out, f'fold{fold}.npz'), ids=te.slide_id.values, labels=te.label.values,
                            patients=te.patient_id.values, probs=probs, emb=emb, anchors=anchors)
        if a.save_ckpt:
            torch.save({'model': self.model.state_dict(), 'anchor_proj': self.anchors.proj.state_dict(), 'config': vars(a)},
                       os.path.join(self.out, f'fold{fold}.pt'))
        json.dump(out, open(jpath, 'w'), indent=1)
        t = out['test']
        print(f'== fold {fold}: AUROC {t["auroc"]:.4f} Acc {t["acc"]:.2f} F1 {t["f1"]:.4f} kappa {t["kappa"]:.4f} '
              f'({t["n"]} test slides, {train_time:.0f}s)', flush=True)
        return out

    def fold_columns(self):
        return sorted(c for c in self.split.columns if c.startswith('fold_'))


def main(argv=None):
    a = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    runner = Runner(a)
    folds = [int(f) for f in a.folds.split(',')] if a.folds else [int(c.split('_')[1]) for c in runner.fold_columns()]
    outs = [runner.run_fold(f) for f in folds]
    # mean and sample standard deviation over the folds; a single test set (RCC) has no standard deviation
    summary = {'dataset': a.dataset, 'name': a.name, 'folds': folds,
               'n_test': [o['test']['n'] for o in outs],
               'test': {m: {'mean': float(np.mean([o['test'][m] for o in outs])),
                            'std': float(np.std([o['test'][m] for o in outs], ddof=1)) if len(outs) > 1 else None}
                        for m in ('auroc', 'acc', 'f1', 'kappa')}}
    json.dump(summary, open(os.path.join(runner.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
