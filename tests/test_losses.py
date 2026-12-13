"""Checks of the SOLID implementation against the equations, prompts and protocol of the paper (CPU, no data needed).
Run: python -m pytest tests"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from solid.losses import SOLIDLoss, olc_loss, rod_loss, soa_loss
from solid.metrics import compute_metrics
from solid.model import EMB, SOLIDModel
from solid.prompts import CLASSES, get_prompts
from train import balanced_batches, ce_weight

TAU = 0.07


def random_inputs(B=8, C=6, d=EMB, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = F.normalize(torch.randn(B, d, generator=g), dim=-1)
    r = F.normalize(torch.randn(C, d, generator=g), dim=-1)
    return v, r, torch.randint(C, (B,), generator=g)


def quarter_circle_anchors(C, d=EMB):
    """Unit vectors evenly spaced on a quarter circle, in rank order."""
    theta = torch.linspace(0, math.pi / 2, C)
    r = torch.zeros(C, d)
    r[:, 0], r[:, 1] = torch.cos(theta), torch.sin(theta)
    return r


def test_soa_matches_eq3():
    v, r, y = random_inputs()
    C, total = r.shape[0], 0.0
    for i in range(len(v)):
        sims = [float(v[i] @ r[k]) for k in range(C)]
        align = -math.log(math.exp(sims[y[i]] / TAU) / sum(math.exp(s / TAU) for s in sims))
        ordinal = sum(abs(j - int(y[i])) / (C - 1) * sims[j] for j in range(C) if j != y[i]) / TAU
        total += align + ordinal
    assert math.isclose(float(soa_loss(v, r, y, TAU)), total / len(v), rel_tol=1e-4, abs_tol=1e-4)


def test_olc_matches_eq4_to_6():
    v, r, y = random_inputs()
    C, total = r.shape[0], 0.0
    for i in range(len(v)):
        S = [sum(float((v[i] - r[h]) @ (r[z] - r[h])) for h in range(C) if h != z) / TAU for z in range(C)]
        total += -math.log(math.exp(S[y[i]] - max(S)) / sum(math.exp(s - max(S)) for s in S))
    assert math.isclose(float(olc_loss(v, r, y, TAU)), total / len(v), rel_tol=1e-4, abs_tol=1e-4)


def test_olc_equals_cross_entropy_with_mean_anchor_offset():
    """The terms of S_z that do not depend on z cancel in the softmax: logits = (C / tau) (v - mean anchor)^T r_z.
    The loss therefore does not use the rank order: permuting anchors and class ids together leaves it unchanged."""
    v, r, y = random_inputs()
    C = r.shape[0]
    reference = F.cross_entropy(C / TAU * (v - r.mean(0)) @ r.T, y)
    assert torch.allclose(olc_loss(v, r, y, TAU), reference, atol=1e-4)
    perm = torch.randperm(C, generator=torch.Generator().manual_seed(1))
    inv = torch.argsort(perm)                                  # class c moves to position inv[c]
    assert torch.allclose(olc_loss(v, r[perm], inv[y], TAU), olc_loss(v, r, y, TAU), atol=1e-4)


def test_rod_matches_eq7():
    g = torch.Generator().manual_seed(0)
    C, m = 6, 1.0
    r = F.normalize(torch.randn(1, EMB, generator=g) + 0.03 * torch.randn(C, EMB, generator=g), dim=-1).double()
    pairs = [(i, j) for i in range(C) for j in range(i + 1, C)]
    dist = [float((r[i] - r[j]).norm()) for i, j in pairs]
    assert all(0 < d < m for d in dist)                                       # every hinge is active
    ref = sum(max(0.0, m - d) for d in dist) / len(pairs)
    assert math.isclose(float(rod_loss(r, m)), ref, abs_tol=1e-9)
    assert float(rod_loss(torch.eye(C, EMB), m)) == 0.0                       # orthogonal anchors are sqrt(2) apart
    collapsed = F.normalize(torch.ones(C, EMB), dim=-1)
    assert math.isclose(float(rod_loss(collapsed, m)), m, abs_tol=1e-6)       # collapsed anchors pay the full margin


def test_soa_olc_prefer_true_anchor():
    C = 6
    r = quarter_circle_anchors(C)
    y = torch.arange(C)
    good, bad = r.clone(), r.roll(1, 0)
    for fn in (soa_loss, olc_loss):
        assert float(fn(good, r, y)) < float(fn(bad, r, y))


def test_soa_penalises_far_mistakes_more():
    """With equal similarities to the wrong anchor, the ordinal penalty grows with the rank distance."""
    C = 6
    r = torch.eye(C, EMB)
    y = torch.zeros(1, dtype=torch.long)
    near, far = r[1:2], r[5:6]
    assert float(soa_loss(near, r, y)) < float(soa_loss(far, r, y))


def test_full_objective_backward():
    torch.manual_seed(0)
    model, C = SOLIDModel(64, 5), 5
    x, y = torch.randn(4, 30, 64), torch.tensor([0, 1, 3, 4])
    r = F.normalize(torch.randn(C, EMB, requires_grad=True), dim=-1)
    v, logits = model(x)
    assert logits.shape == (4, C) and v.shape == (4, EMB)
    assert torch.allclose(v.norm(dim=-1), torch.ones(4), atol=1e-5)           # the classifier sees the normalised v
    loss, parts = SOLIDLoss()(v, r, y)
    (loss + F.cross_entropy(logits, y)).backward()
    assert torch.isfinite(loss) and set(parts) == {'soa', 'olc', 'rod'}
    assert all(p.grad is not None for p in model.agg.parameters())


def test_attention_mask_ignores_padding():
    torch.manual_seed(0)
    model = SOLIDModel(32, 3).eval()
    x = torch.randn(1, 10, 32)
    padded = torch.cat([x, torch.randn(1, 5, 32)], 1)
    mask = torch.tensor([[True] * 10 + [False] * 5])
    assert torch.allclose(model(x)[1], model(padded, mask)[1], atol=1e-5)


def test_balanced_batches_hold_two_samples_of_every_label():
    labels = np.array([0] * 300 + [1] * 40 + [2] * 5 + [3] * 2 + [4] * 1)     # imbalanced, one class with one slide
    batches = balanced_batches(labels, 24, np.random.default_rng(0))
    assert len(batches) == len(labels) // 24
    for b in batches:
        assert len(b) == 24 and (np.bincount(labels[b], minlength=5) >= 2).all()


def test_dynamic_weighting_schedule():
    """Section 3.3: lambda_CE = e / E rises linearly to 1 in the last epoch; lambda_SOLID = 1 - lambda_CE."""
    E = 50
    lam = [ce_weight(epoch, E) for epoch in range(E)]
    assert math.isclose(lam[0], 1 / E) and lam[-1] == 1.0
    assert all(math.isclose(b - a, 1 / E) for a, b in zip(lam, lam[1:]))


TABLE_1 = {    # class name and rank prompt of every class, as printed in Table 1 of the paper
    'panda': [('Benign', 'A WSI showing a diagnosis of benign prostate tissue.'),
              ('ISUP Grade 1', 'A WSI showing a diagnosis of ISUP Grade 1 prostate cancer.'),
              ('ISUP Grade 2', 'A WSI showing a diagnosis of ISUP Grade 2 prostate cancer.'),
              ('ISUP Grade 3', 'A WSI showing a diagnosis of ISUP Grade 3 prostate cancer.'),
              ('ISUP Grade 4', 'A WSI showing a diagnosis of ISUP Grade 4 prostate cancer.'),
              ('ISUP Grade 5', 'A WSI showing a diagnosis of ISUP Grade 5 prostate cancer.')],
    'bracs': [('Benign', 'A WSI showing a diagnosis of normal breast tissue.'),
              ('Pathological Benign', 'A WSI showing a diagnosis of pathological benign lesion in breast tissue.'),
              ('Usual Ductal Hyperplasia', 'A WSI showing a diagnosis of usual ductal hyperplasia in breast tissue.'),
              ('Flat Epithelial Atypia', 'A WSI showing a diagnosis of flat epithelial atypia in breast tissue.'),
              ('Atypical Ductal Hyperplasia', 'A WSI showing a diagnosis of atypical ductal hyperplasia in breast tissue.'),
              ('Ductal Carcinoma in Situ', 'A WSI showing a diagnosis of ductal carcinoma in situ in breast tissue.'),
              ('Invasive Carcinoma', 'A WSI showing a diagnosis of invasive carcinoma in breast tissue.')],
    'rcc': [('Normal', 'A WSI showing a diagnosis of normal kidney tissue.'),
            ('Renal Oncocytoma', 'A WSI showing a diagnosis of renal oncocytoma.'),
            ('Chromophobe RCC', 'A WSI showing a diagnosis of chromophobe renal cell carcinoma.'),
            ('Papillary RCC', 'A WSI showing a diagnosis of papillary renal cell carcinoma.'),
            ('Clear Cell RCC', 'A WSI showing a diagnosis of clear cell renal cell carcinoma.')],
    'nsclc': [('Lung Adenocarcinoma', 'A WSI showing a diagnosis of lung adenocarcinoma.'),
              ('Lung Squamous Cell Carcinoma', 'A WSI showing a diagnosis of lung squamous cell carcinoma.')],
}


def test_classes_and_prompts_match_table1():
    for dataset, rows in TABLE_1.items():
        assert CLASSES[dataset] == [name for name, _ in rows]
        assert get_prompts(dataset, 'rank') == [prompt for _, prompt in rows]
        assert get_prompts(dataset, 'simple') == [name for name, _ in rows]   # class-name prompts (Table 8)


def test_metrics_follow_section_3_5():
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    rng = np.random.default_rng(0)
    # all classes present: one-vs-rest macro AUROC as in scikit-learn, accuracy in percent
    y = np.repeat(np.arange(6), 20)
    p = rng.dirichlet(np.ones(6), len(y)) + np.eye(6)[y]
    p /= p.sum(1, keepdims=True)
    m = compute_metrics(y, p)
    assert math.isclose(m['auroc'], roc_auc_score(y, p, multi_class='ovr', average='macro'))
    assert math.isclose(m['acc'], 100 * (p.argmax(1) == y).mean())
    # TCGA-RCC: class 1 (oncocytoma) is absent from the test labels and never predicted. Kappa keeps the rank
    # distances of the 5-class scale (normal vs chromophobe is 2 apart, not 1); AUROC averages the four present classes.
    y = np.array([0] * 12 + [2] * 108 + [3] * 295 + [4] * 517)
    pred = np.where(rng.random(len(y)) < 0.7, y, rng.choice([0, 2, 3, 4], len(y)))
    p = np.full((len(y), 5), 0.05)
    p[np.arange(len(y)), pred] = 0.8
    m = compute_metrics(y, p)
    assert math.isclose(m['kappa'], cohen_kappa_score(y, pred, weights='quadratic', labels=np.arange(5)))
    assert not math.isclose(m['kappa'], cohen_kappa_score(y, pred, weights='quadratic'))
    assert math.isclose(m['auroc'], np.mean([roc_auc_score(y == c, p[:, c]) for c in (0, 2, 3, 4)]))

