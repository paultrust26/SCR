"""Checks of SCR on a tiny random Llama model; no downloads, runs on CPU in a few seconds."""

import itertools

import torch
from conftest import make_model, random_batches

from scr import RepairConfig, scr_repair, snapshot
from scr.repair import TARGETS, attach, decompose, fold, removal_scores, select_initial, target_matrices


def perturb(model, scale=0.05, seed=1):
    """Stands in for fine-tuning: a random change to every target matrix."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, mod in target_matrices(model, TARGETS):
            mod.weight.add_(scale * torch.randn(mod.weight.shape, generator=g))


def weights(model):
    return {n: m.weight.detach().clone() for n, m in target_matrices(model, TARGETS)}


def test_all_targets_found(model):
    assert len(target_matrices(model, TARGETS)) == 7 * 2


def test_unit_scales_recover_the_fine_tuned_weights(model):
    previous = snapshot(model, dtype=torch.float32)
    perturb(model)
    tuned = weights(model)
    comps, _ = decompose(model, previous, rank=8)
    fold(model, comps)
    for n, w in weights(model).items():
        assert torch.allclose(w, tuned[n], atol=1e-5)


def test_zero_scales_leave_previous_plus_residual(model):
    previous = snapshot(model, dtype=torch.float32)
    perturb(model)
    comps, _ = decompose(model, previous, rank=64)  # rank covers every matrix, so the residual is zero
    with torch.no_grad():
        for cp in comps:
            cp.c.zero_()
    fold(model, comps)
    for n, w in weights(model).items():
        assert torch.allclose(w, previous[n], atol=1e-4)


def test_hooks_match_folded_weights(model):
    previous = snapshot(model, dtype=torch.float32)
    perturb(model)
    comps, _ = decompose(model, previous, rank=4)
    with torch.no_grad():
        for cp in comps:
            cp.c.uniform_(0, 1)
    x = torch.randint(0, 64, (2, 10))
    handles = attach(model, comps)
    with torch.no_grad():
        hooked = model(input_ids=x).logits
    for h in handles:
        h.remove()
    fold(model, comps)
    with torch.no_grad():
        folded = model(input_ids=x).logits
    assert torch.allclose(hooked, folded, atol=1e-4)


def test_removal_scores():
    g = torch.tensor([1.0, -1.0, 2.0, 0.5])
    t = torch.tensor([-2.0, -1.0, 0.0, -0.5])
    s = removal_scores(g, t, eps=1e-8)
    assert s[1] == 0  # no predicted probe gain
    assert s[0] == 0.5 and s[3] == 1.0
    assert s[2] == 2.0 / 1e-8  # no predicted task cost: only the floor limits the score


def test_initial_selection_zeroes_the_top_fraction_with_ties():
    c = [torch.ones(5), torch.ones(5)]
    g = [torch.tensor([3.0, 1.0, 1.0, -1.0, 0.0]), torch.tensor([3.0, 2.0, 0.5, 0.1, 0.2])]
    t = [-torch.ones(5), -torch.ones(5)]
    q = select_initial(c, g, t, alpha=0.1, eps=1e-8)
    assert q == 1
    assert c[0].tolist() == [0, 1, 1, 1, 1] and c[1].tolist() == [0, 1, 1, 1, 1]  # tie at the cutoff


def test_repair_end_to_end(model):
    previous = snapshot(model)
    perturb(model)
    cfg = RepairConfig.default(rank=8, steps=20, init_batches=2)
    stats = scr_repair(model, previous, random_batches(0), random_batches(1), cfg)
    assert stats["components"] == 14 * 8
    assert 0 <= stats["edit_ratio"] <= 1 and 0 <= stats["mean_scale"] <= 1
    assert stats["initial_removed"] == max(1, int(0.05 * 14 * 8))
    assert all(not m._forward_hooks for m in model.modules())  # folded: no hooks or extra modules remain
    assert all(p.requires_grad for p in model.parameters())


def test_refinement_lowers_the_probe_loss_without_a_penalty(model):
    previous = snapshot(model, dtype=torch.float32)
    probe = next(random_batches(5))
    with torch.no_grad():
        before_tuning = float(model(**probe).loss)
    perturb(model, scale=0.3)
    with torch.no_grad():
        after_tuning = float(model(**probe).loss)
    cfg = RepairConfig.default(rank=16, steps=200, lam=0.0, lr=0.05, init_batches=1)
    scr_repair(model, previous, itertools.repeat(probe), random_batches(1), cfg)
    with torch.no_grad():
        repaired = float(model(**probe).loss)
    assert after_tuning > before_tuning
    assert repaired < after_tuning


def test_one_scale_uses_the_grid(model):
    previous = snapshot(model)
    perturb(model)
    stats = scr_repair(model, previous, iter(()), random_batches(1), RepairConfig.default(rank=4), init="one_scale")
    assert stats["common_scale"] in [x / 10 for x in range(11)]
    assert abs(stats["mean_scale"] - stats["common_scale"]) < 1e-6
