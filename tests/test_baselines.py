"""Checks of the stage edits and trainers on a tiny random Llama model."""

import copy
import itertools

import torch
from conftest import random_batches

from scr import hard_threshold, remove_top_component, snapshot
from scr.repair import TARGETS, target_matrices
from scr.trainers import OnlineEWC, freeze_bottom, kl_to_teacher, project_gradient, subspace_bases, train_stage


def add_update(model, rank, noise=0.0, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, mod in target_matrices(model, TARGETS):
            o, i = mod.weight.shape
            low = torch.randn(o, rank, generator=g) @ torch.randn(rank, i, generator=g)
            mod.weight.add_(low + noise * torch.randn(o, i, generator=g))


def test_top_removal_undoes_a_rank_one_update(model):
    previous = snapshot(model, dtype=torch.float32)
    add_update(model, rank=1)
    remove_top_component(model, previous)
    for n, mod in target_matrices(model, TARGETS):
        assert torch.allclose(mod.weight, previous[n], atol=1e-4)


def test_threshold_keeps_the_signal_and_drops_the_noise(model):
    previous = snapshot(model, dtype=torch.float32)
    add_update(model, rank=2, noise=0.01)
    stats = hard_threshold(model, previous)
    for n, mod in target_matrices(model, TARGETS):
        assert torch.linalg.matrix_rank(mod.weight - previous[n], atol=1e-3) == 2
    assert 0 < stats["edit_ratio"] < 0.01


def test_sft_lowers_the_training_loss(model):
    batch = next(random_batches(0))
    with torch.no_grad():
        before = float(model(**batch).loss)
    train_stage(model, itertools.repeat(batch), steps=20, lr=1e-2, accumulation=1, gradient_checkpointing=False)
    with torch.no_grad():
        assert float(model(**batch).loss) < before


def test_kl_to_an_identical_teacher_is_zero(model):
    teacher = copy.deepcopy(model)
    assert abs(float(kl_to_teacher(model, teacher, next(random_batches(0))).detach())) < 1e-6


def test_lwf_runs_with_a_teacher(model):
    teacher = copy.deepcopy(model)
    train_stage(model, random_batches(0), steps=3, lr=1e-3, accumulation=2, teacher=teacher,
                distill_batches=random_batches(1), beta=3.0, gradient_checkpointing=False)


def test_ewc_penalty_points_back_to_the_anchor(model):
    ewc = OnlineEWC(lam=0.5)
    ewc.consolidate(model, itertools.islice(random_batches(0, size=1), 4))
    assert abs(float(torch.cat([f.float().flatten() for f in ewc.fisher.values()]).mean()) - 1) < 1e-2
    named = list(model.named_parameters())
    with torch.no_grad():
        for _, p in named:
            p.add_(0.1)
            p.grad = torch.zeros_like(p)
    ewc.add_penalty_gradient(named)
    for n, p in named:
        expected = 0.5 * ewc.fisher[n].float() * (p.detach() - ewc.anchor[n].float())
        assert torch.allclose(p.grad, expected, atol=1e-3)


def test_projected_gradient_avoids_the_protected_directions(model):
    bases = subspace_bases(model, fraction=0.5)
    named = [(n, p) for n, p in model.named_parameters() if n in bases]
    before = {}
    for n, p in named:
        p.grad = torch.randn_like(p)
        before[n] = p.grad.clone()
    project_gradient(named, bases)
    for n, p in named:
        U, V = (b.float() for b in bases[n])  # bases are stored in bfloat16, so the projection is approximate
        assert (U.T @ p.grad).norm() < 0.05 * (U.T @ before[n]).norm()
        assert (p.grad @ V).norm() < 0.05 * (before[n] @ V).norm()


def test_freeze_bottom(model):
    freeze_bottom(model, layers=1)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert "model.embed_tokens.weight" in frozen
    assert any(".layers.0." in n for n in frozen) and not any(".layers.1." in n for n in frozen)
