"""Spectral Component Repair (Section 3 of the paper).

After fine-tuning, the change in each selected weight matrix is separated into singular components,

    W(c) = W_prev + R + sum_i c_i sigma_i u_i v_i^T,

where R is the part of the change outside the rank-r approximation and stays fixed. Components are ranked by how much
removing them is predicted to lower the loss on probes (the previous model's answers) per unit of predicted increase in
the current task loss. The top fraction is set to zero, then all scales are refined jointly with Adam on

    J(c) = L_probe(c) + lam * [L_task(c) - b - tau]_+ ,

with c clipped to [0, 1]. The fitted scales are folded into the weights, so the repaired model has the original
architecture and no extra cost at inference.
"""

from dataclasses import dataclass

import torch

from .config import RepairConfig
from .text import autocast, device_of, to_device

TARGETS = RepairConfig.default().targets


def target_matrices(model, targets):
    """(name, module) for every linear layer whose last name component is in `targets`."""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in targets]


def snapshot(model, targets=TARGETS, dtype=torch.bfloat16, device="cpu"):
    """Copies of the target matrices before fine-tuning. The paper keeps a bfloat16 copy of the previous model."""
    return {n: m.weight.detach().to(device=device, dtype=dtype).clone() for n, m in target_matrices(model, targets)}


@dataclass
class Component:
    name: str
    U: torch.Tensor
    S: torch.Tensor
    V: torch.Tensor
    c: torch.Tensor  # scales, one per singular component


@torch.no_grad()
def decompose(model, previous, rank, power_iterations=4, targets=None):
    """Replaces each target weight W by W_prev + R and returns its rank-`rank` components with unit scales, together with
    the summed squared Frobenius norm of the full changes. `previous` maps module names to the weights before
    fine-tuning (see `snapshot`)."""
    comps, total = [], 0.0
    for name, mod in target_matrices(model, targets or TARGETS):
        if name not in previous:
            continue
        delta = mod.weight.float() - previous[name].to(mod.weight.device).float()
        U, S, V = torch.svd_lowrank(delta, q=min(rank, *delta.shape), niter=power_iterations)
        total += float(delta.pow(2).sum())
        mod.weight.sub_(((U * S) @ V.T).to(mod.weight.dtype))
        comps.append(Component(name, U.contiguous(), S, V.contiguous(), torch.ones_like(S, requires_grad=True)))
        del delta
    return comps, total


def attach(model, comps):
    """Adds the scaled components to each layer's output through forward hooks. Returns the hook handles."""
    handles = []
    for cp in comps:
        def hook(mod, inputs, output, cp=cp):
            x = inputs[0]
            return output + ((x @ cp.V.to(x.dtype)) * (cp.c * cp.S).to(x.dtype)) @ cp.U.T.to(x.dtype)
        handles.append(model.get_submodule(cp.name).register_forward_hook(hook))
    return handles


@torch.no_grad()
def fold(model, comps):
    """Writes the scaled components back into the weights: W = W_prev + R + U diag(c S) V^T."""
    for cp in comps:
        w = model.get_submodule(cp.name).weight
        w.add_(((cp.U * (cp.c * cp.S)) @ cp.V.T).to(w.dtype))


def removal_scores(g, t, eps):
    """Equation 3: predicted probe-loss reduction per unit of predicted task-loss increase; zero when g <= 0."""
    return torch.where(g > 0, g / (-t).clamp_min(eps), torch.zeros_like(g))


@torch.no_grad()
def select_initial(scales, probe_grads, task_grads, alpha, eps):
    """Sets to zero every scale whose score is positive and at least the q-th largest, q = max(1, floor(alpha n)),
    including ties. Returns q."""
    scores = [removal_scores(g, t, eps) for g, t in zip(probe_grads, task_grads)]
    flat = torch.cat(scores)
    q = max(1, int(alpha * flat.numel()))
    cutoff = flat.topk(q).values[-1]
    for c, s, g in zip(scales, scores, probe_grads):
        c[(s >= cutoff) & (g > 0)] = 0.0
    return q


def _loss(model, batch):
    device = device_of(model)
    with autocast(device):
        return model(**to_device(batch, device)).loss


def scr_repair(model, previous, probe_batches, task_batches, config=None, init="ranked", log=None):
    """Repairs `model` in place and returns statistics of the edit.

    model          the fine-tuned model (its target matrices hold W_prev + change)
    previous       {module name: weight before fine-tuning}, e.g. from `snapshot(model)` taken before training
    probe_batches  endless iterator of batches (dicts accepted by `model(**batch)` with `labels`) built from the probes
    task_batches   the same for the current task's training examples
    init           'ranked'    : SCR, ranked removal followed by refinement of all scales (the paper's method)
                   'one_scale' : baseline, one common scale lowered from 1 in steps of 0.1 while the task loss on fixed
                                 micro-batches stays within tau of its initial value; no refinement
    """
    cfg = config or RepairConfig.default()
    log = log or (lambda record: None)
    was_training = model.training
    requires = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    comps, total = decompose(model, previous, cfg.rank, cfg.power_iterations, cfg.targets)
    scales = [cp.c for cp in comps]
    handles = attach(model, comps)
    stats = {"components": sum(c.numel() for c in scales), "matrices": len(comps)}
    try:
        reference = None
        if init == "ranked":
            # Reference task loss and first-order effects at c = 1, from B micro-batches per loss.
            probe_grads = [torch.zeros_like(c) for c in scales]
            task_grads = [torch.zeros_like(c) for c in scales]
            reference = 0.0
            for _ in range(cfg.init_batches):
                for acc, batches in ((probe_grads, probe_batches), (task_grads, task_batches)):
                    loss = _loss(model, next(batches))
                    for a, g in zip(acc, torch.autograd.grad(loss, scales)):
                        a.add_(g.float() / cfg.init_batches)
                    if acc is task_grads:
                        reference += float(loss) / cfg.init_batches
            stats["initial_removed"] = select_initial(scales, probe_grads, task_grads, cfg.alpha, cfg.eps)
            steps = cfg.steps
        elif init == "one_scale":
            fixed = [next(task_batches) for _ in range(cfg.init_batches)]

            def task_loss():
                with torch.no_grad():
                    return sum(float(_loss(model, b)) for b in fixed) / len(fixed)

            reference, common = task_loss(), 1.0
            for value in [x / 10 for x in range(9, -1, -1)]:
                with torch.no_grad():
                    for c in scales:
                        c.fill_(value)
                if task_loss() > reference + cfg.tau:
                    break
                common = value
            with torch.no_grad():
                for c in scales:
                    c.fill_(common)
            stats["common_scale"] = common
            steps = 0
        else:
            raise ValueError(f"unknown init {init!r}")
        stats["reference_task_loss"] = reference

        # Joint refinement (Equation 4): the reference stays fixed, the penalty applies to the current micro-batch.
        opt = torch.optim.Adam(scales, lr=cfg.lr)
        for step in range(1, steps + 1):
            probe_loss = _loss(model, next(probe_batches))
            task_loss_now = _loss(model, next(task_batches))
            loss = probe_loss + cfg.lam * torch.relu(task_loss_now - reference - cfg.tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for c in scales:
                    c.clamp_(0.0, 1.0)
            if step % 25 == 0:
                log({"repair_step": step, "probe_loss": float(probe_loss), "task_loss": float(task_loss_now)})
    finally:
        for h in handles:
            h.remove()
        fold(model, comps)
        for n, p in model.named_parameters():
            p.requires_grad_(requires[n])
        model.train(was_training)

    with torch.no_grad():
        allc = torch.cat([c.detach() for c in scales])
        removed = sum(float(((1 - cp.c) * cp.S).pow(2).sum()) for cp in comps)
    stats.update({"edit_ratio": removed / max(total, 1e-20),   # Equation 6
                  "below_half": float((allc < 0.5).float().mean()),
                  "mean_scale": float(allc.mean())})
    return stats
