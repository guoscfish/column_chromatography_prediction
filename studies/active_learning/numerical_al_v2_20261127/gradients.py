"""Versioned raw gradient banks. Both endpoint rows share parameter coordinates."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2.gradient_features import countsketch_mapping


def project_bank(bank, transform, *, concatenate=True):
    """Transform the two output axes before combining their feature geometry."""
    transformed = np.einsum("ab,nbd->nad", transform, bank)
    return transformed.reshape(len(bank), -1) if concatenate else transformed


def extract_bank(model, batches: Iterable, indices, *, maps=(), outputs=(1, 4),
                 head_only=False, engine="row", block_size=4, training_outputs=False):
    """Project VJPs on device and transfer one bounded output block at a time.

    Pass batch size one with the row oracle. Scalar chunk VJPs preserve independent
    gradients from a batched forward. Batched VJP is explicit and fail-closed.
    Without maps the caller gets exact unsketched Jacobians.
    """
    if engine not in {"row", "chunk", "batched_vjp"} or block_size < 1:
        raise ValueError("unknown VJP engine or nonpositive block size")
    model.eval()
    module = model.head if head_only else model
    parameters = tuple(p for p in module.parameters() if p.requires_grad)
    count = sum(p.numel() for p in parameters)
    device = parameters[0].device
    projections = {}
    for dimension, seed in maps:
        buckets, signs = countsketch_mapping(count, dimension, seed)
        # The same S is applied to every output. Historical concatenated sketches
        # use separate maps and must not be used as one shared IVR parameter space.
        projections[(dimension, seed)] = (buckets[:count].to(device), signs[:count].to(device))
    collected = {key: [] for key in projections or {None: None}}
    observed = []

    def sketch(flat, mapping):
        if mapping is None:
            return flat
        dimension, _ = mapping
        bucket, sign = projections[mapping]
        output = flat.new_zeros((len(flat), dimension))
        return output.scatter_add_(1, bucket.expand(len(flat), -1), flat * sign)

    for atom, angle in batches:
        position = atom.canonical_position.detach().cpu().reshape(-1).tolist()
        observed.extend(position)
        if training_outputs:
            values = model.head(model.extract_representation(atom, angle))
        else:
            values = model(atom, angle)
        prediction = values[:, outputs].reshape(-1)
        if len(position) * len(outputs) != len(prediction) or (engine == "row" and len(position) != 1):
            raise ValueError("loader batch does not match the gradient strategy")
        for start in range(0, len(prediction), block_size):
            stop = min(start + block_size, len(prediction))
            retain = stop < len(prediction)
            if engine == "batched_vjp":
                basis = prediction.new_zeros((stop - start, len(prediction)))
                rows = torch.arange(stop - start, device=device)
                basis[rows, start + rows] = 1
                parts = torch.autograd.grad(prediction, parameters, basis, is_grads_batched=True,
                                            retain_graph=retain, allow_unused=True)
                flat = torch.cat([p.new_zeros((len(basis), p.numel())) if g is None else g.reshape(len(basis), -1)
                                  for p, g in zip(parameters, parts, strict=True)], dim=1).detach()
            else:
                gradients = []
                for index in range(start, stop):
                    parts = torch.autograd.grad(prediction[index], parameters, allow_unused=True,
                                                retain_graph=index + 1 < len(prediction))
                    gradients.append(torch.cat([p.new_zeros(p.numel()) if g is None else g.flatten()
                                                for p, g in zip(parameters, parts, strict=True)]).detach())
                flat = torch.stack(gradients)
            for key, chunks in collected.items():
                chunks.append(sketch(flat, key).cpu().numpy())
    if observed != list(indices) or len(set(observed)) != len(observed) or not observed:
        raise RuntimeError("gradient loader canonical row order changed")
    result = {key: np.concatenate(chunks).reshape(len(observed), len(outputs), -1)
              for key, chunks in collected.items()}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise RuntimeError("non-finite Jacobian")
    return result
