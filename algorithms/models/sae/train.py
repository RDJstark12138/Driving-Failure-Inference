"""Train one SAE from existing, frozen-Pluto activation captures.

Run ``python -m autodiagnose.models.sae.train --help`` for the portable CLI. The JSON
manifest must contain ``splits.train`` and ``splits.discovery`` lists, each with
``{"scenario_id": "..."}`` records. Captures are ``<activations>/<id>.pt`` with
``{"layer": LAYER, "samples": [{"x": float_tensor_of_shape_N_by_128, ...}]}``.

Each scenario supplies the same deterministic number of vectors. Normalization
is fitted on the training split only; discovery is evaluation-only. The input
driving model and its weights are neither loaded nor updated. No captures are
generated, no missing captures are silently skipped, and outputs never replace
an existing directory. Only one final checkpoint and one JSON report are saved.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import LAYER, TopKSAE


DIM = 128


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_scenario_id(value):
    if (not isinstance(value, str) or not value or value in {".", ".."}
            or len(value) > 240 or any(char in value for char in ("/", "\\", "\x00"))):
        raise ValueError("scenario_id must be a nonempty filename-safe identifier")
    return value


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = payload.get("splits") if isinstance(payload, dict) else None
    if not isinstance(splits, dict):
        raise ValueError("Manifest must contain a splits object")
    for required in ("train", "discovery"):
        if not isinstance(splits.get(required), list) or not splits[required]:
            raise ValueError(f"Manifest splits.{required} must be a nonempty list")
    ids, seen = {}, {}
    for split, rows in splits.items():
        if not isinstance(rows, list):
            raise ValueError(f"Manifest splits.{split} must be a list")
        ids[split] = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Manifest splits.{split} entries must contain scenario_id")
            scenario_id = validate_scenario_id(row.get("scenario_id"))
            if scenario_id in seen:
                raise ValueError(f"Duplicate or overlapping scenario_id {scenario_id!r}: {seen[scenario_id]} / {split}")
            seen[scenario_id] = split
            ids[split].append(scenario_id)
    return ids


def load_activations(path, *, scenario_id=None):
    """Read tensor-only legacy capture files without allowing arbitrary pickle code."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as error:
        raise RuntimeError("This trainer requires torch.load(weights_only=True) support") from error
    if not isinstance(payload, dict) or payload.get("layer") != LAYER:
        raise ValueError(f"Unexpected activation layer: {path}")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Capture samples must be a nonempty list: {path}")
    values = []
    for sample in samples:
        x = sample.get("x") if isinstance(sample, dict) else None
        if (not isinstance(x, torch.Tensor) or not x.is_floating_point()
                or x.ndim != 2 or x.shape[1] != DIM or x.shape[0] == 0):
            raise ValueError(f"Activation must be a nonempty floating tensor [N, {DIM}]: {path}")
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"Activation contains nonfinite values: {path}")
        if scenario_id is not None and "scenario_id" in sample and sample["scenario_id"] != scenario_id:
            raise ValueError(f"Capture scenario_id does not match manifest: {path}")
        values.append(x.detach().to(dtype=torch.float32))
    return torch.cat(values, dim=0)


def prepare_splits(manifest, activations, samples_per_scene):
    ids = load_manifest(manifest)
    directory = Path(activations).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("--activations must be a directory")
    matrices, captures = {}, {}
    for split in ("train", "discovery"):
        values = []
        for scenario_id in ids[split]:
            capture = directory / f"{scenario_id}.pt"
            resolved = capture.resolve(strict=True)
            if resolved.parent != directory or not resolved.is_file():
                raise ValueError(f"Capture must resolve to a file inside --activations: {capture}")
            x = load_activations(resolved, scenario_id=scenario_id)
            # Same deterministic per-scene sampling as the original trainer,
            # including repetitions when fewer vectors than requested exist.
            indices = torch.linspace(0, len(x) - 1, samples_per_scene).long()
            values.append(x[indices])
            captures[scenario_id] = {"file": capture.name, "sha256": file_sha256(resolved),
                                     "captured_vectors": len(x), "sampled_vectors": samples_per_scene}
        matrices[split] = torch.stack(values).flatten(0, 1)
    return ids, matrices, captures


@torch.no_grad()
def quality(sae, x, chunk_size=1024):
    """Bound dictionary-sized intermediates while evaluating sampled vectors."""
    count, squared_error, cosine_sum, nonzero_sum = 0, 0.0, 0.0, 0.0
    observed = torch.zeros(sae.width, dtype=torch.bool, device=x.device)
    active_count = torch.zeros(sae.width, device=x.device)
    for batch in x.split(chunk_size):
        reconstruction, z = sae(batch)
        squared_error += float((reconstruction - batch).square().sum())
        cosine_sum += float(F.cosine_similarity(batch, reconstruction).sum())
        active = z > 0
        active_count += active.sum(0)
        nonzero_sum += float(active.sum())
        observed |= active.any(0)
        count += len(batch)
    mse = squared_error / (count * sae.dim)
    return {"samples": count, "mse": mse, "normalized_mse": mse / float(sae.scale.square()),
            "cosine": cosine_sum / count, "mean_l0": nonzero_sum / count,
            "dead_fraction": float((~observed).float().mean()),
            "feature_frequency": (active_count / count).cpu().tolist()}


def train(manifest, activations, output, *, width=256, k=32, steps=8000, seed=0,
          device="cpu", batch_size=1024, samples_per_scene=128):
    """Validate all inputs, train one configuration, and save a new output directory."""
    for name, value in (("width", width), ("k", k), ("steps", steps),
                        ("batch_size", batch_size), ("samples_per_scene", samples_per_scene)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if k > width:
        raise ValueError("k cannot exceed width")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output}")
    ids, matrices, captures = prepare_splits(manifest, activations, samples_per_scene)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_x = matrices["train"].to(device)
    discovery_x = matrices["discovery"].to(device)
    architecture = {"dim": DIM, "width": width, "k": k}
    sae = TopKSAE(**architecture).to(device)
    sae.center.copy_(train_x.mean(0))
    sae.scale.copy_((train_x - sae.center).square().mean().sqrt().clamp_min(1e-6))
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)
    final_loss = None
    for step in range(steps):
        batch = train_x[torch.randint(len(train_x), (batch_size,), device=device)]
        reconstruction, _ = sae(batch)
        loss = F.mse_loss(reconstruction, batch) / sae.scale.square()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Nonfinite SAE training loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sae.normalize_dictionary()
        final_loss = float(loss.detach())
        if step % 1000 == 0 or step == steps - 1:
            print(f"step={step + 1}/{steps} normalized_mse={final_loss:.6f}", flush=True)
    sae.eval()
    report = {"layer": LAYER, "architecture": architecture, "seed": seed, "steps": steps,
              "device": device, "batch_size": batch_size, "optimizer": {"name": "Adam", "lr": 1e-3},
              "normalization_fit_split": "train", "samples_per_scene": samples_per_scene,
              "sampling": "equal count per scene, deterministic linspace; repetitions for short captures",
              "manifest_sha256": file_sha256(manifest), "train_scenes": ids["train"],
              "discovery_scenes": ids["discovery"], "captures": captures,
              "final_training_normalized_mse": final_loss,
              "quality": {"train": quality(sae, train_x), "discovery": quality(sae, discovery_x)},
              "note": "Frozen-Pluto activation reconstruction only; no driving-model updates, "
                      "no behavioral or semantic validation, no discovery-based model selection"}
    # Do not leave output scaffolding behind for invalid inputs or failed training.
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / f"w{width}_k{k}_seed{seed}.pt"
    torch.save({"layer": LAYER, "architecture": architecture,
                "state_dict": sae.cpu().state_dict(), "provenance": report}, checkpoint)
    (output / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"checkpoint": checkpoint, "report": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory; must not already exist")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--samples-per-scene", type=int, default=128)
    args = parser.parse_args(argv)
    result = train(**vars(args))
    print(f"SAE checkpoint saved: {result['checkpoint']}", flush=True)


if __name__ == "__main__":
    main()
