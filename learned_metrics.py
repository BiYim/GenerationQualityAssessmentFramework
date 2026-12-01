"""Post-hoc sequence discrimination and soft-sensor augmentation metrics."""

from copy import deepcopy
from math import floor, isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SequenceGRU(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.gru = nn.GRU(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, outputs)

    def forward(self, x):
        _, state = self.gru(x)
        return self.head(state[-1])


class _EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.remaining = patience
        self.loss = float("inf")

    def check(self, model, loss, step):
        if not isfinite(loss):
            raise FloatingPointError("Learned metric validation loss is nonfinite")
        if loss < self.loss:
            self.loss, self.step = loss, step
            self.state = deepcopy(model.state_dict())
            self.remaining = self.patience
        else:
            self.remaining -= 1
        return self.remaining == 0

    def restore(self, model, completed):
        model.load_state_dict(self.state)
        return {"best": self.step, "completed": completed, "best_validation_loss": self.loss}


def _split_sizes(total, fractions):
    """Allocate ``total`` sampling units by the largest-remainder method."""
    scaled = [total * fraction for fraction in fractions]
    sizes = [floor(value) for value in scaled]
    order = sorted(range(3), key=lambda index: (-(scaled[index] - sizes[index]), index))
    for index in order[:total - sum(sizes)]:
        sizes[index] += 1
    return sizes


def discriminator_split(real_count, synthetic_count, ratio, fractions, seed):
    """Randomly draw disjoint, ratio-preserving train/val/test samples.

    Only two source pools are sampled: real training windows and generated
    windows. One sampling unit is a complete group of ``real_per_group`` real
    and ``gen_per_group`` generated windows. Units are drawn without
    replacement from each pool and assigned to the three subsets by a shuffled
    group order, so every subset keeps the configured real:generated ratio
    exactly and no sample comes from a chronological position or another
    source. A single seeded generator makes the draw reproducible.
    """
    real_per_group, gen_per_group = ratio
    if real_per_group < 1 or gen_per_group < 1:
        raise ValueError("Generation ratio terms must be positive integers")
    if (len(fractions) != 3 or any(not np.isfinite(f) or f <= 0 for f in fractions)
            or abs(sum(fractions) - 1.0) > 1e-6):
        raise ValueError("Discriminator fractions must be three positive values summing to 1")
    group_count = min(real_count // real_per_group, synthetic_count // gen_per_group)
    sizes = _split_sizes(group_count, fractions)
    if min(sizes) < 2:
        raise ValueError("Discrimination needs at least two ratio groups in each of train, validation and test")
    rng = np.random.default_rng(seed)
    real_pick = rng.choice(real_count, size=group_count * real_per_group, replace=False)
    gen_pick = rng.choice(synthetic_count, size=group_count * gen_per_group, replace=False)
    real_groups = real_pick.reshape(group_count, real_per_group)
    gen_groups = gen_pick.reshape(group_count, gen_per_group)
    order = rng.permutation(group_count)
    splits, offset = {}, 0
    for name, size in zip(("train", "val", "test"), sizes):
        groups = order[offset:offset + size]
        splits[name] = {
            "real": real_groups[groups].ravel(),
            "synthetic": gen_groups[groups].ravel(),
        }
        offset += size
    return splits


def summarize(values):
    if any(value is None for value in values):
        return {"mean": None, "sample_std": None}
    return {
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def _tensor(array, device):
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32), device=device)


def _discriminator_loss(real_logits, gen_logits):
    return (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            + F.binary_cross_entropy_with_logits(gen_logits, torch.zeros_like(gen_logits)))


def timegan_discriminative(real_train, synthetic, settings, device):
    """Discriminate randomly drawn partitions of real training and generated windows."""
    real_per_group, gen_per_group = settings.get("generation_ratio", (1, 3))
    split_seed = settings["subset_seed"]
    fractions = settings.get("split_fractions", settings.get("synthetic_fractions", [0.7, 0.15, 0.15]))
    splits = discriminator_split(len(real_train), len(synthetic),
                                 (real_per_group, gen_per_group), fractions, split_seed)
    real_x = {key: _tensor(real_train[part["real"]].transpose(0, 2, 1), device)
              for key, part in splits.items()}
    gen_x = {key: _tensor(synthetic[part["synthetic"]].transpose(0, 2, 1), device)
             for key, part in splits.items()}
    train_real, train_gen = real_x["train"], gen_x["train"]
    batch = settings["batch_size"]
    batch_groups = min(len(splits["train"]["real"]) // real_per_group,
                       max(1, 2 * batch // (real_per_group + gen_per_group)))
    real_batch, gen_batch = batch_groups * real_per_group, batch_groups * gen_per_group
    per_seed = []
    for seed in settings["seeds"]:
        torch.manual_seed(seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        model = SequenceGRU(train_real.shape[2], settings["hidden_size"], 1).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
        stop = _EarlyStopping(settings["patience"])
        for step in range(1, settings["steps"] + 1):
            model.train()
            real_idx = torch.randperm(len(train_real), generator=rng, device=device)[:real_batch]
            gen_idx = torch.randperm(len(train_gen), generator=rng, device=device)[:gen_batch]
            inputs = torch.cat((train_real[real_idx], train_gen[gen_idx]))
            order = torch.randperm(len(inputs), generator=rng, device=device)
            logits = model(inputs[order])
            is_real = order < real_batch
            loss = _discriminator_loss(logits[is_real], logits[~is_real])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % settings["validation_interval"] == 0 or step == settings["steps"]:
                val_loss = _discriminator_loss(_predict(model, real_x["val"], batch),
                                               _predict(model, gen_x["val"], batch)).item()
                if stop.check(model, val_loss, step):
                    break

        fit = stop.restore(model, step)
        real_accuracy = (_predict(model, real_x["test"], batch) > 0).sum().item() / len(real_x["test"])
        gen_accuracy = (_predict(model, gen_x["test"], batch) <= 0).sum().item() / len(gen_x["test"])
        accuracy = (real_accuracy + gen_accuracy) / 2
        per_seed.append({"seed": seed, "balanced_accuracy": accuracy, "score": abs(accuracy - 0.5),
                         "real_accuracy": real_accuracy, "synthetic_accuracy": gen_accuracy,
                         "validation_fit_steps": fit})
    group_counts = {key: len(part["real"]) // real_per_group for key, part in splits.items()}
    return {
        "score": summarize([row["score"] for row in per_seed]),
        "per_seed": per_seed,
        "n_real": {key: len(part["real"]) for key, part in splits.items()},
        "n_synthetic": {key: len(part["synthetic"]) for key, part in splits.items()},
        "real_split_indices": {key: part["real"].tolist() for key, part in splits.items()},
        "synthetic_split_indices": {key: part["synthetic"].tolist() for key, part in splits.items()},
        "split": {
            "sources": ["real_train", "generated"],
            "strategy": "random_without_replacement_ratio_preserved_groups",
            "seed": split_seed,
            "generation_ratio": [real_per_group, gen_per_group],
            "fractions": list(fractions),
            "n_groups": sum(group_counts.values()),
            "n_groups_by_split": group_counts,
        },
    }


def soft_sensor_arrays(windows, targets):
    """Align each process observation with the previously observed quality values."""
    quality = windows[:, targets, :].transpose(0, 2, 1)
    process = windows[:, [i for i in range(windows.shape[1]) if i not in targets], :].transpose(0, 2, 1)
    previous_quality = np.zeros_like(quality)
    previous_quality[:, 1:, :] = quality[:, :-1, :]
    available = np.ones((*process.shape[:2], 1), dtype=windows.dtype)
    available[:, 0, :] = 0
    return np.concatenate((process, previous_quality, available), axis=2), quality[:, -1, :].copy()


def _predict(model, x, batch_size):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in x.split(batch_size)])


def _fit_sensor(train, val, settings, seed, device):
    train_x, train_y = train
    val_x, val_y = val
    n_train = len(train_x)
    if n_train < 1 or len(train_y) != n_train:
        raise ValueError("Invalid soft-sensor training arrays")

    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    model = SequenceGRU(train_x.shape[2], settings["hidden_size"], train_y.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    batch_size = settings["batch_size"]
    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    stop = _EarlyStopping(settings["patience"])
    optimizer_steps = 0
    samples_seen = 0

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = torch.randperm(n_train, generator=rng, device=device)
        epoch_seen, epoch_steps = 0, 0

        for batch in order.split(batch_size):
            loss = F.mse_loss(model(train_x[batch]), train_y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_steps += 1
            epoch_seen += len(batch)

        if epoch_seen != n_train or epoch_steps != steps_per_epoch:
            raise RuntimeError("Incomplete soft-sensor training epoch")
        optimizer_steps += epoch_steps
        samples_seen += epoch_seen

        val_loss = F.mse_loss(_predict(model, val_x, batch_size), val_y).item()
        if stop.check(model, val_loss, epoch):
            break

    fit = stop.restore(model, epoch)
    fit.update({
        "n_train": n_train,
        "steps_per_epoch": steps_per_epoch,
        "max_optimizer_steps": steps_per_epoch * settings["epochs"],
        "optimizer_steps": optimizer_steps,
        "samples_seen": samples_seen,
        "best_checkpoint_optimizer_steps": fit["best"] * steps_per_epoch,
    })
    return model, fit


def _regression_scores(truth, pred):
    error = truth - pred
    sse = np.square(error).sum()
    sst = np.square(truth - truth.mean()).sum() if np.ptp(truth) > 0 else 0
    return {"MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt(sse / len(truth))),
            "R2": float(1 - sse / sst) if sst > 0 else None}


def _gain(real, augmented):
    return {
        "MAE": real["MAE"] - augmented["MAE"],
        "RMSE": real["RMSE"] - augmented["RMSE"],
        "R2": augmented["R2"] - real["R2"] if real["R2"] is not None else None,
    }


def soft_sensor_augmentation(train, val, test, synthetic, targets, names, settings, device):
    """Real-only vs full real-plus-synthetic epoch training."""
    rng = np.random.default_rng(settings.get("subset_seed", settings["seeds"][0]))
    val = val[rng.permutation(len(val))]
    test = test[rng.permutation(len(test))]
    train, val, test_data, synthetic_data = [
        tuple(_tensor(item, device) for item in soft_sensor_arrays(data, targets))
        for data in (train, val, test, synthetic)
    ]
    augmented = tuple(torch.cat((real, generated), dim=0)
                      for real, generated in zip(train, synthetic_data))
    n_real, n_syn = len(train[0]), len(synthetic_data[0])
    if n_real < 1 or n_syn < 1:
        raise ValueError("Full augmentation requires real and synthetic training windows")
    if len(augmented[0]) != n_real + n_syn or len(augmented[1]) != n_real + n_syn:
        raise RuntimeError("Augmented X/Y size mismatch")
    batch_size = settings["batch_size"]
    truth = test[:, targets, -1]
    persistence = test[:, targets, -2]
    regimes = {"real_only": train, "real_plus_synthetic": augmented}
    per_seed = []
    for seed in settings["seeds"]:
        scores, fit_records = {}, {}
        for regime, data in regimes.items():
            model, record = _fit_sensor(data, val, settings, seed, device)
            fit_records[regime] = record
            record["real_samples_seen"] = n_real * record["completed"]
            record["synthetic_samples_seen"] = (
                n_syn * record["completed"] if regime == "real_plus_synthetic" else 0
            )
            pred = _predict(model, test_data[0], batch_size).cpu().numpy()
            scores[regime] = {
                name: _regression_scores(truth[:, i], pred[:, i])
                for i, name in enumerate(names)
            }
        scores["gain"] = {
            name: _gain(scores["real_only"][name], scores["real_plus_synthetic"][name])
            for name in names
        }
        per_seed.append({"seed": seed, "validation_fit_epochs": fit_records, **scores})

    steps = {name: (len(data[0]) + batch_size - 1) // batch_size
             for name, data in regimes.items()}
    return {
        "training_protocol": "full_dataset_per_epoch",
        "target_metrics": {
            name: {
                **{regime: {
                    metric: summarize([row[regime][name][metric] for row in per_seed])
                    for metric in ("MAE", "RMSE", "R2")
                } for regime in (*regimes, "gain")},
                "persistence": _regression_scores(truth[:, i], persistence[:, i]),
            } for i, name in enumerate(names)
        },
        "per_seed": per_seed,
        "n_real_train": n_real,
        "n_synthetic_train": n_syn,
        "n_augmented_train": n_real + n_syn,
        "n_validation": len(val[0]),
        "n_test": len(test),
        "steps_per_epoch": steps,
        "max_optimizer_steps_per_fit": {
            name: count * settings["epochs"] for name, count in steps.items()
        },
    }
