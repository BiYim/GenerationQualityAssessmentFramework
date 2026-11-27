"""Post-hoc sequence discrimination and soft-sensor augmentation metrics."""

from copy import deepcopy
from math import isfinite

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


def discriminator_split(synthetic_count, fractions, seed):
    """Shuffle and partition the discriminator's sampling units without overlap."""
    train_count = int(round(synthetic_count * fractions[0]))
    val_count = int(round(synthetic_count * fractions[1]))
    if min(train_count, val_count, synthetic_count - train_count - val_count) < 2:
        raise ValueError("Discrimination needs at least two ratio groups in each of train, validation and test")
    order = np.random.default_rng(seed).permutation(synthetic_count)
    train, val, test = np.split(order, [train_count, train_count + val_count])
    return {"train": train, "val": val, "test": test}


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


def timegan_discriminative(real, synthetic, settings, device):
    """Discriminate shuffled partitions of real training and generated windows."""
    real_train = real["train"]
    real_per_group, gen_per_group = settings.get("generation_ratio", (1, 3))
    # Complete groups preserve the configured ratio even when the input pools differ in size.
    group_count = min(len(real_train) // real_per_group, len(synthetic) // gen_per_group)
    split_seed = settings["subset_seed"]
    groups = discriminator_split(group_count, settings["synthetic_fractions"], split_seed)
    split_rng = np.random.default_rng(split_seed)
    real_order = split_rng.permutation(len(real_train))[:group_count * real_per_group]
    gen_order = split_rng.permutation(len(synthetic))[:group_count * gen_per_group]
    real_order = real_order.reshape(group_count, real_per_group)
    gen_order = gen_order.reshape(group_count, gen_per_group)
    real_indices = {key: real_order[group].ravel() for key, group in groups.items()}
    gen_indices = {key: gen_order[group].ravel() for key, group in groups.items()}
    real_x = {key: _tensor(real_train[indices].transpose(0, 2, 1), device) for key, indices in real_indices.items()}
    gen_x = {key: _tensor(synthetic[indices].transpose(0, 2, 1), device) for key, indices in gen_indices.items()}
    train_real, train_gen = real_x["train"], gen_x["train"]
    batch = settings["batch_size"]
    batch_groups = min(len(groups["train"]), max(1, 2 * batch // (real_per_group + gen_per_group)))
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
    return {
        "score": summarize([row["score"] for row in per_seed]),
        "per_seed": per_seed,
        "n_real": {key: len(real_x[key]) for key in groups},
        "n_synthetic": {key: len(gen_x[key]) for key in groups},
        "real_split_indices": {key: indices.tolist() for key, indices in real_indices.items()},
        "synthetic_split_indices": {key: indices.tolist() for key, indices in gen_indices.items()},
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


def _fit_sensor(train, val, settings, steps_per_epoch, seed, device):
    train_x, train_y = train
    val_x, val_y = val
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    model = SequenceGRU(train_x.shape[2], settings["hidden_size"], train_y.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    batch_size = settings["batch_size"]
    stop = _EarlyStopping(settings["patience"])
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=rng, device=device)
        for batch in order[:steps_per_epoch * batch_size].split(batch_size):
            loss = F.mse_loss(model(train_x[batch]), train_y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
        val_loss = F.mse_loss(_predict(model, val_x, batch_size), val_y).item()
        if stop.check(model, val_loss, epoch):
            break
    return model, stop.restore(model, epoch)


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
    """Estimate current quality under matched real-only and augmented training budgets."""
    rng = np.random.default_rng(settings.get("subset_seed", settings["seeds"][0]))
    val = val[rng.permutation(len(val))]
    test = test[rng.permutation(len(test))]
    train, val, test_data, synthetic_data = [
        tuple(_tensor(item, device) for item in soft_sensor_arrays(data, targets))
        for data in (train, val, test, synthetic)
    ]
    augmented = tuple(torch.cat((real, generated)) for real, generated in zip(train, synthetic_data))
    batch_size = settings["batch_size"]
    steps_per_epoch = (len(train[0]) + batch_size - 1) // batch_size
    truth = test[:, targets, -1]
    persistence = test[:, targets, -2]
    regimes = {"real_only": train, "real_plus_synthetic": augmented}
    per_seed = []
    for seed in settings["seeds"]:
        scores, fit_records = {}, {}
        for regime, data in regimes.items():
            model, fit_records[regime] = _fit_sensor(data, val, settings, steps_per_epoch, seed, device)
            fit_records[regime]["optimizer_steps"] = fit_records[regime]["completed"] * steps_per_epoch
            pred = _predict(model, test_data[0], batch_size).cpu().numpy()
            scores[regime] = {name: _regression_scores(truth[:, i], pred[:, i]) for i, name in enumerate(names)}
        scores["gain"] = {name: _gain(scores["real_only"][name], scores["real_plus_synthetic"][name])
                          for name in names}
        per_seed.append({"seed": seed, "validation_fit_epochs": fit_records, **scores})
    return {
        "target_metrics": {
            name: {
                **{regime: {metric: summarize([row[regime][name][metric] for row in per_seed])
                            for metric in ("MAE", "RMSE", "R2")}
                   for regime in (*regimes, "gain")},
                "persistence": _regression_scores(truth[:, i], persistence[:, i]),
            }
            for i, name in enumerate(names)
        },
        "per_seed": per_seed,
        "n_real_train": len(train[0]),
        "n_synthetic_train": len(synthetic_data[0]),
        "n_validation": len(val[0]),
        "n_test": len(test),
        "max_optimizer_steps_per_fit": steps_per_epoch * settings["epochs"],
    }
