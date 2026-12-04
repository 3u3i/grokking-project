import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import OneLayerTransformer

THRESHOLD = 0.99  # grokking threshold


def make_data(p, train_frac, seed):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    equals = torch.full_like(a, p)  # "=" token
    inputs = torch.stack([a, b, equals], dim=1)
    labels = (a + b) % p

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(p * p, generator=generator)
    n_train = int(train_frac * p * p)
    train, test = order[:n_train], order[n_train:]
    return inputs[train], labels[train], inputs[test], labels[test]


def loss_and_accuracy(model, inputs, labels):
    logits = model(inputs)
    loss = F.cross_entropy(logits.to(torch.float64), labels)  # float64 stability
    accuracy = (logits.argmax(dim=-1) == labels).float().mean()
    return loss, accuracy


def weight_norm(model):
    return math.sqrt(sum((w.detach() ** 2).sum().item() for w in model.parameters()))


def first_step_at_or_above(steps, values, threshold):
    return next((s for s, v in zip(steps, values) if v >= threshold), None)


def train(p, train_frac, weight_decay, lr, steps, seed, log_every, device, save_model=None):
    torch.manual_seed(seed)
    x_train, y_train, x_test, y_test = make_data(p, train_frac, seed)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    model = OneLayerTransformer(p=p).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98)
    )
    warmup = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 10)
    )  # linear warmup

    names = ["step", "train_loss", "test_loss", "train_acc", "test_acc", "weight_norm"]
    history = {name: [] for name in names}
    start = time.time()

    for step in range(steps + 1):
        train_loss, train_acc = loss_and_accuracy(model, x_train, y_train)  # full batch

        if step % log_every == 0:
            with torch.no_grad():
                test_loss, test_acc = loss_and_accuracy(model, x_test, y_test)
            row = [step, train_loss.item(), test_loss.item(), train_acc.item(),
                   test_acc.item(), weight_norm(model)]
            history["step"].append(step)
            for name, value in zip(names[1:], row[1:]):
                history[name].append(float(f"{value:.6g}"))

        if step == steps:
            break
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        warmup.step()

    memorised = first_step_at_or_above(history["step"], history["train_acc"], THRESHOLD)
    generalised = first_step_at_or_above(history["step"], history["test_acc"], THRESHOLD)
    summary = {
        "memorised_step": memorised,
        "generalised_step": generalised,
        "grokking_delay": None if memorised is None or generalised is None
        else generalised - memorised,
        "final_train_acc": history["train_acc"][-1],
        "final_test_acc": history["test_acc"][-1],
        "seconds": round(time.time() - start, 1),
    }
    if save_model:
        save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_model)
    return history, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=113)
    parser.add_argument("--train-frac", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-model", type=Path, default=None,
                        help="save trained weights")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    print(f"Training on {device}: {config}", flush=True)

    history, summary = train(args.p, args.train_frac, args.weight_decay, args.lr,
                             args.steps, args.seed, args.log_every, device, args.save_model)
    print(f"Done: {summary}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"config": config, "summary": summary, "history": history}, f)


if __name__ == "__main__":
    main()
