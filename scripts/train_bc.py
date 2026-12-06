"""Train a BC policy on LeRobotDataset v3 with image/proprio inputs."""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from model import BCPolicy


def _predict(model, obs, proprio):
    # Keep the image-only positional contract for older policies and tests.
    if proprio is None:
        return model(obs)
    return model(obs=obs, proprio=proprio)


def train_step(model, optimizer, obs_batch, action_batch, proprio_batch=None):
    optimizer.zero_grad()
    pred = _predict(model, obs_batch, proprio_batch)
    loss = nn.functional.mse_loss(pred, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--obs_mode", choices=["image", "both", "proprio"], default="image")
    parser.add_argument("--proprio_encoder_type", choices=["mlp", "identity"], default="mlp")
    return parser.parse_args()


class EpisodeDataset(Dataset):
    def __init__(self, data_dir, obs_mode="image"):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        if obs_mode not in {"image", "both", "proprio"}:
            raise ValueError(f"Unknown obs_mode: {obs_mode}")
        self.obs_mode = obs_mode
        self.dataset = LeRobotDataset(repo_id="local/practice4", root=data_dir,
                                      video_backend="torchcodec")
        print(f"Loaded {self.dataset.meta.total_episodes} episodes, {len(self)} steps from {data_dir}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Proprio-only can read tabular data without decoding an unused video.
        table = getattr(self.dataset, "hf_dataset", None)
        sample = table[idx] if self.obs_mode == "proprio" and table is not None else self.dataset[idx]
        result = {"action": torch.as_tensor(sample["action"], dtype=torch.float32)}
        if self.obs_mode in {"image", "both"}:
            result["image"] = torch.as_tensor(sample["observation.images.front"], dtype=torch.float32)
        if self.obs_mode in {"proprio", "both"}:
            result["proprio"] = torch.as_tensor(sample["observation.proprio"], dtype=torch.float32)
        return result


def compute_proprio_stats(dataset):
    """Population mean/std over train frames, without decoding RGB if possible."""
    table = getattr(getattr(dataset, "dataset", None), "hf_dataset", None)
    if table is not None and "observation.proprio" in table.column_names:
        column = table.select_columns(["observation.proprio"]).with_format("numpy")[:]["observation.proprio"]
        values = torch.as_tensor(np.asarray(column), dtype=torch.float32)
    else:
        values = torch.stack([dataset[i]["proprio"] for i in range(len(dataset))]).float()
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 16:
        raise ValueError("Expected nonempty proprio data of shape (N,16).")
    return values.mean(dim=0), values.std(dim=0, unbiased=False)


def _batch_to_device(batch, device):
    obs = batch.get("image")
    proprio = batch.get("proprio")
    return (obs.to(device) if obs is not None else None,
            proprio.to(device) if proprio is not None else None,
            batch["action"].to(device))


def evaluate(model, eval_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in eval_loader:
            obs, proprio, actions = _batch_to_device(batch, device)
            total_loss += criterion(_predict(model, obs, proprio), actions).item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    train_dataset = EpisodeDataset(args.train_dir, obs_mode=args.obs_mode)
    eval_dataset = EpisodeDataset(args.eval_dir, obs_mode=args.obs_mode)
    use_image = args.obs_mode in {"image", "both"}
    use_proprio = args.obs_mode in {"proprio", "both"}
    mean, std = compute_proprio_stats(train_dataset) if use_proprio else (None, None)
    if use_proprio:
        print("Proprio mean:", mean.tolist())
        print("Proprio std:", std.tolist())
    pin = device == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=pin)
    if len(train_loader) == 0 or len(eval_loader) == 0:
        raise ValueError("Not enough frames for training/evaluation.")
    model = BCPolicy(action_dim=8, use_image=use_image, use_proprio=use_proprio,
                     proprio_mean=mean, proprio_std=std,
                     proprio_encoder_type=args.proprio_encoder_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    best_eval_loss = float("inf")
    best_epoch = 0

    def save_checkpoint(filename, epoch, train_loss, eval_loss):
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "eval_loss": eval_loss,
                    "train_loss": train_loss, "obs_mode": args.obs_mode,
                    "proprio_encoder_type": args.proprio_encoder_type},
                   os.path.join(ckpt_dir, filename))

    print(f"\nОбучение: {args.exp_name} | obs_mode: {args.obs_mode} | proprio_encoder: {args.proprio_encoder_type}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}\n")
    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            train_loss_sum = 0.0
            n_batches = 0
            for batch in train_loader:
                obs, proprio, actions = _batch_to_device(batch, device)
                train_loss_sum += train_step(model, optimizer, obs, actions, proprio_batch=proprio)
                n_batches += 1
            train_loss = train_loss_sum / max(n_batches, 1)
            eval_loss = evaluate(model, eval_loader, criterion, device)
            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("eval/loss", eval_loss, epoch)
            writer.flush()
            if eval_loss < best_eval_loss:
                best_eval_loss, best_epoch = eval_loss, epoch
                save_checkpoint("best.pt", epoch, train_loss, eval_loss)
            print(f"Epoch {epoch:3d}/{args.epochs} | train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | {time.time()-t0:.0f}s")
        save_checkpoint("last.pt", args.epochs, train_loss, eval_loss)
    finally:
        writer.close()
    print(f"\nCheckpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
