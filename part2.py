print("Importing...")

import time
start_time = time.perf_counter()

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import math
import numpy as np
import einops
from pathlib import Path
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
from DIT import DiT

from utils import debug
import os
import argparse
from datetime import datetime

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'

debug("Finished importing.", start_time)

# ============================================================================
# CONFIGURATION
# ============================================================================
IMAGE_SIZE = 32
PATCH_SIZE = 4
DIM = 256
DEPTH = 4
HEADS = 4
MLP_RATIO = 4.0
CHANNELS = 1
BATCH_SIZE = 128
EPOCHS = 40
LR = 3e-4
T = 500
device = "cuda"

NUM_CLASSES = 10

parser = argparse.ArgumentParser()
parser.add_argument('--conditional_generation', action="store_true", default=False)
parser.add_argument('--cfg', action="store_true", default=False)
parser.add_argument('--cfg_scale', action="store", default=1, type=int)
args = parser.parse_args()

print("Args:", args)

# ============================================================================
# DDPM UTILS
# ============================================================================


def get_ddpm_schedule(T):
    betas = torch.linspace(1e-4, 0.03, T).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


def forward_diffusion(x0, t, alphas_cumprod):
    ### YOUR CODE STARTS HERE ###
    # Your code should compute xt at timestep t, and also return the noise

    '''
    Compute xt at timestep t, and also return noise
    
    :param x0: (B x C x H x W)
    :param t: (B x 1)
    :param alphas_cumprod: (T x 1)
    '''

    # Get batch size
    bsz = x0.shape[0]

    # Reshape alphas_cumprod[t]
    alphas_cumprod_t = alphas_cumprod[t].view(bsz, 1, 1, 1) # (B x 1 x 1 x 1)

    # Generate noise from standard normal (same shape as batch of images)
    noise = torch.randn(bsz, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device) # (B x C x H x W)

    # Compute xt from x0 and accumulated noise
    xt = torch.sqrt(alphas_cumprod_t) * x0 + torch.sqrt(1 - alphas_cumprod_t) * noise  # (B x C x H x W)
    
    ### YOUR CODE ENDS HERE ###
    return xt, noise


@torch.no_grad()
def sample_ddpm(net, T, bsz, betas, alphas, alphas_cumprod, num_snapshots=10):
    net.eval()

    # sample the initial noise
    x = torch.randn(bsz, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device)

    # Identify which timesteps to save for the visualization grid
    snapshot_indices = torch.linspace(T - 1, 0, num_snapshots).long()
    snapshots = []

    for t in reversed(range(T)):

        ### YOUR CODE STARTS HERE ###
        # Your code should compute xt at timestep t

        # Sample z from standard normal (unless final timestep, in which case set z = 0)
        if t > 1:
            z = torch.randn(bsz, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device)
        else:
            z = torch.zeros(bsz, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device)

        # Set standard deviation for reverse/sampling process for this timestep (suggested in paper as optimal for x0 ~ N(0, I))
        sigma = torch.sqrt(betas[t]) # scalar

        # Set mean (mu) for reverse/sampling process for this timestep (parameterised using DiT net)
        A_t = 1 / torch.sqrt(alphas[t]) # scalar
        B_t = betas[t] / torch.sqrt(1 - alphas_cumprod[t]) # scalar
        if args.cfg:
            labels = torch.tensor([i % NUM_CLASSES for i in range(bsz)], device=device)
            pred_noise = net.forward_with_cfg(x, torch.tensor(t, device=device).unsqueeze(0), labels, cfg_scale=torch.tensor(args.cfg_scale))
        elif args.conditional_generation:
            labels = torch.tensor([i % NUM_CLASSES for i in range(bsz)], device=device)
            pred_noise = net(x, torch.tensor(t, device=device).unsqueeze(0), labels)
        else:
            pred_noise = net(x, torch.tensor(t, device=device).unsqueeze(0))
        mu = A_t * (x - B_t * pred_noise) # (B x C x H x W)

        # Compute x[t-1]
        x = mu + sigma * z  # (B x C x H x W)

        ### YOUR CODE ENDS HERE ###

        if t in snapshot_indices:
            snapshots.append(x.cpu())

    # Return shape: (num_snapshots, bsz, C, H, W)
    return torch.stack(snapshots)


def visualize_forward_diffusion(dataloader, alphas_cumprod, n_steps=10):
    # Get a batch of real images
    images, _ = next(iter(dataloader))
    images = images[:8]

    # Select timesteps to show (0 to T-1)
    indices = torch.linspace(0, T - 1, n_steps).long()

    cols = []
    for t in indices:
        t_batch = torch.full((images.shape[0],), t, dtype=torch.long)
        # Apply the forward diffusion
        xt, _ = forward_diffusion(images.to(device), t_batch.to(device), alphas_cumprod)
        cols.append(xt.cpu())

    # Stack and rearrange: (Steps, Batch, C, H, W) -> (Batch * Steps, C, H, W)
    result = torch.stack(cols, dim=1)
    result = einops.rearrange(result, "b t c h w -> (b t) c h w")

    grid = vutils.make_grid(result, nrow=n_steps, normalize=True, value_range=(-1, 1))

    plt.figure(figsize=(15, 8))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.savefig(f"images/{config_dir_name}/{log_dir_name}/forward_diffusion_process.png", dpi=600)
    plt.show()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":

    debug("Starting MAIN...", start_time)

    if args.cfg:
        config_dir_name = f"cfg_{args.cfg_scale}"
    elif args.conditional_generation:
        config_dir_name = f"conditional_generation"
    else:
        config_dir_name = f"unconditional_generation"
    log_dir_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    Path(f"images/{config_dir_name}/{log_dir_name}").mkdir(parents=True, exist_ok=True)

    # 1. Data Setup
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )

    debug("Setting up model...", start_time)

    # 2. Model Setup
    net = DiT(
        input_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=CHANNELS,
        hidden_size=DIM,
        depth=DEPTH,
        num_heads=HEADS,
        mlp_ratio=MLP_RATIO,
        num_classes=NUM_CLASSES,
        learn_sigma=False,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in net.parameters()):,}")

    optimizer = optim.AdamW(net.parameters(), lr=LR)
    # get noise schedule parameters
    betas, alphas, alphas_cumprod = get_ddpm_schedule(T)

    # Visualize the forward process before training
    visualize_forward_diffusion(dataloader, alphas_cumprod)

    # 3. Training Loop
    debug("Starting Training...", start_time)
    loss_history = []

    for epoch in range(EPOCHS):
        net.train()
        epoch_loss = 0
        for i, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            bsz = images.shape[0]

            # Sample random timesteps
            t = torch.randint(0, T, (bsz,), device=device).long()

            # Add noise
            xt, noise = forward_diffusion(images, t, alphas_cumprod)

            # Predict noise
            if args.cfg:
                labels = labels.to(device)
                pred_noise = net(xt, t, labels)
            elif args.conditional_generation:
                labels = labels.to(device)
                pred_noise = net(xt, t, labels)
            else:
                pred_noise = net(xt, t)

            # Use MSE loss
            loss = nn.functional.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

        # Inside the training loop:
        if (epoch + 5) % 5 == 0:
            num_samples = 8
            num_steps = 10  # How many steps of the process to show

            # Generate the trajectory
            # Shape: (num_steps, num_samples, C, H, W)
            traj = sample_ddpm(
                net, T, num_samples, betas, alphas, alphas_cumprod, num_steps
            )

            grid_ready = einops.rearrange(traj, "s b c h w -> b s c h w")
            grid_ready = einops.rearrange(grid_ready, "b s c h w -> (b s) c h w")

            # Create the grid
            grid = vutils.make_grid(
                grid_ready, nrow=num_steps, normalize=True, value_range=(-1, 1)
            )

            # Save the result
            vutils.save_image(grid, f"images/{config_dir_name}/{log_dir_name}/evolution_epoch_{epoch+1}.png")
            print(
                f"Epoch {epoch+1}: Saved generation grid to images/{config_dir_name}/{log_dir_name}/evolution_epoch_{epoch+1}.png"
            )

    # 4. Final Sampling & Visualization
    debug("Generating Final Samples...", start_time)

    if args.conditional_generation or args.cfg:

        trajectory = sample_ddpm(net, T, 5 * NUM_CLASSES, betas, alphas, alphas_cumprod)

        # Save the final result
        final_grid = vutils.make_grid(
            trajectory[-1], nrow=NUM_CLASSES, normalize=True, value_range=(-1, 1)
        )
        vutils.save_image(final_grid, f"images/{config_dir_name}/{log_dir_name}/dit_mnist_final.png")

    else:

        trajectory = sample_ddpm(net, T, 16, betas, alphas, alphas_cumprod)

        # Save the final result
        final_grid = vutils.make_grid(
            trajectory[-1], nrow=4, normalize=True, value_range=(-1, 1)
        )
        vutils.save_image(final_grid, f"images/{config_dir_name}/{log_dir_name}/dit_mnist_final.png")

    # Save Loss Plot
    # plt.figure()
    plt.figure(figsize=(8, 6))
    plt.plot(loss_history)
    # plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"images/{config_dir_name}/{log_dir_name}/loss_curve.png", dpi=600)

    np.save(f"images/{config_dir_name}/{log_dir_name}/loss_history.npy", np.array(loss_history))

    print("Done! Check the 'images' folder.")
