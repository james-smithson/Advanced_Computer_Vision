print("Starting imports...")

import time
start_time = time.perf_counter()

import numpy as np
import matplotlib.pyplot as plt

from representations import (
    create_feature_extractor,
    visualize_samples,
    FeaturesDataset,
    visualize_features_tsne,
    train_linear_probe,
    train_finetune_probe,
    evaluate_linear,
    evaluate_finetune,
    plot_losses,
    plot_all_losses,
)

from utils import debug

debug("Finished importing.", start_time)

device = "cuda:0"

feature_extractors = {
    "clip": create_feature_extractor("vit_base_patch16_clip_224", "openai", device=device),
    "dino": create_feature_extractor("vit_base_patch16_224", "dino", device=device),
    "mae":  create_feature_extractor("vit_base_patch16_224", "mae", device=device),
}

debug("Finished creating feature extractors.", start_time)

# Visualise some samples
visualize_samples("photo_val", seed=0)

debug("Finished visualising samples.", start_time)

# Extract features for training set
train_features_datasets = {}
for method_name, fx in feature_extractors.items():
    debug(f"Extracting features for training set using {method_name}...", start_time)
    train_features_datasets[method_name] = FeaturesDataset.create(
        "photo_train", fx, device=device
    )
    assert train_features_datasets[method_name].features.shape[0] == 13000
    assert train_features_datasets[method_name].features.ndim == 2

# Visualize features using t-SNE
for method_name in feature_extractors.keys():
    debug(f"Visualizing features for {method_name}...", start_time)
    visualize_features_tsne(
        train_features_datasets[method_name],
        title=f"Features t-SNE ({method_name})"
    )

# Linear probe training
linear_probes = {}
all_losses = {}
for method_name in feature_extractors.keys():
    debug(f"Training linear probe for {method_name}...", start_time)
    linear_probes[method_name], losses, mini_batch_losses = train_linear_probe(
        train_features_datasets[method_name], device=device
    )
    plot_losses(losses, f"{method_name}_lp")
    all_losses[f"{method_name}_linear_probe"] = losses
plot_all_losses(all_losses, "lp_training_loss_curves")

# Evaluate linear probes on photo_val (implement evaluate_linear from scratch)
for method_name, probe in linear_probes.items():
    val_feats = FeaturesDataset.create("photo_val", feature_extractors[method_name], device=device)
    acc = evaluate_linear(probe, val_feats, device=device)
    debug(f"{method_name} linear probe photo-val accuracy: {acc:.4f}", start_time)

# Finetune probe training (init from linear probe)
finetuned_models = {}
all_mini_batch_ft_losses = {}
for method_name, fx in feature_extractors.items():
    debug(f"Fine-tuning {method_name} (init from linear probe)...", start_time)
    finetuned_models[method_name], ft_losses, mini_batch_ft_losses = train_finetune_probe(
        "photo_train",
        fx,
        pretrained_linear_probe=linear_probes[method_name],
        device=device,
    )
    plot_losses(ft_losses, f"{method_name}_finetune")
    all_mini_batch_ft_losses[f"{method_name}_finetune"] = mini_batch_ft_losses
plot_all_losses(all_mini_batch_ft_losses, "finetune_mini_batch_training_loss_curves")

# Evaluate finetuned models on photo_val (implement evaluate_finetune from scratch)
for method_name, fx in feature_extractors.items():
    debug(f"Evaluating {method_name} finetuned model...", start_time)
    acc = evaluate_finetune(finetuned_models[method_name], "photo_val", fx, device=device)
    debug(f"{method_name} finetune photo-val accuracy: {acc:.4f}", start_time)

debug("Finished CW part 1.", start_time)
