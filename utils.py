import torch
import numpy as np
import time
from torch.utils.data import DataLoader

def debug(msg, start_time):
    '''
    Prints debug messages with a timestamp
    '''
    elapsed = time.perf_counter() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"[{minutes}m{seconds}s] {msg}")

def inference(
        dataset,
        batch_size,
        num_workers,
        device,
        feature_extractor=None,
        head=None,
        report_interval=50
        ):

    # Create dataloader
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False
    )

    # General list structure to store components of model
    model = [feature_extractor, head]
    model = [component for component in model if component is not None]

    # Move model to GPU
    for component in model:
        component.to(device)
        component.eval()

    # If doing feature extraction, initialise list of output features
    if head is None:
        features = []

    # Main forward pass
    num_correct = 0
    with torch.no_grad():
        for batch_idx, (batch_inputs, batch_labels) in enumerate(loader):

            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)

            if feature_extractor is not None:
                batch_inputs = feature_extractor(batch_inputs)
                if head is None:
                    batch_inputs = batch_inputs.detach().cpu().numpy()
                    features.append(batch_inputs)

            if head is not None:
                batch_outputs = head(batch_inputs)
                batch_pred_classes = torch.argmax(batch_outputs, dim=-1)
                num_correct += torch.sum(batch_pred_classes == batch_labels)             

            if report_interval is not None:
                if (batch_idx + 1) % report_interval == 0:
                    print(f"Processed {batch_idx + 1}/{len(loader)} batches")

    if head is None:
        return np.concatenate(features)

    # Compute accuracy
    num_examples = len(dataset.labels)
    acc = num_correct / num_examples

    return acc

def training(
        dataset,
        batch_size,
        num_workers,
        device,
        num_epochs,
        feature_lr,
        head_lr,
        weight_decay,
        feature_extractor=None,
        head=None,
        report_interval=50
        ):

    # Create dataloader
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True
    )

    # General list structure to store components of model
    model = [feature_extractor, head]
    model = [component for component in model if component is not None]

    # Move model to GPU
    for component in model:
        component.to(device)
        component.eval()

    # Define loss function and optimisers (separate for feature extractor / probe)
    loss_fn = torch.nn.CrossEntropyLoss()
    if feature_extractor is not None:
        ft_optimiser = torch.optim.Adam(feature_extractor.parameters(), lr=feature_lr, weight_decay=weight_decay)
    optimiser = torch.optim.Adam(head.parameters(), lr=head_lr, weight_decay=weight_decay)

    # Main training loop
    epoch_losses = []
    mini_batch_losses = []
    for epoch_idx, epoch in enumerate(range(num_epochs)):

        print(f"--- EPOCH {epoch_idx + 1}/{num_epochs} ---")

        batch_losses = []

        for batch_idx, (batch_features, batch_labels) in enumerate(loader):

            if feature_extractor is not None:
                ft_optimiser.zero_grad()
            optimiser.zero_grad()
 
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            if feature_extractor is not None:
                batch_features = feature_extractor(batch_features)

            batch_outputs = head(batch_features)

            loss = loss_fn(batch_outputs, batch_labels)
            loss.backward()

            if feature_extractor is not None:
                ft_optimiser.step()
            optimiser.step()

            batch_losses.append(loss.item())

            if report_interval is not None:
                if (batch_idx + 1) % report_interval == 0:
                    print(f"Processed {batch_idx + 1}/{len(loader)} batches")
                    mini_batch_mean_loss = torch.mean(torch.tensor(batch_losses)[batch_idx + 1 - report_interval:])
                    mini_batch_losses.append(mini_batch_mean_loss)

        batch_losses = torch.tensor(batch_losses)
        epoch_mean_loss = torch.mean(batch_losses)
        epoch_losses.append(epoch_mean_loss)

    return model, epoch_losses, mini_batch_losses
