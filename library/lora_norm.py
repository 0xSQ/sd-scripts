"""Batched implementation of sd-scripts' LoRA weight norm cap."""

import torch


@torch.no_grad()
def apply_max_norm_regularization(network, max_norm_value, device):
    """Limits each effective LoRA update and returns the scaled count, mean and maximum."""
    # The SDXL and Anima trainers register each LoRA as a direct child in state_dict order.
    layers = [layer for layer in network.children() if hasattr(layer, "lora_down")]
    # Read the registered alphas together. A loaded checkpoint can override the original
    # alpha, so the module's cached scale alone cannot establish that a multiply is redundant.
    alphas = torch.stack([layer.alpha.to(device).reshape(()) for layer in layers]).tolist()
    groups = {}
    for index, (layer, alpha) in enumerate(zip(layers, alphas)):
        norm = _weight_norm(layer, alpha, device)
        groups.setdefault(norm.dtype, []).append((index, norm))

    # Transfer all scalar norms together. Keep the original CPU division and square root
    # in each layer's dtype, and report the unclamped norm for layers below the cap.
    norms = [0.0] * len(layers)
    keys_scaled = 0
    for group in groups.values():
        indices, values = zip(*group)
        raw = torch.stack(values).cpu()
        denominator = raw.clamp(min=max_norm_value / 2)
        ratios = denominator.clamp(max=max_norm_value) / denominator
        factors = (ratios**0.5).tolist()
        for i in (ratios != 1).nonzero().flatten().tolist():
            layer = layers[indices[i]]
            factor = factors[i]
            layer.lora_up.weight.mul_(factor)
            layer.lora_down.weight.mul_(factor)
            keys_scaled += 1
        for index, value in zip(indices, (raw * ratios).tolist()):
            norms[index] = value

    return keys_scaled, sum(norms) / len(norms), max(norms)


def _weight_norm(layer, alpha, device):
    # Preserve the original product and reduction order for deterministic training.
    down = layer.lora_down.weight.to(device)
    up = layer.lora_up.weight.to(device)
    if up.shape[2:] == (1, 1) and down.shape[2:] == (1, 1):
        delta = (up.squeeze(2).squeeze(2) @ down.squeeze(2).squeeze(2)).unsqueeze(2).unsqueeze(3)
    elif up.shape[2:] == (3, 3) or down.shape[2:] == (3, 3):
        delta = torch.nn.functional.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
    else:
        delta = up @ down
    if alpha != down.shape[0]:
        delta *= layer.alpha.to(device) / down.shape[0]
    return delta.norm()
