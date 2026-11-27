"""Client and server updates for FedJQCD with dual residual feedback."""
# Adapted from the upstream FedJQCD runner and modified for this standalone repository.

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader


@torch.no_grad()
def quantize_dequantize(vector: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Simulate asymmetric min-max quantization with stochastic rounding."""
    # The final group uses its own range, excluding any padding.
    group_size = min(group_size, vector.numel())
    full_length = (vector.numel() // group_size) * group_size
    groups = vector[:full_length].reshape(-1, group_size)
    tail = vector[full_length:]
    levels = (1 << bits) - 1

    def reconstruct(values):
        low = values.amin(dim=-1, keepdim=True)
        high = values.amax(dim=-1, keepdim=True)
        scale = (high - low) / levels
        safe_scale = torch.where(scale > 0, scale, 1.0)
        position = ((values - low) / safe_scale).clamp(0, levels)
        floor = position.floor()
        codes = floor + (torch.rand_like(position) < position - floor)
        return low + codes * scale

    restored = reconstruct(groups).flatten()
    if tail.numel():
        restored = torch.cat((restored, reconstruct(tail.unsqueeze(0)).flatten()))
    return restored


def with_feedback(delta, residual, bits, group_size, *, enabled=True):
    if not enabled:
        return quantize_dequantize(delta, bits, group_size), torch.zeros_like(residual)

    corrected = delta + residual
    reconstructed = quantize_dequantize(corrected, bits, group_size)
    return reconstructed, corrected - reconstructed


@dataclass(frozen=True)
class ClientUpdate:
    model_delta: torch.Tensor
    control_delta: torch.Tensor
    loss: float


class Client:
    def __init__(self, model: nn.Module, loader: DataLoader):
        self.model = deepcopy(model)
        self.loader = loader
        parameters = parameters_to_vector(model.parameters()).detach()
        self.control = torch.zeros_like(parameters)
        self.model_residual = torch.zeros_like(parameters)
        self.control_residual = torch.zeros_like(parameters)

    def train(self, weights, global_control, *, epochs, lr, bits, group_size,
              control_bits=None, control_group_size=None, use_ef=True, ef_control=True):
        control_bits = bits if control_bits is None else control_bits
        control_group_size = group_size if control_group_size is None else control_group_size
        self.model.train()
        with torch.no_grad():
            vector_to_parameters(weights.clone(), self.model.parameters())

        # The upstream runner simulates a quantized control broadcast at each client.
        received_control = quantize_dequantize(global_control, control_bits, control_group_size)
        correction = received_control - self.control
        device = weights.device
        loss_sum = 0.0
        steps = 0

        for _ in range(epochs):
            for inputs, labels in self.loader:
                self.model.zero_grad(set_to_none=True)
                logits = self.model(inputs.to(device))
                loss = nn.functional.cross_entropy(logits, labels.to(device))
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite client loss.")
                loss.backward()
                with torch.no_grad():
                    offset = 0
                    for parameter in self.model.parameters():
                        end = offset + parameter.numel()
                        correction_slice = correction[offset:end].view_as(parameter)
                        parameter.sub_(lr * (parameter.grad + correction_slice))
                        offset = end
                loss_sum += loss.item()
                steps += 1

        if steps == 0:
            raise ValueError("Local training requires at least one batch.")

        model_delta = parameters_to_vector(self.model.parameters()).detach() - weights
        next_control = self.control - received_control - model_delta / (lr * steps)
        uploaded_model, model_residual = with_feedback(
            model_delta, self.model_residual, bits, group_size, enabled=use_ef
        )
        uploaded_control, control_residual = with_feedback(
            next_control - self.control, self.control_residual, control_bits, control_group_size,
            enabled=ef_control,
        )
        self.model_residual = model_residual
        self.control_residual = control_residual
        self.control = self.control + uploaded_control
        return ClientUpdate(uploaded_model, uploaded_control, loss_sum / steps)


class Server:
    def __init__(self, model: nn.Module, total_clients: int):
        self.model = model
        self.total_clients = total_clients
        self.control = torch.zeros_like(self.weights)

    @property
    def weights(self):
        return parameters_to_vector(self.model.parameters()).detach()

    @torch.no_grad()
    def step(self, updates: list[ClientUpdate], lr: float):
        count = len(updates)
        if not 0 < count <= self.total_clients:
            raise ValueError("Expected between one and total_clients client updates.")
        model_mean = torch.stack([update.model_delta for update in updates]).mean(dim=0)
        control_mean = torch.stack([update.control_delta for update in updates]).mean(dim=0)
        next_weights = self.weights + lr * model_mean
        next_control = self.control + (count / self.total_clients) * control_mean
        if not torch.isfinite(next_weights).all() or not torch.isfinite(next_control).all():
            raise FloatingPointError("Non-finite server update.")
        vector_to_parameters(next_weights, self.model.parameters())
        self.control = next_control
