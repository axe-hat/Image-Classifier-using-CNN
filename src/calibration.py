"""Confidence calibration: temperature scaling and the expected calibration error (ECE).

A network trained with label smoothing (as this one is) tends to report confidences that do not match how often it
is right. Temperature scaling divides the logits by one number T, fitted on the validation split by minimizing the
negative log-likelihood. Predictions (the argmax) do not change; only the confidences do. See Guo et al., "On
Calibration of Modern Neural Networks" (ICML 2017).
"""

from typing import Dict

import torch
import torch.nn.functional as F

MIN_TEMPERATURE, MAX_TEMPERATURE = 0.05, 20.0


def negative_log_likelihood(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> float:
    """Mean cross-entropy of the temperature-scaled logits."""
    return F.cross_entropy(logits.float() / temperature, labels).item()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    """The temperature T that minimizes the NLL of softmax(logits / T) on held-out data.

    T is optimized in log space (so it stays positive) with L-BFGS and clamped to a sane range. T > 1 softens an
    over-confident model, T < 1 sharpens an under-confident one."""
    if logits.ndim != 2 or logits.shape[0] != labels.shape[0] or logits.shape[0] == 0:
        raise ValueError('need a non-empty (N, classes) logits tensor and N labels')
    logits, labels = logits.detach().float(), labels.detach().long()
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn='strong_wolfe')

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.exp().item())
    if not torch.isfinite(torch.tensor(temperature)):
        return 1.0
    return min(max(temperature, MIN_TEMPERATURE), MAX_TEMPERATURE)


def expected_calibration_error(probabilities: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """ECE in percent: the confidence of the top class is put into equal-width bins, and the gap between mean
    confidence and accuracy in each bin is averaged, weighted by how many predictions fall in it. 0 is perfect."""
    if probabilities.shape[0] == 0:
        return 0.0
    confidences, predictions = probabilities.max(dim=1)
    correct = predictions.eq(labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(())
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidences > lower) & (confidences <= upper)
        if in_bin.any():
            gap = (confidences[in_bin].mean() - correct[in_bin].mean()).abs()
            ece += gap * in_bin.float().mean()
    return 100.0 * ece.item()


def calibration_report(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> Dict[str, float]:
    """NLL, ECE and mean confidence of the logits at a temperature."""
    probabilities = torch.softmax(logits.float() / temperature, dim=1)
    return {
        'temperature': temperature,
        'nll': negative_log_likelihood(logits, labels, temperature),
        'ece': expected_calibration_error(probabilities, labels),
        'mean_confidence': 100.0 * probabilities.max(dim=1).values.mean().item(),
    }
