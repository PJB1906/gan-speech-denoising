import numpy as np
import pytest
import torch

from speech_gan import SAMPLE_RATE
from speech_gan.attention import SpectralEnhancer
from speech_gan.metrics import measure, summarize
from speech_gan.model import Discriminator, Generator, MultiResolutionSTFT


def signal(seconds=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(int(SAMPLE_RATE * seconds))).astype(np.float32)


@pytest.mark.parametrize("length", [16000, 16001, 20000])
def test_generator_keeps_the_input_length(length):
    noisy = torch.randn(2, 1, length) * 0.1
    assert Generator()(noisy).shape == noisy.shape


def test_discriminator_returns_one_score_per_patch():
    clip = torch.zeros(2, 1, 16384)
    scores = Discriminator()(clip, clip)
    assert scores.shape[:2] == (2, 1) and scores.shape[-1] > 1


def test_spectral_loss_is_zero_for_identical_audio():
    clip = torch.randn(2, 1, 16000) * 0.1
    assert MultiResolutionSTFT()(clip, clip).item() == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("use_convolution", [False, True])
def test_untrained_enhancer_passes_audio_through(use_convolution):
    torch.manual_seed(0)
    noisy = torch.randn(1, 1, 16000) * 0.1
    with torch.inference_mode():
        estimate = SpectralEnhancer(use_convolution).eval()(noisy)
    assert torch.allclose(estimate, noisy, atol=1e-3)


def test_both_attention_models_start_from_the_same_weights():
    torch.manual_seed(0)
    plain = SpectralEnhancer(False).state_dict()
    torch.manual_seed(0)
    convolved = SpectralEnhancer(True).state_dict()
    assert all(torch.equal(value, convolved[key]) for key, value in plain.items())


def test_si_sdr_ignores_volume_and_drops_with_noise():
    clean = signal()
    _, louder = measure(clean, 2 * clean)
    _, noisy = measure(clean, clean + signal(seed=1))
    assert louder > 60
    assert noisy == pytest.approx(0, abs=0.5)


def test_measure_rejects_non_finite_audio():
    with pytest.raises(ValueError):
        measure(signal(), np.full(SAMPLE_RATE, np.nan, dtype=np.float32))


def test_summary_skips_missing_scores():
    rows = [
        {"stoi": 0.8, "si_sdr_db": None, "inference_s": None, "duration_s": 1.0},
        {"stoi": None, "si_sdr_db": 10.0, "inference_s": None, "duration_s": 1.0},
    ]
    summary = summarize(rows)
    assert (summary["clips"], summary["stoi"], summary["stoi_count"], summary["si_sdr_db"]) == (2, 0.8, 1, 10.0)
    assert "median_inference_ms" not in summary
