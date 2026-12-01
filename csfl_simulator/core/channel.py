"""Massive MIMO channel noise simulation for Federated Distillation.

Implements the mMIMO uplink/downlink noise model from:
  Mu et al., "Federated Distillation in Massive MIMO Networks",
  IEEE TCCN, vol. 10, no. 4, Aug 2024.

ZF (zero-forcing) approach at the base station.  Noise variances are derived
from Eqs. 16, 22, 23d and Appendix A of the paper.
"""
from __future__ import annotations
import math
import hashlib
import numpy as np
import torch


def fd_seed(seed: int, stream: str, *indices: int) -> int:
    """Independent deterministic random streams without changing global RNG state."""
    key = ":".join(map(str, (seed, stream, *indices))).encode("ascii")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") >> 1


class MIMOChannel:
    """Simulates mMIMO uplink/downlink impairments on logit transmissions.

    Parameters:
        n_bs:      Number of base-station antennas  (N_BS, paper default 64)
        n_device:  Number of antennas per device     (N_D, paper default 1)
        ul_snr_db: Uplink   SNR in dB               (paper default -8)
        dl_snr_db: Downlink SNR in dB               (paper default -20)
        quantization_bits: Uniform quantization bits (paper default 8)
        combining: Combining / detection scheme at the BS. "zf" (zero-forcing,
            paper default) gives exact interference cancellation but amplifies noise
            as N_D/(2*SNR*N_BS). "mmse" (minimum-mean-squared-error) attenuates
            the same noise by a 1/(1 + 1/(SNR*N_BS)) factor (see paper §VI-C),
            becoming equivalent to ZF in the high-SNR regime.
    """

    def __init__(
        self,
        n_bs: int = 64,
        n_device: int = 1,
        ul_snr_db: float = -8.0,
        dl_snr_db: float = -20.0,
        quantization_bits: int = 8,
        combining: str = "zf",
        mimo_shadow_db: float = 0.0,
        mimo_temporal_rho: float = 0.0,
        spatial_zf_dl: bool = False,
    ):
        self.n_bs = n_bs
        self.n_device = n_device
        self.ul_snr_db = ul_snr_db
        self.dl_snr_db = dl_snr_db
        self.quantization_bits = quantization_bits
        self.combining = (combining or "zf").lower()
        if self.combining not in ("zf", "mmse"):
            raise ValueError(f"Unknown combining scheme: {combining!r}. Use 'zf' or 'mmse'.")
        self.mimo_shadow_db = float(mimo_shadow_db)
        self.mimo_temporal_rho = float(mimo_temporal_rho)
        if not (0.0 <= self.mimo_temporal_rho <= 1.0):
            raise ValueError("mimo_temporal_rho must be between 0.0 and 1.0")
        self.spatial_zf_dl = bool(spatial_zf_dl)
        self._last_diag_inv_gram = {}

    def init_wireless_state(self, total_clients: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if self.mimo_shadow_db > 0:
            zeta = np.random.default_rng(fd_seed(seed, "mimo-shadow")).normal(0.0, self.mimo_shadow_db, size=total_clients)
            beta = 10.0 ** (zeta / 10.0)
            beta = beta * float(np.mean(1.0 / beta))
        else:
            beta = np.ones(total_clients, dtype=np.float64)
        h_tilde = np.empty((total_clients, self.n_bs), dtype=np.complex128)
        for cid in range(total_clients):
            rng = np.random.default_rng(fd_seed(seed, "uplink-init", cid))
            real, imag = rng.standard_normal((2, self.n_bs))
            h_tilde[cid] = (real + 1j * imag) / math.sqrt(2)
        return beta, h_tilde

    def step_channels(self, h_tilde_prev: np.ndarray, beta: np.ndarray, seed: int, round_idx: int) -> tuple[np.ndarray, np.ndarray]:
        total_clients = len(beta)
        h_tilde_new = np.empty((total_clients, self.n_bs), dtype=np.complex128)
        for cid in range(total_clients):
            rng = np.random.default_rng(fd_seed(seed, "uplink-channel", round_idx, cid))
            real, imag = rng.standard_normal((2, self.n_bs))
            w = (real + 1j * imag) / math.sqrt(2)
            if self.mimo_temporal_rho <= 0.0:
                h_tilde_new[cid] = w
            else:
                h_tilde_new[cid] = self.mimo_temporal_rho * h_tilde_prev[cid] + math.sqrt(1.0 - self.mimo_temporal_rho ** 2) * w
        h_full = h_tilde_new * np.sqrt(beta)[:, None]
        return h_tilde_new, h_full

    # ------------------------------------------------------------------
    # Quantization
    # ------------------------------------------------------------------

    def quantize(self, logits: torch.Tensor) -> torch.Tensor:
        """Uniform mid-tread quantization to *quantization_bits* bits.

        Adds quantization error whose variance is approximately Delta^2 / 12
        where Delta = (max - min) / (2^bits - 1).
        """
        qmin = logits.min()
        qmax = logits.max()
        n_levels = 2 ** self.quantization_bits - 1
        if n_levels == 0 or (qmax - qmin).item() < 1e-12:
            return logits.clone()
        scale = (qmax - qmin) / n_levels
        return torch.round((logits - qmin) / scale) * scale + qmin

    # ------------------------------------------------------------------
    # Uplink noise  (Eq. 16)
    # ------------------------------------------------------------------

    def uplink_noise(self, logits: torch.Tensor) -> torch.Tensor:
        r"""Add ZF estimation noise for the uplink channel.

        From Eq. 16 of the paper, after ZF processing at the BS the
        estimated logits are:
            \hat{Z}_t = Z_t + \omega_{t,UL}
        where \omega_{t,UL} ~ N(0, \sigma_{UL}^2 I) with
            \sigma_{UL}^2 = N_D \sigma^2 / (2 P_{UL} N_{BS})

        We parameterise via SNR_{UL} = P_{UL} / \sigma^2, so:
            noise_var = N_D / (2 * SNR_UL_linear * N_BS)

        For MMSE combining, the receiver attenuates the noise by a
        1 / (1 + 1/(SNR_UL * N_BS)) factor, asymptotically matching ZF for
        SNR * N_BS -> inf (paper §VI-C, Fig. 7).
        """
        snr_lin = 10.0 ** (self.ul_snr_db / 10.0)
        noise_var = self.n_device / (2.0 * snr_lin * self.n_bs)
        if self.combining == "mmse":
            # MMSE attenuation factor: 1 / (1 + 1/(SNR*N_BS))
            mmse_att = 1.0 / (1.0 + 1.0 / max(snr_lin * self.n_bs, 1e-12))
            noise_var *= mmse_att
        noise = torch.randn_like(logits) * math.sqrt(max(noise_var, 0.0))
        return logits + noise

    # ------------------------------------------------------------------
    # Downlink noise  (Eq. 22)
    # ------------------------------------------------------------------

    def downlink_noise(self, logits: torch.Tensor, generator=None) -> torch.Tensor:
        r"""Add ZF precoder noise for the downlink channel.

        From Eq. 22, the estimation error at the n-th user is approximately:
            \omega_{n,DL} ~ N(0, \hat{\sigma}_z^2 \sigma^2 / (2 P_{DL}) I)

        Using SNR_{DL} = P_{DL} / \sigma^2 and approximating \hat{\sigma}_z^2
        by the empirical variance of the aggregated logits:
            noise_var = var(logits) / (2 * SNR_DL_linear)
        """
        snr_lin = 10.0 ** (self.dl_snr_db / 10.0)
        logit_var = logits.var().item() + 1e-10
        noise_var = logit_var / (2.0 * snr_lin)
        noise = torch.randn(logits.shape, device=logits.device, dtype=logits.dtype,
                            generator=generator) * math.sqrt(max(noise_var, 0.0))
        return logits + noise

    def spatial_uplink(self, logits_by_id, data_sizes, seed, round_idx, channel_vectors=None):
        """Decode equal-power real streams over a flat, block-Rayleigh uplink.

        Each device quantizes centered logits, then sends symbols normalized by
        their packet RMS at P/N0 = SNR. With perfect payload-time receiver CSI
        the decoded logit tensor equals the quantized tensor plus its RMS times
        Re[H^+ n]. A single antenna-noise trace is common to all cohorts.
        """
        ids = sorted(logits_by_id)
        if not ids:
            return {}, {}, {}
        if self.n_device != 1 or self.combining != "zf" or len(ids) >= self.n_bs:
            raise ValueError("Statistical spatial ZF requires one stream/device and K < M")

        columns = []
        for cid in ids:
            if channel_vectors is not None and cid in channel_vectors:
                columns.append(channel_vectors[cid])
            else:
                rng = np.random.default_rng(fd_seed(seed, "uplink-channel", round_idx, cid))
                real, imag = rng.standard_normal((2, self.n_bs))
                columns.append((real + 1j * imag) / math.sqrt(2))
        h = np.column_stack(columns)
        gram = h.conj().T @ h
        inv_gram = np.linalg.inv(gram)
        detector = inv_gram @ h.conj().T
        self._last_diag_inv_gram = dict(zip(ids, np.diag(inv_gram).real.astype(float).tolist()))
        snr = 10.0 ** (self.ul_snr_db / 10.0)
        covariance = (detector @ detector.conj().T).real / (2 * snr)
        device = logits_by_id[ids[0]].device
        projection = torch.as_tensor(
            np.concatenate((detector.real, -detector.imag), axis=1) / math.sqrt(2 * snr),
            dtype=torch.float32, device=device)
        transmitted = []
        for cid in ids:
            z = logits_by_id[cid].float()
            transmitted.append(self.quantize(z - z.mean(dim=-1, keepdim=True)))
        packet = torch.stack(transmitted)
        shape = packet.shape
        flat = packet.flatten(1)
        scale = flat.square().mean(dim=1).sqrt()
        decoded = torch.empty_like(flat)
        gen = torch.Generator(device=device).manual_seed(fd_seed(seed, "uplink-noise", round_idx))
        for start in range(0, flat.shape[1], 4096):
            block = flat[:, start:start + 4096]
            antenna_noise = torch.randn(2 * self.n_bs, block.shape[1], device=device, generator=gen)
            decoded[:, start:start + 4096] = block + scale[:, None] * (projection @ antenna_noise)

        scales = scale.cpu().numpy().astype(np.float64)
        weights = np.array([data_sizes[cid] for cid in ids], dtype=np.float64)
        weights /= weights.sum()
        coeff = weights * scales
        observed_error = torch.as_tensor(weights, dtype=flat.dtype, device=device) @ (decoded - flat)
        diagnostics = {
            "zf_aggregate_variance": float(coeff @ covariance @ coeff),
            "zf_aggregate_noise_mse": observed_error.square().mean().item(),
            "zf_gram_condition": float(np.linalg.cond(gram)),
            "zf_pilot_symbols": len(ids),
            "zf_payload_symbols": flat.shape[1],  # simultaneous real symbols per device
            "zf_scale_control_bits": 32 * len(ids),
            "zf_dl_trace_inv_gram": float(np.trace(inv_gram).real),
        }
        return dict(zip(ids, decoded.reshape(shape).unbind())), dict(zip(ids, scales.tolist())), diagnostics

    def spatial_downlink_noise(self, logits: torch.Tensor, trace_inv_gram: float, generator=None) -> torch.Tensor:
        snr_lin = 10.0 ** (self.dl_snr_db / 10.0)
        logit_var = logits.var().item() + 1e-10
        noise_var = (logit_var * max(float(trace_inv_gram), 0.0)) / (2.0 * snr_lin)
        noise = torch.randn(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator) * math.sqrt(max(noise_var, 0.0))
        return logits + noise

    # ------------------------------------------------------------------
    # Effective noise variance  (Eq. 23d / Appendix A)
    # ------------------------------------------------------------------

    def effective_noise_variance(self, n_selected: int, logit_var: float) -> float:
        r"""Compute \sigma_\omega^2 from the composite UL+DL mapping (Eq. 23d).

            \sigma_\omega^2 = \sigma_{UL}^2 / N + \sigma_{DL}^2

        where N is the number of selected (participating) clients.
        """
        snr_ul = 10.0 ** (self.ul_snr_db / 10.0)
        snr_dl = 10.0 ** (self.dl_snr_db / 10.0)
        sigma_ul_sq = self.n_device / (2.0 * snr_ul * self.n_bs)
        sigma_dl_sq = (logit_var + 1e-10) / (2.0 * snr_dl)
        return sigma_ul_sq / max(1, n_selected) + sigma_dl_sq
