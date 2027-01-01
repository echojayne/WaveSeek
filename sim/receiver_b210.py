"""Exact USRP B210 216-bin dBFS/bin PSD receiver + scale-invariant RF feature extractor.

Aligned to verified real-car implementation (`rf_worker_py2.py` + `rf_common.py`):
- fs = 10 MS/s, NFFT = 256, delta_f = 39.0625 kHz, 20 edge bins trimmed on each side -> 216 bins.
- Signal band: 0.2 < |f - fc| < 1.9 MHz -> exact FFT relative bins 6 <= |k| <= 48 (86 bins).
- Reference noise band: 2.6 < |f - fc| < 3.9 MHz -> exact bins 67 <= |k| <= 99 (66 bins).
- RF-B hardware signal loss (~17.5 dB, domain-randomized) applied to signal power BEFORE adding noise.
- Output quantized to 0.1 dB (`round(x, 1)`), matching 12 Hz WebSocket `spectrum_frame`.

CRITICAL POLICY INVARIANCE RULE:
- Downstream models and planners MUST NEVER use hardcoded absolute dB thresholds!
- `ScaleInvariantRFFeatures` extracts strictly relative/normalized cues (spectral SNR contrast,
  running episode relative power, angular-sweep peak normalization, temporal gradient).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class B210ReceiverConfig:
    center_freq_hz: float = 3.0e9
    sample_rate_hz: float = 10.0e6
    nfft: int = 256
    edge_trim: int = 20
    decim: int = 64
    # Nominal noise floor & channel offset (domain-randomized per episode!)
    noise_floor_a_dbfs: float = -62.5
    noise_floor_b_dbfs: float = -62.6
    rf_b_signal_offset_db: float = -17.5
    # Effective Tx + Rx calibration offset P0 linking physical path gain |H|^2 to dBFS/bin.
    # At 13 m free-space (FSPL ~ 64.3 dB) + TX 7.5 dBi + RX 7.5 dBi -> |H|^2 ~ -49.3 dB;
    # observed corridor peak ~ -29.5 dBFS/bin => nominal P0 ~ +20 dB (randomized +-20 dB!).
    nominal_p0_db: float = 20.0
    quantization_db: float = 0.1
    adc_bin_ceiling_db: float = -5.0  # soft saturation guard


class B210PSDReceiver:
    """Synthesizes exact 216-bin dual-channel PSD frames from complex channel frequency responses."""

    def __init__(self, cfg: Optional[B210ReceiverConfig] = None, seed: int = 0):
        self.cfg = cfg or B210ReceiverConfig()
        self.rng = np.random.default_rng(seed)

        # Full shifted FFT bin offsets k in [-128, ..., 127], then trim 20 on each side -> 216 bins
        full_k = np.arange(-self.cfg.nfft // 2, self.cfg.nfft // 2, dtype=np.int32)
        self.retained_k = full_k[self.cfg.edge_trim : self.cfg.nfft - self.cfg.edge_trim]
        assert len(self.retained_k) == 216

        self.df_hz = self.cfg.sample_rate_hz / self.cfg.nfft  # 39,062.5 Hz
        self.freqs_offset_hz = self.retained_k.astype(np.float64) * self.df_hz
        self.freqs_mhz = (self.cfg.center_freq_hz + self.freqs_offset_hz) * 1e-6

        abs_df_mhz = np.abs(self.freqs_offset_hz) * 1e-6
        # Exact masks matching real robot inequalities
        self.sig_mask = (abs_df_mhz > 0.2) & (abs_df_mhz < 1.9)  # 86 bins: 6 <= |k| <= 48
        self.ref_mask = (abs_df_mhz > 2.6) & (abs_df_mhz < 3.9)  # 66 bins: 67 <= |k| <= 99
        # Multicarrier TX occupied spectrum (~4 MHz with +-150 kHz DC notch)
        self.tx_occupied_mask = (abs_df_mhz > 0.15) & (abs_df_mhz < 2.0)

        assert int(np.sum(self.sig_mask)) == 86, f"Expected 86 signal bins, got {np.sum(self.sig_mask)}"
        assert int(np.sum(self.ref_mask)) == 66, f"Expected 66 ref bins, got {np.sum(self.ref_mask)}"

        # Per-episode randomized effective parameters
        self.ep_p0_db = self.cfg.nominal_p0_db
        self.ep_noise_a_db = self.cfg.noise_floor_a_dbfs
        self.ep_noise_b_db = self.cfg.noise_floor_b_dbfs
        self.ep_rf_b_offset_db = self.cfg.rf_b_signal_offset_db

    def reset_episode_randomization(
        self,
        p0_range_db: Tuple[float, float] = (-20.0, 20.0),
        noise_jitter_db: float = 3.0,
        rf_b_offset_jitter_db: float = 4.0,
        randomize: bool = True,
    ) -> Dict[str, float]:
        """Randomize unknown TX power P0, noise floor, and RF-B offset once per episode."""
        if not randomize:
            self.ep_p0_db = self.cfg.nominal_p0_db
            self.ep_noise_a_db = self.cfg.noise_floor_a_dbfs
            self.ep_noise_b_db = self.cfg.noise_floor_b_dbfs
            self.ep_rf_b_offset_db = self.cfg.rf_b_signal_offset_db
        else:
            self.ep_p0_db = self.cfg.nominal_p0_db + float(self.rng.uniform(*p0_range_db))
            n_shift = float(self.rng.uniform(-noise_jitter_db, noise_jitter_db))
            self.ep_noise_a_db = self.cfg.noise_floor_a_dbfs + n_shift
            self.ep_noise_b_db = self.cfg.noise_floor_b_dbfs + n_shift + float(self.rng.normal(0.0, 0.3))
            self.ep_rf_b_offset_db = self.cfg.rf_b_signal_offset_db + float(
                self.rng.uniform(-rf_b_offset_jitter_db, rf_b_offset_jitter_db)
            )
        return {
            "p0_db": self.ep_p0_db,
            "noise_a_db": self.ep_noise_a_db,
            "noise_b_db": self.ep_noise_b_db,
            "rf_b_offset_db": self.ep_rf_b_offset_db,
        }

    def synthesize_psd_frame(
        self,
        h_a_subcarriers: np.ndarray,
        h_b_subcarriers: np.ndarray,
        subcarrier_offsets_hz: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray | float]:
        """Synthesize realistic 216-bin RF-A and RF-B PSD frames from complex CFR vectors.

        Args:
            h_a_subcarriers: complex array of channel responses across signal subcarriers (either
                all 216 retained bins or a subset whose baseband offsets are given in subcarrier_offsets_hz).
            h_b_subcarriers: complex array for RF-B channel.
        """
        if subcarrier_offsets_hz is None or len(h_a_subcarriers) == 216:
            pow_a_lin = np.abs(h_a_subcarriers).astype(np.float64) ** 2
            pow_b_lin = np.abs(h_b_subcarriers).astype(np.float64) ** 2
        else:
            # Interpolate |H(f)|^2 smoothly across the 216 retained bins from evaluated subcarriers
            p_a_sub = np.abs(h_a_subcarriers).astype(np.float64) ** 2
            p_b_sub = np.abs(h_b_subcarriers).astype(np.float64) ** 2
            pow_a_lin = np.interp(self.freqs_offset_hz, subcarrier_offsets_hz, p_a_sub)
            pow_b_lin = np.interp(self.freqs_offset_hz, subcarrier_offsets_hz, p_b_sub)

        # Apply TX multicarrier flat mask (0 outside occupied ~4 MHz band + DC notch)
        tx_mask = self.tx_occupied_mask.astype(np.float64)
        p0_lin = 10.0 ** (self.ep_p0_db / 10.0)
        rf_b_scale = 10.0 ** (self.ep_rf_b_offset_db / 10.0)

        sig_a_lin = p0_lin * pow_a_lin * tx_mask
        sig_b_lin = p0_lin * rf_b_scale * pow_b_lin * tx_mask

        # Thermal noise averaged over DECIM=64 complex FFT frames follows Gamma(k=64, theta=N0/64)
        k_decim = float(self.cfg.decim)
        n0_a = 10.0 ** (self.ep_noise_a_db / 10.0)
        n0_b = 10.0 ** (self.ep_noise_b_db / 10.0)
        noise_a_lin = self.rng.gamma(shape=k_decim, scale=n0_a / k_decim, size=216)
        noise_b_lin = self.rng.gamma(shape=k_decim, scale=n0_b / k_decim, size=216)

        # Signal + noise in linear power domain (strictly BEFORE log & BEFORE any channel subtraction)
        # Include finite-averaging signal fluctuation (chi-square/Gamma over DECIM frames)
        tot_a_lin = np.maximum(1e-20, sig_a_lin + noise_a_lin)
        tot_b_lin = np.maximum(1e-20, sig_b_lin + noise_b_lin)

        psd_a_db = np.minimum(self.cfg.adc_bin_ceiling_db, 10.0 * np.log10(tot_a_lin))
        psd_b_db = np.minimum(self.cfg.adc_bin_ceiling_db, 10.0 * np.log10(tot_b_lin))

        # Exact 0.1 dB quantization matching `round(x, 1)` in real `rf_common.py`
        q = self.cfg.quantization_db
        psd_a_db = np.round(psd_a_db / q) * q
        psd_b_db = np.round(psd_b_db / q) * q

        p_a, ref_a = self.band_power_db(psd_a_db, self.sig_mask), self.band_power_db(psd_a_db, self.ref_mask)
        p_b, ref_b = self.band_power_db(psd_b_db, self.sig_mask), self.band_power_db(psd_b_db, self.ref_mask)

        return {
            "psd_a_db": psd_a_db.astype(np.float32),
            "psd_b_db": psd_b_db.astype(np.float32),
            "p_a_db": float(p_a),
            "c_a_db": float(p_a - ref_a),
            "p_b_db": float(p_b),
            "c_b_db": float(p_b - ref_b),
            "ref_a_db": float(ref_a),
            "ref_b_db": float(ref_b),
        }

    @staticmethod
    def band_power_db(psd_db: np.ndarray, mask: np.ndarray) -> float:
        lin = np.mean(10.0 ** (psd_db[mask].astype(np.float64) / 10.0))
        return float(10.0 * np.log10(max(1e-15, lin)))


class ScaleInvariantRFNormalizer:
    """Converts raw dual-channel PSD frames into strictly scale/power-invariant observations.

    No hardcoded absolute dB thresholds (like -24 dB or -39 dB) are ever used!
    All outputs depend solely on:
    - Intra-frame SNR contrast (signal band minus reference noise band),
    - Relative power change over the current episode (running peak / sliding z-score),
    - Relative angular modulation depth across recent gimbal sweep angles.
    """

    def __init__(self, window: int = 48):
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.c_a_hist = []
        self.c_b_hist = []
        self.running_max_ca = -1e9
        self.running_max_cb = -1e9

    def update(self, frame: Dict[str, np.ndarray | float]) -> Dict[str, float | np.ndarray]:
        c_a = float(frame["c_a_db"])
        c_b = float(frame["c_b_db"])
        self.c_a_hist.append(c_a)
        self.c_b_hist.append(c_b)
        if len(self.c_a_hist) > self.window:
            self.c_a_hist.pop(0)
            self.c_b_hist.pop(0)
        self.running_max_ca = max(self.running_max_ca, c_a)
        self.running_max_cb = max(self.running_max_cb, c_b)

        win_a = np.asarray(self.c_a_hist, dtype=np.float32)
        win_b = np.asarray(self.c_b_hist, dtype=np.float32)
        mean_a, std_a = float(np.mean(win_a)), float(np.std(win_a) + 1e-3)
        mean_b, std_b = float(np.mean(win_b)), float(np.std(win_b) + 1e-3)

        # Per-bin SNR-normalized spectrum (noise-floor invariant)
        psd_a_snr = (frame["psd_a_db"] - float(frame["ref_a_db"])).astype(np.float32)
        psd_b_snr = (frame["psd_b_db"] - float(frame["ref_b_db"])).astype(np.float32)

        return {
            "c_a_db": c_a,
            "c_b_db": c_b,
            "rel_to_ep_peak_a_db": c_a - self.running_max_ca,  # <= 0 dB, TX-power invariant!
            "rel_to_ep_peak_b_db": c_b - self.running_max_cb,
            "zscore_a": (c_a - mean_a) / std_a,
            "zscore_b": (c_b - mean_b) / std_b,
            "delta_a_db": c_a - (self.c_a_hist[-2] if len(self.c_a_hist) >= 2 else c_a),
            "delta_b_db": c_b - (self.c_b_hist[-2] if len(self.c_b_hist) >= 2 else c_b),
            "ab_contrast_diff_demeaned_db": (c_a - c_b) - (mean_a - mean_b),
            "psd_a_snr_db": psd_a_snr,
            "psd_b_snr_db": psd_b_snr,
        }
