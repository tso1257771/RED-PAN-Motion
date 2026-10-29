#!/usr/bin/env python3
"""Waveform utilities: window weights, validation, padding, and noise generation."""

import gc
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def create_gaussian_weights(pred_npts: int, sigma_factor: float = 6.0) -> np.ndarray:
    """
    Create Gaussian position weights exactly like SeisBench
    
    These weights give higher importance to predictions from the center
    of each window, which are generally more reliable than edge predictions.
    
    Args:
        pred_npts: Length of prediction window
        sigma_factor: Factor to determine sigma (pred_npts / sigma_factor)
        
    Returns:
        Gaussian weights centered on prediction window
    """
    center = pred_npts // 2
    sigma = pred_npts / sigma_factor  # SeisBench default: 6.0
    positions = np.arange(pred_npts)
    weights = np.exp(-0.5 * ((positions - center) / sigma) ** 2)
    
    # Normalize to prevent weight inflation
    weights = weights / np.mean(weights)
    
    # Clean up intermediate variables
    del positions
    gc.collect()
    
    logger.debug(f"Created Gaussian weights: center={center}, sigma={sigma:.1f}, "
                f"range=[{weights.min():.3f}, {weights.max():.3f}]")
    
    return weights.astype(np.float32)


def validate_waveform(wf, min_length: int) -> None:
    """
    Validate input waveform for processing
    
    Args:
        wf: Input waveform (Stream or numpy array)
        min_length: Minimum required length
        
    Raises:
        ValueError: If waveform is invalid
    """
    if wf is None:
        raise ValueError("Waveform cannot be None")
    
    # Handle numpy arrays
    if isinstance(wf, np.ndarray):
        if len(wf) == 0:
            raise ValueError("Waveform array is empty")
        if len(wf) < min_length:
            raise ValueError(f"Data should be longer than {min_length} points, got {len(wf)}")
        return
    
    # Handle ObsPy Streams
    if hasattr(wf, '__len__'):
        if len(wf) == 0:
            raise ValueError("Waveform stream is empty")
        
        if hasattr(wf[0], 'data'):
            if len(wf[0].data) < min_length:
                raise ValueError(f"Data should be longer than {min_length} points, "
                               f"got {len(wf[0].data)}")
            
            # Check for consistent sampling across components
            if len(wf) > 1:
                lengths = [len(trace.data) for trace in wf]
                if len(set(lengths)) > 1:
                    logger.warning(f"Inconsistent trace lengths: {lengths}")
            return
        else:
            raise ValueError("Invalid Stream format - traces do not have 'data' attribute")
    else:
        raise ValueError(f"Invalid input type: {type(wf)}. Expected numpy array or ObsPy Stream")


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """
    Normalize weights to prevent accumulation bias
    
    Args:
        weights: Input weights array
        
    Returns:
        Normalized weights
    """
    if weights.sum() == 0:
        return weights
    
    return weights / np.mean(weights)


def create_triangular_weights(pred_npts: int) -> np.ndarray:
    """
    Create triangular position weights as alternative to Gaussian
    
    Args:
        pred_npts: Length of prediction window
        
    Returns:
        Triangular weights centered on prediction window
    """
    center = pred_npts // 2
    positions = np.arange(pred_npts)
    weights = 1 - np.abs(positions - center) / center
    weights = np.maximum(weights, 0.1)  # Minimum weight threshold
    
    # Clean up intermediate variables
    del positions
    gc.collect()
    
    return normalize_weights(weights).astype(np.float32)


def create_cosine_weights(pred_npts: int) -> np.ndarray:
    """
    Create cosine position weights as alternative to Gaussian
    
    Args:
        pred_npts: Length of prediction window
        
    Returns:
        Cosine weights centered on prediction window  
    """
    positions = np.arange(pred_npts)
    weights = 0.5 * (1 + np.cos(np.pi * (positions - pred_npts/2) / (pred_npts/2)))
    
    # Clean up intermediate variables
    del positions
    gc.collect()
    
    return normalize_weights(weights).astype(np.float32)


def sac_len_complement(wf, max_length=None, pad_mode='noise', rng=None):
    """
    Complement SAC data into the same length with configurable padding.

    Args:
        wf: ObsPy Stream object
        max_length: Target length (if None, uses max trace length)
        pad_mode: Padding method for shorter traces
            - 'noise': Spectrum-matched background noise (default), matched
              to the end of the trace it extends
            - 'repeat_last': Repeat last sample value (original behavior)
            - 'zero': Zero padding
        rng: Optional numpy Generator for the 'noise' pad. None uses the
            global np.random state.

    Returns:
        Stream with all traces padded to max_length
    """

    if not wf or len(wf) == 0:
        return wf
    
    # Determine target length efficiently
    if max_length is None:
        max_length = max((len(trace.data) for trace in wf), default=0)
        if max_length == 0:
            return wf
    
    # Process traces in-place for memory efficiency
    for trace in wf:
        current_len = len(trace.data)
        
        if current_len == max_length:
            continue
        elif current_len == 0:
            trace.data = np.zeros(max_length, dtype=trace.data.dtype)
        elif current_len < max_length:
            pad_npts = max_length - current_len
            
            if pad_mode == 'noise':
                # Spectrum-matched noise, matched to the end it is joined to
                reference_signal = find_reference_signal(trace.data[::-1])[::-1]
                pad_data = generate_matching_noise(reference_signal, pad_npts, rng=rng)
                trace.data = np.concatenate([trace.data, pad_data.astype(trace.data.dtype)])
            elif pad_mode == 'zero':
                trace.data = np.concatenate([
                    trace.data,
                    np.zeros(pad_npts, dtype=trace.data.dtype)
                ])
            else:  # 'repeat_last' or default fallback
                last_val = trace.data[-1] if current_len > 0 else 0
                trace.data = np.concatenate([
                    trace.data, 
                    np.full(pad_npts, last_val, dtype=trace.data.dtype)
                ])
        else:
            trace.data = trace.data[:max_length]
    
    # Clean up any temporary arrays
    gc.collect()
    return wf

def align_wf_starttime(wf, target_starttime):
    '''Pad the waveform if start time is later than target_starttime'''
    for trc in wf:
        if trc.stats.starttime > target_starttime:
            time_diff = trc.stats.starttime - target_starttime
            # create padding array
            pad_samples = int(np.ceil(time_diff / trc.stats.delta))
            pad_value = np.median(trc.data)
            padding = np.full(pad_samples, pad_value)
            # concatenate padding and original data
            trc.data = np.concatenate([padding, trc.data])
            # update starttime
            trc.stats.starttime = target_starttime
    return wf
    
def stream_standardize(st, data_length):
    """
    input: obspy.stream object (raw data)
    output: obspy.stream object (standardized)
    """
    data_len = [len(i.data) for i in st]
    check_len = np.array_equal(data_len, np.repeat(data_length, 3))
    if not check_len:
        st = sac_len_complement(st, max_length=data_length)

    st = st.detrend("demean")
    for s in st:
        data_valid = s.data[~np.isnan(s.data) & ~np.isinf(s.data)]
        data_std = np.std(data_valid)
        if data_std == 0:
            data_std = 1
        s.data /= data_std
        s.data[np.isinf(s.data)] = data_valid.mean()
        s.data[np.isnan(s.data)] = data_valid.mean()
    return st


def generate_matching_noise(reference_signal, output_length, rng=None):
    """
    Generate noise that matches the spectral characteristics of reference_signal.
    Uses spectral shaping to create realistic seismic background noise.

    Args:
        reference_signal: Array of reference waveform data
        output_length: Length of output noise array
        rng: Optional numpy Generator for the white noise. None uses the
            global np.random state.

    Returns:
        Noise array with matched spectral characteristics
    """
    rng = np.random if rng is None else rng
    if len(reference_signal) < 50:
        return rng.normal(np.mean(reference_signal),
                          max(np.std(reference_signal), 1e-6), output_length)

    ref_fft = np.fft.rfft(reference_signal)
    ref_amplitude = np.abs(ref_fft)
    white_noise = rng.normal(0, 1, output_length)
    noise_fft = np.fft.rfft(white_noise)
    
    ref_freqs = np.linspace(0, 1, len(ref_amplitude))
    noise_freqs = np.linspace(0, 1, len(noise_fft))
    interp_amplitude = np.interp(noise_freqs, ref_freqs, ref_amplitude)
    
    shaped_fft = noise_fft * interp_amplitude / (np.abs(noise_fft) + 1e-10)
    shaped_noise = np.fft.irfft(shaped_fft, n=output_length)
    
    shaped_noise = shaped_noise - np.mean(shaped_noise)
    if np.std(shaped_noise) > 1e-10:
        shaped_noise = shaped_noise / np.std(shaped_noise) * np.std(reference_signal)
    shaped_noise = shaped_noise + np.mean(reference_signal)
    
    return shaped_noise


def make_sliding_boundary_pads(wf_np, pad_npts, dt=0.01):
    """
    Create front and back padding arrays for sliding-window boundary extension.

    Front pad: spectrum-matched noise generated from the first 1 s of each channel.
    Back  pad: per-channel median value (constant).

    Parameters
    ----------
    wf_np    : (N, C) float32 ndarray  — channel-last waveform (already normalised)
    pad_npts : int   — number of samples to pad at each end (typically model.in_samples)
    dt       : float — sample interval in seconds (default 0.01 = 100 Hz)

    Returns
    -------
    front_pad : (pad_npts, C) float32
    back_pad  : (pad_npts, C) float32
    """
    npts, n_ch = wf_np.shape
    noise_ref_n = max(10, int(round(1.0 / dt)))   # first 1 second of trace

    front_pad = np.zeros((pad_npts, n_ch), dtype=np.float32)
    back_pad  = np.zeros((pad_npts, n_ch), dtype=np.float32)

    for ch in range(n_ch):
        ref = wf_np[:min(noise_ref_n, npts), ch]
        front_pad[:, ch] = generate_matching_noise(ref, pad_npts).astype(np.float32)
        back_pad[:, ch]  = float(np.median(wf_np[:, ch]))

    return front_pad, back_pad


def find_reference_signal(wf_data, window_size=500, max_search=5000, min_unique=300):
    """
    Find a non-flat reference region in waveform data for noise generation.
    
    Args:
        wf_data: Waveform data array
        window_size: Size of window to check
        max_search: Maximum samples to search
        min_unique: Minimum unique values to consider non-flat
        
    Returns:
        Reference signal array
    """
    for start_idx in range(0, min(len(wf_data) - window_size, max_search), 100):
        sample_window = wf_data[start_idx:start_idx + window_size]
        n_unique = len(np.unique(np.round(sample_window, decimals=4)))
        if n_unique > min_unique:
            return sample_window
    
    # Fallback: use beginning of data
    return wf_data[:window_size] if len(wf_data) >= window_size else wf_data


def pad_waveform_with_noise(wf_data, pad_npts, pad_position='front', rng=None):
    """
    Pad waveform with spectrum-matched background noise.

    The noise is matched to the end of the record it is joined to: the first
    non-flat samples for a front pad and the last for a back pad. A back pad
    matched to the start leaves a step in amplitude where a record ends in
    coda, and the model can take that step for an onset.

    Args:
        wf_data: Original waveform data
        pad_npts: Number of samples to pad
        pad_position: 'front' or 'back'
        rng: Optional numpy Generator for the noise. None uses the global
            np.random state.

    Returns:
        Padded waveform data
    """
    if pad_position == 'front':
        reference_signal = find_reference_signal(wf_data)
    else:
        reference_signal = find_reference_signal(wf_data[::-1])[::-1]
    pad_noise = generate_matching_noise(reference_signal, pad_npts, rng=rng)
    
    if pad_position == 'front':
        return np.concatenate([pad_noise, wf_data])
    else:
        return np.concatenate([wf_data, pad_noise])


def fill_flat_regions(data, reference_signal=None, window_size=100, min_unique=50):
    """
    Fill flat/constant regions in waveform data with spectrum-matched noise.

    Args:
        data: Waveform data array (1D)
        reference_signal: Reference signal for noise generation (optional)
        window_size: Size of window to check for flat regions
        min_unique: Minimum unique values to consider non-flat

    Returns:
        Data with flat regions filled with noise
    """
    if reference_signal is None:
        reference_signal = find_reference_signal(data)

    filled_data = data.copy()
    for j in range(0, len(filled_data) - window_size, window_size):
        segment = filled_data[j:j+window_size]
        n_unique = len(np.unique(np.round(segment, decimals=4)))
        if n_unique < min_unique:
            noise_fill = generate_matching_noise(reference_signal, window_size)
            filled_data[j:j+window_size] = noise_fill

    return filled_data


def fill_flat_regions_3C(waveform_3C, window_size=100, min_unique=50, step_size=None):
    """
    Detect and fill flat regions in 3-channel waveform with spectrum-matched noise.

    A region is considered "flat" if it has fewer than min_unique unique values
    in a window_size window.

    Args:
        waveform_3C: 3-channel waveform, shape (3, npts)
        window_size: Size of sliding window for flat detection
        min_unique: Minimum unique values to be considered non-flat
        step_size: Step size for scanning (default: window_size // 2)

    Returns:
        Waveform with flat regions filled with noise, shape (3, npts)
    """
    if step_size is None:
        step_size = window_size // 2

    waveform_3C = waveform_3C.copy()
    npts = waveform_3C.shape[1]

    for ch in range(3):
        data = waveform_3C[ch].copy()

        # Find reference signal (non-flat region) for this channel
        reference_signal = _find_non_flat_reference(data, window_size, min_unique)

        # Scan and mark flat regions
        flat_mask = np.zeros(npts, dtype=bool)

        for j in range(0, npts - window_size + 1, step_size):
            segment = data[j:j + window_size]
            n_unique = len(np.unique(np.round(segment, decimals=4)))
            if n_unique < min_unique:
                flat_mask[j:j + window_size] = True

        # Find contiguous flat regions and fill with noise
        if np.any(flat_mask):
            # Find start and end of each flat region
            diff = np.diff(flat_mask.astype(int))
            starts = np.where(diff == 1)[0] + 1
            ends = np.where(diff == -1)[0] + 1

            # Handle edge cases
            if flat_mask[0]:
                starts = np.concatenate([[0], starts])
            if flat_mask[-1]:
                ends = np.concatenate([ends, [npts]])

            # Fill each flat region with smooth blending
            for start, end in zip(starts, ends):
                fill_len = end - start
                if fill_len > 0:
                    noise = generate_matching_noise(reference_signal, fill_len)
                    # Smooth transition at boundaries
                    fade_len = min(20, fill_len // 4)
                    if fade_len > 0 and start > 0:
                        fade_in = np.linspace(0, 1, fade_len)
                        fade_out = 1 - fade_in
                        # Blend at start
                        noise[:fade_len] = (data[start:start + fade_len] * fade_out +
                                            noise[:fade_len] * fade_in)
                    if fade_len > 0 and end < npts:
                        fade_in = np.linspace(0, 1, fade_len)
                        fade_out = 1 - fade_in
                        # Blend at end
                        noise[-fade_len:] = (noise[-fade_len:] * fade_out +
                                             data[end - fade_len:end] * fade_in)
                    data[start:end] = noise

        waveform_3C[ch] = data

    return waveform_3C


def _find_non_flat_reference(data, window_size=100, min_unique=50):
    """
    Find a non-flat region in data to use as reference for noise generation.

    Args:
        data: 1D array of waveform data
        window_size: Size of sliding window for flat detection
        min_unique: Minimum unique values to be considered non-flat

    Returns:
        Reference signal from non-flat region
    """
    n = len(data)
    if n < window_size:
        return data

    # Scan for non-flat region
    for j in range(0, n - window_size, window_size // 2):
        segment = data[j:j + window_size]
        n_unique = len(np.unique(np.round(segment, decimals=4)))
        if n_unique >= min_unique:
            # Found non-flat region, return a larger context if available
            start = max(0, j - window_size)
            end = min(n, j + window_size * 2)
            return data[start:end]

    # No non-flat region found, return middle portion
    mid = n // 2
    return data[max(0, mid - window_size):min(n, mid + window_size)]
