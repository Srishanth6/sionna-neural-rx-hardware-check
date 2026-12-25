# Hardware Reality Check for Sionna Neural Receivers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Srishanth6/sionna-neural-rx-hardware-check/blob/main/sionna_neural_rx_quant_adc.ipynb)

Most neural receiver results are reported in FP32 simulation with an ideal RF front end. A real baseband runs the network at lower precision, digitizes the received signal with a finite-resolution ADC that can clip OFDM peaks, and uses a local oscillator that adds phase noise.

This repository checks where a small neural receiver built with NVIDIA Sionna 2.2.1 (PyTorch backend) loses its advantage over a classical LS + LMMSE receiver under those hardware constraints:

1. Weight and activation quantization: FP32, FP16, INT8 and INT4 post-training quantization (PTQ).
2. RF front end: uniform ADCs with clipping at 12, 8, 6 and 4 bits, and Wiener phase noise.
3. Recovery: whether a short quantization-aware fine-tuning (QAT) run brings INT8 or INT4 back.

Author: Bankiti Srishanth Reddy (B.E. ECE, CBIT Hyderabad)

## Contents

```
sionna_neural_rx_quant_adc.ipynb   notebook with the link, receivers, quantization, ADC and QAT code
results/summary_metrics.json       measured BER/BLER and the 1e-3 crossing points
results/ber_quantization_cliff.png
results/ber_adc_impairment_cliff.png
results/qat_recovery.png
requirements.txt
LICENSE
```

## System and training setup

| Item | Setting |
|---|---|
| Waveform | 5G-like OFDM, 14 symbols x 72 subcarriers, 30 kHz SCS, CP length 6 |
| Modulation and coding | 16-QAM, 5G LDPC rate 0.5, 1704 information bits per slot |
| Pilots | Kronecker pilots on OFDM symbols 2 and 11 |
| Channel | 3GPP TDL-A, 100 ns delay spread, 3.5 GHz carrier, 3 m/s |
| Antennas | SISO |
| Classical baseline | LS channel estimation with linear interpolation + LMMSE equalizer + APP demapper + LDPC decoder |
| Neural receiver | 3 residual CNN blocks, 32 convolutional channels; inputs are the real/imag received grid and log10(N0); outputs are per-bit LLRs fed to the LDPC decoder |
| Library | Sionna 2.2.1, PyTorch 2.16.0+cu132, run on CPU |
| FP32 training | results/fixed12.pt (trained 3000 iterations, batch 32, Adam lr 1e-3, fixed Eb/N0 = 12 dB, seed 42) |
| Evaluation grid | Eb/N0 = 0, 2, 4, 6, 8, 10, 12, 14, 16 dB |
| Slots per SNR point | 512 below 10 dB, 2048 at 10 dB and above (eval batch 64) |
| QAT | 300 steps per bit-width, 75.6 s total on CPU |

The ADC and phase noise are applied to the time-domain samples before the FFT. The ADC is a uniform quantizer with symmetric clipping at 3.0 x RMS.

The crossing point "Eb/N0 at BER = 1e-3" is found by linear interpolation of log10(BER) versus Eb/N0. Crossings are only comparable within the same sweep, because the QAT sweep used different Monte Carlo draws from the quantization sweep.

## Results

### Weight quantization (post-training quantization)

BER versus Eb/N0 (dB):

| Receiver | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical LS+LMMSE | 3.56e-01 | 3.12e-01 | 2.62e-01 | 1.82e-01 | 4.14e-02 | 8.34e-03 | 2.29e-03 | 1.23e-03 | 4.23e-04 |
| Neural Rx FP32 | 3.71e-01 | 3.32e-01 | 2.86e-01 | 2.23e-01 | 4.61e-02 | 4.56e-03 | 5.07e-04 | 2.29e-04 | 4.09e-04 |
| Neural Rx FP16 | 3.71e-01 | 3.31e-01 | 2.86e-01 | 2.22e-01 | 4.64e-02 | 4.56e-03 | 5.09e-04 | 2.28e-04 | 4.11e-04 |
| Neural Rx INT8 (PTQ) | 3.71e-01 | 3.33e-01 | 2.87e-01 | 2.29e-01 | 4.98e-02 | 5.34e-03 | 5.66e-04 | 2.93e-04 | 4.09e-04 |
| Neural Rx INT4 (PTQ) | 4.19e-01 | 3.69e-01 | 3.55e-01 | 3.41e-01 | 3.25e-01 | 3.19e-01 | 3.42e-01 | 3.41e-01 | 3.40e-01 |

| Receiver | Eb/N0 at BER = 1e-3 |
|---|---|
| Classical LS+LMMSE | 14.39 dB |
| Neural Rx FP32 | 11.38 dB |
| Neural Rx FP16 | 11.38 dB |
| Neural Rx INT8 (PTQ) | 11.49 dB |
| Neural Rx INT4 (PTQ) | not reached |

FP16 matches FP32. INT8 PTQ needs about 0.11 dB more. INT4 PTQ stays around BER 0.32 to 0.34 from 8 dB to 16 dB and never reaches 1e-3.

![BER vs weight quantization](results/ber_quantization_cliff.png)

### QAT, 300 steps per bit-width

BER versus Eb/N0 (dB):

| Receiver | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical LS+LMMSE | 3.55e-01 | 3.12e-01 | 2.61e-01 | 1.90e-01 | 3.99e-02 | 9.40e-03 | 1.87e-03 | 1.05e-03 | 4.59e-04 |
| Neural Rx FP32 | 3.67e-01 | 3.30e-01 | 2.85e-01 | 2.32e-01 | 4.60e-02 | 4.90e-03 | 2.59e-04 | 2.35e-04 | 6.77e-04 |
| Neural Rx INT8 (PTQ) | 3.68e-01 | 3.32e-01 | 2.86e-01 | 2.34e-01 | 5.06e-02 | 6.03e-03 | 3.42e-04 | 2.67e-04 | 6.26e-04 |
| Neural Rx INT8 (QAT) | 3.69e-01 | 3.31e-01 | 2.87e-01 | 2.33e-01 | 4.84e-02 | 5.54e-03 | 3.86e-04 | 2.27e-04 | 5.60e-04 |
| Neural Rx INT4 (PTQ) | 4.15e-01 | 3.69e-01 | 3.55e-01 | 3.45e-01 | 3.25e-01 | 3.19e-01 | 3.43e-01 | 3.41e-01 | 3.40e-01 |
| Neural Rx INT4 (QAT) | 4.08e-01 | 3.70e-01 | 3.56e-01 | 3.25e-01 | 3.14e-01 | 3.05e-01 | 3.06e-01 | 3.03e-01 | 3.21e-01 |

| Receiver | Eb/N0 at BER = 1e-3 |
|---|---|
| Classical LS+LMMSE | 14.12 dB |
| Neural Rx FP32 | 11.08 dB |
| Neural Rx INT8 (PTQ) | 11.25 dB |
| Neural Rx INT8 (QAT) | 11.28 dB |
| Neural Rx INT4 (PTQ) | not reached |
| Neural Rx INT4 (QAT) | not reached |

INT8 QAT ends up at about the same crossing as INT8 PTQ (11.28 dB vs 11.25 dB). INT4 QAT lowers the high-SNR BER floor from about 0.34 to about 0.30 to 0.32, but still does not reach 1e-3.

![PTQ vs QAT](results/qat_recovery.png)

### ADC sweep, 3.0 x RMS clipping backoff

| ADC | Classical LS+LMMSE, Eb/N0 at BER = 1e-3 | Neural Rx FP32, Eb/N0 at BER = 1e-3 |
|---|---|---|
| Ideal | 14.39 dB | 11.38 dB |
| 12-bit | 14.10 dB | 10.88 dB |
| 8-bit | 13.53 dB | 11.23 dB |
| 6-bit | 14.14 dB | 11.41 dB |
| 4-bit | not reached | 13.75 dB |

BER at 16 dB with the 4-bit ADC: classical 2.91e-03, neural 2.38e-03.

12, 8 and 6 bit ADCs move the neural crossing only a little compared with the ideal front end. The clear drop is at 4 bits: the classical receiver never reaches 1e-3, and the neural receiver crosses 1e-3 at 13.75 dB but its BER rises again to 2.38e-03 at 16 dB.

### Phase noise at 14 dB

| RMS step (deg/sample) | Classical LS+LMMSE BER | Neural Rx FP32 BER |
|---|---|---|
| 0.00 | 9.82e-04 | 6.33e-05 |
| 0.25 | 8.62e-04 | 2.73e-04 |
| 0.50 | 2.31e-03 | 5.43e-04 |
| 1.00 | 1.75e-02 | 1.01e-02 |
| 1.50 | 7.67e-02 | 5.09e-02 |
| 2.00 | 1.62e-01 | 1.21e-01 |

The neural receiver keeps a lower BER than classical LS + LMMSE across this sweep, but both get much worse from about 1.0 deg/sample.

![ADC clipping and phase noise](results/ber_adc_impairment_cliff.png)

## Key takeaways

- With an ideal front end the FP32 neural receiver reaches BER 1e-3 at 11.38 dB, against 14.39 dB for classical LS + LMMSE, about 3.01 dB lower.
- FP16 costs nothing measurable, and INT8 PTQ costs about 0.11 dB. INT4 PTQ breaks the receiver, and 300 steps of QAT do not fix it.
- ADC resolutions from 6 to 12 bits are mostly harmless here. 4 bits is the cliff.
- Phase noise is the impairment both receivers handle worst: at 2.0 deg/sample the BER at 14 dB is 1.62e-01 (classical) and 1.21e-01 (neural).
- Below about 8 dB the neural receiver is slightly worse than classical LS + LMMSE. Its gain shows up at higher SNR.
- At 16 dB several neural curves tick upward because of rare decoded-block failures. They stay below 1e-3 except for the 4-bit ADC case. For example, FP32 goes from 2.29e-04 at 14 dB to 4.09e-04 at 16 dB.
- Low precision is simulated with fake quantization in FP32, so no INT8/FP16 speed or energy is measured. The phase noise is a Wiener random walk, not a measured oscillator mask. SISO only.

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook sionna_neural_rx_quant_adc.ipynb
```

Or open the notebook in Google Colab with the badge at the top.

A few things to know before re-running:

- The checkpoint `results/fixed12.pt` (about 1.8 MB) is not included in this repository. The notebook trains the FP32 neural receiver itself: 3000 steps, batch 32, Adam lr 1e-3, fixed Eb/N0 12 dB, seed 42, and saves the weights as `neural_rx_fp32.pt`. Checkpoints are ignored by `.gitignore`.
- The notebook is saved with `FAST_DEMO = True`. In that mode it evaluates only Eb/N0 = 0, 4, 8, 12 and 16 dB, with 3 batches of 64 slots (192 slots) per point, and uses fewer phase-noise steps. Training (3000 steps) and QAT (300 steps per bit-width) are hard-coded to the reported settings. Running the notebook as saved will therefore not reproduce the tables above. Even with `FAST_DEMO = False`, the notebook uses one fixed Monte Carlo budget per point and does not switch to 2048 slots at 10 dB and above.
- The tables and plots in `results/` come from the full evaluation on CPU: 512 slots per point below 10 dB and 2048 slots at 10 dB and above, with 300 QAT steps per bit-width, loaded from `fixed12.pt`. The full evaluation took about 18 minutes on CPU.

## License

MIT License. See [LICENSE](LICENSE).
