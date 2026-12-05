
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# ==========================================
# 1. SIGNAL PARAMETERS
# ==========================================

sampling_frequency = 16000  # Samples per second (Hz)
duration = 0.1               # Signal duration in seconds

message_frequency = 500     # Message frequency (Hz)
carrier_frequency = 3000     # Carrier frequency (Hz)

# Generate time samples
t = np.arange(0, duration, 1 / sampling_frequency)


# ==========================================
# 2. MESSAGE SIGNAL GENERATION
# ==========================================

message_signal = np.sin(2 * np.pi * message_frequency * t)


# ==========================================
# 3. CARRIER SIGNAL GENERATION
# ==========================================

carrier_signal = np.cos(2 * np.pi * carrier_frequency * t)


# ==========================================
# 4. DSB-SC MODULATION
# ==========================================

modulated_signal = message_signal * carrier_signal


# ==========================================
# 5. ADD GAUSSIAN NOISE
# ==========================================

N = len(modulated_signal)

np.random.seed(42)

noise = np.random.normal(0, 0.2, N)

noisy_signal = modulated_signal + noise


# ==========================================
# 6. FFT ANALYSIS
# ==========================================

# FFT of clean signal
clean_fft = np.fft.rfft(modulated_signal)

# FFT of noisy signal
noisy_fft = np.fft.rfft(noisy_signal)

# Generate frequency axis
frequencies = np.fft.rfftfreq(
    N,
    d=1 / sampling_frequency
)

# Calculate magnitude spectrum
clean_magnitude = 2 * np.abs(clean_fft) / N

noisy_magnitude = 2 * np.abs(noisy_fft) / N

local_carrier=np.cos(2 * np.pi * carrier_frequency * t)
mixed_signal=2*noisy_signal*local_carrier
sos=butter(
    6,
    1000,
    btype='low',
    fs=sampling_frequency,
    output='sos'
)

recovered_signal=sosfiltfilt(sos,mixed_signal)


# ==========================================
# 7. TIME-DOMAIN PLOTS
# ==========================================

plt.figure(figsize=(12, 10))

plt.subplot(4, 1, 1)
plt.plot(t, message_signal)
plt.title("Message Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(4, 1, 2)
plt.plot(t, carrier_signal)
plt.title("Carrier Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(4, 1, 3)
plt.plot(t, modulated_signal)
plt.title("Clean DSB-SC Modulated Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(4, 1, 4)
plt.plot(t, noisy_signal)
plt.title("Noisy DSB-SC Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()
plt.show()


# ==========================================
# 8. FREQUENCY-DOMAIN COMPARISON
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    frequencies,
    clean_magnitude,
    label="Clean Signal"
)

plt.plot(
    frequencies,
    noisy_magnitude,
    label="Noisy Signal",
    alpha=0.7
)

plt.title("Clean vs Noisy Signal - Frequency Domain")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")

plt.xlim(0, 2000)

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ==========================================
# 9. SIGNAL-TO-NOISE RATIO (SNR)
# ==========================================
signal_power = np.mean(modulated_signal ** 2)
noise_power = np.mean(noise ** 2)
snr=10 * np.log10(signal_power / noise_power)






clean_mixed_signal = 2 * modulated_signal * local_carrier

clean_recovered_signal = sosfiltfilt(
    sos,
    clean_mixed_signal
)

# Noise Component at Output

recovered_noise = recovered_signal - clean_recovered_signal

# Output SNR

output_signal_power = np.mean(clean_recovered_signal ** 2)

output_noise_power = np.mean(recovered_noise ** 2)

output_snr = 10 * np.log10(
    output_signal_power / output_noise_power
)
print("========== SIGNAL ANALYSIS ==========")

print("Sampling Frequency:", sampling_frequency, "Hz")
print("Duration:", duration, "seconds")
print("Number of Samples:", N)

print("Message Frequency:", message_frequency, "Hz")
print("Carrier Frequency:", carrier_frequency, "Hz")



print("Signal Power:", output_signal_power)
print("Noise Power:", output_noise_power)


# SNR Improvement

snr_improvement = output_snr - snr

print("\n----- SNR PERFORMANCE -----")
print(f"Input SNR: {snr:.2f} dB")
print(f"Output SNR: {output_snr:.2f} dB")
print(f"SNR Improvement: {snr_improvement:.2f} dB")