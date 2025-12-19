import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import firwin, butter, lfilter
import sounddevice as sd
import noisereduce as nr
from scipy.signal import lfilter_zi

# PARAMETERS
AUDIO_FILE = "audio.wav"
FILTER_ORDER = 2
CUTOFF_HZ = 1500
BLOCKSIZE = 4096
DEVICE = (1, 3)  
RECORD_DURATION = 5  

# SIGNAL PREPARATION
signal, fs = librosa.load(AUDIO_FILE, sr=None)
time = np.arange(len(signal)) / fs

plt.figure(figsize=(10,4))
plt.plot(time, signal)
plt.title("Original Audio Signal (Time Domain)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.show()

# NOISE REDUCTION
signal_nr = nr.reduce_noise(y=signal, sr=fs)

plt.figure(figsize=(10,4))
plt.plot(time, signal_nr)
plt.title("Noise-Reduced Signal (Offline)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.show()

# CONVOLUTION (ECHO)
impulse = np.zeros(int(0.5 * fs))
impulse[0] = 1
impulse[int(0.2 * fs)] = 0.6

convolved = np.convolve(signal_nr, impulse, mode="same")

plt.figure(figsize=(10,4))
plt.plot(time, convolved)
plt.title("Convolved Signal (Echo Effect)")
plt.show()

# CORRELATION
auto_corr = np.correlate(signal_nr, signal_nr, mode="full")
cross_corr = np.correlate(signal_nr, convolved, mode="full")

plt.figure(figsize=(10,4))
plt.plot(auto_corr)
plt.title("Auto-correlation")
plt.show()

plt.figure(figsize=(10,4))
plt.plot(cross_corr)
plt.title("Cross-correlation")
plt.show()

# FIR & IIR FILTERS
fir = firwin(101, 3000, fs=fs)
fir_out = lfilter(fir, 1.0, signal_nr)

b, a = butter(FILTER_ORDER, CUTOFF_HZ, btype='low', fs=fs)
iir_out = lfilter(b, a, signal_nr)

plt.figure(figsize=(10,4))
plt.plot(time, signal_nr, label="Original")
plt.plot(time, fir_out, label="FIR")
plt.plot(time, iir_out, label="IIR")
plt.legend()
plt.title("FIR vs IIR Filtered Signals")
plt.show()

# MULTIRATE DSP
down = signal_nr[::2]  
up = np.zeros(len(signal_nr)*2)
up[::2] = signal_nr  

# FFT / SPECTRUM
fft = np.fft.fft(signal_nr)
freq = np.fft.fftfreq(len(signal_nr), 1/fs)

plt.figure(figsize=(10,4))
plt.plot(freq[:len(freq)//2], np.abs(fft)[:len(freq)//2])
plt.xlim(0, 5000)
plt.title("Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.show()

# REAL-TIME DSP SIMULATION (FILTER + ECHO)
b, a = butter(FILTER_ORDER, CUTOFF_HZ, btype='low', fs=fs)
zi = lfilter_zi(b, a) 

AMPLIFY = 3.0      
ECHO_GAIN = 0.6    
ECHO_DELAY_SEC = 0.2  
echo_buffer = np.zeros(int(ECHO_DELAY_SEC * fs))  

print("Real-time DSP: Speak now (Ctrl+C to stop)...")

def callback(indata, outdata, frames, time, status):
    global zi, echo_buffer
    if status:
        print(status)
    
    mono = indata[:, 0].astype(np.float32)
    
    filtered, zi = lfilter(b, a, mono, zi=zi)
    
    filtered = filtered * AMPLIFY
    
    out = np.zeros_like(filtered)
    delay_samples = len(echo_buffer)
    if len(filtered) >= delay_samples:
        out[delay_samples:] = filtered[:-delay_samples] * ECHO_GAIN
    
    outdata[:, 0] = np.clip(filtered + out, -1.0, 1.0)
    
    if len(filtered) >= delay_samples:
        echo_buffer = filtered[-delay_samples:]
    else:
        echo_buffer[:len(filtered)] = filtered

with sd.Stream(
    samplerate=fs,
    channels=1,
    dtype='float32',
    callback=callback,
    blocksize=BLOCKSIZE,
    device=DEVICE
):
    while True:
        sd.sleep(1000)