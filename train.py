import os
import glob
import numpy as np
import librosa
import tensorflow as tf

SR = 16000
N_FFT = 512
HOP_LENGTH = 128
CHUNK_SECONDS = 2.0
CHUNK_SAMPLES = int(SR * CHUNK_SECONDS)

def build_unet(input_shape=(257, 256, 1)):
    inputs = tf.keras.Input(shape=input_shape)
    
    c1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    p1 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c1)
    
    c2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(p1)
    p2 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c2)
    
    b = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p2)
    
    u1 = tf.keras.layers.UpSampling2D((2, 2))(b)
    u1 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u1)
    concat1 = tf.keras.layers.Concatenate()([u1, c2])
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(concat1)
    
    u2 = tf.keras.layers.UpSampling2D((2, 2))(c3)
    u2 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u2)
    concat2 = tf.keras.layers.Concatenate()([u2, c1])
    c4 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(concat2)
    
    mask = tf.keras.layers.Conv2D(1, (1, 1), activation="sigmoid", padding="same")(c4)
    outputs = tf.keras.layers.Multiply()([inputs, mask])
    
    return tf.keras.Model(inputs, outputs)

def audio_to_mag(audio):
    if len(audio) < CHUNK_SAMPLES:
        audio = np.pad(audio, (0, CHUNK_SAMPLES - len(audio)))
    else:
        audio = audio[:CHUNK_SAMPLES]
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)[:, :256]
    mag = np.log1p(np.abs(stft))
    return mag[..., np.newaxis].astype(np.float32)

def load_dataset(clean_dir, noisy_dir):
    clean_files = sorted(glob.glob(os.path.join(clean_dir, "*.wav")))
    noisy_files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
    
    X_noisy, Y_clean = [], []
    for c_path, n_path in zip(clean_files, noisy_files):
        c_audio, _ = librosa.load(c_path, sr=SR, mono=True)
        n_audio, _ = librosa.load(n_path, sr=SR, mono=True)
        
        for start in range(0, min(len(c_audio), len(n_audio)) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES):
            X_noisy.append(audio_to_mag(n_audio[start : start + CHUNK_SAMPLES]))
            Y_clean.append(audio_to_mag(c_audio[start : start + CHUNK_SAMPLES]))
            
    return np.array(X_noisy), np.array(Y_clean)

if __name__ == "__main__":
    X_train, Y_train = load_dataset("/content/drive/MyDrive/dataset/clean", "/content/drive/MyDrive/dataset/noisy")
    
    model = build_unet()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    
    model.fit(X_train, Y_train, batch_size=16, epochs=25, validation_split=0.1)
    
    model.save_weights("model.weights.h5")
    print("Saved model.weights.h5 successfully!")
