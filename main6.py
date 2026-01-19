import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


DATA_FOLDER = "Date_Bune"  # Folderul cu fișierele .npy filtrate
FS = 512  # Frecvența de eșantionare (Hz)
WINDOW_MS = 250  # 250ms
OVERLAP_MS = 125  # 50% overlap
MODEL_FILE = "rf_emg_model.pkl"
SCALER_FILE = "scaler_emg.pkl"

# Calculăm dimensiunile în eșantioane
WINDOW_SIZE = int(FS * (WINDOW_MS / 1000))
STEP_SIZE = int(FS * ((WINDOW_MS - OVERLAP_MS) / 1000))




def bandpass_filter(signal, fs, low=20, high=450, order=4):

    nyq = 0.5 * fs
    if high >= nyq: high = nyq - 1.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal)


def calculate_coactivation(val1, val2):
    """
    Formula: 2 * min(A, B) / (A + B)
    """
    if (val1 + val2) == 0: return 0
    return (2 * min(val1, val2)) / (val1 + val2)


def extract_features_per_muscle(window):

    # 1. RMS (Root Mean Square)
    rms = np.sqrt(np.mean(window ** 2))

    # 2. WL (Waveform Length)
    wl = np.sum(np.abs(np.diff(window)))

    # 3. ZCR (Zero Crossing Rate)
    threshold = 0.015
    zcr = np.sum((window[:-1] * window[1:] < 0) & (np.abs(np.diff(window)) > threshold))

    return {"RMS": rms, "WL": wl, "ZCR": zcr}




def build_dataset_relational(folder_path):
    X = []
    y = []

    file_list = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
    print(f"Procesare dataset: {len(file_list)} fișiere găsite.")

    for file_name in file_list:
        try:
            #  Extragere Label
            parts = file_name.split('_')
            label = int(parts[2])

            #  Încărcare Date
            path = os.path.join(folder_path, file_name)
            data = np.load(path).astype(np.float32)
            if data.shape[0] == 8: data = data.T  # (Samples, 8)

            #  Grupare si procesare
            #  Filtrare Bandpass pe toate canalele
            filtered_data = np.zeros_like(data)
            for ch in range(8):
                # Centrare + Filtrare
                sig = data[:, ch] - np.mean(data[:, ch])
                filtered_data[:, ch] = bandpass_filter(sig, FS)


            # Canalele 0-3:
            # Canalele 4-7:
            biceps_signal = np.mean(np.abs(filtered_data[:, 0:4]), axis=1)
            triceps_signal = np.mean(np.abs(filtered_data[:, 4:8]), axis=1)

            # Fereastra glisanta
            num_samples = len(biceps_signal)
            for start in range(0, num_samples - WINDOW_SIZE, STEP_SIZE):
                end = start + WINDOW_SIZE

                win_b = biceps_signal[start:end]
                win_t = triceps_signal[start:end]

                #  Trasaturi individuale
                feats_b = extract_features_per_muscle(win_b)
                feats_t = extract_features_per_muscle(win_t)

                #  ANALIZĂ RELAȚIONALĂ (Co-activare)
                # Raportul RMS (Biceps / Triceps)
                ratio_rms = feats_b["RMS"] / (feats_t["RMS"] + 1e-6)

                # Index Co-activare
                coactiv = calculate_coactivation(feats_b["RMS"], feats_t["RMS"])

                # Diferența de activare
                diff_wl = feats_b["WL"] - feats_t["WL"]

                # G. VECTOR FINAL

                features_vector = [
                    feats_b["RMS"], feats_b["WL"], feats_b["ZCR"],
                    feats_t["RMS"], feats_t["WL"], feats_t["ZCR"],
                    ratio_rms, coactiv, diff_wl
                ]

                X.append(features_vector)
                y.append(label)

        except Exception as e:
            continue

    return np.array(X), np.array(y)



if __name__ == "__main__":
    #  Construire Dataset
    X, y = build_dataset_relational(DATA_FOLDER)
    print(f"Dataset Generat: {X.shape} (Ferestre x 9 Features)")

    # Împărțire Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # C. Normalizare
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # D. Clasificare (Random Forest)
    print("Antrenare Random Forest...")
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train_scaled, y_train)

    # E. Evaluare
    y_pred = clf.predict(X_test_scaled)
    print(f"\nAcuratețe: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nRaport Detaliat:")
    print(classification_report(y_test, y_pred))
    print(f"\nSalvare model și scaler...")

    # 1. Salvăm Modelul
    joblib.dump(clf, MODEL_FILE)

    # 2. Salvăm Scaler-ul
    joblib.dump(scaler, SCALER_FILE)

    # F. Matricea de Confuzie
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Matrice de Confuzie')
    plt.ylabel('Adevărat')
    plt.xlabel('Predicție')
    plt.show()