import joblib
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


MODEL_FILE = "rf_emg_model.pkl"
SCALER_FILE = "scaler_emg.pkl"

FS = 512
WINDOW_MS = 250
OVERLAP_MS = 125
WINDOW_SIZE = int(FS * (WINDOW_MS / 1000))
STEP_SIZE = int(FS * ((WINDOW_MS - OVERLAP_MS) / 1000))

# Clase
CLASE_MISCARE = {
    0: "Mișcarea 0",
    1: "Mișcarea 1 ",
    2: "Mișcarea 2 ",
    3: "Necunoscut"
}




def bandpass_filter(signal, fs, low=20, high=450, order=4):
    nyq = 0.5 * fs
    if high >= nyq: high = nyq - 1.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal)


def extract_features_per_muscle(window):
    rms = np.sqrt(np.mean(window ** 2))
    wl = np.sum(np.abs(np.diff(window)))
    threshold = 0.015
    zcr = np.sum((window[:-1] * window[1:] < 0) & (np.abs(np.diff(window)) > threshold))
    return {"RMS": rms, "WL": wl, "ZCR": zcr}


def calculate_coactivation(val1, val2):
    if (val1 + val2) == 0: return 0
    return (2 * min(val1, val2)) / (val1 + val2)


def process_file_and_predict(file_path, model, scaler):
    print(f"Analizez fișierul: {file_path}")

    #  ÎNCĂRCARE ȘI DETECTARE DIMENSIUNI
    try:
        data = np.load(file_path).astype(np.float32)

        # Transpunem dacă e (Canale, Timp) -> Vrem (Timp, Canale)
        if data.shape[0] < data.shape[1] and data.shape[0] <= 8:
            data = data.T

        num_canale = data.shape[1]
        print(f" -> Structură detectată: {data.shape[0]} eșantioane pe {num_canale} canale.")

    except Exception as e:
        print(f"Eroare la încărcare: {e}")
        return None, None, None, None


    try:
        # Filtrare preliminară pe toate canalele detectate
        filtered_data = np.zeros_like(data)
        for ch in range(num_canale):
            sig = data[:, ch] - np.mean(data[:, ch])  # Centrare
            filtered_data[:, ch] = bandpass_filter(sig, FS)

        # LOGICA DE SELECȚIE A CANALELOR
        if num_canale == 8:
            print(" -> Mod 8 Canale: Aplicare grupare (Media 0-3 vs 4-7)")
            # Grup 1 (0-3) vs Grup 2 (4-7)
            # Folosim np.abs (rectificare) înainte de medie
            sig_grup1 = np.mean(np.abs(filtered_data[:, 0:4]), axis=1)
            sig_grup2 = np.mean(np.abs(filtered_data[:, 4:8]), axis=1)

        elif num_canale == 2:
            print(" -> Mod 2 Canale: Utilizare directă (Ch 0 vs Ch 1)")
            # Grup 1 = Canal 0, Grup 2 = Canal 1
            # Aplicăm rectificare (abs) pentru a obține anvelopa de putere
            sig_grup1 = np.abs(filtered_data[:, 0])
            sig_grup2 = np.abs(filtered_data[:, 1])

        else:
            print(f"EROARE: Număr de canale neașteptat ({num_canale}). Modelul acceptă doar 2 sau 8.")
            return None, None, None, None

    except Exception as e:
        print(f"Eroare la procesare semnal: {e}")
        return None, None, None, None


    predictions = []
    time_points = []
    all_features = []

    num_samples = len(sig_grup1)

    for start in range(0, num_samples - WINDOW_SIZE, STEP_SIZE):
        end = start + WINDOW_SIZE

        win_1 = sig_grup1[start:end]
        win_2 = sig_grup2[start:end]

        # Feature Extraction
        f1 = extract_features_per_muscle(win_1)
        f2 = extract_features_per_muscle(win_2)

        # Relaționale
        ratio = f1["RMS"] / (f2["RMS"] + 1e-6)
        coactiv = calculate_coactivation(f1["RMS"], f2["RMS"])
        diff_wl = f1["WL"] - f2["WL"]

        # Vector final (9 valori)
        feat_vec = [
            f1["RMS"], f1["WL"], f1["ZCR"],
            f2["RMS"], f2["WL"], f2["ZCR"],
            ratio, coactiv, diff_wl
        ]

        all_features.append(feat_vec)
        time_points.append((start + WINDOW_SIZE / 2) / FS)

    if len(all_features) > 0:
        X_scaled = scaler.transform(np.array(all_features))
        y_pred = model.predict(X_scaled)
        return sig_grup1, sig_grup2, time_points, y_pred
    else:
        print("Fișier prea scurt.")
        return None, None, None, None


def plot_results(sig1, sig2, time_points, predictions):
    t_signal = np.arange(len(sig1)) / FS

    plt.figure(figsize=(12, 8))

    # Grafic Semnale
    plt.subplot(2, 1, 1)
    plt.plot(t_signal, sig1, label='Grup 1 (Canal 0/0-3)', color='#1f77b4', alpha=0.8)
    plt.plot(t_signal, sig2, label='Grup 2 (Canal 1/4-7)', color='#ff7f0e', alpha=0.8)
    plt.title('Semnale EMG Procesate (Anvelopă)')
    plt.legend()
    plt.ylabel('Amplitudine')
    plt.grid(True, alpha=0.3)

    # Grafic Predicții
    plt.subplot(2, 1, 2)
    plt.step(time_points, predictions, where='mid', color='black', linewidth=2)
    plt.yticks([0, 1, 2], ['Mișc 0 ', 'Mișc 1', 'Mișc 2'])
    plt.ylim(-0.5, 2.5)
    plt.title('Clasificare Automată')
    plt.xlabel('Timp (secunde)')
    plt.grid(True, alpha=0.3)
    plt.fill_between(time_points, predictions, step='mid', alpha=0.2, color='green')

    plt.tight_layout()
    plt.show()


# --- 3. MAIN ---
if __name__ == "__main__":
    try:
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
    except:
        print("EROARE: Nu găsesc fișierele .pkl!")
        exit()


    FILE_TO_TEST = ("Validare_test/Subiect_63_2_r.npy")

    s1, s2, times, preds = process_file_and_predict(FILE_TO_TEST, model, scaler)

    if preds is not None:
        plot_results(s1, s2, times, preds)
        print("\n" + "=" * 50)
        print(f" RAPORT STATISTIC: {FILE_TO_TEST}")
        print("=" * 50)

        unique, counts = np.unique(preds, return_counts=True)
        total_frames = len(preds)

        # Găsim mișcarea predominantă
        dom_idx = np.argmax(counts)
        dom_class = unique[dom_idx]

        print(f"Total ferestre analizate: {total_frames}\n")
        print("Distribuția detectată:")

        for cls, count in zip(unique, counts):
            nume = CLASE_MISCARE.get(cls, "Necunoscut")
            procent = (count / total_frames) * 100
            # Bară vizuală simplă în text
            bar = "#" * int(procent / 5)
            print(f"  [{cls}] {nume:<25} : {count:3d} ferestre ({procent:5.1f}%) {bar}")

        print("-" * 50)
        print(f" CONCLUZIE: Predomină {CLASE_MISCARE.get(dom_class).upper()}")
        print("=" * 50 + "\n")