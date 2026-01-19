import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


FOLDER_DATE = "Date_Bune"  # Folderul cu fișiere .npy
FS = 512  # Frecvența de eșantionare

# Procesăm fișierele pentru Mișcarea 2
MISCARE_TARGET = 2

# Praguri asimetrie
LIMITA_HEALTHY = 15.0
LIMITA_MILD = 30.0
LIMITA_MODERATE = 50.0


def bandpass_filter(signal, fs, low=20, high=200, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal)


def get_asymmetry_class(k_val):
    if k_val < LIMITA_HEALTHY:
        return "Sănătos"
    elif k_val < LIMITA_MILD:
        return "Asimetrie Ușoară"
    elif k_val < LIMITA_MODERATE:
        return "Asimetrie Moderată"
    else:
        return "Asimetrie Severă"


def process_asymmetry_filtered():
    if not os.path.exists(FOLDER_DATE):
        print(f"Eroare: Nu găsesc folderul '{FOLDER_DATE}'")
        return

    files = [f for f in os.listdir(FOLDER_DATE) if f.endswith('.npy')]
    data_report = []

    print(f"Filtrare activă: Căutăm doar Mișcarea {MISCARE_TARGET}...")

    processed_count = 0

    for file_name in files:
        try:

            parts = file_name.split('_')


            try:
                clasa_miscare = int(parts[2])
            except:
                continue

            if clasa_miscare != MISCARE_TARGET:
                continue



            path = os.path.join(FOLDER_DATE, file_name)
            raw_data = np.load(path).astype(np.float32)

            if raw_data.shape[0] < raw_data.shape[1] and raw_data.shape[0] <= 8:
                raw_data = raw_data.T

            num_channels = raw_data.shape[1]
            processed_data = np.zeros_like(raw_data)

            for ch in range(num_channels):
                sig = raw_data[:, ch] - np.mean(raw_data[:, ch])
                processed_data[:, ch] = bandpass_filter(sig, FS)



                grup1 = np.mean(np.abs(processed_data[:, 0:4]), axis=1)
                grup2 = np.mean(np.abs(processed_data[:, 4:8]), axis=1)


            # Calcul RMS
            rms1 = np.sqrt(np.mean(grup1 ** 2))
            rms2 = np.sqrt(np.mean(grup2 ** 2))

            if max(rms1, rms2) == 0: continue

            # Formula K_as
            k_as = (abs(rms1 - rms2) / max(rms1, rms2)) * 100

            data_report.append({
                "Nume Fișier": file_name,
                "RMS Grup 1": round(rms1, 2),
                "RMS Grup 2": round(rms2, 2),
                "K_As (%)": round(k_as, 2),
                "Diagnostic": get_asymmetry_class(k_as)
            })

            processed_count += 1

        except Exception as e:
            print(f"Eroare la {file_name}: {e}")
            continue

    print(f"\nAnaliză completă: Au fost procesate {processed_count}.")

    # --- GENERARE REZULTATE ---
    if not data_report:
        print("Nu s-au găsit fișiere valide pentru această mișcare.")
        return

    df = pd.DataFrame(data_report)

    # Salvare CSV specific
    csv_name = f"Raport_Asimetrie.csv"
    df.to_csv(csv_name, index=False)
    print(f"Raport salvat în: {csv_name}")

    # Statistici
    counts = df['Diagnostic'].value_counts()
    print("\nDISTRIBUȚIA SUBIECȚILOR:")
    print(counts)

    # Grafic
    plt.figure(figsize=(10, 6))
    colors_map = {
        "Sănătos": "#66c2a5",
        "Asimetrie Ușoară": "#fee08b",
        "Asimetrie Moderată": "#fdae61",
        "Asimetrie Severă": "#d53e4f"
    }
    pie_colors = [colors_map.get(lbl, 'gray') for lbl in counts.index]

    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=pie_colors,
            explode=[0.05] * len(counts))
    plt.title(f'Distribuția Asimetriei')
    plt.show()


if __name__ == "__main__":
    process_asymmetry_filtered()