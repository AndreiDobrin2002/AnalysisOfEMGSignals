import os
import shutil
import numpy as np
import glob
from collections import Counter

# --- CONFIGURARE ---
FOLDER_SURSA = "sEmg_databases"  # Folderul cu fișierele originale
FOLDER_DESTINATIE = "Date_Bune"  # Folderul pentru fișierele curate
PRAG_ACTIVITATE = 5  # Sensibilitatea filtrului de zgomot


def extrage_clasa_din_nume(nume_fisier):
    """
    Parsează numele de tip 'Subiect_1_0_r.npy' pentru a extrage clasa.
    Logica: Split după '_', luăm penultimul element.
    Ex: 'Subiect_1_0_r.npy' -> ['Subiect', '1', '0', 'r'] -> Clasa este '0'
    """
    try:
        nume_fara_ext = os.path.splitext(nume_fisier)[0]  # Scoate .npy
        parti = nume_fara_ext.split('_')

        # Căutăm cifra care reprezintă mișcarea.
        # Bazat pe formatul tău, este elementul dinaintea lui "r" (penultimul)
        clasa = parti[-2]

        # Verificăm dacă e număr
        if clasa.isdigit():
            return int(clasa)
        else:
            return "Necunoscut"
    except:
        return "Eroare_Format"


def verifica_calitate_fisier(file_path):
    """ Returnează True dacă semnalul este valid (fără erori majore). """
    try:
        data = np.load(file_path)
        if data.shape[0] == 8: data = data.T

        # 1. Verificare Canale Moarte (std aproape 0)
        stds = np.std(data, axis=0)
        if np.any(stds < 0.5): return False

        # 2. Verificare Activitate vs Zgomot
        max_vals = np.max(data, axis=0)
        min_vals = np.min(data, axis=0)
        has_activity = np.any((max_vals > (128 + PRAG_ACTIVITATE)) | (min_vals < (128 - PRAG_ACTIVITATE)))
        if not has_activity: return False

        # 3. Verificare Saturație (>50% din semnal e blocat la capete)
        total_samples = data.size
        saturated = np.sum(data == 255) + np.sum(data == 0)
        if (saturated / total_samples) > 0.5: return False

        return True
    except:
        return False


def proceseaza_si_numara():
    # Curățăm folderul destinație (opțional, pentru a nu dubla la rulări repetate)
    if os.path.exists(FOLDER_DESTINATIE):
        shutil.rmtree(FOLDER_DESTINATIE)
    os.makedirs(FOLDER_DESTINATIE)

    fisiere = glob.glob(os.path.join(FOLDER_SURSA, "*.npy"))
    print(f"Analizez {len(fisiere)} fișiere...\n")

    # Counter pentru statistică: {Clasa_0: nr, Clasa_1: nr, ...}
    statistici = Counter()
    total_bune = 0

    for cale_fisier in fisiere:
        nume_fisier = os.path.basename(cale_fisier)

        # 1. Extragem Clasa (chiar dacă fișierul e rău, vrem să știm ce era)
        clasa_miscare = extrage_clasa_din_nume(nume_fisier)

        # 2. Verificăm Calitatea
        if verifica_calitate_fisier(cale_fisier):
            # Copiem
            cale_dest = os.path.join(FOLDER_DESTINATIE, nume_fisier)
            shutil.copy2(cale_fisier, cale_dest)

            # Actualizăm statistica
            statistici[clasa_miscare] += 1
            total_bune += 1
        else:
            # Opțional: Poți număra și fișierele respinse dacă vrei
            pass

    # --- RAPORT FINAL ---
    print("\n" + "=" * 40)
    print(" RAPORT FINAL DE FILTRARE")
    print("=" * 40)
    print(f"Total fișiere procesate: {len(fisiere)}")
    print(f"Total fișiere BUNE:      {total_bune}")
    print(f"Total fișiere RESPINSE:  {len(fisiere) - total_bune}")
    print("-" * 40)
    print("Distribuția pe Clase (Măsurători Bune):")

    # Sortăm clasele ca să le afișăm în ordine (0, 1, 2...)
    clase_sortate = sorted(statistici.keys())

    for clasa in clase_sortate:
        nr_fisiere = statistici[clasa]
        print(f"  -> Mișcarea {clasa}: {nr_fisiere} fișiere")

    print("=" * 40)


if __name__ == "__main__":
    proceseaza_si_numara()