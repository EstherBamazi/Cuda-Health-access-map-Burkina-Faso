import numpy as np

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

data = np.load("data/prepared/prepared_1km.npz")

cell_x = data["cell_x"]
cell_y = data["cell_y"]
population = data["cell_pop"]

fac_x = data["fac_x"]
fac_y = data["fac_y"]

# ==========================================
# 2. PARAMETRES
# ==========================================

RAYON = 10_000
TAILLE_BLOC = 5000

NB_CELLULES = len(cell_x)

distances_min = np.full(NB_CELLULES, np.inf, dtype=np.float32)

# ==========================================
# 3. DISTANCES AUX CENTRES EXISTANTS
# ==========================================

for debut in range(0, NB_CELLULES, TAILLE_BLOC):

    fin = min(debut + TAILLE_BLOC, NB_CELLULES)

    x = cell_x[debut:fin, None]
    y = cell_y[debut:fin, None]

    dx = x - fac_x[None, :]
    dy = y - fac_y[None, :]

    d2 = dx**2 + dy**2

    distances_min[debut:fin] = np.sqrt(
        np.min(d2, axis=1)
    )

# ==========================================
# 4. IDENTIFICATION DES CANDIDATS
# ==========================================

candidats_valides = distances_min > RAYON

candidats_x = cell_x[candidats_valides]
candidats_y = cell_y[candidats_valides]

population_candidats = population[candidats_valides]

# ==========================================
# 5. AFFICHAGE DES RESULTATS
# ==========================================

print("\n========== CANDIDATS ADMISSIBLES ==========")

print("Nombre total de cellules :", NB_CELLULES)

print("Nombre de candidats admissibles :",
      len(candidats_x))

print("Nombre de cellules non admissibles :",
      NB_CELLULES - len(candidats_x))

print("Population située dans les cellules candidates :",
      round(float(population_candidats.sum())))

print("\nPremiers candidats :")

for i in range(min(5, len(candidats_x))):
    print(
        f"Candidat {i + 1} : "
        f"X={candidats_x[i]:.2f}, "
        f"Y={candidats_y[i]:.2f}"
    )

print("\n========== FIN DU TEST ==========")