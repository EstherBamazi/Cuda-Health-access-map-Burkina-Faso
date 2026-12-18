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

# Tableau indiquant si chaque cellule est couverte
deja_couvertes = np.zeros(NB_CELLULES, dtype=bool)

distances_min = np.full(NB_CELLULES, np.inf, dtype=np.float32)

# ==========================================
# 3. CALCUL DES DISTANCES PAR BLOCS
# ==========================================

for debut in range(0, NB_CELLULES, TAILLE_BLOC):

    fin = min(debut + TAILLE_BLOC, NB_CELLULES)

    x = cell_x[debut:fin, None]
    y = cell_y[debut:fin, None]

    dx = x - fac_x[None, :]
    dy = y - fac_y[None, :]

    d2 = dx**2 + dy**2

    distances_bloc = np.sqrt(np.min(d2, axis=1))

    distances_min[debut:fin] = distances_bloc

    deja_couvertes[debut:fin] = distances_bloc <= RAYON

    print(f"Cellules traitees : {fin}/{NB_CELLULES}")

# ==========================================
# 4. CALCUL DES RESULTATS
# ==========================================

population_totale = population.sum()

population_couverte = population[deja_couvertes].sum()

population_non_couverte = population[~deja_couvertes].sum()

pourcentage_couvert = (
    population_couverte / population_totale
) * 100

pourcentage_non_couvert = (
    population_non_couverte / population_totale
) * 100

# ==========================================
# 5. AFFICHAGE
# ==========================================

print("\n========== COUVERTURE INITIALE ==========")

print("Nombre total de cellules :", NB_CELLULES)

print("Cellules couvertes :", np.sum(deja_couvertes))

print("Cellules non couvertes :", np.sum(~deja_couvertes))

print("Population totale :", round(float(population_totale)))

print("Population couverte :", round(float(population_couverte)))

print("Population non couverte :", round(float(population_non_couverte)))

print("Pourcentage couvert :", round(float(pourcentage_couvert), 2), "%")

print("Pourcentage non couvert :", round(float(pourcentage_non_couvert), 2), "%")

print("\n========== FIN DU CALCUL ==========")