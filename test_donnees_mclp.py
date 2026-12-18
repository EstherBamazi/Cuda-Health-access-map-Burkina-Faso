import numpy as np

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

data = np.load("data/prepared/prepared_1km.npz")

# Cellules habitées
cell_x = data["cell_x"]
cell_y = data["cell_y"]
population = data["cell_pop"]

# Centres de santé existants
fac_x = data["fac_x"]
fac_y = data["fac_y"]

# ==========================================
# 2. INFORMATIONS GENERALES
# ==========================================

print("\n========== DONNEES DU PROJET ==========")

print("Nombre de cellules :", len(cell_x))
print("Nombre de centres existants :", len(fac_x))
print("Population totale :", population.sum())

# ==========================================
# 3. VERIFICATION DES DIMENSIONS
# ==========================================

print("\n========== DIMENSIONS ==========")

print("cell_x :", cell_x.shape)
print("cell_y :", cell_y.shape)
print("population :", population.shape)
print("fac_x :", fac_x.shape)
print("fac_y :", fac_y.shape)

# ==========================================
# 4. VERIFICATION DES TYPES
# ==========================================

print("\n========== TYPES DE DONNEES ==========")

print("Type cell_x :", cell_x.dtype)
print("Type cell_y :", cell_y.dtype)
print("Type population :", population.dtype)
print("Type fac_x :", fac_x.dtype)
print("Type fac_y :", fac_y.dtype)

# ==========================================
# 5. AFFICHAGE DE QUELQUES DONNEES
# ==========================================

print("\n========== PREMIERES CELLULES ==========")

for i in range(min(5, len(cell_x))):
    print(
        f"Cellule {i + 1} : "
        f"X={cell_x[i]}, "
        f"Y={cell_y[i]}, "
        f"Population={population[i]}"
    )

print("\n========== PREMIERS CENTRES ==========")

for i in range(min(5, len(fac_x))):
    print(
        f"Centre {i + 1} : "
        f"X={fac_x[i]}, "
        f"Y={fac_y[i]}"
    )

# ==========================================
# 6. VERIFICATION DE LA QUALITE DES DONNEES
# ==========================================

print("\n========== VERIFICATIONS ==========")

print("Coordonnées cellules valides :",
      np.isfinite(cell_x).all() and np.isfinite(cell_y).all())

print("Populations positives :",
      np.all(population > 0))

print("Coordonnées centres valides :",
      np.isfinite(fac_x).all() and np.isfinite(fac_y).all())

print("\n========== FIN DU TEST ==========")