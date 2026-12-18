import numpy as np

# Chargement des données
data = np.load("data/prepared/prepared_1km.npz")

cell_x = data["cell_x"]
cell_y = data["cell_y"]
cell_row = data["cell_row"]
cell_col = data["cell_col"]

fac_x = data["fac_x"]
fac_y = data["fac_y"]

RAYON = 10_000
TAILLE_BLOC = 10

# Calcul des distances aux centres existants
# (les distances ont déjà été calculées dans notre précédent script,
# mais nous les recalculons ici pour garder ce test autonome)

distances_min = np.full(len(cell_x), np.inf, dtype=np.float32)

for debut in range(0, len(cell_x), 5000):
    fin = min(debut + 5000, len(cell_x))

    dx = cell_x[debut:fin, None] - fac_x[None, :]
    dy = cell_y[debut:fin, None] - fac_y[None, :]

    d2 = dx**2 + dy**2

    distances_min[debut:fin] = np.sqrt(
        np.min(d2, axis=1)
    )

# Identification des cellules admissibles
masque = distances_min > RAYON

indices = np.where(masque)[0]

# Regroupement par blocs de 10 x 10
groupes = {}

for i in indices:

    bloc_ligne = cell_row[i] // TAILLE_BLOC
    bloc_colonne = cell_col[i] // TAILLE_BLOC

    cle = (bloc_ligne, bloc_colonne)

    if cle not in groupes:
        groupes[cle] = []

    groupes[cle].append(i)

# Sélection d'un candidat par bloc
candidats_reduits = []

for (ligne, colonne), membres in groupes.items():

    centre_ligne = ligne * TAILLE_BLOC + (TAILLE_BLOC - 1) / 2
    centre_colonne = colonne * TAILLE_BLOC + (TAILLE_BLOC - 1) / 2

    meilleur = min(
        membres,
        key=lambda i: (
            (cell_row[i] - centre_ligne)**2
            + (cell_col[i] - centre_colonne)**2
        )
    )

    candidats_reduits.append(meilleur)

candidats_reduits = np.array(candidats_reduits)

print("\n========== REDUCTION DES CANDIDATS ==========")

print("Candidats initiaux :", len(indices))

print("Candidats apres reduction :", len(candidats_reduits))

print(
    "Reduction :",
    round(
        (1 - len(candidats_reduits) / len(indices)) * 100,
        2
    ),
    "%"
)

print("\nPremiers candidats reduits :")

for j, i in enumerate(candidats_reduits[:5]):
    print(
        f"Candidat {j+1} : "
        f"X={cell_x[i]:.2f}, "
        f"Y={cell_y[i]:.2f}"
    )

print("\n========== FIN DU TEST ==========")