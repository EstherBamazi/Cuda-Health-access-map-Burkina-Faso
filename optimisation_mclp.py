import numpy as np

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

data = np.load("data/prepared/prepared_1km.npz")

# Cellules représentant la population
cell_x = data["cell_x"]
cell_y = data["cell_y"]
population = data["cell_pop"]

# Centres de santé existants
fac_x = data["fac_x"]
fac_y = data["fac_y"]

# Paramètres
RAYON = 10_000       # 10 km en mètres
K = 5                # Nombre de nouveaux centres
TAILLE_BLOC = 5000

# ==========================================
# 2. CALCUL DE LA COUVERTURE INITIALE
# ==========================================

nb_cellules = len(cell_x)

distances_min = np.full(
    nb_cellules,
    np.inf,
    dtype=np.float32
)

print("Calcul de la couverture initiale...")

for debut in range(0, nb_cellules, TAILLE_BLOC):

    fin = min(debut + TAILLE_BLOC, nb_cellules)

    dx = cell_x[debut:fin, None] - fac_x[None, :]
    dy = cell_y[debut:fin, None] - fac_y[None, :]

    d2 = dx**2 + dy**2

    distances_min[debut:fin] = np.sqrt(
        np.min(d2, axis=1)
    )

    print(f"Cellules traitees : {fin}/{nb_cellules}")

# Une cellule est couverte si elle se trouve
# à 10 km ou moins d'un centre existant.

deja_couvertes = distances_min <= RAYON

print("\nCouverture initiale calculee.")

# ==========================================
# 3. AFFICHAGE DE LA COUVERTURE INITIALE
# ==========================================

population_totale = np.sum(population, dtype=np.float64)

population_couverte = np.sum(
    population[deja_couvertes],
    dtype=np.float64
)

pourcentage = population_couverte / population_totale * 100

print("\n========== COUVERTURE INITIALE ==========")

print("Population totale :", round(population_totale))
print("Population couverte :", round(population_couverte))
print("Pourcentage couvert :", round(pourcentage, 2), "%")

# ==========================================
# 4. IDENTIFICATION DES CANDIDATS
# ==========================================

candidats_admissibles = distances_min > RAYON

indices_candidats = np.where(candidats_admissibles)[0]

print("\nNombre de candidats initiaux :", len(indices_candidats))

# ==========================================
# 5. REDUCTION DES CANDIDATS
# ==========================================

TAILLE_GRILLE = 10

cell_row = data["cell_row"]
cell_col = data["cell_col"]

groupes = {}

for i in indices_candidats:

    bloc_ligne = cell_row[i] // TAILLE_GRILLE
    bloc_colonne = cell_col[i] // TAILLE_GRILLE

    cle = (bloc_ligne, bloc_colonne)

    if cle not in groupes:
        groupes[cle] = []

    groupes[cle].append(i)

candidats_reduits = []

for (ligne, colonne), membres in groupes.items():

    centre_ligne = ligne * TAILLE_GRILLE + 4.5
    centre_colonne = colonne * TAILLE_GRILLE + 4.5

    meilleur = min(
        membres,
        key=lambda i: (
            (cell_row[i] - centre_ligne)**2
            + (cell_col[i] - centre_colonne)**2
        )
    )

    candidats_reduits.append(meilleur)

candidats_reduits = np.array(candidats_reduits)

candidats_x = cell_x[candidats_reduits]
candidats_y = cell_y[candidats_reduits]

print("Nombre de candidats reduits :", len(candidats_reduits))

print("\nChargement et préparation terminés.")

# ==========================================
# 6. CALCUL DU GAIN DE CHAQUE CANDIDAT
# ==========================================

print("\nCalcul des gains potentiels...")

NB_CANDIDATS = len(candidats_x)
gains = np.zeros(NB_CANDIDATS, dtype=np.float64)

# Les cellules qui ne sont pas encore couvertes
indices_non_couverts = np.where(~deja_couvertes)[0]

x_non_couverts = cell_x[indices_non_couverts]
y_non_couverts = cell_y[indices_non_couverts]
pop_non_couverts = population[indices_non_couverts]

# Traitement par blocs de candidats
TAILLE_BLOC_CANDIDATS = 25

for debut in range(0, NB_CANDIDATS, TAILLE_BLOC_CANDIDATS):

    fin = min(
        debut + TAILLE_BLOC_CANDIDATS,
        NB_CANDIDATS
    )

    # Coordonnées des candidats du bloc
    cx = candidats_x[debut:fin]
    cy = candidats_y[debut:fin]

    # Distances entre candidats et cellules non couvertes
    dx = cx[:, None] - x_non_couverts[None, :]
    dy = cy[:, None] - y_non_couverts[None, :]

    distances2 = dx**2 + dy**2

    # Une cellule est couverte si sa distance est <= 10 km
    couvertures = distances2 <= RAYON**2

    # Somme de la population nouvellement couverte
    gains[debut:fin] = (
        couvertures @ pop_non_couverts.astype(np.float64)
    )

    print(
        f"Candidats traites : {fin}/{NB_CANDIDATS}"
    )

print("\n========== ANALYSE DES GAINS ==========")

print("Nombre de candidats :", NB_CANDIDATS)

print("Gain maximal :", round(np.max(gains)))

print("Gain minimal :", round(np.min(gains)))

print("Gain moyen :", round(np.mean(gains)))

print("\n========== FIN DU CALCUL DES GAINS ==========")

# ==========================================
# 7. ALGORITHME GLOUTON (GREEDY)
# ==========================================

print("\n========== OPTIMISATION GLOUTONNE ==========")

# Population déjà couverte par les centres existants
population_initiale = np.sum(
    population[deja_couvertes],
    dtype=np.float64
)

# État de couverture des cellules
couvertes = deja_couvertes.copy()

# Liste des centres sélectionnés
centres_selectionnes = []

# Population totale
population_totale = np.sum(population, dtype=np.float64)

# Sélection de K nouveaux centres
for etape in range(K):

    meilleurs_gain = -1
    meilleur_candidat = -1

    # Examiner chaque candidat non sélectionné
    for j in range(NB_CANDIDATS):

        if j in centres_selectionnes:
            continue

        # Distance entre le candidat et toutes les cellules
        dx = cell_x - candidats_x[j]
        dy = cell_y - candidats_y[j]

        distances2 = dx**2 + dy**2

        # Cellules que ce candidat pourrait couvrir
        nouvelle_couverture = (
            (distances2 <= RAYON**2) & (~couvertes)
        )

        # Gain démographique
        gain = np.sum(
            population[nouvelle_couverture],
            dtype=np.float64
        )

        if gain > meilleurs_gain:
            meilleurs_gain = gain
            meilleur_candidat = j

    # Sélection du meilleur candidat
    centres_selectionnes.append(meilleur_candidat)

    # Mise à jour de la couverture
    dx = cell_x - candidats_x[meilleur_candidat]
    dy = cell_y - candidats_y[meilleur_candidat]

    distances2 = dx**2 + dy**2

    nouvelles_cellules = distances2 <= RAYON**2

    couvertes = couvertes | nouvelles_cellules

    # Calcul de la couverture totale
    population_couverte = np.sum(
        population[couvertes],
        dtype=np.float64
    )

    pourcentage = population_couverte / population_totale * 100

    print(f"\nEtape {etape + 1}")
    print(f"Candidat selectionne : {meilleur_candidat}")
    print(f"Gain supplementaire : {round(meilleurs_gain)} habitants")
    print(f"Population totale couverte : {round(population_couverte)}")
    print(f"Taux de couverture : {pourcentage:.2f} %")

# ==========================================
# 8. RESULTAT FINAL
# ==========================================

print("\n========== RESULTAT FINAL ==========")

print("Centres selectionnes :", centres_selectionnes)

print(
    "Population initialement couverte :",
    round(population_initiale)
)

population_finale = np.sum(
    population[couvertes],
    dtype=np.float64
)

print("Population finalement couverte :", round(population_finale))

print(
    "Population supplementaire couverte :",
    round(population_finale - population_initiale)
)

print(
    "Taux de couverture final :",
    round(population_finale / population_totale * 100, 2),
    "%"
)

print("\n========== COORDONNEES DES NOUVEAUX CENTRES ==========")

for numero, j in enumerate(centres_selectionnes, start=1):

    print(f"\nNouveau centre {numero}")
    print(f"Indice candidat : {j}")
    print(f"X : {candidats_x[j]:.2f} metres")
    print(f"Y : {candidats_y[j]:.2f} metres")

# ==========================================
# VERIFICATION DES DISTANCES ENTRE CENTRES
# ==========================================

print("\n========== DISTANCES ENTRE LES NOUVEAUX CENTRES ==========")

for i in range(len(centres_selectionnes)):

    for j in range(i + 1, len(centres_selectionnes)):

        dx = candidats_x[centres_selectionnes[i]] - candidats_x[centres_selectionnes[j]]

        dy = candidats_y[centres_selectionnes[i]] - candidats_y[centres_selectionnes[j]]

        distance = np.sqrt(dx**2 + dy**2)

        print(
            f"Centre {i+1} - Centre {j+1} : "
            f"{distance / 1000:.2f} km"
        )