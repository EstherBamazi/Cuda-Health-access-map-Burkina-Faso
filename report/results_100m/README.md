# Résultats de la grille 100 m

Cette page documente les résultats calculés à partir des 32 804 004 cellules de la grille 100 m du Burkina Faso.

## Carte des distances

- Aperçu PNG : `distance_map_100m.png` (à ajouter au dépôt).
- GeoTIFF complet : [télécharger / consulter sur Google Drive](https://drive.google.com/file/d/1b867E5n1SJOMQp1TcNuw1KheDfDPk6U5/view?usp=sharing).

Le GeoTIFF conserve les distances en kilomètres et les métadonnées géographiques :
- Dimensions : 9 509 colonnes × 6 818 lignes.
- CRS : EPSG:4326.
- Valeur NoData : -9999.
- Format : Float32, compression DEFLATE.

## Contrôles effectués

- 32 804 004 cellules et 32 804 004 distances.
- Toutes les coordonnées et distances sont finies.
- Les indices de lignes et de colonnes sont dans les limites de la grille.
- Les distances ont été replacées dans le raster à l'aide de `cell_row` et `cell_col` issus de `prepared_100m.npz`.
- Distance minimale : 0,002127 km.
- Distance maximale : 88,74585 km.

## Indicateurs pondérés par la population

| Indicateur | Population | Pourcentage |
|---|---:|---:|
| À 5 km ou moins | 8 728 861,23 | 38,23 % |
| À 10 km ou moins | 12 073 324,82 | 52,88 % |
| À 20 km ou moins | 16 516 253,80 | 72,34 % |

Population totale utilisée : 22 832 358,65.

## Limites de reproductibilité

Les indicateurs et les fichiers de visualisation 100 m mentionnés ici ont été calculés dans Google Colab. Le traitement 100 m n'est pas encore intégré comme commande reproductible complète dans `src/histogram.py`. La version CUDA actuelle de l'histogramme/scan comporte une limite de 256 classes ; elle ne doit donc pas être utilisée telle quelle pour les quelque 890 classes de l'histogramme 100 m.

Le GeoTIFF est conservé sur Google Drive afin d'éviter d'ajouter un fichier volumineux au dépôt Git.
