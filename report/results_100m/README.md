# Résultats de la grille 100 m

Cette page documente les résultats calculés à partir des 32 804 004 cellules de la grille 100 m du Burkina Faso.

## Carte des distances

- Aperçu PNG : [distance_map_100m.png](../distance_map_100m.png) (version image dans le dépôt).
- GeoTIFF complet : [consulter / télécharger sur Google Drive](https://drive.google.com/file/d/1b867E5n1SJOMQp1TcNuw1KheDfDPk6U5/view?usp=sharing).

Le GeoTIFF conserve les distances en kilomètres et les métadonnées géographiques :
- Dimensions : 9 509 colonnes × 6 818 lignes.
- CRS : EPSG:4326.
- Valeur NoData : -9999.
- Type : Float32, compression DEFLATE.

## Contrôles des données et de la carte

- 32 804 004 cellules et 32 804 004 distances, dans le même ordre.
- Coordonnées et distances finies : aucune valeur NaN.
- Les indices de lignes et de colonnes sont dans les limites de la grille.
- Les distances ont été replacées dans le raster avec `cell_row` et `cell_col` issus de `prepared_100m.npz`.
- Distance minimale : 0,002127 km.
- Distance maximale : 88,74585 km.

## Indicateurs pondérés par la population

| Indicateur | Population | Pourcentage |
|---|---:|---:|
| À 5 km ou moins | 8 728 861,23 | 38,23 % |
| À 10 km ou moins | 12 073 324,82 | 52,88 % |
| À 20 km ou moins | 16 516 253,80 | 72,34 % |

Population totale utilisée : 22 832 358,65.

## Reproduire l'analyse 100 m

La commande ci-dessous a été exécutée avec succès sur les données réelles dans Google Colab. Elle utilise la référence CPU, une largeur de classe de 0,1 km et évite de générer un nuage de points de 32,8 millions de cellules.

```bash
python src/histogram.py --grid 100m --backend cpu --bin-width 0.1 \
  --prepared /chemin/vers/prepared_100m.npz \
  --distances /chemin/vers/distances_100m.npy \
  --output-dir /chemin/vers/results_100m --no-map
```

Résultat de l'exécution réelle :
- Histogramme CPU et somme cumulative : terminés.
- Nombre de cellules : 32 804 004.
- Population totale : 22 832 358,65.
- Distance maximale : 88,746 km.
- Couverture à 5 km : 38,23 %.
- Couverture à 10 km : 52,88 %.
- Couverture à 20 km : 72,34 %.

Les fichiers produits lors de cette exécution dans le dossier de sortie sont :
- `accessibility_100m.csv`
- `histogram_100m.png`
- `accessibility_curve_100m.png`

Ces trois fichiers ont été générés et leur présence ainsi que leurs tailles ont été vérifiées dans le dossier de sortie Google Drive `resultats_100m_repro`. Ils ne sont pas ajoutés au dépôt par cette documentation.

## Limite GPU

La version CUDA actuelle de l'histogramme et du scan est limitée à 256 classes. L'histogramme 100 m utilise environ 890 classes avec des intervalles de 0,1 km ; la voie CPU est donc celle validée pour cette résolution. Les tests CUDA du projet concernent la grille 1 km.

Le GeoTIFF complet est conservé sur Google Drive afin d'éviter d'ajouter un fichier volumineux au dépôt Git.
