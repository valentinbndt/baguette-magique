# Données

Gestes de 2 s à 100 Hz, un geste par fichier, au format `i,t_ms,ax,ay,az,gx,gy,gz`. Les accélérations sont en g, les vitesses angulaires en °/s.

| Fichiers | Classe | Provenance |
|---|---|---|
| `valentin_<classe>_0..19.csv` | cercle, eclair, expe, huit | Mes enregistrements réels (`baguette.html`) |
| `valentin_<classe>_20..99.csv` | cercle, eclair, expe, huit, triangles | Synthétiques générés à partir de mes gestes réels (voir `augmentation_manifest.csv`) |

`valentin_calibration.json` contient le biais du gyroscope et le bruit au repos de mon capteur.
