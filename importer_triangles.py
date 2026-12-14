# Importe les 100 triangles d'Aude (dépôt commun Dataset_mpu_movement, même montage du capteur que moi)
# dans data/ au même format que mes CSV : i,t_ms,ax,ay,az,gx,gy,gz à 100 Hz (300 Hz -> moyenne de 3 échantillons)
import csv, glob, os
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
AXES = ["ax", "ay", "az", "gx", "gy", "gz"]

fichiers = sorted(glob.glob("../Dataset_mpu_movement/aude/classes/triangle/*.csv"))[:20]   # 20 vrais, comme les autres classes
for n, f in enumerate(fichiers):
    lignes = list(csv.DictReader(open(f, encoding="utf-8")))
    x = np.array([[float(l[a]) for a in AXES] for l in lignes])
    x = x[:600].reshape(200, 3, 6).mean(1)
    with open(f"data/valentin_triangle_{n}.csv", "w", newline="") as fo:
        fo.write("i,t_ms," + ",".join(AXES) + "\n")
        for i, v in enumerate(x):
            fo.write(f"{i},{i * 10}," + ",".join(f"{a:.4f}" for a in v[:3]) + "," + ",".join(f"{g:.2f}" for g in v[3:]) + "\n")
print(f"{len(fichiers)} triangles d'Aude copiés dans data/valentin_triangle_*.csv")
