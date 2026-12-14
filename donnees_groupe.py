# Rassemble les données BRUTES du dépôt de groupe en un seul fichier : data_groupe/groupe.npz
#   X        (N, 200, 6)  ax ay az en g, gx gy gz en °/s, 100 Hz, 2 s
#   y        (N,)         numéro de classe dans CLASSES
#   personne (N,)         qui a enregistré le geste
#   type     (N,)         reel / synthetique / inconnu
#   fichier  (N,)         chemin d'origine
# Gardés : valentin (data/ du projet), aude, charlotte, mahel (dé-normalisé), paco, romain
# Écartés : maxime, oscar, jolann (normalisés fichier par fichier sans les moyennes / écarts-types : brut irrécupérable)
import csv, glob, os, re
import numpy as np

DEPOT = "../Dataset_mpu_movement"
CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def lire(chemin):
    """Lit les 6 axes d'un CSV, quel que soit le nom des colonnes (ax, ax_g, gx_dps...)."""
    lignes = list(csv.reader(open(chemin, encoding="utf-8")))
    entete = [c.strip().split("_")[0] for c in lignes[0]]
    cols = [entete.index(a) for a in AXES]
    x = np.array([[float(l[c]) for c in cols] for l in lignes[1:] if l], dtype=np.float32)
    if len(x) == 600:                       # 300 Hz -> 100 Hz : moyenne de 3 échantillons
        x = x.reshape(200, 3, 6).mean(1)
    return a_200(x)


def a_200(x):
    """Ramène à 200 lignes : garde le milieu si trop long, répète la dernière ligne si trop court (1 à 3 lignes)."""
    if len(x) > 200:
        debut = (len(x) - 200) // 2
        x = x[debut:debut + 200]
    if len(x) < 200:
        x = np.vstack([x, np.repeat(x[-1:], 200 - len(x), 0)])
    return x


gestes = []                                 # (X, classe, personne, type, fichier)


def ajoute(chemin, classe, personne, type_="inconnu", x=None):
    x = lire(chemin) if x is None else x
    if x.shape == (200, 6) and classe in CLASSES:
        gestes.append((x, CLASSES.index(classe), personne, type_, os.path.relpath(chemin, DEPOT)))
    else:
        print("ignoré :", chemin, x.shape)


# valentin : les CSV bruts du projet
synth = {l["fichier"] for l in csv.DictReader(open("data/augmentation_manifest.csv", encoding="utf-8"))}
for f in sorted(glob.glob("data/valentin_*_*.csv")):
    m = re.match(r"valentin_(\w+?)_\d+\.csv", os.path.basename(f))
    if m[1] == "triangle":          # ce sont ceux d'Aude, déjà comptés plus bas
        continue
    x = np.loadtxt(f, delimiter=",", skiprows=1, usecols=range(2, 8), dtype=np.float32)
    ajoute(f, m[1], "valentin", "synthetique" if os.path.basename(f) in synth else "reel", x)

# aude (300 Hz), charlotte, paco, romain : bruts
for personne, motif in [("aude", "aude/classes/*/*.csv"), ("charlotte", "charlotte/*/*.csv"),
                        ("paco", "paco/100hz/classes/*/*.csv"), ("romain", "romain/100hz/classes/*/*.csv")]:
    origine = {}
    if personne == "romain":
        origine = {l["fichier"]: l["origine"] for l in csv.DictReader(open(f"{DEPOT}/romain/classes/correspondance.csv", encoding="utf-8"))}
    for f in sorted(glob.glob(f"{DEPOT}/{motif}")):
        classe = os.path.basename(os.path.dirname(f))
        if classe == "calibration":
            continue
        rel = f"{classe}/{os.path.basename(f)}"
        ajoute(f, classe, personne, {"reel": "reel", "synthetique": "synthetique"}.get(origine.get(rel), "reel" if personne != "romain" else "inconnu"))

# mahel : normalisé par fichier, mais les moyennes / écarts-types sont fournis -> on retrouve le brut
stats = {}
for l in csv.DictReader(open(f"{DEPOT}/mahel/normalization_stats.csv", encoding="utf-8")):
    stats.setdefault(l["file"], {})[l["axis"]] = (float(l["mean"]), float(l["std"]))
types = {l["file"]: "reel" if l["source_type"] == "real" else "synthetique"
         for l in csv.DictReader(open(f"{DEPOT}/mahel/metadata.csv", encoding="utf-8"))}
for f in sorted(glob.glob(f"{DEPOT}/mahel/*/*.csv")):
    rel = os.path.relpath(f, f"{DEPOT}/mahel").replace("\\", "/")
    if rel not in stats:
        continue
    moy = np.array([stats[rel][a][0] for a in AXES], dtype=np.float32)
    ect = np.array([stats[rel][a][1] for a in AXES], dtype=np.float32)
    ajoute(f, rel.split("/")[0], "mahel", types.get(rel, "inconnu"), lire(f) * ect + moy)

X = np.stack([g[0] for g in gestes])
os.makedirs("data_groupe", exist_ok=True)
np.savez_compressed("data_groupe/groupe.npz", X=X, y=np.array([g[1] for g in gestes]),
                    personne=np.array([g[2] for g in gestes]), type=np.array([g[3] for g in gestes]),
                    fichier=np.array([g[4] for g in gestes]), classes=CLASSES, axes=AXES)

# résumé
pers = np.array([g[2] for g in gestes]); y = np.array([g[1] for g in gestes]); typ = np.array([g[3] for g in gestes])
print(f"{len(X)} gestes -> data_groupe/groupe.npz\n")
print(f"{'personne':10s}" + "".join(f"{c:>9s}" for c in CLASSES) + "   réels  synth    gravité au repos (ax ay az, g)")
for p in dict.fromkeys(pers):
    s = pers == p
    g = X[s, :10, :3].mean((0, 1))
    print(f"{p:10s}" + "".join(f"{(y[s] == k).sum():9d}" for k in range(len(CLASSES)))
          + f"  {(typ[s] == 'reel').sum():6d} {(typ[s] == 'synthetique').sum():6d}    {g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f}")
