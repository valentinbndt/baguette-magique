# Export des gestes au format du dépôt de groupe Dataset_mpu_movement (dossier valentin/ sur main)
#   <classe>/valentin_<classe>_<nnn>_echantillon.csv  colonnes t_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
#   metadata.csv            : réel ou synthétique, geste d'origine, train / test / exclu
#   normalization_stats.csv : moyenne et écart-type utilisés pour chaque fichier (permet de retrouver les valeurs brutes)
import csv, json, os, re, shutil
import numpy as np

MODE = "global"    # "global"  : moyenne / écart-type du train, comme normalisation.py
                   # "fichier" : z-score par fichier et par axe
SORTIE = "../Dataset_mpu_movement/valentin"
COLONNES = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]

os.chdir(os.path.dirname(os.path.abspath(__file__)))
source = {l["fichier"]: l["source"] for l in csv.DictReader(open("data/augmentation_manifest.csv", encoding="utf-8"))}
norm = json.load(open("data_normalise/normalisation.json", encoding="utf-8"))
test = set(norm["test"])
for vieux in ["cercle", "eclair", "expe", "huit"]:       # repart de zéro (le README est gardé)
    shutil.rmtree(f"{SORTIE}/{vieux}", ignore_errors=True)


def nouveau_nom(f):
    m = re.match(r"^valentin_(\w+?)_(\d+)\.csv$", f)
    return m[1], f"valentin_{m[1]}_{int(m[2]) + 1:03d}_echantillon.csv"


meta, stats = [], []
for f in sorted(os.listdir("data")):
    if not re.match(r"^valentin_(cercle|eclair|expe|huit)_\d+\.csv$", f):
        continue
    x = np.loadtxt("data/" + f, delimiter=",", skiprows=1, usecols=range(2, 8))
    if MODE == "fichier":
        moy, ect = x.mean(0), x.std(0)
    else:
        moy, ect = np.array(norm["moyenne"]), np.array(norm["ecart_type"])
    ect = np.where(ect < 1e-9, 1.0, ect)
    classe, nom = nouveau_nom(f)
    os.makedirs(f"{SORTIE}/{classe}", exist_ok=True)
    t = np.arange(len(x)) * 10
    np.savetxt(f"{SORTIE}/{classe}/{nom}", np.column_stack([t, (x - moy) / ect]), delimiter=",",
               header="t_ms," + ",".join(COLONNES), comments="", fmt=["%d"] + ["%.6f"] * 6)
    src = source.get(f, f)
    meta.append({"fichier": f"{classe}/{nom}", "classe": classe,
                 "type": "reel" if src == f else "synthetique",
                 "split": "test" if f in test else ("exclu" if src in test else "train"),
                 "geste_origine": f"{classe}/{nouveau_nom(src)[1]}", "nom_original": f})
    stats.append({"fichier": f"{classe}/{nom}",
                  **{f"moy_{c}": round(float(v), 6) for c, v in zip(COLONNES, moy)},
                  **{f"ect_{c}": round(float(v), 6) for c, v in zip(COLONNES, ect)}})

for nom, lignes in [("metadata.csv", meta), ("normalization_stats.csv", stats)]:
    with open(f"{SORTIE}/{nom}", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)

print(f"{len(meta)} fichiers écrits dans {os.path.abspath(SORTIE)} (mode {MODE})")
for c in sorted({m["classe"] for m in meta}):
    l = [m for m in meta if m["classe"] == c]
    print(f"  {c:7s} {len(l)} = {sum(m['type'] == 'reel' for m in l)} réels + {sum(m['type'] == 'synthetique' for m in l)} synthétiques")
