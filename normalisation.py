# Normalisation z-score par axe : x_norm = (x - moyenne) / ecart_type
# - test  : 5 VRAIS gestes par classe (jamais de synthétiques)
# - train : les autres vrais + leurs synthétiques (ceux issus des gestes de test sont exclus)
# - moyenne / écart-type calculés sur le train uniquement
import csv, json, os, re
import numpy as np

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
CLASSES = ["cercle", "eclair", "expe", "huit", "triangle"]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data_normalise", exist_ok=True)
rng = np.random.default_rng(42)

# Synthétique -> vrai fichier source
source = {}
if os.path.exists("data/augmentation_manifest.csv"):
    source = {l["fichier"]: l["source"] for l in csv.DictReader(open("data/augmentation_manifest.csv", encoding="utf-8"))}

# Chargement
gestes = []
for f in sorted(os.listdir("data")):
    m = re.match(r"^.+_(cercle|eclair|expe|huit|triangle)_\d+\.csv$", f)
    if m:
        x = np.loadtxt("data/" + f, delimiter=",", skiprows=1, usecols=range(2, 8))
        gestes.append((f, CLASSES.index(m[1]), source.get(f, f), x))

# Choix des gestes de test (5 vrais par classe)
test = set()
for c in range(len(CLASSES)):
    vrais = [f for f, y, s, x in gestes if y == c and f == s]
    test.update(rng.choice(vrais, 5, replace=False))

train = [g for g in gestes if g[2] not in test]
tst = [g for g in gestes if g[0] in test]

# Normalisation
Xtr = np.stack([g[3] for g in train])
moy, ect = Xtr.reshape(-1, 6).mean(0), Xtr.reshape(-1, 6).std(0)
norm = lambda gs: (np.stack([g[3] for g in gs]) - moy) / ect

np.savez("data_normalise/dataset.npz",
         X_train=norm(train), y_train=[g[1] for g in train], groupes_train=[g[2] for g in train],
         X_test=norm(tst), y_test=[g[1] for g in tst], fichiers_test=[g[0] for g in tst],
         classes=CLASSES, axes=AXES, moyenne=moy, ecart_type=ect)
json.dump({"axes": AXES, "moyenne": moy.round(6).tolist(), "ecart_type": ect.round(6).tolist(), "test": sorted(test)},
          open("data_normalise/normalisation.json", "w"), indent=1)
open("data_normalise/normalisation.h", "w").write(
    "// x_norm = (x - NORM_MOY[k]) / NORM_ECT[k]  ordre : ax ay az gx gy gz\n"
    f"const float NORM_MOY[6] = {{{', '.join(f'{v:.6f}f' for v in moy)}}};\n"
    f"const float NORM_ECT[6] = {{{', '.join(f'{v:.6f}f' for v in ect)}}};\n")

print(f"train {len(train)}  test {len(tst)}  exclus {len(gestes) - len(train) - len(tst)}")
for a, m_, e in zip(AXES, moy, ect):
    print(f"{a}: moyenne {m_:8.3f}  ecart-type {e:8.3f}")
