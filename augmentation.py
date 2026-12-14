"""
Augmentation de données - Baguette magique
==========================================
Génère des enregistrements synthétiques à partir des vrais enregistrements de data/
pour atteindre CIBLE fichiers par classe.

Pour chaque fichier synthétique, on part d'un vrai geste (chaque vrai geste est
utilisé à tour de rôle) et on applique une combinaison aléatoire de petites
transformations réalistes :

  1. Rotation 3D   : DÉSACTIVÉE (ROT_MAX_DEG = 0). La baguette est toujours tenue droite,
                     à plat, face à l'écran : une rotation artificielle créerait des
                     torsions qui n'existent pas. Les 6 axes restent dans les fichiers.
  2. Déformation temporelle : vitesse du geste modifiée de façon douce (±WARP_MAX)
                     -> simule un geste un peu plus lent ou plus rapide par moments.
  3. Décalage temporel : ±SHIFT_MAX échantillons (bords prolongés)
                     -> simule un départ un peu plus tôt ou plus tard.
  4. Changement d'amplitude : facteur ~ N(1, SCALE_STD) -> geste plus ou moins ample.
  5. Bruit gaussien : bruit proche de celui du capteur (mesuré lors de la calibration).

  Les points 4 et 5 ne s'appliquent QUE pendant le geste (détecté au gyroscope, avec une
  transition douce) : les phases de repos du début et de la fin restent identiques au vrai
  enregistrement (même angle de départ et d'arrivée).

Sorties :
  data/<nom>_<classe>_<num>.csv            (même format, numéros après les vrais)
  data/augmentation_manifest.csv           (liste des synthétiques + leur vrai fichier source)

Relancer le script est sans danger : il supprime d'abord les synthétiques listés dans le
manifest, puis les régénère à partir des seuls vrais enregistrements.

IMPORTANT pour l'entraînement : un fichier synthétique doit toujours aller dans le même
ensemble (train / validation / test) que son fichier source, et le test doit se faire
uniquement sur de VRAIS enregistrements. Sinon le score est faussé (fuite de données).

Utilisation :  python augmentation.py                 (toutes les classes)
               python augmentation.py triangle        (seulement ces classes : les autres
                                                       synthétiques ne sont pas touchés)
"""

import csv
import json
import math
import os
import random
import re
import sys

# ---------------- Paramètres ----------------
DOSSIER_SOURCE = "data"
DOSSIER_SORTIE = "data"  # les synthétiques sont rangés avec les vrais (repérés par le manifest)
CIBLE = 100              # nombre total de fichiers par classe (vrais + synthétiques)
ROT_MAX_DEG = 0.0        # désactivée : la baguette est toujours tenue droite, à plat, face à l'écran.
                         # Une rotation artificielle mélangerait gx/gy/gz et créerait des torsions
                         # du poignet qui n'existent pas dans les vrais gestes.
                         # (Les 6 axes restent tous présents dans les fichiers.)
SEUIL_GESTE = 30.0       # °/s : au-dessus, la baguette est considérée en mouvement
MARGE = 12               # échantillons ajoutés autour du geste détecté pour la transition douce
WARP_MAX = 0.10          # variation max de vitesse (10 %)
SHIFT_MAX = 4            # décalage max en échantillons (0,04 s) : faible pour garder le repos du début/fin
SCALE_STD = 0.08         # écart-type du facteur d'amplitude
GRAINE = 42              # pour obtenir toujours le même résultat
N = 200                  # échantillons par geste
COLS = ["ax", "ay", "az", "gx", "gy", "gz"]

ici = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(ici, DOSSIER_SOURCE)
out_dir = os.path.join(ici, DOSSIER_SORTIE)
rng = random.Random(GRAINE)


# ---------------- Lecture ----------------
def lire_csv(chemin):
    with open(chemin, newline="", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return [[float(l[c]) for c in COLS] for l in lignes]


def ecrire_csv(chemin, data):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        f.write("i,t_ms,ax,ay,az,gx,gy,gz\n")
        for i, d in enumerate(data):
            f.write(f"{i},{i * 10},{d[0]:.4f},{d[1]:.4f},{d[2]:.4f},{d[3]:.2f},{d[4]:.2f},{d[5]:.2f}\n")


# Bruit du capteur : pris dans la calibration si elle existe (x3 pour rester visible).
# Valeurs par défaut = celles mesurées le 10/12/2026 (le fichier de calibration a ensuite été
# remis à zéro par une calibration faite avec le capteur en panne).
bruit_acc, bruit_gyr = 0.0267, 4.93
SEULEMENT = set(sys.argv[1:])     # classes à (re)générer ; vide = toutes
for fn in os.listdir(src_dir):
    if fn.endswith("_calibration.json"):
        with open(os.path.join(src_dir, fn), encoding="utf-8") as f:
            cal = json.load(f).get("bruit_ecart_type", {})
        if cal and max(cal.values()) > 0:
            bruit_acc = max(0.005, 3 * max(cal.get(k, 0) for k in ("ax", "ay", "az")))
            bruit_gyr = max(0.5, 3 * max(cal.get(k, 0) for k in ("gx", "gy", "gz")))
        break


# ---------------- Transformations ----------------
def matrice_rotation(max_deg, axe):
    """Rotation d'angle uniforme dans [-max, max] autour de l'axe donné.
    Avec l'axe de la gravité au repos, la mesure de gravité au repos est inchangée :
    la baguette ne penche pas, seul le geste est tourné."""
    ang = math.radians(rng.uniform(-max_deg, max_deg))
    ux, uy, uz = axe
    n = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    ux, uy, uz = ux / n, uy / n, uz / n
    c, s, t = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    R = [[t * ux * ux + c,      t * ux * uy - s * uz, t * ux * uz + s * uy],
         [t * ux * uy + s * uz, t * uy * uy + c,      t * uy * uz - s * ux],
         [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c]]
    return R, math.degrees(ang)


def tourner(data, R):
    out = []
    for d in data:
        a, g = d[0:3], d[3:6]
        ra = [sum(R[i][j] * a[j] for j in range(3)) for i in range(3)]
        rg = [sum(R[i][j] * g[j] for j in range(3)) for i in range(3)]
        out.append(ra + rg)
    return out


def interpoler(data, t):
    """Valeur au temps (fractionnaire) t, en échantillons, bords prolongés."""
    t = min(max(t, 0.0), len(data) - 1.0)
    i = int(t)
    if i >= len(data) - 1:
        return list(data[-1])
    f = t - i
    return [data[i][k] * (1 - f) + data[i + 1][k] * f for k in range(6)]


def deformer_temps(data, warp_max, shift):
    """Vitesse variable douce (2 bosses sinusoïdales aléatoires) + décalage."""
    a1, a2 = rng.uniform(-warp_max, warp_max), rng.uniform(-warp_max, warp_max)
    p1, p2 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    vitesses = [1 + a1 * math.sin(2 * math.pi * i / N + p1) + a2 * math.sin(4 * math.pi * i / N + p2) for i in range(N)]
    # temps cumulé, renormalisé pour couvrir toute la fenêtre
    cum, s = [], 0.0
    for v in vitesses:
        cum.append(s)
        s += v
    k = (N - 1) / cum[-1]
    out = []
    for i in range(N):
        d = interpoler(data, cum[i] * k - shift)
        # Le geste va localement plus vite (ou moins vite) : la vitesse de rotation doit suivre,
        # sinon l'angle total parcouru change et la baguette ne revient pas à sa position.
        v = vitesses[i] * k
        out.append(d[:3] + [g * v for g in d[3:]])
    return out, max(abs(a1), abs(a2))


def enveloppe(data):
    """Poids entre 0 (repos) et 1 (geste) pour chaque échantillon.
    Le geste est détecté avec le gyroscope, élargi de MARGE échantillons,
    puis lissé pour éviter toute cassure entre repos et mouvement."""
    actif = [1.0 if math.sqrt(d[3] ** 2 + d[4] ** 2 + d[5] ** 2) > SEUIL_GESTE else 0.0 for d in data]
    n = len(data)
    elargi = [max(actif[max(0, i - MARGE):min(n, i + MARGE + 1)]) for i in range(n)]
    h = MARGE // 2
    return [sum(elargi[max(0, i - h):min(n, i + h + 1)]) / (min(n, i + h + 1) - max(0, i - h)) for i in range(n)]


def amplitude_et_bruit(data, facteur, w):
    """Amplitude et bruit appliqués UNIQUEMENT pendant le geste (pondérés par w).
    Au repos (w = 0), les valeurs restent exactement celles du vrai enregistrement."""
    repos_debut = [sum(d[k] for d in data[:10]) / 10 for k in range(3)]
    out = []
    for d, wi in zip(data, w):
        acc = [d[k] + wi * ((facteur - 1) * (d[k] - repos_debut[k]) + rng.gauss(0, bruit_acc)) for k in range(3)]
        gyr = [d[k] + wi * ((facteur - 1) * d[k] + rng.gauss(0, bruit_gyr)) for k in range(3, 6)]
        out.append(acc + gyr)
    return out


# ---------------- Programme principal ----------------
# Les fichiers synthétiques d'une exécution précédente sont listés dans le manifest :
# on les supprime pour repartir des seuls VRAIS enregistrements.
chemin_manifest = os.path.join(out_dir, "augmentation_manifest.csv")
gardes = []                       # lignes du manifest des classes qu'on ne régénère pas
if os.path.exists(chemin_manifest):
    with open(chemin_manifest, newline="", encoding="utf-8") as f:
        lignes = list(csv.reader(f))[1:]
    gardes = [l for l in lignes if SEULEMENT and l[2] not in SEULEMENT]
    anciens = [l[0] for l in lignes if l not in gardes]
    for fn in anciens:
        p = os.path.join(out_dir, fn)
        if os.path.exists(p):
            os.remove(p)
    print(f"{len(anciens)} anciens fichiers synthétiques supprimés, {len(gardes)} gardés")
synthetiques = {l[0] for l in gardes}

motif = re.compile(r"^(.+)_(cercle|eclair|expe|huit|triangle)_(\d+)\.csv$")
sources = {}
for fn in sorted(os.listdir(src_dir)):
    m = motif.match(fn)
    if m and fn not in synthetiques and (not SEULEMENT or m.group(2) in SEULEMENT):
        sources.setdefault((m.group(1), m.group(2)), []).append((int(m.group(3)), fn))

os.makedirs(out_dir, exist_ok=True)
manifest = list(gardes)
for (nom, classe), fichiers in sorted(sources.items()):
    fichiers.sort()
    reels = len(fichiers)
    a_creer = max(0, CIBLE - reels)
    num = max(n for n, _ in fichiers) + 1
    print(f"{nom} / {classe:7s}: {reels} vrais -> {a_creer} synthétiques (n° {num} à {num + a_creer - 1})")
    for k in range(a_creer):
        _, src = fichiers[k % reels]                    # chaque vrai geste sert à tour de rôle
        data = lire_csv(os.path.join(src_dir, src))
        angle = 0.0
        if ROT_MAX_DEG > 0:
            gravite = [sum(d[k] for d in data[:10]) / 10 for k in range(3)]   # repos du début
            R, angle = matrice_rotation(ROT_MAX_DEG, gravite)
            data = tourner(data, R)
        shift = rng.randint(-SHIFT_MAX, SHIFT_MAX)
        data, warp = deformer_temps(data, WARP_MAX, shift)
        facteur = max(0.75, min(1.25, rng.gauss(1, SCALE_STD)))
        data = amplitude_et_bruit(data, facteur, enveloppe(data))
        sortie = f"{nom}_{classe}_{num}.csv"
        ecrire_csv(os.path.join(out_dir, sortie), data)
        manifest.append([sortie, src, classe, f"{angle:.2f}", f"{warp:.3f}", shift, f"{facteur:.3f}"])
        num += 1

with open(chemin_manifest, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["fichier", "source", "classe", "rotation_deg", "variation_vitesse", "decalage_echantillons", "facteur_amplitude"])
    w.writerows(manifest)

print(f"\n{len(manifest) - len(gardes)} fichiers créés dans {DOSSIER_SORTIE}/ "
      f"(bruit : {bruit_acc:.4f} g, {bruit_gyr:.2f} °/s)")
