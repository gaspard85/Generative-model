"""
Flow Matching (chemin linéaire) sur des données synthétiques.

Principe : on apprend un champ de vitesses u_theta(x, t) tel que l'ODE
    dx/dt = u_theta(x, t),  x(0) ~ N(0, I)
transporte le bruit gaussien vers la loi des données à t = 1.

Chemin conditionnel utilisé : x_t = (1 - t) * eps + t * z, dont la vitesse
vaut z - eps. Le réseau est entraîné à prédire cette vitesse (perte MSE).

Exemples :
    python flow_matching.py
    python flow_matching.py --donnees deux_lunes
    python flow_matching.py --donnees deux_gaussiennes --dimension 10
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------

def creer_donnees(n, d, type_donnees):
    """Crée n vecteurs de R^d selon la loi choisie."""
    if type_donnees == "une_gaussienne":
        centre = torch.zeros(d)
        centre[0], centre[1] = 2.0, 1.0
        if d > 2:
            centre[2:] = 0.7
        return centre + 0.5 * torch.randn(n, d)

    if type_donnees == "deux_gaussiennes":
        centres = centres_deux_gaussiennes(d)
        # chaque point choisit un des deux centres avec probabilité 1/2
        choix = torch.randint(0, 2, (n,))
        return centres[choix] + 0.3 * torch.randn(n, d)

    if type_donnees == "deux_lunes":
        if d != 2:
            raise ValueError("'deux_lunes' n'existe qu'en dimension 2.")
        n_a = n // 2
        n_b = n - n_a
        angle_a = math.pi * torch.rand(n_a)
        angle_b = math.pi * torch.rand(n_b)
        lune_a = torch.stack([torch.cos(angle_a), torch.sin(angle_a)], dim=1)
        lune_b = torch.stack([1 - torch.cos(angle_b), 0.5 - torch.sin(angle_b)], dim=1)
        points = torch.cat([lune_a, lune_b], dim=0)
        points = points + 0.05 * torch.randn(n, 2)
        # recentrage et mise à l'échelle pour être proche de N(0, I)
        return 2.0 * (points - torch.tensor([0.5, 0.25]))

    raise ValueError("Choisir 'une_gaussienne', 'deux_gaussiennes' ou 'deux_lunes'.")


def centres_deux_gaussiennes(d):
    centre_a = torch.zeros(d)
    centre_b = torch.zeros(d)
    centre_a[0], centre_a[1] = -2.0, -1.5
    centre_b[0], centre_b[1] = 2.0, 1.5
    if d > 2:
        centre_a[2:] = -0.7
        centre_b[2:] = 0.7
    return torch.stack([centre_a, centre_b])


# ---------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------

class ChampVecteurs(nn.Module):
    """MLP qui prend (x, t) en entrée et renvoie une vitesse dans R^d."""

    def __init__(self, d, nb_couches, nb_neurones):
        super().__init__()
        couches = []
        taille_entree = d + 1  # x et t concaténés

        for _ in range(nb_couches):
            couches.append(nn.Linear(taille_entree, nb_neurones))
            couches.append(nn.SiLU())
            taille_entree = nb_neurones

        couches.append(nn.Linear(taille_entree, d))
        self.reseau = nn.Sequential(*couches)

    def forward(self, x, t):
        return self.reseau(torch.cat([x, t], dim=1))


# ---------------------------------------------------------------------------
# Entraînement et génération
# ---------------------------------------------------------------------------

def entrainer(modele, donnees, nb_etapes, taille_batch, taux):
    optimiseur = torch.optim.Adam(modele.parameters(), lr=taux)
    # le taux d'apprentissage décroît doucement jusqu'à la fin
    planning = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=nb_etapes)
    n, d = donnees.shape
    pertes = []

    for etape in range(1, nb_etapes + 1):
        indices = torch.randint(0, n, (taille_batch,))
        z = donnees[indices]
        epsilon = torch.randn(taille_batch, d)
        t = torch.rand(taille_batch, 1)

        x_t = (1 - t) * epsilon + t * z
        vitesse_cible = z - epsilon
        perte = ((modele(x_t, t) - vitesse_cible) ** 2).mean()

        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        planning.step()

        pertes.append(perte.item())
        if etape == 1 or etape % max(1, nb_etapes // 10) == 0:
            print(f"Étape {etape:5d}/{nb_etapes} | perte = {perte.item():.4f}")

    return pertes


@torch.no_grad()
def generer(modele, nb_points, d, nb_pas, garder_trajectoires=False):
    """Intègre l'ODE de t=0 à t=1 avec le schéma d'Euler explicite."""
    x = torch.randn(nb_points, d)
    trajectoires = [x.clone()] if garder_trajectoires else None
    dt = 1.0 / nb_pas

    for k in range(nb_pas):
        t = torch.full((nb_points, 1), k * dt)
        x = x + dt * modele(x, t)
        if garder_trajectoires:
            trajectoires.append(x.clone())

    if garder_trajectoires:
        return x, torch.stack(trajectoires)
    return x


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------

def wasserstein_tranche(a, b, nb_directions=500, graine=0):
    """
    Distance de Wasserstein-2 « tranchée » (sliced) entre deux nuages de même taille.
    On projette sur des directions aléatoires ; en 1D, W2 se calcule en triant.
    """
    g = torch.Generator().manual_seed(graine)
    directions = torch.randn(a.shape[1], nb_directions, generator=g)
    directions = directions / directions.norm(dim=0, keepdim=True)
    proj_a, _ = torch.sort(a @ directions, dim=0)
    proj_b, _ = torch.sort(b @ directions, dim=0)
    return ((proj_a - proj_b) ** 2).mean().sqrt().item()


def part_premier_mode(points, d):
    """Proportion de points plus proches du premier centre (vaut 0.5 si les modes sont équilibrés)."""
    centres = centres_deux_gaussiennes(d)
    distances = torch.cdist(points, centres)
    return (distances.argmin(dim=1) == 0).float().mean().item()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def tracer(donnees, generes, trajectoires, pertes, pas_testes, distances, reference,
           titre, chemin):
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))

    axes[0].scatter(donnees[:, 0], donnees[:, 1], s=4, alpha=0.4, label="Données")
    axes[0].scatter(generes[:, 0], generes[:, 1], s=4, alpha=0.4, label="Générés")
    axes[0].set_title("Données et points générés")
    axes[0].legend(markerscale=3)

    for i in range(min(300, trajectoires.shape[1])):
        axes[1].plot(trajectoires[:, i, 0], trajectoires[:, i, 1], lw=0.4, alpha=0.4, color="gray")
    axes[1].scatter(trajectoires[0, :300, 0], trajectoires[0, :300, 1], s=5, label="t = 0 (bruit)")
    axes[1].scatter(trajectoires[-1, :300, 0], trajectoires[-1, :300, 1], s=5, label="t = 1")
    axes[1].set_title("Trajectoires de l'ODE")
    axes[1].legend(markerscale=3)

    for ax in axes[:2]:
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)

    # moyenne glissante pour lire la tendance de la perte
    fenetre = 100
    lissee = torch.tensor(pertes).unfold(0, fenetre, 1).mean(dim=1)
    axes[2].plot(pertes, alpha=0.25, label="Par étape")
    axes[2].plot(range(fenetre - 1, len(pertes)), lissee, label=f"Moyenne sur {fenetre}")
    axes[2].set_title("Perte d'entraînement (MSE)")
    axes[2].set_xlabel("Étape")
    axes[2].legend()

    axes[3].plot(pas_testes, distances, marker="o", label="Générés vs données")
    axes[3].axhline(reference, ls="--", color="gray", label="Deux échantillons des données")
    axes[3].set_xscale("log")
    axes[3].set_title("Distance selon le nombre de pas d'Euler")
    axes[3].set_xlabel("Nombre de pas")
    axes[3].set_ylabel("Wasserstein tranchée")
    axes[3].legend()

    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    print(f"Figure enregistrée : {chemin}")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Flow Matching sur données synthétiques")
    parser.add_argument("--donnees", default="deux_gaussiennes",
                        choices=["une_gaussienne", "deux_gaussiennes", "deux_lunes"])
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--nb_couches", type=int, default=3)
    parser.add_argument("--nb_neurones", type=int, default=128)
    parser.add_argument("--nb_donnees", type=int, default=5000)
    parser.add_argument("--nb_etapes", type=int, default=5000)
    parser.add_argument("--taille_batch", type=int, default=256)
    parser.add_argument("--taux", type=float, default=1e-3)
    parser.add_argument("--nb_generes", type=int, default=2000)
    parser.add_argument("--nb_pas_euler", type=int, default=100)
    parser.add_argument("--graine", type=int, default=42)
    parser.add_argument("--dossier", default="figures")
    args = parser.parse_args()

    if args.dimension < 2:
        raise ValueError("Il faut dimension >= 2 (on trace les deux premières coordonnées).")

    torch.manual_seed(args.graine)
    d = args.dimension
    donnees = creer_donnees(args.nb_donnees, d, args.donnees)
    modele = ChampVecteurs(d, args.nb_couches, args.nb_neurones)
    print("Forme des données :", tuple(donnees.shape))
    print("Nombre de paramètres :", sum(p.numel() for p in modele.parameters()))

    pertes = entrainer(modele, donnees, args.nb_etapes, args.taille_batch, args.taux)

    # Échantillons neufs de la vraie loi, pour comparer sans réutiliser les données d'entraînement.
    # On moyenne sur plusieurs tirages : avec deux modes, la part de points dans chaque mode
    # varie d'un échantillon à l'autre et rend une seule mesure bruitée.
    nb_rep = 10
    tests = [creer_donnees(args.nb_generes, d, args.donnees) for _ in range(nb_rep)]
    test = tests[0]
    # Distance « plancher » : deux échantillons de la vraie loi ne sont jamais identiques
    reference = sum(wasserstein_tranche(a, creer_donnees(args.nb_generes, d, args.donnees))
                    for a in tests) / nb_rep

    generes, trajectoires = generer(modele, args.nb_generes, d, args.nb_pas_euler,
                                    garder_trajectoires=True)

    print("\n--- Résultats ---")
    print("Moyenne données / générés :",
          [round(v, 2) for v in test.mean(dim=0)[:2].tolist()],
          [round(v, 2) for v in generes.mean(dim=0)[:2].tolist()])
    print("Écart-type données / générés :",
          [round(v, 2) for v in test.std(dim=0)[:2].tolist()],
          [round(v, 2) for v in generes.std(dim=0)[:2].tolist()])
    if args.donnees == "deux_gaussiennes":
        print(f"Part de points dans le premier mode : {part_premier_mode(generes, d):.3f} (cible 0.5)")

    print(f"\nWasserstein tranchée moyenne, référence (deux échantillons de la vraie loi) : {reference:.4f}")
    pas_testes = [1, 2, 5, 10, 20, 50, 100]
    distances = []
    for nb_pas in pas_testes:
        torch.manual_seed(args.graine + 1)
        x = generer(modele, args.nb_generes, d, nb_pas)
        distances.append(sum(wasserstein_tranche(x, a) for a in tests) / nb_rep)
        print(f"  {nb_pas:4d} pas d'Euler : {distances[-1]:.4f}")

    os.makedirs(args.dossier, exist_ok=True)
    chemin = os.path.join(args.dossier, f"{args.donnees}_d{d}.png")
    titre = f"Flow Matching : {args.donnees.replace('_', ' ')}, dimension {d}"
    tracer(test, generes, trajectoires, pertes, pas_testes, distances, reference, titre, chemin)


if __name__ == "__main__":
    main()
