# Flow Matching sur données synthétiques

Implémentation en PyTorch d'un modèle de **Flow Matching** à chemin linéaire, testée sur trois lois synthétiques. Le code fait partie de ma contribution à un projet de recherche de Master 2 Data Science (Université d'Angers, groupe de 3, encadré par [nom de l'enseignant]), qui porte sur les modèles génératifs fondés sur les ODE et les SDE.

Référence principale : P. Holderrieth et E. Erives, *An Introduction to Flow Matching and Diffusion Models*, cours MIT 6.S184 ([site du cours](https://diffusion.csail.mit.edu/)).

![Deux lunes](figures/deux_lunes_d2.png)

## Principe

On cherche à transformer du bruit gaussien en échantillons d'une loi inconnue, dont on ne dispose que d'exemples. Pour cela, on apprend un champ de vitesses $u_\theta(x, t)$ et on intègre l'ODE

$$\frac{dx}{dt} = u_\theta(x, t), \qquad x(0) \sim \mathcal{N}(0, I),$$

de $t = 0$ à $t = 1$.

Pour l'apprentissage, on relie chaque point de bruit $\varepsilon$ à une donnée $z$ par le chemin linéaire $x_t = (1 - t)\,\varepsilon + t\,z$. Sa vitesse vaut $z - \varepsilon$. Le réseau est entraîné à prédire cette vitesse :

$$\mathcal{L}(\theta) = \mathbb{E}_{t,\,\varepsilon,\,z}\big[\,\| u_\theta(x_t, t) - (z - \varepsilon) \|^2\,\big].$$

Le résultat central du Flow Matching est que minimiser cette perte « conditionnelle » revient à apprendre le champ de vitesses marginal, qui transporte toute la loi du bruit vers celle des données.

**Pourquoi la perte ne descend pas vers 0.** Un même point $x_t$ peut provenir de nombreux couples $(\varepsilon, z)$, qui n'ont pas la même vitesse $z - \varepsilon$. Le réseau ne peut prédire que leur moyenne. Une partie de la perte est donc incompressible : c'est pour ça qu'elle se stabilise autour de 1,7 à 1,9 sur les courbes.

## Ce que fait le code

| Étape | Choix |
|---|---|
| Données | une gaussienne, mélange de deux gaussiennes (en dimension $d$ quelconque) ou deux lunes (en 2D) ; 5 000 points d'entraînement |
| Réseau | MLP à 3 couches cachées de 128 neurones, activation SiLU, entrée $(x, t)$ |
| Entraînement | 5 000 étapes, lots de 256, Adam (taux 10⁻³ avec décroissance cosinus) |
| Génération | schéma d'Euler explicite, 100 pas par défaut |
| Évaluation | distance de Wasserstein-2 tranchée (*sliced*, 500 projections) entre 2 000 points générés et des échantillons neufs de la vraie loi, moyennée sur 10 tirages |

La distance n'a de sens que comparée à une **référence** : la distance moyenne entre deux échantillons indépendants de la vraie loi. Même deux échantillons parfaits ne sont jamais identiques, donc un modèle ne peut pas descendre sous ce niveau.

## Résultats

Distance de Wasserstein tranchée selon le nombre de pas d'Euler (graine 42) :

| Loi | 1 pas | 5 pas | 10 pas | 100 pas | Référence |
|---|---|---|---|---|---|
| Deux gaussiennes, $d = 2$ | 1,66 | 0,32 | 0,30 | 0,32 | 0,26 |
| Deux gaussiennes, $d = 10$ | 0,91 | 0,18 | 0,14 | 0,11 | 0,11 |
| Deux lunes, $d = 2$ | 1,27 | 0,32 | 0,17 | 0,08 | 0,05 |

Ce que j'en retiens :

- **Les deux modes sont retrouvés et équilibrés.** Pour le mélange de deux gaussiennes, 49,7 % des points générés tombent dans le premier mode en dimension 2 (49,1 % en dimension 10), pour une cible de 50 %. Les moyennes et écarts-types des points générés sont à 0,05 près de ceux des données.
- **Il faut quelques pas d'intégration, mais pas beaucoup.** Avec un seul pas d'Euler, les points restent groupés près du centre. Pour les gaussiennes, l'essentiel du gain est atteint dès 5 à 10 pas : les trajectoires sont presque rectilignes (figure ci-dessous).
- **Les deux lunes demandent plus de pas.** La loi est courbée et étroite : la distance continue de baisser jusqu'à 100 pas. Il reste un écart avec la référence (0,08 contre 0,05), qui se voit sur la figure : quelques points générés tombent entre les deux lunes.
- En dimension 2, la distance pour les gaussiennes remonte légèrement au-delà de 10 pas (0,30 → 0,32). L'écart est faible ; je ne l'ai pas encore expliqué.

![Deux gaussiennes](figures/deux_gaussiennes_d2.png)

Pour chaque loi, la figure montre de gauche à droite : les données et les points générés, les trajectoires de l'ODE du bruit vers les données, la perte d'entraînement, et la distance selon le nombre de pas.

## Utilisation

```bash
pip install -r requirements.txt

python flow_matching.py                                   # deux gaussiennes en 2D
python flow_matching.py --donnees deux_lunes
python flow_matching.py --donnees deux_gaussiennes --dimension 10
python flow_matching.py --help                            # tous les paramètres
```

Chaque exécution prend environ 15 secondes sur CPU et enregistre sa figure dans `figures/`.

## Limites et suites possibles

- Les lois testées sont simples et connues : elles servent à vérifier que le modèle fonctionne, pas à mesurer ses performances sur des données réelles.
- La distance de Wasserstein tranchée ne voit que des projections en 1D ; elle peut manquer certains défauts en grande dimension.
- Pistes : comparer avec un schéma d'intégration d'ordre 2 (Heun), passer au cadre SDE (diffusion, score matching), tester un chemin de probabilité différent.
