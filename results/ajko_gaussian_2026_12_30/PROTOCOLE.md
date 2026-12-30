# Contrôle analytique G1 · 30 décembre 2026

Comparaison exploratoire décidée après réception d’un compte rendu A-JKO sur 135 configurations. Sa grille et ses règles numériques ne sont pas connues. G1 est distinct de cette série et des archives M5. Aucun ajustement du solveur Flow, aucun changement des critères M5, aucun tirage aléatoire. Calculs sur Codex Cloud.

## Avant exécution

Gaussiennes centrées de cible N(0,1). Grille cartésienne σ₀ ∈ {0,25 · 0,5 · 0,8 · 2 · 4}, τ ∈ {0,1 · 0,2 · 0,35 · 0,5}, q ∈ {0,4 · 0,6 · 0,8 · 0,95}. Soit 80 cas déterministes, auxquels s’ajoute l’équilibre σ₀ = 1 comme test technique. α = (1/q − 1)/τ, pas proximal s = qτ². Le cas illustratif est σ₀ = 4, τ = 0,35 et q = 0,8.

Chaque bras dispose de 50 évaluations proximales. J utilise le centre courant et le pas s. A utilise le centre extrapolé de la définition 1 de [Lee et Nitanda](https://arxiv.org/html/2612.27910v1). R tente A, refuse toute remontée de KL supérieure à 10⁻³² puis recommence depuis le centre courant avec le même s et une vitesse d’entrée nulle. Il reprend comme vitesse le déplacement accepté divisé par τ. Une proposition rejetée consomme un appel. Si le budget finit sur un rejet, la dernière position acceptée reste celle de sortie. T utilise le JKO classique de pas τ en sensibilité, avec le même plafond d’appels. Un centre non positif arrête le cas et compte comme échec. Aucun remplacement par valeur absolue. La comparaison principale garde s constant entre les trois premiers bras. Le pas τ de T est différent et fournit une référence de sensibilité, sans affirmer un temps physique commun.

## Critères et diagnostics

L’erreur finale est W₂ à la cible, soit |σ − 1|. Publier médianes et victoires appariées, taux sous 10⁻³ au budget et coût du premier franchissement. Vérifier les retours au-dessus du seuil. Une comparaison favorable à R exige une médiane des écarts finaux R − témoin strictement négative et davantage de cas sous le seuil face à J et à A, sans défaillance de domaine ou de résidu et sans hausse de KL acceptée au-delà de la tolérance. Ne pas annoncer une domination robuste si le contrôle T fait mieux. Les paramètres forment un plan déterministe et ne définissent pas une population d’essais indépendants.

Contrôler le résidu stationnaire au centre employé, puis, séparément, au centre non extrapolé. Vérifier l’inégalité complète (49) sur les pas A avec λ⁻ = 0 et défaut de transport nul pour les applications croissantes. Pour R distinguer la comptabilité après remise à zéro et la dynamique A originale. Précision décimale de 50 chiffres, tolérance des contrôles de résidu et d’énergie 10⁻³². Contrôle positif de l’équilibre, recherche d’un exemple où KL monte malgré la dissipation totale, et contrôle indépendant par dichotomie sur le pas illustratif. Le coût est un nombre de calculs proximaux, l’énergie est mathématique. Aucune mesure de joules ou de vitesse matérielle.
