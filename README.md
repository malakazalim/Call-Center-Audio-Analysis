# Sujet 28 — Call Center Audio Analysis

## Objectif
Analyser automatiquement des enregistrements d'appels (sans écoute manuelle) pour extraire :
- segmentation parole/silence par interlocuteur (VAD) ;
- évolution de l'énergie acoustique dans le temps ;
- indicateurs métier : % parole/silence, nombre/durée des silences, silence le plus long, ratio de parole agent/client.

Contrainte respectée : exécution CPU (NumPy/Matplotlib ; Librosa optionnel).

## Structure
```text
Projet/
  src/
    analyze_call.py   # pipeline 2 canaux (stéréo ou 2 pistes mono)
    analyze_mono.py   # pipeline 1 canal (appel mono mixé)
    check_audio.py    # inspection format audio
    inspect_data.py   # inspection format données
  outputs*/           # résultats générés (PNG + résumé texte)
  requirements.txt
  README.md
```

## Installation
```powershell
python -m pip install -r Projet/requirements.txt
```

## Exécution
### 1) Appel à 2 canaux (agent/client)
Deux pistes mono (une par interlocuteur) :
```powershell
python Projet/src/analyze_call.py "archive (1)/Sample - 01/SPEAKER_00.wav" "archive (1)/Sample - 01/SPEAKER_01.wav" --out Projet/outputs --max-seconds 120 --label-a "Interlocuteur A" --label-b "Interlocuteur B"
```
Fichier stéréo (canal 1 = agent, canal 2 = client) :
```powershell
python Projet/src/analyze_call.py "chemin/appel_stereo.wav" --out Projet/outputs --max-seconds 120
```

### 2) Appel mono (un seul canal)
```powershell
python Projet/src/analyze_mono.py "archive (2)/Customer Call Center Dataset + Analysis/calls_audio/call_recording_01.wav" --out Projet/outputs_mono --max-seconds 60
```

Sorties : `analyse_appel.png` / `analyse_mono.png` (forme d'onde + énergie STE avec zones de parole) et `resume.txt` / `resume_mono.txt`.

## Méthode (4 phases du cahier)
1. **Prétraitement** : chargement audio (Librosa si disponible, sinon `wave`), conversion mono/canaux, séparation stéréo→2 canaux ou chargement de 2 pistes mono, normalisation du gain.
2. **Extraction** : fenêtrage 20 ms ; calcul de l'énergie à court terme (STE) et du taux de passage par zéro (ZCR) par fenêtre ; VAD par double seuillage adaptatif calibré sur le bruit ambiant (percentile d'énergie + seuil ZCR) avec hystérésis.
3. **Apprentissage/agrégation** : agrégation statistique temporelle des segments parole/silence (durées, comptes, ratios).
4. **Reconnaissance/affichage** : étiquetage Parole/Silence, indicateurs textuels et visualisation (courbe d'énergie + zones de parole).

## Données utilisées
- `archive (1)/Sample - 01` : 4 pistes WAV mono, 8000 Hz, ~2015 s chacune (`SPEAKER_00..03`). Les rôles agent/client ne sont pas fournis par le dataset ; l'analyse est faite sur deux pistes choisies (interlocuteurs A/B).
- `archive (2)/Customer Call Center Dataset + Analysis/calls_audio` : 20 enregistrements WAV mono, 24000 Hz, ~15 s (call center, canal mixé).

## Résultats (exemples générés)
### Deux pistes (archive 1, SP00 vs SP01, 120 s) — `Projet/outputs_demo/resume.txt`
- Interlocuteur A (SP00) : parole 11.8 %, silence 88.2 %, 39 silences, silence max 23.56 s, temps de parole 14.1 s.
- Interlocuteur B (SP01) : parole 2.2 %, silence 97.8 %, 10 silences, silence max 106.70 s, temps de parole 2.7 s.
- Ratio temps de parole : A 84.0 % / B 16.0 %.
- Résumé global : parole 7 %, silence 93 %, silence le plus long 106.7 s.

### Deux pistes (archive 1, SP00 vs SP01, 480 s) — `Projet/outputs/resume.txt`
- SP00 : parole 18.8 %, silence 81.2 %, silence max 23.56 s.
- SP01 : parole 0.6 %, silence 99.4 %, silence max 466.70 s.
- Résumé global : parole 10 %, silence 90 %, silence le plus long 466.7 s.

### Mono (archive 2, call_recording_01, 14.8 s) — `Projet/outputs_mono/resume_mono.txt`
- Parole 81.3 %, silence 18.7 %, 20 silences, silence max 0.42 s, temps de parole 12.0 s.
- Résumé : parole 81 %, silence 19 %, silence le plus long 0.4 s.

## Limites / évaluation
- **Vérité terrain absente** : pas d'annotations parole/silence fournies, donc pas de F1/précision/rappel calculés automatiquement (extension possible si labels disponibles).
- **Chevauchement de parole** : avec pistes séparées, chaque piste est analysée indépendamment (OK). Avec un mono mixé, le VAD détecte la parole globale mais ne sépare pas les locuteurs.
- **Bruit / niveau faible** : le double seuillage s'adapte au bruit (percentile bas), mais un bruit non stationnaire ou un locuteur très faible (ex. SP01) peut être sous-détecté.
- **Choix des pistes** : le dataset archive (1) ne nomme pas agent/client ; le mapping doit être confirmé selon le contexte métier.
- **Seuils** : paramètres fixes (fenêtre 20 ms, facteurs de seuil) simples et robustes sur CPU ; à calibrer selon le type d'appel.
