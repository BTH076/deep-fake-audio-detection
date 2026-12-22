# Deepfake Audio Detection

Démonstrateur Streamlit local pour une soutenance de Master en IA. L’application affiche un verdict expérimental Real/Fake, les fenêtres utilisées et les résultats de robustesse. La fusion adaptative a obtenu 99,0 % sur le test interne 1DFA et 49,0 % sur In-The-Wild. Le score d’un fichier importé ne constitue pas une preuve d’authenticité.

## Installer sous Ubuntu

Prérequis recommandés pour cette procédure · Ubuntu 24.04, Python 3.12 et FFmpeg avec `libmp3lame`.

```bash
sudo apt update
sudo apt install python3-venv ffmpeg libsndfile1
cd deepfake_audio_app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install --no-cache-dir -r requirements.txt
```

## Récupérer les modèles

Le notebook [export_models_colab.ipynb](export_models_colab.ipynb) ouvre en lecture les deux archives du projet dans Google Drive. Exécutez ses deux cellules sur Colab CPU, puis déposez le ZIP téléchargé dans ce dossier. Le ZIP contient les quatre artefacts ci-dessous.

```text
models/
├── 08_aasist_v2_aug_best.pt
├── ssl_logistic.joblib
├── 10_frozen_selection.json
├── 10_gate.json
└── wav2vec2-base/
    ├── config.json
    ├── preprocessor_config.json
    └── model.safetensors
```

```bash
python get_assets.py --bundle dfa_models_08_10.zip
python get_assets.py --encoder
```

Le second appel télécharge les trois fichiers nécessaires depuis la [révision Hugging Face figée](https://huggingface.co/facebook/wav2vec2-base/tree/2a1c0a517df4af330ffff46909a1b02704671423). Aucun téléchargement de modèles ne se fait au lancement de Streamlit. Le chargeur lit le checkpoint AASIST avec `weights_only=True`, vérifie son empreinte observée dans le notebook 11 et utilise le classifieur Joblib issu de l’archive de projet. Utilisez uniquement l’export Drive de confiance. Si les fichiers se trouvent dans un autre dossier, exportez la variable `DFA_MODELS_DIR` avec son chemin absolu.

Le modèle Hugging Face occupe environ **380 Mo** et le checkpoint AASIST environ **4,4 Mo**. Prévoyez **environ 2 à 3 Go sur disque** pour les poids et l’environnement Python CPU, avec **4 Go libres** pendant l’installation. L’usage RAM dépend de la plateforme et des fenêtres. Wav2Vec2 ne traite qu’une fenêtre à la fois et n’est chargé qu’au premier appel d’un mode qui l’utilise. `DFA_CPU_THREADS=2` est le défaut. Sur un CPU très limité, essayez `DFA_CPU_THREADS=1`.

## Valider, puis lancer la soutenance

```bash
python -m unittest discover -v
python get_assets.py --references
python verify_models.py
streamlit run app.py
```

Ouvrez `http://127.0.0.1:8501`. Lancez Streamlit depuis ce dossier pour appliquer sa configuration locale.

La validation télécharge uniquement trois petits WAV du [corpus In-The-Wild](https://huggingface.co/datasets/modulate/svd-eval-in-the-wild), à la révision de l’évaluation 11. Leurs scores archivés sont dans `tests/reference_scores.csv` et proviennent du CSV des [prédictions de l’étape 11](https://drive.google.com/file/d/1VBgoxor9tVyq8hdU1GY0e-1k-aHarZI4/view). Le script compare les scores agrégés et les verdicts, puis mesure le chargement et les temps CPU à chaud sur les poids réels. Il renvoie 0 si les vérifications passent, 1 pour un écart de score ou de verdict et 2 si la vérification est bloquée par un artefact, une référence ou un autre prérequis. La tolérance absolue initiale est 0,03. Cette tolérance doit être confirmée lors du premier essai réel avec les poids.

Le notebook 11 utilisait l’autocast CUDA et regroupait plusieurs fichiers à la fois. L’application utilise float32 sur CPU et calcule le même log-Mel HTK directement dans PyTorch, avec le plancher dynamique de 80 dB partagé par les fenêtres du fichier. Ce plancher peut varier avec la composition du lot d’origine. Le script vérifie donc une concordance numérique avec tolérance et une égalité du verdict.

## Parcours et protocole

- **Analyse audio** · Importez un WAV, MP3 ou FLAC depuis le panneau latéral. La lecture utilise le fichier importé. Les graphiques représentent sa version mono 16 kHz et indiquent les fenêtres analysées. La branche de détection analyse trois fenêtres de 4 s réparties régulièrement, ou une fenêtre complétée de zéros quand l’audio est court. Le signal silencieux est affiché sans verdict. Par défaut, un fichier est limité à 32 Mio et 120 s.
- **Détection** · Choisissez AASIST V2, Wav2Vec2, la fusion ou les trois. Le fichier reste en session quand vous changez de méthode. La première fusion réutilise les scores individuels déjà calculés. Une relance recalcule les scores de la méthode choisie. Si un mode est indisponible, le message indique les fichiers concernés ou l’erreur de chargement. Le verdict bascule vers Fake à partir de 0,50. Les scores des fenêtres sont moyennés par branche, puis combinés selon le modèle figé. Le temps hybride couvre les deux branches et la fusion, hors chargement.
- **Robustesse** · Ajoutez un bruit blanc déterministe à 20 dB SNR ou réencodez en MP3 à 64 kb/s avec les paramètres FFmpeg du notebook 11. Les perturbations portent sur les fenêtres analysées. Les différences et les bascules décrivent la stabilité sur ce fichier. Une fenêtre peut être écoutée dans les trois conditions.
- **Résultats scientifiques** · Le tableau reprend l’accuracy par enregistrement sur les jeux étiquetés. Le test interne porte sur 200 enregistrements et deux locuteurs. Le test externe porte sur 1 000 enregistrements et 54 locuteurs. AASIST multi-domaines figure dans les résultats historiques de l’étape 14.

Les fichiers audio, vues et prédictions restent dans la session Streamlit en mémoire. Retirer ou remplacer un fichier efface son analyse dans la session. Le serveur écoute sur la boucle locale. Aucun entraînement, Docker ou base de données n’est requis.

## Structure

| Fichier | Rôle |
|---|---|
| `app.py`, `style.css` | Écrans, navigation et identité visuelle |
| `dfa/audio.py` | Décodage, rééchantillonnage, fenêtrage et perturbations |
| `dfa/aasist.py`, `dfa/logmel.py`, `dfa/models.py` | Architecture, log-Mel et adaptateurs d’inférence CPU |
| `dfa/fusion.py`, `dfa/inference.py` | Fusion, réutilisation des scores et chronométrage |
| `dfa/charts.py`, `dfa/science.py` | Graphiques et résultats historiques |
| `get_assets.py`, `export_models_colab.ipynb` | Installation des artefacts sélectionnés |
| `verify_models.py`, `tests/` | Concordance et chronométrage réels, tests audio et interface |
