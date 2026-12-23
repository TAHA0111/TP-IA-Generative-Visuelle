# TP d'intelligence artificielle générative visuelle

Solutions des huit énoncés de travaux pratiques. Les notebooks sont conçus pour Python 3.11 et PyTorch.

| Notebook | Contenu |
|---|---|
| [TP 1 – Introduction](TP_01_Introduction.ipynb) | Maximum de vraisemblance, EM, ACP, modèles autorégressifs |
| [TP 2 – AE, VAE, CVAE et PixelCNN](TP_02_AE_VAE_CVAE_PixelCNN.ipynb) | Reconstruction, débruitage, génération et causalité |
| [GAN et espace latent](TP_GAN.ipynb) | Cercle, demi-lunes, Swiss roll, MNIST, DCGAN, SVM, SLERP |
| [StyleGAN](TP_StyleGAN.ipynb) | Mapping, AdaIN, bruit, troncature, style mixing |
| [DDPM](TP_DDPM.ipynb) | Diffusion directe et inverse, U-Net temporel |
| [DDIM et score](TP_DDIM_Score.ipynb) | Accélération, inversion et score matching |
| [Diffusion latente et texte-image](TP_Diffusion_Latente.ipynb) | VAE spatial, cross-attention, CFG |
| [Comparaison GAN 3D et diffusion 3D](TP_Comparaison_3D.ipynb) | Voxels, GAN hinge, DDIM, Chamfer, COV, 1-NNA |

## Exécution

Ouvrir le dossier dans VS Code, sélectionner un interpréteur Python avec Jupyter et exécuter les cellules de chaque notebook. Installer les dépendances avec :

```powershell
python -m pip install -r requirements.txt
```

Les jeux MNIST et Fashion-MNIST sont téléchargés au premier accès dans `donnees/`. Exécuter DDPM avant DDIM si les poids ne sont pas présents. Les modules `common.py`, `gan_mnist.py` et `diffusion.py` regroupent les composants partagés.

## Conditions expérimentales

Les expériences sont de taille pédagogique, sur CPU avec un budget réduit. Les sorties incluent des courbes et des exemples générés. Les résultats ne constituent pas une comparaison à grande échelle.

- Diffusion 3D : profil exécuté avec chaises procédurales à 16³ et un temps égal par modèle. Le profil ModelNet10 nécessite `torch-geometric`, `TP_USE_MODELNET=1`, `TP_3D_RESOLUTION=32` et `TP_3D_SECONDS=7200` pour l'exemple de budget de deux heures.
- Diffusion latente : l'expérience locale utilise Fashion-MNIST et un encodeur lexical. Le chemin CLIP est disponible avec `TP_USE_CLIP=1` et `transformers`. Stable Diffusion est disponible dans la dernière partie avec `TP_RUN_STABLE_DIFFUSION=1`, après installation de `diffusers transformers accelerate safetensors` et récupération des poids. Ces deux expériences à poids externes ne sont pas exécutées dans le profil local.

Les fichiers Python portant le même nom que les notebooks sont des sources éditables par cellules. Le script `build_notebooks.py` permet de reconstruire et exécuter un notebook, par exemple :

```powershell
python build_notebooks.py TP_01_Introduction.py --execute
```
