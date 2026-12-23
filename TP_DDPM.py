# %% [markdown]
# # TP DDPM — Diffusion directe et inverse
# Le calendrier linéaire fixe $\beta_t$, $\alpha_t=1-\beta_t$ et $\bar\alpha_t=\prod_s\alpha_s$. L'objectif MSE entraîne le U-Net à prédire le bruit.
# %%
from diffusion import *
import time
seed()
(x,y),(test,labels)=mnist()
x=2*x-1; test=2*test-1
print("Périphérique", DEVICE)
T=300
beta,alpha,ab=schedule(T)
fig,axs=plt.subplots(1,2,figsize=(8,3))
axs[0].plot(beta.cpu()); axs[0].set_title("β")
axs[1].plot(ab.cpu()); axs[1].set_title("α cumulée")
plt.show()
times=torch.tensor([0,10,50,100,200,299],device=DEVICE)
sample=test[:1].repeat(len(times),1,1,1).to(DEVICE)
grid(q_sample(sample,times,ab),"Diffusion directe",cols=6,labels=times.cpu(),vmin=-1,vmax=1)
# %% [markdown]
# ## Entraînement et génération
# On compare 100 et 300 pas avec le même nombre de mises à jour. Le modèle 300 est sauvegardé pour le TP DDIM.
# %%
for T in (100,300):
    seed()
    beta,alpha,ab=schedule(T)
    model=UNet(width=12)
    started=time.perf_counter()
    h=train(model,x,None,lambda m,a,b:diffusion_loss(m,a,ab),steps=800,batch=48,lr=.001)
    curve(h,f"MSE bruit T={T}")
    print("T",T,"MSE début/fin",np.mean(h[:50]),np.mean(h[-50:]),"durée",time.perf_counter()-started)
    generated=ddpm(model,torch.randn(12,1,28,28,device=DEVICE),beta,alpha,ab)
    grid(generated,f"DDPM T={T}",cols=6,vmin=-1,vmax=1)
    if T==300: save(model,"ddpm_unet")
# %% [markdown]
# **Analyse.** Prédire un bruit normal centré donne une cible de variance comparable entre étapes et permet de reconstruire une moyenne inverse. β contrôle le bruit injecté. Un T faible laisse davantage de signal au dernier pas (avec ce calendrier), un T élevé augmente le coût de génération. La normalisation des images homogénéise leur échelle. Le temps informe le réseau du niveau de bruit. Avec ce budget réduit les générations peuvent rester bruitées ou ambiguës, particulièrement lorsque la loi terminale diffère du bruit pur. Le backend utilisé est affiché ci-dessus.

# %% [markdown]
# **Résultats mesurés.** La MSE moyenne des 50 dernières itérations vaut 0,0896 pour T=100 et 0,0656 pour T=300, contre 0,4861 et 0,4352 en début d’apprentissage. Les pertes dépendent du calendrier et leur comparaison directe ne suffit pas à quantifier la qualité des images.
