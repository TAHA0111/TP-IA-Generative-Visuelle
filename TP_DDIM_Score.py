# %% [markdown]
# # TP DDIM et modèles à base de score
# DDIM réutilise le prédicteur de bruit DDPM et les mêmes marginales. Un saut de t à s combine l'estimation de l'image propre, une direction et un bruit modulé par η.
# %%
from diffusion import *
import time
seed()
(x,y),(test,labels)=mnist()
x=2*x-1; test=2*test-1
model=load(UNet(width=12),"ddpm_unet")
beta,alpha,ab=schedule(300)
noise=torch.randn(64,1,28,28,device=DEVICE)
for method,steps,eta in [("DDPM",300,1),("DDIM",10,0),("DDIM",20,0),("DDIM",50,0),("DDIM",50,1),("DDIM",100,0),("DDIM",100,1),("DDIM",10,1)]:
    t=time.perf_counter()
    images=ddpm(model,noise,beta,alpha,ab) if method=="DDPM" else ddim(model,noise,ab,steps,eta).clamp(-1,1)
    print(method,steps,eta,"64 images, secondes",round(time.perf_counter()-t,3))
    grid(images[:8],f"{method} {steps} étapes η={eta}",vmin=-1,vmax=1)
assert torch.allclose(ddim(model,noise[:1],ab,20),ddim(model,noise[:1],ab,20))
# %% [markdown]
# ## Inversion, interpolation
# η=0 rend la trajectoire déterministe depuis un même bruit. L'inversion reste approximative car le bruit prédit change au cours du trajet et la discrétisation est finie.
# %%
a,b=noise[:2]; angle=torch.acos(F.cosine_similarity(a.flatten()[None],b.flatten()[None]).clamp(-1,1))
values=torch.linspace(0,1,8,device=DEVICE)
inter=torch.stack([(torch.sin((1-v)*angle)*a+torch.sin(v*angle)*b)/torch.sin(angle) for v in values])
grid(ddim(model,inter,ab,50).clamp(-1,1),"SLERP du bruit initial",vmin=-1,vmax=1)
real=test[:4].to(DEVICE)
for n in (20,50,200):
    reconstruction=ddim(model,invert(model,real,ab,n),ab,n).clamp(-1,1)
    print("Inversion",n,"MSE",F.mse_loss(reconstruction,real).item())
    grid(torch.cat([real,reconstruction]),f"{n} étapes : original / reconstruction",cols=4,vmin=-1,vmax=1)
# %% [markdown]
# ## Score matching sur mélange 2D
# Pour le noyau gaussien, le gradient de la log-densité par rapport à x vaut $-\epsilon/\sigma$. Le score marginal est l'espérance conditionnelle de ce gradient. La pondération $\sigma^2$ évite que les petits σ dominent artificiellement la perte.
# %%
class Score2D(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,t): return self.net(torch.cat([x,t[:,None]/999],1))
points=torch.randn(5000,2)*.5+torch.where(torch.rand(5000,1)>.5,torch.tensor([2.,1.]),torch.tensor([-2.,-1.]))
score=Score2D()
h=train(score,points,None,lambda m,a,b:score_loss(m,a),steps=1200,batch=128)
curve(h,"DSM 2D")
axis=torch.linspace(-5,5,20); mesh=torch.cartesian_prod(axis,axis).to(DEVICE)
fig,axs=plt.subplots(1,3,figsize=(11,3))
for ax,t in zip(axs,[.25,.5,.75]):
    with torch.no_grad(): v=(score(mesh,torch.full((len(mesh),),t*999,device=DEVICE))/sigma(torch.tensor(t))).cpu()
    q=mesh.cpu(); ax.scatter(*points[:300].T,s=3,alpha=.25); ax.quiver(q[:,0],q[:,1],v[:,0],v[:,1]); ax.set_title(f"Temps {t}")
plt.show()
# %% [markdown]
# ## VE-SDE sur images et comparaison des échantillonneurs
# La VE-SDE ajoute du bruit de variance croissante sans contraction du signal, alors que la VP-SDE maintient la variance via un terme de dérive. SDE inverse stochastique, ODE déterministe et correcteur de Langevin sont comparés à 40 évaluations du réseau.
# %%
ve=UNet(width=12)
h=train(ve,x,None,lambda m,a,b:score_loss(m,a),steps=700,batch=48)
curve(h,"DSM images")
start=torch.randn(8,1,28,28,device=DEVICE)*50
for method,n in (("sde",40),("ode",40),("pc",20)):
    t=time.perf_counter()
    samples=score_sample(ve,start,method,n)
    print(method,"40 NFE",round(time.perf_counter()-t,3),"secondes")
    grid(samples.clamp(-1,1),method.upper(),vmin=-1,vmax=1)
# %% [markdown]
# **Discussion.** Le paramètre η accroît l'aléa du parcours et la diversité des sorties depuis une même condition. Avec très peu d'étapes, l'erreur numérique peut augmenter. Les figures comparent visuellement la netteté et la structure des chiffres. Le prédicteur-correcteur consomme deux évaluations par pas dans cette implémentation. Les performances restent tributaires de la qualité du score appris, surtout aux niveaux de bruit extrêmes.

# %% [markdown]
# **Résultats mesurés.** Sur 64 images, DDPM 300 prend environ 28,77 s, DDIM 10 environ 0,90 s et DDIM 50 environ 4,44 s (η=0). L’erreur d’inversion décroît de 0,00146 à 0,000247 puis 0,0000164 lorsqu’on passe de 20 à 50 puis 200 étapes.
