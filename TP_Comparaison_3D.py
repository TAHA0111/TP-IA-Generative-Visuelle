# %% [markdown]
# # TP — Comparaison GAN 3D et diffusion 3D
# Protocole reproductible à budget égal. Le profil local utilise des chaises voxelisées procédurales et une résolution 16³ pour valider les modèles. Le profil ModelNet10 utilise les partitions officielles, 32³ et un budget configurable. Les résultats des deux profils doivent être interprétés séparément.
# %%
from diffusion import *
from torch.nn.utils.parametrizations import spectral_norm as SN
import os, time, platform, copy
seed()
R=int(os.getenv("TP_3D_RESOLUTION","16"))
USE_MODELNET=os.getenv("TP_USE_MODELNET","0")=="1"
BUDGET=float(os.getenv("TP_3D_SECONDS","45"))
print("Machine",platform.platform(),platform.processor(),"PyTorch",torch.__version__,"device",DEVICE,"R",R,"budget par modèle",BUDGET)
if DEVICE.type=="cuda": print(torch.cuda.get_device_name(0))
def voxelize(points,R):
    lo=points.min(0).values; hi=points.max(0).values
    p=(points-(lo+hi)/2)/(hi-lo).max().clamp_min(1e-8)
    idx=((p*.95+.5)*R).long().clamp(0,R-1)
    v=-torch.ones(1,R,R,R); v[0,idx[:,0],idx[:,1],idx[:,2]]=1
    return v
def modelnet(train):
    from torch_geometric.datasets import ModelNet
    import torch_geometric.transforms as T
    ds=ModelNet(root=str(DATA/"ModelNet10"),name="10",train=train,transform=T.SamplePoints(20000))
    return torch.stack([voxelize(ds[i].pos,R) for i in range(len(ds)) if int(ds.get(i).y)==2])
def chair_shapes(n,seed_value):
    rng=np.random.default_rng(seed_value); all_shapes=[]
    for _ in range(n):
        v=-torch.ones(1,R,R,R)
        left=int(rng.integers(2,4)*R/16); right=R-left-1
        front=int(rng.integers(2,4)*R/16); back=R-front-1
        height=int(rng.integers(6,10)*R/16); thick=max(1,R//16)
        v[:,left:right+1,front:back+1,height:height+thick]=1
        for i in (left,right-thick+1):
            for j in (front,back-thick+1): v[:,i:i+thick,j:j+thick,1:height]=1
        top=min(R-1,height+int(rng.integers(4,7)*R/16))
        v[:,left:right+1,back-thick+1:back+1,height:top]=1
        all_shapes.append(v)
    return torch.stack(all_shapes)
if USE_MODELNET:
    train3d,test3d=modelnet(True),modelnet(False)
else:
    train3d,test3d=chair_shapes(240,42),chair_shapes(24,43)
torch.save({"train":train3d,"test":test3d},DATA/"voxels.pt")
print("Jeu", "ModelNet10 chair" if USE_MODELNET else "chaises procédurales",train3d.shape,test3d.shape,"occupation",float((train3d>0).float().mean()))
def voxels(sets,title):
    n=min(len(sets),6); fig=plt.figure(figsize=(2.4*n,2.8))
    for i,v in enumerate(sets[:n]):
        ax=fig.add_subplot(1,n,i+1,projection="3d")
        ax.voxels(v[0].detach().cpu().numpy()>0,facecolors="#3a90ba",edgecolor=None)
        ax.set_axis_off(); ax.set_box_aspect((1,1,1)); ax.view_init(22,-55)
    fig.suptitle(title); plt.show()
voxels(train3d,"Chaises d'entraînement")
# %% [markdown]
# ## B — GAN 3D hinge + normalisation spectrale
# Le discriminateur minimise max(0,1-D(réel))+max(0,1+D(faux)). Le générateur minimise -D(G(z)). G et le U-Net ont des tailles du même ordre.
# %%
def up(a,b): return nn.Sequential(nn.ConvTranspose3d(a,b,4,2,1),nn.BatchNorm3d(b),nn.ReLU())
def down(a,b): return nn.Sequential(SN(nn.Conv3d(a,b,4,2,1)),nn.LeakyReLU(.2))
G=nn.Sequential(nn.Linear(128,32*4**3),nn.Unflatten(1,(32,4,4,4)),nn.BatchNorm3d(32),nn.ReLU(),up(32,16),*( [up(16,16)] if R==32 else []),nn.ConvTranspose3d(16,1,4,2,1),nn.Tanh()).to(DEVICE)
D=nn.Sequential(down(1,12),down(12,24),*( [down(24,24)] if R==32 else []),nn.Flatten(),SN(nn.Linear(24*4**3,1))).to(DEVICE)
denoiser=UNet(width=8,ndim=3).to(DEVICE)
opt_g=torch.optim.Adam(G.parameters(),lr=.001,betas=(0.0,.9)); opt_d=torch.optim.Adam(D.parameters(),lr=.001,betas=(0.0,.9))
fixed=torch.randn(6,128,device=DEVICE)
print("Paramètres G",sum(p.numel() for p in G.parameters()),"D",sum(p.numel() for p in D.parameters()),"U-Net",sum(p.numel() for p in denoiser.parameters()))
gan_hist=[]; gan_checkpoints=[]; start=time.perf_counter()
checkpoints=[BUDGET/4,BUDGET/2,BUDGET]; next_checkpoint=0
if DEVICE.type=="cuda": torch.cuda.reset_peak_memory_stats()
while time.perf_counter()-start<BUDGET or not gan_hist:
    real=train3d[torch.randint(len(train3d),(8,))].to(DEVICE)
    fake=G(torch.randn(len(real),128,device=DEVICE))
    opt_d.zero_grad(); ld=F.relu(1-D(real)).mean()+F.relu(1+D(fake.detach())).mean()
    ld.backward(); opt_d.step()
    D.requires_grad_(False); opt_g.zero_grad(); lg=-D(fake).mean(); lg.backward(); opt_g.step(); D.requires_grad_(True)
    gan_hist.append([ld.item(),lg.item()])
    if next_checkpoint<len(checkpoints) and time.perf_counter()-start>=checkpoints[next_checkpoint]:
        gan_checkpoints.append(copy.deepcopy(G).eval()); next_checkpoint+=1
gan_time=time.perf_counter()-start
gan_mem=torch.cuda.max_memory_allocated()/2**20 if DEVICE.type=="cuda" else None
G.eval(); gan_checkpoints.append(copy.deepcopy(G).eval())
curve(gan_hist,"GAN 3D",["D","G"])
with torch.no_grad(): voxels(G(fixed),"GAN après entraînement")
print("Itérations GAN",len(gan_hist),"durée",gan_time)
# %% [markdown]
# ## C — DDPM 3D et DDIM
# U-Net temporel à trois résolutions, GroupNorm, SiLU et sauts. On entraîne la MSE du bruit avec AdamW et moyenne mobile exponentielle. Les tenseurs sont de forme [B,1,R,R,R].
# %%
beta,alpha,ab=schedule(1000)
ema=copy.deepcopy(denoiser).eval().requires_grad_(False)
opt=torch.optim.AdamW(denoiser.parameters(),lr=.001)
h=[]; diffusion_checkpoints=[]; start=time.perf_counter(); next_checkpoint=0
if DEVICE.type=="cuda": torch.cuda.reset_peak_memory_stats()
while time.perf_counter()-start<BUDGET or not h:
    batch=train3d[torch.randint(len(train3d),(4,))].to(DEVICE)
    opt.zero_grad(); loss=diffusion_loss(denoiser,batch,ab); loss.backward(); opt.step()
    ema_update(ema,denoiser,.98); h.append(loss.item())
    if next_checkpoint<len(checkpoints) and time.perf_counter()-start>=checkpoints[next_checkpoint]:
        diffusion_checkpoints.append(copy.deepcopy(ema)); next_checkpoint+=1
diffusion_time=time.perf_counter()-start
diffusion_mem=torch.cuda.max_memory_allocated()/2**20 if DEVICE.type=="cuda" else None
diffusion_checkpoints.append(copy.deepcopy(ema))
curve(h,"DDPM 3D")
print("Itérations diffusion",len(h),"durée",diffusion_time)
fixed_noise=torch.randn(6,1,R,R,R,device=DEVICE)
for steps in (10,25,50,100):
    voxels(ddim(ema,fixed_noise,ab,steps),f"DDIM {steps} pas")
# %% [markdown]
# ## D–E Évaluation
# Chamfer au carré bidirectionnelle entre centres de voxels. Les formes vides ont un point sentinelle éloigné. MMD moyenne les plus proches voisins de chaque réel, COV compte la proportion de réels appariés, 1-NNA évalue la distinction réel/généré en leave-one-out.
# %%
def to_points(v,n=256):
    p=(v[0]>0).nonzero().float()/R
    if not len(p): return torch.full((1,3),10.)
    return p[torch.randperm(len(p),generator=torch.Generator().manual_seed(0))[:n]]
def chamfer(p,q):
    d=torch.cdist(p,q).square()
    return d.min(1).values.mean()+d.min(0).values.mean()
def metrics(fake,real):
    points=[to_points(v.cpu()) for v in torch.cat([fake.cpu(),real.cpu()])]
    n=len(fake); k=len(points); distances=torch.full((k,k),float("inf"))
    for i in range(k):
        for j in range(i):
            distances[i,j]=distances[j,i]=chamfer(points[i],points[j])
    cross=distances[:n,n:]
    mmd=cross.min(0).values.mean().item()
    cov=cross.argmin(1).unique().numel()/len(real)
    labels=torch.arange(k)>=n
    nna=(labels[distances.argmin(1)]==labels).float().mean().item()
    return [mmd,cov,nna]
n=len(test3d); z=torch.randn(n,128,device=DEVICE); noise=torch.randn(n,1,R,R,R,device=DEVICE)
table=[]
def evaluate(name,fn,model,train_time,mem,nfe):
    start=time.perf_counter()
    with torch.no_grad(): out=torch.cat([fn(i).cpu() for i in range(0,n,8)])
    sec=(time.perf_counter()-start)/n
    score=metrics(out,test3d)
    print(name,"MMD, COV, 1-NNA",score,"s/forme",sec,"NFE",nfe,"params",sum(p.numel() for p in model.parameters()),"temps train",train_time,"pic CUDA MiB",mem)
    table.append(score); return out
print("Référence réel/réel",metrics(train3d[:n],test3d))
generated_g=evaluate("GAN",lambda i:G(z[i:i+8]),G,gan_time,gan_mem,1)
generated_d=evaluate("DDIM10",lambda i:ddim(ema,noise[i:i+8],ab,10),ema,diffusion_time,diffusion_mem,10)
evaluate("DDIM50",lambda i:ddim(ema,noise[i:i+8],ab,50),ema,diffusion_time,diffusion_mem,50)
for title,generated in [("GAN",generated_g),("DDIM",generated_d)]:
    pairs=[]
    for v in generated[:3]:
        nearest=min(range(len(train3d)),key=lambda i:float(chamfer(to_points(v),to_points(train3d[i]))))
        pairs.extend([v,train3d[nearest]])
    voxels(torch.stack(pairs),title+" : généré / plus proche entraînement")
fig,ax=plt.subplots(figsize=(6,3))
for models,name in [(gan_checkpoints,"GAN"),(diffusion_checkpoints,"DDIM 10")]:
    scores=[]
    for m in models:
        with torch.no_grad():
            generated=m(z[:8]).cpu() if name=="GAN" else ddim(m,noise[:8],ab,10).cpu()
        scores.append(metrics(generated,test3d[:8])[0])
    ax.plot(np.array(checkpoints+[BUDGET])[:len(scores)],scores,"o-",label=name)
ax.set(xlabel="Budget (s)",ylabel="MMD sur 8 formes"); ax.legend(); plt.show()
# %% [markdown]
# ## Conclusion
# Comparer les scores au réel/réel. Un COV faible accompagné de formes répétées indique un manque de diversité ; un 1-NNA éloigné de 50 % révèle une distinction entre distributions. Le seuil binaire peut favoriser les formes vides lorsque l'occupation est très faible. Un GAN génère en une passe, avantageux pour des milliers de formes ; DDIM génère par plusieurs évaluations et peut être préférable si l'apprentissage adversarial est instable. Les méthodes latentes et creuses réduisent le nombre de voxels traités. Le profil court utilise une seule graine et des chaises synthétiques ; il ne permet pas de conclure sur ModelNet10 ni le protocole de deux heures. Pour mesurer la mémoire CPU, utiliser un moniteur de processus ; la mémoire CUDA n'est rapportée que sur GPU. Pour le protocole complet : TP_USE_MODELNET=1, TP_3D_RESOLUTION=32, TP_3D_SECONDS=7200, répéter avec plusieurs graines.

# %% [markdown]
# **Résultats mesurés (chaises procédurales).** À 45 s, le GAN obtient une MMD de 0,00994 et une couverture de 16,7 %, contre 0,04772 et 20,8 % pour DDIM 10. Le 1-NNA vaut 100 % pour les deux modèles, signe d’une forte différence avec les formes de référence. Les temps par forme sont respectivement 0,00060 s et 0,02455 s. Le GAN est plus rapide et plus fidèle ici, mais aucune conclusion générale sur ModelNet10 ne peut être tirée.
