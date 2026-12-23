# %% [markdown]
# # TP StyleGAN — Q1 à Q20
# **Q1.** Le GAN classique reçoit z au début de la synthèse. StyleGAN transforme z en w par un mapping et injecte des styles à chaque résolution. Z suit le prior normal, W est appris.
#
# **Q2.** Usages positifs : augmentation de données et création de contenus pédagogiques. Risques : falsification, biais des données. Documenter les images générées et utiliser des données autorisées, avec respect de la vie privée.
# %%
from common import *
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
seed()
(x,y),(test,labels)=mnist()
x=2*x-1
print("Q3 périphérique", DEVICE)
print("Q4 batch",x[:64].shape,"pixels",x.min().item(),x.max().item())
grid(x[:16],"MNIST réel",vmin=-1,vmax=1)
# %% [markdown]
# ## Q5–Q10 Architectures
# La normalisation de z réduit sa dépendance à sa norme. AdaIN normalise les activations et applique une échelle et un biais conditionnés par w, contrôlant l'intensité et le décalage des caractéristiques. Le bruit local peut moduler de petits détails des traits.
# %%
class Mapping(nn.Module):
    def __init__(self,d=64):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,d),nn.LeakyReLU(.2),nn.Linear(d,d),nn.LeakyReLU(.2),nn.Linear(d,d))
    def forward(self,z): return self.net(F.normalize(z,dim=1)*z.shape[1]**.5)
class AdaIN(nn.Module):
    def __init__(self,c,d=64):
        super().__init__(); self.affine=nn.Linear(d,2*c)
    def forward(self,x,w):
        gamma,beta=self.affine(w).chunk(2,1)
        return F.instance_norm(x)*(1+gamma[:,:,None,None])+beta[:,:,None,None]
class Noise(nn.Module):
    def __init__(self,c):
        super().__init__(); self.weight=nn.Parameter(torch.zeros(1,c,1,1))
    def forward(self,x,random=True):
        if not random: return x
        return x+self.weight*torch.randn(len(x),1,*x.shape[-2:],device=x.device)
class StyledBlock(nn.Module):
    def __init__(self,a,b,up=False):
        super().__init__(); self.up=up; self.conv=nn.Conv2d(a,b,3,padding=1)
        self.noise=Noise(b); self.style=AdaIN(b)
    def forward(self,x,w,random=True):
        if self.up: x=F.interpolate(x,scale_factor=2,mode="nearest")
        return self.style(F.leaky_relu(self.noise(self.conv(x),random),.2),w)
class MiniStyleGAN(nn.Module):
    def __init__(self):
        super().__init__(); self.mapping=Mapping(); self.constant=nn.Parameter(torch.randn(1,32,7,7))
        self.blocks=nn.ModuleList([StyledBlock(32,32),StyledBlock(32,24,True),StyledBlock(24,16,True)])
        self.out=nn.Conv2d(16,1,1)
    def synthesize(self,w_a,w_b=None,cut=1,random=True):
        if w_b is None: w_b=w_a
        x=self.constant.expand(len(w_a),-1,-1,-1)
        for i,block in enumerate(self.blocks): x=block(x,w_a if i<cut else w_b,random)
        return self.out(x).tanh()
    def forward(self,z,z2=None,cut=1,random=True):
        return self.synthesize(self.mapping(z),None if z2 is None else self.mapping(z2),cut,random)
G=MiniStyleGAN().to(DEVICE)
D=nn.Sequential(nn.Conv2d(1,24,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(24,48,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(48*7*7,1),nn.Sigmoid()).to(DEVICE)
# %% [markdown]
# ## Q11–Q12 Entraînement
# Optimisation alternée BCE, Adam ; codes fixes pour comparer les images. Pour limiter le temps, on effectue 4 blocs de 200 mini-batches tirés aléatoirement.
# %%
og=torch.optim.Adam(G.parameters(),lr=.001,betas=(.5,.999)); od=torch.optim.Adam(D.parameters(),lr=.0005,betas=(.5,.999))
fixed=torch.randn(16,64,device=DEVICE); h=[]
for epoch in range(4):
    for real,_ in batches(x,batch=48,steps=200):
        z=torch.randn(len(real),64,device=DEVICE); fake=G(z)
        od.zero_grad(); r=D(real); f=D(fake.detach())
        ld=F.binary_cross_entropy(r,torch.ones_like(r))+F.binary_cross_entropy(f,torch.zeros_like(f))
        ld.backward(); od.step()
        D.requires_grad_(False); og.zero_grad(); f=D(fake)
        lg=F.binary_cross_entropy(f,torch.ones_like(f)); lg.backward(); og.step(); D.requires_grad_(True)
        h.append([ld.item(),lg.item()])
    with torch.no_grad(): grid(G(fixed,random=False),f"Bloc {epoch+1}",vmin=-1,vmax=1)
curve(h,"Pertes adversariales",["D","G"])
save(G,"stylegan")
# %% [markdown]
# ## Q13 — Troncature
# Avec ψ=0 les codes sont tous remplacés par la moyenne w. L'augmentation de ψ conserve de plus en plus de variations et peut produire des codes éloignés de la région centrale.
# %%
G.eval()
with torch.no_grad():
    w=G.mapping(torch.randn(1000,64,device=DEVICE)); mean=w.mean(0)
    for psi in (0,.5,1,1.5):
        grid(G.synthesize(mean+psi*(w[:8]-mean),random=False),f"ψ={psi}",vmin=-1,vmax=1)
# %% [markdown]
# ## Q14–Q16 — Interpolation, mélange et bruit
# W permet de traverser les styles après la transformation non linéaire du mapping. La matrice mélange les styles grossiers (lignes) et fins (colonnes). Le bruit varie localement pour un style fixe.
# %%
with torch.no_grad():
    z=fixed[:2]; a=torch.linspace(0,1,8,device=DEVICE)[:,None]
    w=G.mapping(z)
    grid(G(torch.lerp(z[:1],z[1:],a),random=False),"Interpolation Z",vmin=-1,vmax=1)
    grid(G.synthesize(torch.lerp(w[:1],w[1:],a),random=False),"Interpolation W",vmin=-1,vmax=1)
    w=G.mapping(fixed[:4])
    mixed=torch.cat([G.synthesize(w[i:i+1].expand(4,-1),w,cut=1,random=False) for i in range(4)])
    grid(mixed,"Mélange : style grossier en ligne, fin en colonne",cols=4,vmin=-1,vmax=1)
    images=G(fixed[:1].expand(8,-1),random=True)
    grid(images,"Même z, bruit variable",vmin=-1,vmax=1)
    print("Variabilité moyenne par pixel",images.std(0).mean().item())
# %% [markdown]
# ## Q17 — t-SNE
# %%
with torch.no_grad():
    z=torch.randn(350,64,device=DEVICE); w=G.mapping(z)
with threadpool_limits(1):
    emb=TSNE(perplexity=25,random_state=42).fit_transform(w.cpu().numpy())
plt.scatter(*emb.T,s=8); plt.title("Projection t-SNE W"); plt.show()
# %% [markdown]
# ## Q18–Q20 — Discussion
# StyleGAN2 module les poids convolutionnels par le style puis les démodule pour contrôler la variance des sorties ; la régularisation de longueur de chemin tend à uniformiser la sensibilité de la génération aux déplacements dans W. Ici, résolution 28×28, capacité réduite, données simples et budget de calcul limité restreignent la qualité. Les pertes et les grilles montrent la progression de la synthèse, parfois irrégulière. La troncature réduit la diversité, les interpolations montrent les transformations et le mélange sépare partiellement les attributs liés aux résolutions. Une analyse quantitative de diversité, davantage d'époques et des régularisations permettraient d'améliorer et évaluer le modèle.
