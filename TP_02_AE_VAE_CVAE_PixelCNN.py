# %% [markdown]
# # TP 2 — AE, VAE, CVAE et PixelCNN
# Expérience sur Fashion-MNIST et MNIST. On limite le nombre d'itérations sur CPU. Les pertes et figures correspondent à ce budget.
# %%
from common import *
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
seed()
(x,y),(xt,yt)=mnist(True)
(digits,dy),(dt,dty)=mnist()
grid(xt[:16],"Fashion-MNIST réel")
# %% [markdown]
# ## A — AE dense, convolutionnel et débruiteur
# L'AE minimise une erreur de reconstruction et compresse les images dans un code. L'architecture convolutionnelle partage les filtres spatialement.
# %%
class DenseAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Flatten(),nn.Linear(784,1024),nn.ReLU(),nn.Linear(1024,256),nn.ReLU(),nn.Linear(256,128))
        self.decoder=nn.Sequential(nn.Linear(128,256),nn.ReLU(),nn.Linear(256,1024),nn.ReLU(),nn.Linear(1024,784),nn.Sigmoid(),nn.Unflatten(1,(1,28,28)))
    def forward(self,x): return self.decoder(self.encoder(x))

def conv_encoder(size):
    return nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(32*7*7,size))
def conv_decoder(size):
    return nn.Sequential(nn.Linear(size,32*7*7),nn.ReLU(),nn.Unflatten(1,(32,7,7)),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1),nn.Sigmoid())
class ConvAE(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=conv_encoder(128); self.decoder=conv_decoder(128)
    def forward(self,x): return self.decoder(self.encoder(x))
dense= DenseAE(); conv=ConvAE(); dae=ConvAE()
for model, title, noise in [(dense,"Dense",0),(conv,"Convolutionnel",0),(dae,"Débruiteur",.35)]:
    h=train(model,x,None,lambda m,a,b:F.mse_loss(m((a+noise*torch.randn_like(a)).clamp(0,1)),a),steps=500)
    curve(h,title)
    with torch.no_grad(): rec=model(xt[:8].to(DEVICE))
    grid(torch.cat([xt[:8],rec.cpu()]),title+" : original / reconstruit")
with torch.no_grad():
    test=xt[:8].to(DEVICE)
    for sigma in (.15,.4,.7):
        noisy=(test+sigma*torch.randn_like(test)).clamp(0,1)
        grid(torch.cat([test,noisy,conv(noisy),dae(noisy)]),f"σ={sigma} : original / bruit / AE / DAE")
    z=dense.encoder(test[:2]); a=torch.linspace(0,1,8,device=DEVICE)[:,None]
    grid(dense.decoder(torch.lerp(z[:1],z[1:],a)),"Interpolation latente AE")
    Z=dense.encoder(xt[:600].to(DEVICE)).cpu().numpy()
with threadpool_limits(1): emb=TSNE(n_components=2,perplexity=25,random_state=42).fit_transform(Z)
plt.scatter(*emb.T,c=yt[:600],s=8,cmap="tab10"); plt.colorbar(); plt.title("t-SNE de l'AE dense"); plt.show()
# %% [markdown]
# Un goulot latent peut supprimer une partie du bruit en rapprochant les entrées des structures apprises. Le DAE apprend explicitement cette correction. Une amplitude élevée supprime aussi des détails utiles. Les convolutions exploitent les voisinages et utilisent moins de paramètres que de grandes matrices denses. Entre deux codes AE, aucune contrainte n'impose que tous les codes interpolés soient plausibles.
# ## B — VAE convolutionnel
# La reparamétrisation $z=\mu+\exp(\log\sigma^2/2)\epsilon$ permet la rétropropagation. La perte BCE + KL régularise la distribution latente.
# %%
class VAE(nn.Module):
    def __init__(self,d=12,conditional=False):
        super().__init__()
        self.d=d; self.conditional=conditional
        self.encoder=conv_encoder(128)
        self.stats=nn.Linear(128+10*conditional,2*d)
        self.decoder=conv_decoder(d+10*conditional)
    def encode(self,x,y=None):
        h=self.encoder(x)
        if self.conditional: h=torch.cat([h,onehot(y)],1)
        return self.stats(h).chunk(2,dim=1)
    def decode(self,z,y=None):
        if self.conditional: z=torch.cat([z,onehot(y)],1)
        return self.decoder(z)
    def forward(self,x,y=None):
        mu,lv=self.encode(x,y)
        return self.decode(mu+torch.exp(.5*lv)*torch.randn_like(mu),y),mu,lv
def vae_loss(rec,x,mu,lv,beta=1):
    reconstruction=F.binary_cross_entropy(rec,x,reduction="sum")/len(x)
    kl=.5*(lv.exp()+mu.square()-1-lv).sum()/len(x)
    return reconstruction,beta*kl
def fit_vae(model,data,labels,beta=1,steps=900):
    history=[]
    def loss(m,a,b):
        parts=vae_loss(*((lambda r,mu,lv:(r,a,mu,lv))(*m(a,b))),beta)
        history.append([p.item() for p in parts])
        return sum(parts)
    train(model,data,labels,loss,steps=steps)
    curve(history,"BCE et KL",["BCE","β KL"])
    return model
vae=fit_vae(VAE(),x,None)
with torch.no_grad():
    batch=xt[:8].to(DEVICE); rec,_,_=vae(batch)
    grid(torch.cat([batch,rec]),"VAE original / reconstruction")
    z=torch.randn(8,vae.d,device=DEVICE); grid(vae.decode(z),"Prior normal")
    grid(vae.decode(torch.lerp(z[:1],z[1:2],a)),"Interpolation VAE")
    codes=vae.encode(xt[:600].to(DEVICE))[0].cpu().numpy()
with threadpool_limits(1): emb=TSNE(n_components=2,perplexity=25,random_state=42).fit_transform(codes)
plt.scatter(*emb.T,c=yt[:600],s=8,cmap="tab10"); plt.colorbar(); plt.title("t-SNE du VAE"); plt.show()
# %% [markdown]
# Le terme KL attire les distributions postérieures vers le prior normal et facilite l'échantillonnage. Une KL trop forte réduit l'information gardée par le code. Un décodeur avec BCE favorise une moyenne des sorties plausibles, ce qui peut rendre les détails flous.
# ## C — CVAE
# L'étiquette one-hot est concaténée à la représentation encodée et au bruit latent. Le modèle apprend une distribution de génération propre à chaque classe.
# %%
cvae=fit_vae(VAE(conditional=True),digits,dy,steps=1200)
with torch.no_grad():
    labels=torch.arange(10,device=DEVICE).repeat(3)
    z=torch.randn(30,cvae.d,device=DEVICE)
    samples=cvae.decode(z,labels)
    grid(samples,"CVAE : classes demandées 0 à 9",cols=10,labels=labels.cpu())
    from gan_mnist import LeNet5
    state=torch.load(MODELS/"lenet5.pt",map_location="cpu",weights_only=True)
    classifier=LeNet5().to(DEVICE); classifier.load_state_dict(state["weights"]); classifier.eval()
    predicted=classifier(samples*2-1).argmax(1)
    print("Accord classifieur / étiquette",float((predicted==labels).float().mean()))
# %% [markdown]
# Un conditionnement insuffisant peut être ignoré par le réseau. L'accord avec un classifieur fournit un indicateur quantitatif de fidélité à la classe, complémentaire à l'inspection visuelle.
# ## D — PixelCNN
# Le masque A interdit le pixel courant et les pixels futurs. Le masque B conserve le centre, qui ne contient déjà que de l'information passée. La génération raster est donc causale.
# %%
class MaskedConv2d(nn.Conv2d):
    def __init__(self,mask_type,*args,**kwargs):
        super().__init__(*args,**kwargs)
        mask=torch.ones_like(self.weight)
        h,w=mask.shape[-2:]; mask[:,:,h//2+1:]=0
        mask[:,:,h//2,w//2+(mask_type=="B"):]=0
        self.register_buffer("mask",mask)
    def forward(self,x):
        return F.conv2d(x,self.weight*self.mask,self.bias,self.stride,self.padding,self.dilation,self.groups)
pixel=nn.Sequential(MaskedConv2d("A",1,16,7,padding=3),nn.ReLU(),
    MaskedConv2d("B",16,16,3,padding=1),nn.ReLU(),
    MaskedConv2d("B",16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,256,1)).to(DEVICE)
fig,axs=plt.subplots(1,2,figsize=(5,2.5))
for ax,layer,name in zip(axs,[pixel[0],pixel[2]],["A","B"]): ax.imshow(layer.mask[0,0].cpu()); ax.set_title(name)
plt.show()
h=train(pixel,x,None,lambda m,a,b:F.cross_entropy(m(a),(a[:,0]*255).round().long()),steps=250,batch=24)
curve(h,"NLL PixelCNN")
with torch.no_grad():
    batch=xt[:8].to(DEVICE)
    predictions=pixel(batch).argmax(1)/255
    grid(torch.cat([batch[:,0],predictions]),"Réel / prédiction avec contexte réel")
    s=torch.zeros(8,1,28,28,device=DEVICE)
    for i in range(28):
        for j in range(28):
            logits=pixel(s)[:,:,i,j]
            s[:,0,i,j]=torch.multinomial(logits.softmax(1),1).flatten()/255
    grid(s,"Génération séquentielle PixelCNN")
# %% [markdown]
# La vraisemblance des pixels est explicitement calculable. La contrepartie est le coût de 784 étapes séquentielles pour une image 28×28. Le VAE décode une image en une seule passe et offre un espace latent manipulable. Les modèles ici restent limités par leur faible budget d'entraînement.

# %% [markdown]
# **Résultat mesuré du CVAE.** Sur 30 générations, LeNet-5 reconnaît la classe demandée dans 36,7 % des cas. La condition influence certains chiffres, mais le modèle a encore besoin d’apprentissage et d’une régularisation latente plus forte pour éviter que le code z absorbe toute l’information de classe.
