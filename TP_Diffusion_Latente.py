# %% [markdown]
# # TP — Diffusion latente et texte-image
# Fashion-MNIST 32×32, VAE spatial 4×8×8, diffusion avec cross-attention et classifier-free guidance (CFG). L'expérience locale utilise un encodeur lexical avec embeddings déterministes. Pour l'expérience CLIP de l'énoncé, activer USE_CLIP ; le modèle préentraîné doit être téléchargé.
# %%
from diffusion import *
import os
seed()
(x,y),(xt,yt)=mnist(True)
x=F.interpolate(x,size=(32,32),mode="bilinear",align_corners=False)*2-1
xt=F.interpolate(xt,size=(32,32),mode="bilinear",align_corners=False)*2-1
class SpatialVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.SiLU(),nn.Conv2d(16,32,4,2,1),nn.SiLU(),nn.Conv2d(32,8,3,padding=1))
        self.decoder=nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.SiLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.SiLU(),nn.ConvTranspose2d(16,1,4,2,1),nn.Tanh())
    def encode(self,x): return self.encoder(x).chunk(2,dim=1)
    def decode(self,z): return self.decoder(z)
    def forward(self,x):
        mu,lv=self.encode(x)
        return self.decode(mu+(.5*lv).exp()*torch.randn_like(mu)),mu,lv
vae=SpatialVAE()
def vae_objective(m,a,b):
    rec,mu,lv=m(a)
    return F.mse_loss(rec,a)+1e-6*.5*(lv.exp()+mu.square()-1-lv).mean()
h=train(vae,x,None,vae_objective,steps=650,batch=64)
curve(h,"VAE latent")
with torch.no_grad():
    batch=xt[:8].to(DEVICE)
    rec=vae.decode(vae.encode(batch)[0])
    mse=F.mse_loss(rec,batch)
    print("Latent",vae.encode(batch)[0].shape,"compression scalaire",1024/256,"PSNR (dB)",float(10*torch.log10(4/mse)))
    grid(torch.cat([batch,rec]),"Original / reconstruit",vmin=-1,vmax=1)
    latents=torch.cat([vae.encode(batch.to(DEVICE))[0].cpu() for batch in x[:16000].split(128)])
gamma=1/latents.std(); latents*=gamma
print("γ",float(gamma))
vae.requires_grad_(False).eval(); save(vae,"latent_vae")
# %% [markdown]
# ## B–C Texte et cross-attention
# CLIP produit [B,77,512]. Pour obtenir une expérience reproductible sans poids externes, l'encodage lexical local attribue à chaque token un vecteur fixe de 64 dimensions. Les classes sont désignées par des descriptions variées. Les requêtes visuelles sont de forme [B,HW,C], K et V proviennent des tokens textuels ; par tête la carte d'attention est [B,HW,L].
# %%
classes=["t-shirt","trouser","pullover","dress","coat","sandal","shirt","sneaker","bag","ankle boot"]
templates=["a photo of a {}","a grayscale image of a {}","a fashion item: {}"]
prompts=[template.format(name) for name in classes for template in templates]
USE_CLIP=os.getenv("TP_USE_CLIP","0")=="1"
if USE_CLIP:
    from transformers import CLIPTokenizer,CLIPTextModel
    tokenizer=CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    encoder=CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval().requires_grad_(False)
    @torch.no_grad()
    def encode_text(p):
        tok=tokenizer(p,padding="max_length",max_length=77,truncation=True,return_tensors="pt").to(DEVICE)
        return encoder(**tok).last_hidden_state
    dim=512
else:
    import hashlib
    def encode_text(p):
        all_tokens=[]
        for prompt in p:
            vectors=[]
            for token in prompt.lower().split()[:12]:
                g=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(token.encode()).digest()[:4],"little"))
                vectors.append(torch.randn(64,generator=g))
            vectors.extend([torch.zeros(64)]*(12-len(vectors)))
            all_tokens.append(torch.stack(vectors))
        return torch.stack(all_tokens).to(DEVICE)
    dim=64
context=encode_text(prompts+[""]).cpu()
print("Encodeur", "CLIP" if USE_CLIP else "lexical", "cache",context.shape)
model=UNet(channels=4,width=16,context_dim=dim)
# %% [markdown]
# ## D–E Entraînement latent et CFG
# 10 % des conditions sont remplacées par la condition vide. Le guidage combine les deux estimations du bruit : $\epsilon_{null}+s(\epsilon_{texte}-\epsilon_{null})$.
# %%
beta,alpha,ab=schedule(300)
def loss(m,a,b):
    idx=b.cpu()*3+torch.randint(3,(len(b),))
    idx[torch.rand(len(b))<.1]=len(prompts)
    return diffusion_loss(m,a,ab,context[idx].to(DEVICE))
h=train(model,latents,y[:len(latents)],loss,steps=900,batch=48)
curve(h,"Diffusion latente")
save(model,"latent_unet")
@torch.no_grad()
def generate(prompts,s,noise):
    c=encode_text(prompts); null=encode_text([""]*len(prompts))
    def predict(z,t):
        e0=model(z,t,null); e1=model(z,t,c)
        return e0+s*(e1-e0)
    z=ddim(model,noise,ab,50,predict=predict)
    return vae.decode(z/gamma).clamp(-1,1)
clf=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*8*8,10))
h=train(clf,x,y,lambda m,a,b:F.cross_entropy(m(a),b),steps=500)
with torch.no_grad(): print("Exactitude classifieur Fashion-MNIST",float((clf(xt[:800].to(DEVICE)).argmax(1).cpu()==yt[:800]).float().mean()))
labels=torch.arange(10).repeat(2); p=[templates[0].format(classes[i]) for i in labels]
noise=torch.randn(len(p),4,8,8,device=DEVICE)
for s in (0,1,3,7):
    images=generate(p,s,noise)
    with torch.no_grad(): acc=(clf(images).argmax(1).cpu()==labels).float().mean()
    print("CFG",s,"accord",float(acc))
    grid(images,f"CFG={s}",cols=10,labels=[classes[i] for i in labels],vmin=-1,vmax=1)
# %% [markdown]
# ## F — Stable Diffusion préentraîné
# Cette expérience nécessite plusieurs Go de poids et un environnement GPU. Elle est désactivée pour l'exécution locale ; activer TP_RUN_STABLE_DIFFUSION=1 après avoir installé les dépendances facultatives. Les mesures ci-dessus concernent le mini-modèle uniquement.
# %%
if os.getenv("TP_RUN_STABLE_DIFFUSION","0")=="1":
    from diffusers import StableDiffusionPipeline,DDIMScheduler
    pipe=StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5").to(DEVICE)
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    prompt="a watercolor painting of a Moroccan medina"
    print("Dimensions latentes",pipe.unet.config.in_channels,pipe.unet.config.sample_size)
    print("Dimensions texte",pipe.text_encoder.config.hidden_size,pipe.tokenizer.model_max_length)
    experiments=[(prompt,42,30,7.5,""),(prompt,43,30,7.5,""),(prompt,42,15,7.5,""),(prompt,42,30,3,""),(prompt,42,30,7.5,"photograph"),("une peinture à l'aquarelle d'une médina marocaine",42,30,7.5,""),("لوحة بالألوان المائية لمدينة مغربية عتيقة",42,30,7.5,"")]
    for text,sd,steps,guidance,negative in experiments:
        im=pipe(text,negative_prompt=negative,num_inference_steps=steps,guidance_scale=guidance,generator=torch.Generator("cpu").manual_seed(sd)).images[0]
        plt.imshow(im); plt.title(f"{text} | #{sd}, {steps}, CFG {guidance}",fontsize=8); plt.axis("off"); plt.show()
else:
    print("Stable Diffusion : expérience non exécutée lors du test local.")
# %% [markdown]
# ## Analyse
# 1. La compression divise ici le nombre de scalaires par 4 et réduit les résolutions du débruiteur. Les textures fines peuvent disparaître.
# 2. La normalisation stabilise le rapport signal/bruit. Le facteur 0,18215 dépend du VAE d'origine ; notre γ est estimé sur nos latents.
# 3. Pour H×W requêtes, L tokens et d dimensions par tête, Q:[B,h,HW,d], K,V:[B,h,L,d], attention:[B,h,HW,L].
# 4. CFG demande une prédiction avec contexte et une avec contexte vide. Elles peuvent être regroupées en un batch. Un s trop grand peut provoquer des artefacts et une perte de diversité.
# 5. Les différences de langue et de contexte culturel doivent être mesurées avec le modèle préentraîné. Les données d'entraînement peuvent sous-représenter certaines langues ou styles culturels ; ici l'encodeur lexical reste limité aux mots rencontrés.
# 6. En médecine, une image plausible peut inventer ou masquer des lésions ; validation clinique et exactitude anatomique sont indispensables.

# %% [markdown]
# **Résultats mesurés.** Compression 4:1, PSNR moyen sur le lot visualisé 22,73 dB. Le classifieur atteint 85,9 % sur 800 images Fashion-MNIST réelles. Sur 20 images générées avec les mêmes bruits, l’accord au prompt passe de 10 % (s=0) à 40 % (s=1), 85 % (s=3) et 90 % (s=7). Les résultats portent sur le vocabulaire local et un petit échantillon.
