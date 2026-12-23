# %% [markdown]
# # TP 1 — Introduction aux modèles génératifs
# Estimation de paramètres, génération gaussienne d'images et factorisation autorégressive. Les expériences utilisent une graine fixe.
# %%
from common import *
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from scipy.stats import multivariate_normal, norm
from sklearn.mixture import GaussianMixture
from matplotlib.patches import Ellipse
from collections import Counter, defaultdict
import re
seed()
torch.set_num_threads(1)
rng = np.random.default_rng(42)
# %% [markdown]
# ## 1.1 Bernoulli
# La NLL moyenne est $-\overline{x\log p+(1-x)\log(1-p)}$. Le maximum de vraisemblance est la moyenne empirique. La sigmoïde assure la contrainte $0<p<1$.
# %%
x = rng.binomial(1, .7, 1000)
history = []
for sigmoid in (False, True):
    phi = torch.tensor(0. if sigmoid else .5, requires_grad=True)
    opt = torch.optim.SGD([phi], lr=.1)
    records = []
    for _ in range(250):
        opt.zero_grad()
        p = phi.sigmoid() if sigmoid else phi
        loss = -(torch.tensor(x)*p.log()+(1-torch.tensor(x))*torch.log1p(-p)).mean()
        loss.backward()
        opt.step()
        if not sigmoid:
            with torch.no_grad(): phi.clamp_(1e-6, 1-1e-6)
        records.append([p.detach().item(),loss.item()])
    history.append(records)
    print("Sigmoïde" if sigmoid else "Clamp", records[-1], "MLE", x.mean(), "vrai", .7)
fig, ax = plt.subplots(1,2,figsize=(8,3))
for h, label in zip(history,["Clamp","Sigmoïde"]):
    ax[0].plot(np.asarray(h)[:,0],label=label); ax[1].plot(np.asarray(h)[:,1],label=label)
ax[0].axhline(x.mean(),ls="--",color="black"); ax[0].set_title("p"); ax[1].set_title("NLL")
for a in ax: a.legend()
plt.show()
# %% [markdown]
# ## 1.2 Gaussienne univariée et multivariée
# On optimise une échelle positive par softplus, puis une matrice de Cholesky de diagonale positive. La NLL multivariée utilise une résolution triangulaire, évitant le calcul explicite de l'inverse.
# %%
x = torch.tensor(rng.normal(2,1.5,2000),dtype=torch.float32)
mu = torch.tensor(0.,requires_grad=True); rho = torch.tensor(0.,requires_grad=True)
opt = torch.optim.Adam([mu,rho],lr=.05); hist=[]
for _ in range(400):
    opt.zero_grad(); sigma=F.softplus(rho)+1e-6
    loss=(sigma.log()+.5*np.log(2*np.pi)+.5*((x-mu)/sigma).square()).mean()
    loss.backward(); opt.step(); hist.append([mu.item(),sigma.item(),loss.item()])
curve(hist,"Convergence gaussienne",["μ","σ","NLL"])
q=np.linspace(-4,8,150); plt.hist(x.numpy(),bins=35,density=True,alpha=.4)
plt.plot(q,norm.pdf(q,2,1.5),label="Vraie"); plt.plot(q,norm.pdf(q,mu.item(),sigma.item()),label="Estimée"); plt.legend(); plt.show()
print("Estimés",hist[-1][:2],"vrais",[2,1.5])
mu_true=np.array([1.,-2.,3.]); cov_true=np.array([[2,.8,.4],[.8,1.5,.2],[.4,.2,1]])
x=torch.tensor(rng.multivariate_normal(mu_true,cov_true,2000),dtype=torch.float32)
mu=torch.zeros(3,requires_grad=True); raw=torch.eye(3,requires_grad=True)
opt=torch.optim.Adam([mu,raw],lr=.04); hist=[]
for _ in range(500):
    opt.zero_grad()
    L=torch.tril(raw,-1)+torch.diag(F.softplus(raw.diag())+1e-6)
    whiten=torch.linalg.solve_triangular(L,(x-mu).T,upper=False)
    loss=.5*3*np.log(2*np.pi)+L.diag().log().sum()+.5*whiten.square().sum(0).mean()
    loss.backward(); opt.step()
    hist.append([*mu.detach().tolist(),*(L@L.T).diag().detach().tolist(),loss.item()])
curve(hist,"Multivariée",["μ1","μ2","μ3","Var1","Var2","Var3","NLL"])
estimated=(L@L.T).detach().numpy()
def correlation(c): return c/np.sqrt(np.outer(c.diagonal(),c.diagonal()))
fig,axs=plt.subplots(1,2,figsize=(7,3))
for a,c,t in zip(axs,[cov_true,estimated],["Vraie","Estimée"]):
    im=a.imshow(correlation(c),vmin=-1,vmax=1,cmap="coolwarm"); a.set_title(t)
fig.colorbar(im,ax=axs); plt.show()
print("Moyenne estimée",mu.detach().numpy(),"covariance estimée",estimated)
# %% [markdown]
# ## 1.3 Mélange gaussien — EM
# Les responsabilités de l'étape E normalisent les densités pondérées. L'étape M recalcule poids, centres et covariances. L'alignement par coût des centres (algorithme hongrois) résout l'ambiguïté de permutation des étiquettes.
# %%
means=np.array([[-4,0,1],[0,4,-1],[4,-2,2]])
weights=np.array([.25,.35,.4]); covs=np.stack([np.eye(3),np.diag([1,2,.5]),np.eye(3)*.6])
z=rng.choice(3,6000,p=weights); X=np.array([rng.multivariate_normal(means[k],covs[k]) for k in z])
m=X[rng.choice(len(X),3,replace=False)].copy(); c=np.stack([np.eye(3)*4]*3); w=np.ones(3)/3
ll=[]
for iteration in range(150):
    logp=np.stack([np.log(w[k])+multivariate_normal.logpdf(X,m[k],c[k]) for k in range(3)],axis=1)
    logden=logsumexp(logp,axis=1); ll.append(logden.mean())
    r=np.exp(logp-logden[:,None]); nk=r.sum(0); w=nk/len(X); m=r.T@X/nk[:,None]
    c=np.stack([((X-m[k])*r[:,k,None]).T@(X-m[k])/nk[k]+np.eye(3)*1e-5 for k in range(3)])
    if len(ll)>1 and abs(ll[-1]-ll[-2])<1e-6: break
_,perm=linear_sum_assignment(((means[:,None]-m[None])**2).sum(-1))
print("Poids vrais/estimés",weights,w[perm]); print("Centres",m[perm]); print("Covariances",c[perm])
curve(ll,"Log-vraisemblance EM")
# %% [markdown]
# ## 1.4 GMM 2D
# La génération globale tire d'abord une composante selon ses poids. La génération conditionnée explore uniquement la gaussienne sélectionnée.
# %%
x1=rng.uniform(0,10,300); X=np.c_[x1,np.sin(x1)+rng.normal(0,.1,300)]
gmm=GaussianMixture(6,random_state=42).fit(X); samples,_=gmm.sample(200)
conditional=rng.multivariate_normal(gmm.means_[0],gmm.covariances_[0],100)
fig,axs=plt.subplots(1,3,figsize=(11,3))
axs[0].scatter(*X.T,s=8)
for mu,cov in zip(gmm.means_,gmm.covariances_):
    values,vectors=np.linalg.eigh(cov); angle=np.degrees(np.arctan2(*vectors[:,1][::-1]))
    axs[0].add_patch(Ellipse(mu,4*np.sqrt(values[1]),4*np.sqrt(values[0]),angle=angle,fill=False,color="orange"))
axs[1].scatter(*samples.T,s=8); axs[2].scatter(*conditional.T,s=8)
for a,t in zip(axs,["Réel et ellipses","Mélange global","Composante 0"]): a.set_title(t)
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 2. Modèle gaussien latent sur images
# $G(z)=\hat\mu+Az$, avec $A=E_r\Lambda_r^{1/2}$. Les grandes valeurs propres décrivent les variations dominantes des pixels. Un générateur affine ne peut pas modéliser une variété non linéaire ni plusieurs modes distincts.
# %%
(train_x,train_y),_=mnist(); X=train_x[:4000].flatten(1).numpy()
mean=X.mean(0); C=(X-mean).T@(X-mean)/len(X)
eig,vec=np.linalg.eigh(C); eig=eig[::-1].clip(0); vec=vec[:,::-1]
grid(torch.from_numpy(mean.reshape(1,28,28)),"Image moyenne",cols=1)
e=torch.from_numpy(vec[:,:8].T.copy()).reshape(-1,28,28)
grid(e,"Directions principales",vmin=-.15,vmax=.15)
for r in (10,25,50):
    A=vec[:,:r]*np.sqrt(eig[:r])
    samples=mean+rng.standard_normal((8,r))@A.T
    grid(torch.from_numpy(samples.clip(0,1).reshape(-1,28,28)),f"r = {r}")
for k in (0,1,4):
    images=mean+np.linspace(-3,3,7)[:,None]*vec[:,k]*np.sqrt(eig[k])
    grid(torch.from_numpy(images.clip(0,1).reshape(-1,28,28)),f"Direction {k+1}",cols=7)
# %% [markdown]
# ## 3. Modèles autorégressifs
# $p(x_1,x_2,x_3,x_4)=p(x_1)p(x_2|x_1)p(x_3|x_1,x_2)p(x_4|x_1,x_2,x_3)$. Le bigramme suppose une dépendance au dernier token. Un dictionnaire stocke seulement les transitions observées.
# %%
corpus="Une image représente une scène . Une scène contient une image . Une image générative montre une forme . Une forme contient une couleur . Une couleur représente une scène ."
words=re.findall(r"\w+|\.",corpus)
vocab={w:i for i,w in enumerate(sorted(set(words)))}
def make_pairs(corpus): return zip(corpus[:-1],corpus[1:])
def build_transition_matrix(corpus):
    d=defaultdict(Counter)
    for a,b in make_pairs(corpus): d[a][b]+=1
    return d
def sample_next_word(word,d):
    c=d[word]; return rng.choice(list(c),p=np.array(list(c.values()))/sum(c.values()))
d=build_transition_matrix(words)
print("Vocabulaire",len(vocab)); print("10 bigrammes",Counter(make_pairs(words)).most_common(10))
phrase=["Une"]
for _ in range(35):
    if phrase[-1]=="." or not d[phrase[-1]]: break
    phrase.append(sample_next_word(phrase[-1],d))
print(" ".join(phrase))
sequences=[list(s)+["<eos>"] for s in ("ABC","ABD","ACD","BCD")]
V=list("ABCD")+["<eos>"]
def fit_ngram(order):
    counts=defaultdict(Counter)
    for seq in sequences:
        padded=["<bos>"]*order+seq
        for i in range(order,len(padded)): counts[tuple(padded[i-order:i])][padded[i]]+=1
    return counts
def proba(c,alpha):
    p=np.array([c[v]+alpha for v in V],float)
    return p/p.sum() if p.sum() else np.ones(len(V))/len(V)
for order,alpha in [(1,0),(1,.5),(2,.5)]:
    counts=fit_ngram(order); losses=[]
    for seq in sequences:
        padded=["<bos>"]*order+seq
        for i in range(order,len(padded)):
            p=proba(counts[tuple(padded[i-order:i])],alpha)
            losses.append(-np.log(p[V.index(padded[i])]))
    generated=[]
    for _ in range(20):
        s=["<bos>"]*order
        for _ in range(15):
            s.append(rng.choice(V,p=proba(counts[tuple(s[-order:])],alpha)))
            if s[-1]=="<eos>": break
        generated.append(" ".join(s[order:]))
    print("ordre",order,"lissage",alpha,"NLL",np.mean(losses),"contextes",len(counts),"\n",generated)
# %% [markdown]
# Le lissage réduit les transitions impossibles mais peut produire des suites inédites mal formées. Un ordre 2 conserve un historique plus précis, au prix d'un nombre de contextes potentiels quadratique. Sur un corpus minuscule, la sparsité et le surapprentissage augmentent. Les modèles gaussiens donnent des échantillons rapides mais souvent flous. EM optimise la vraisemblance et peut dépendre de l'initialisation.

# %% [markdown]
# **Résultats mesurés.** Bernoulli : les deux optimisations approchent la moyenne 0,696. La gaussienne estimée (μ=1,960, σ=1,519) est proche de la vérité. Le mélange EM présente ici un optimum local : deux centres se concentrent près de (4,−2,2) et un seul représente les deux autres modes. L’alignement seul ne corrige pas cet échec ; plusieurs réinitialisations et la sélection de la meilleure log-vraisemblance amélioreraient le résultat.
