"""U-Net 2D/3D temporel et échantillonneurs DDPM/DDIM."""
from common import *
import math
import copy


class TimeEmbedding(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.register_buffer("freq", torch.exp(-math.log(10000)*torch.arange(d//2)/(d//2)))
        self.proj=nn.Sequential(nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,d))
    def forward(self,t):
        a=t.float()[:,None]*self.freq[None]
        return self.proj(torch.cat([a.sin(),a.cos()],1))


class Block(nn.Module):
    def __init__(self,a,b,ndim=2):
        super().__init__()
        Conv=nn.Conv2d if ndim==2 else nn.Conv3d
        self.conv=Conv(a,b,3,padding=1)
        self.time=nn.Linear(32,b)
        self.net=nn.Sequential(nn.GroupNorm(4,b),nn.SiLU(),Conv(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
    def forward(self,x,t):
        h=self.conv(x)
        return self.net(h+self.time(t).reshape(len(x),-1,*([1]*(x.ndim-2))))


class CrossAttention(nn.Module):
    def __init__(self,channels,context_dim):
        super().__init__()
        self.norm=nn.GroupNorm(4,channels)
        self.attn=nn.MultiheadAttention(channels,4,kdim=context_dim,vdim=context_dim,batch_first=True)
    def forward(self,h,context):
        q=self.norm(h).flatten(2).transpose(1,2)
        a,_=self.attn(q,context,context,need_weights=False)
        return h+a.transpose(1,2).reshape_as(h)


class UNet(nn.Module):
    def __init__(self,channels=1,width=16,ndim=2,context_dim=None):
        super().__init__()
        self.time=TimeEmbedding()
        self.a=Block(channels,width,ndim)
        self.b=Block(width,width*2,ndim)
        self.mid=Block(width*2,width*4,ndim)
        self.c=Block(width*6,width*2,ndim)
        self.d=Block(width*3,width,ndim)
        self.out=(nn.Conv2d if ndim==2 else nn.Conv3d)(width,channels,1)
        self.pool=nn.AvgPool2d(2) if ndim==2 else nn.AvgPool3d(2)
        self.attn_a=CrossAttention(width,context_dim) if context_dim else None
        self.attn_b=CrossAttention(width*2,context_dim) if context_dim else None
    def forward(self,x,t,context=None):
        v=self.time(t)
        a=self.a(x,v)
        if self.attn_a is not None: a=self.attn_a(a,context)
        b=self.b(self.pool(a),v)
        if self.attn_b is not None: b=self.attn_b(b,context)
        h=self.mid(self.pool(b),v)
        h=self.c(torch.cat([F.interpolate(h,size=b.shape[2:],mode="nearest"),b],1),v)
        h=self.d(torch.cat([F.interpolate(h,size=a.shape[2:],mode="nearest"),a],1),v)
        return self.out(h)


def schedule(T,device=DEVICE):
    beta=torch.linspace(.0001,.02,T,device=device)
    alpha=1-beta
    return beta,alpha,alpha.cumprod(0)


def extract(a,t,x):
    return a[t].reshape(len(x),*([1]*(x.ndim-1)))


def q_sample(x,t,ab,noise=None):
    if noise is None: noise=torch.randn_like(x)
    a=extract(ab,t,x)
    return a.sqrt()*x+(1-a).sqrt()*noise


def diffusion_loss(model,x,ab,context=None):
    t=torch.randint(len(ab),(len(x),),device=x.device); eps=torch.randn_like(x)
    noisy=q_sample(x,t,ab,eps)
    prediction=model(noisy,t) if context is None else model(noisy,t,context)
    return F.mse_loss(prediction,eps)


@torch.no_grad()
def ddpm(model,x,beta,alpha,ab):
    for t in reversed(range(len(ab))):
        tt=torch.full((len(x),),t,device=x.device)
        mean=(x-beta[t]/(1-ab[t]).sqrt()*model(x,tt))/alpha[t].sqrt()
        variance=beta[t]*(1-ab[t-1])/(1-ab[t]) if t>0 else 0
        x=mean+variance.sqrt()*torch.randn_like(x) if t>0 else mean
    return x.clamp(-1,1)


def ddim_transition(x,eps,a,b,eta=0):
    clean=(x-(1-a).sqrt()*eps)/a.sqrt()
    sigma=eta*((1-b)/(1-a)*(1-a/b)).clamp(min=0).sqrt()
    direction=(1-b-sigma.square()).clamp(min=0).sqrt()*eps
    return b.sqrt()*clean+direction+sigma*torch.randn_like(x)


@torch.no_grad()
def ddim(model,x,ab,steps=50,eta=0,predict=None):
    times=torch.linspace(len(ab)-1,0,steps).long().tolist()
    for t,s in zip(times,times[1:]+[-1]):
        tt=torch.full((len(x),),t,device=x.device)
        eps=model(x,tt) if predict is None else predict(x,tt)
        x=ddim_transition(x,eps,ab[t],ab[s] if s>=0 else torch.ones_like(ab[t]),eta)
    return x


@torch.no_grad()
def invert(model,x,ab,steps):
    times=torch.linspace(0,len(ab)-1,steps).long().tolist()
    prev=torch.ones_like(ab[0])
    for t in times:
        tt=torch.full((len(x),),t,device=x.device)
        eps=model(x,tt)
        clean=(x-(1-prev).sqrt()*eps)/prev.sqrt()
        x=ab[t].sqrt()*clean+(1-ab[t]).sqrt()*eps
        prev=ab[t]
    return x


def ema_update(ema,model,decay=.99):
    with torch.no_grad():
        for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,1-decay)


def sigma(t):
    return .01*(50/.01)**t


def score_loss(model,x):
    t=torch.rand(len(x),device=x.device)*.999+.001
    std=sigma(t).reshape(len(x),*([1]*(x.ndim-1)))
    eps=torch.randn_like(x)
    return F.mse_loss(model(x+std*eps,t*999),-eps)


@torch.no_grad()
def score_sample(model,x,method="sde",steps=30):
    times=torch.linspace(1,.001,steps+1,device=x.device)
    for t,s in zip(times,times[1:]):
        std=sigma(t); delta=std.square()-sigma(s).square()
        score=model(x,torch.full((len(x),),float(t*999),device=x.device))/std
        if method=="ode":
            x=x+.5*delta*score
        else:
            x=x+delta*score+delta.sqrt()*torch.randn_like(x)
        if method=="pc":
            score=model(x,torch.full((len(x),),float(s*999),device=x.device))/sigma(s)
            noise=torch.randn_like(x)
            eps=2*(.16*noise.flatten(1).norm(dim=1).mean()/score.flatten(1).norm(dim=1).mean().clamp_min(1e-8))**2
            x=x+eps*score+(2*eps).sqrt()*noise
    return x
