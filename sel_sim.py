"""Arousal as displacement of beta from its sensitivity-selected value.
Follows the Selection Algorithm and Decoding Algorithm of Verma & Sengupta (2023)."""
import numpy as np, matplotlib.pyplot as plt

M=70; ALPHA=2.2; I0=0.33; T_STIM=5.0; T_TOT=250.0; DT=0.25; SIG=0.03
INVENTORY=[0.01,0.04,0.15]          # the three published inhibition strengths
def F(x):
    xp=np.clip(x,0.,None); return xp/(1.+xp)

def MA(beta,g,n,P=24,seed=0,noise=0.0):
    rng=np.random.default_rng(seed)
    x=np.zeros((P,M)); stim=np.zeros((P,M))
    for p in range(P): stim[p,rng.choice(M,size=int(n),replace=False)]=1.
    ns=int(T_TOT/DT); ss=int(T_STIM/DT); sq=np.sqrt(DT)
    for t in range(ns):
        Fx=F(x); S=Fx.sum(axis=1,keepdims=True)
        I=I0*stim if t<ss else 0.
        x=x+DT*(-x+g*(ALPHA*Fx-beta*(S-Fx))+I)
        if noise>0: x=x+noise*sq*rng.standard_normal(x.shape)
        np.clip(x,-5.,50.,out=x)
    return (np.clip(x,0.,None).sum(axis=1)/M)

NS=np.arange(1,51)
curves={}
for b in INVENTORY:
    curves[b]=np.array([MA(b,1.0,int(n),P=48,seed=11,noise=SIG).mean() for n in NS])
    print(f"beta={b}: MA(1)={curves[b][0]:.4f} MA(10)={curves[b][9]:.4f} MA(30)={curves[b][29]:.4f}",flush=True)

def mono_span(v):
    # longest run of increase, as in Verma & Sengupta: monotone region need not start at 1
    best=(0,1); i=0
    while i<len(v)-1:
        j=i
        while j<len(v)-1 and v[j+1]>v[j]: j+=1
        if j-i>best[1]-best[0]: best=(i,j)
        i=max(j+1,i+1)
    return best[0]+1,best[1]+1

fits={}
print("\nmonotone spans and linear fits (Verma & Sengupta decoding):")
for b in INVENTORY:
    lo,hi=mono_span(curves[b])
    ns=NS[lo-1:hi]; ma=curves[b][lo-1:hi]
    sl,ic=np.polyfit(ma,ns,1)          # inverse fit: n = sl*MA + ic
    fits[b]=(sl,ic,ns[0],ns[-1])
    print(f"  beta={b:.2f}: monotone n={ns[0]:2d}..{ns[-1]:2d}   n_hat = {sl:.2f}*MA {ic:+.2f}")

def sensitivity(b,n):
    if n>=2:
        return (curves[b][min(n,49)]-curves[b][n-2])/2.0
    return curves[b][1]-curves[b][0]

def select_beta(n):
    # highest sensitivity among strengths whose monotone region covers n
    ok=[b for b in INVENTORY if fits[b][2]<=n<=fits[b][3]]
    if not ok: ok=INVENTORY
    return max(ok,key=lambda b:sensitivity(b,n))

print("\nselection algorithm choice by numerosity:")
for n in [2,4,6,10,15,20,30,40,50]:
    print(f"   n={n:2d} -> beta={select_beta(n):.2f}")

# Arousal displaces the realised beta above the selected one; decoder stays calibrated on selected beta
print("\nestimation error when arousal displaces beta (decoder calibrated on selected beta):")
deltas=[0.0,0.01,0.02,0.04]
test=np.array([2,4,6,8,10,14,18,24,30,40,50])
res={}
for d in deltas:
    errs=[]
    for n in test:
        bs=select_beta(int(n)); sl,ic,_,_=fits[bs]
        m=MA(bs+d,1.0,int(n),P=48,seed=int(n)*7,noise=SIG)
        est=sl*m+ic
        errs.append(est.mean()-n)
    res[d]=np.array(errs)
    print(f"  delta_beta={d:.2f}: "+" ".join(f"n{n}:{e:+.1f}" for n,e in zip(test,res[d])))

fig,(a1,a2)=plt.subplots(1,2,figsize=(12.2,4.6))
for b,c in zip(INVENTORY,["#d62728","#2ca02c","#1f77b4"]):
    lo,hi=mono_span(curves[b])
    a1.plot(NS,curves[b],"-",color=c,lw=1.2,alpha=.45)
    a1.plot(NS[lo-1:hi],curves[b][lo-1:hi],"o-",color=c,ms=3,lw=2,
            label=rf"$\beta$={b:.2f} (monotone {lo}--{hi})")
a1.set_xlabel("numerosity $n$"); a1.set_ylabel("mean activation $A$")
a1.set_title("Each inhibition strength codes one range")
a1.legend(fontsize=8); a1.grid(alpha=.25)
for d,c in zip(deltas,["#333333","#7f7f7f","#ff7f0e","#d62728"]):
    a2.plot(test,res[d],"o-",color=c,lw=2,label=rf"$\Delta\beta$={d:.2f}")
a2.axhline(0,color="k",lw=.8)
a2.set_xlabel("numerosity $n$"); a2.set_ylabel("signed error (items)")
a2.set_title("Arousal displaces $\\beta$ from its selected value")
a2.legend(fontsize=8,title="arousal"); a2.grid(alpha=.25)
fig.tight_layout(); fig.savefig("fig7_selection.png",dpi=160)
print("\nsaved fig7_selection.png")
