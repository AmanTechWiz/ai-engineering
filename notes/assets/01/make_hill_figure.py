import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
t=np.linspace(0,40,801); relu=lambda z:np.maximum(0,z)
a=relu(t-10); b=-2*relu(t-25); hill=a+b
pts=np.arange(10,41,2.5); ypts=relu(pts-10)-2*relu(pts-25)
ptsx=np.concatenate([[0,2.5,5,7.5],pts]); ptsy=np.concatenate([[0,0,0,0],ypts])
m,c=np.polyfit(ptsx,ptsy,1)
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(2,2,figsize=(13,9))
def base(x,title):
    x.set_title(title,loc="left",weight="bold"); x.set_xlabel("room temperature (°C)"); x.set_ylabel("comfort score"); x.axhline(0,color="#ccc",lw=1); x.set_ylim(-32,32)
x=ax[0,0]; base(x,"1. No activation: only a straight line")
x.plot(ptsx,ptsy,"o",color="#141517",label="data (a hill)"); x.plot(t,m*t+c,color="#6b7079",lw=3,label="best straight line"); x.legend(frameon=False)
x=ax[0,1]; base(x,"2. Two ReLU neurons: each is ONE bend")
x.plot(t,a,color="#ff4f00",lw=3,label="A = ReLU(t − 10)   bends UP at 10")
x.plot(t,b,color="#2563eb",lw=3,label="B = −2 × ReLU(t − 25)   bends DOWN at 25"); x.legend(frameon=False,loc="upper left",fontsize=11)
x=ax[1,0]; base(x,"3. Add them: A + B = the hill")
x.plot(t,a,"--",color="#ff4f00",lw=1.5,label="A"); x.plot(t,b,"--",color="#2563eb",lw=1.5,label="B")
x.plot(t,hill,color="#141517",lw=3.5,label="A + B"); x.plot(ptsx,ptsy,"o",color="#141517"); x.legend(frameon=False,loc="upper left")
for T in (15,25,35):
    v=relu(T-10)-2*relu(T-25); x.annotate(f"{T}°C → {v:.0f}",(T,v),textcoords="offset points",xytext=(0,10),ha="center",weight="bold")
x=ax[1,1]; base(x,"4. More neurons = smoother hill")
smooth=15*np.exp(-((t-25)/8)**2); x.plot(t,smooth,color="#6b7079",lw=6,alpha=.35,label="real smooth pattern")
for n,col in [(4,"#2563eb"),(12,"#ff4f00")]:
    k=np.linspace(0,40,n+1); x.plot(k,15*np.exp(-((k-25)/8)**2),color=col,lw=2,label=f"{n} straight pieces")
x.set_ylim(-3,22); x.legend(frameon=False,loc="upper left")
fig.tight_layout(); fig.savefig("relu_hill.png",dpi=140,facecolor="white")
