import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,OR,GREY,L3="#141517","#ff4f00","#6b7079","#cfd2d7"
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"text.parse_math":False})

# A: rise over run + four kinds of slope
fig=plt.figure(figsize=(14,6.2))
ax=fig.add_axes([0.04,0.1,0.38,0.78])
x=np.linspace(0,4,50); ax.plot(x,2*x,color=INK,lw=2.5)
ax.plot([1,2],[2,2],color=OR,lw=3); ax.plot([2,2],[2,4],color=OR,lw=3)
ax.text(1.5,1.55,"run = 1 step right",ha="center",color=OR,weight="bold")
ax.text(2.1,3,"rise = 2 up",color=OR,weight="bold",va="center")
ax.plot([1,2],[2,4],"o",color=OR,ms=8)
ax.text(0.1,7.3,"y = 2x\nslope = rise ÷ run = 2 ÷ 1 = 2",fontsize=13,weight="bold",va="top")
ax.text(0.1,5.7,"every 1 step right, y goes up 2",fontsize=11,color=GREY)
ax.set_xlim(0,4); ax.set_ylim(0,8); ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Slope = how much y changes when x moves 1 step",loc="left",weight="bold")
kinds=[("steep uphill\nslope = +3",3,OR),("gentle uphill\nslope = +0.5",0.5,INK),("flat\nslope = 0",0,GREY),("downhill\nslope = −2",-2,INK)]
for i,(t,m,c) in enumerate(kinds):
    a=fig.add_axes([0.5+(i%2)*0.25,0.55-(i//2)*0.45,0.2,0.33])
    xx=np.linspace(-1,1,10); a.plot(xx,m*xx,color=c,lw=3)
    a.set_xlim(-1,1); a.set_ylim(-3,3); a.set_xticks([]); a.set_yticks([])
    a.axhline(0,color=L3,lw=1); a.set_title(t,fontsize=12,weight="bold")
save=lambda n: (fig.savefig(n,dpi=150,bbox_inches="tight",facecolor="white"),plt.close(fig))
save("s1_slope_basics.png")

# B: curve whose slope changes + zoom idea
fig,(a,b)=plt.subplots(1,2,figsize=(14,5.6))
x=np.linspace(-0.5,4,200); a.plot(x,x**2,color=INK,lw=2.5)
for x0,c in [(1,GREY),(3,OR)]:
    t=np.linspace(x0-0.9,x0+0.9,10); a.plot(t,x0**2+2*x0*(t-x0),color=c,lw=2,ls="--")
    a.plot(x0,x0**2,"o",color=c,ms=9)
    a.text(x0+0.12,x0**2-1.2,f"at x = {x0}\nslope = {2*x0}",color=c,weight="bold")
a.text(0,15,"y = x²  (a curve)\nits slope is different at every point",fontsize=12,weight="bold",va="top")
a.set_xlabel("x"); a.set_ylabel("y"); a.set_ylim(-1,16)
a.set_title("On a curve, slope = steepness at ONE point",loc="left",weight="bold")
b.axis("off"); b.set_xlim(0,10); b.set_ylim(0,10)
b.set_title("How to measure it: take a tiny step",loc="left",weight="bold")
lines=["At x = 3:   y = 3² = 9","Tiny step: x = 3.001  →  y = 9.006001","","rise = 9.006001 − 9 = 0.006001","run  = 0.001","","slope ≈ 0.006001 ÷ 0.001 ≈ 6"]
for i,l in enumerate(lines):
    b.text(0.3,8.8-i*0.95,l,fontsize=13,family="DejaVu Sans Mono",color=OR if l.startswith("slope") else INK,weight="bold" if l.startswith("slope") else "normal")
b.text(0.3,1.6,"Zoom in far enough and any smooth curve looks\nlike a straight line. Its slope there is the\n'gradient' (or 'derivative').",fontsize=12,color=GREY)
fig.tight_layout(); save("s2_slope_on_curve.png")

# C: activation slopes
sig=lambda z:1/(1+np.exp(-z))
fig,(a,b)=plt.subplots(1,2,figsize=(14,5.4))
z=np.linspace(-6,6,300)
a.plot(z,np.maximum(0,z),color=INK,lw=2.5)
for z0 in [-3,2,4.5]:
    m=1 if z0>0 else 0; t=np.linspace(z0-1,z0+1,5); a.plot(t,max(0,z0)+m*(t-z0),color=OR,lw=3)
    a.plot(z0,max(0,z0),"o",color=OR,ms=8); a.text(z0,max(0,z0)+0.6,f"slope {m}",ha="center",color=OR,weight="bold")
a.set_title("ReLU = max(0, z)",loc="left",weight="bold"); a.set_xlabel("z (input)"); a.set_ylabel("output")
a.text(-5.8,5,"left side: flat → slope 0\nright side: 45° line → slope 1\n(output goes up exactly as\nmuch as the input)",fontsize=11,color=GREY,va="top")
b.plot(z,sig(z),color=INK,lw=2.5)
for z0 in [-5,0,2,5]:
    m=sig(z0)*(1-sig(z0)); t=np.linspace(z0-1.2,z0+1.2,5); b.plot(t,sig(z0)+m*(t-z0),color=OR,lw=3)
    b.plot(z0,sig(z0),"o",color=OR,ms=8)
    b.text(z0,sig(z0)+(0.09 if z0<=0 else -0.13),f"slope {m:.3g}",ha="center",color=OR,weight="bold")
b.set_title("Sigmoid",loc="left",weight="bold"); b.set_xlabel("z (input)"); b.set_ylim(-0.15,1.15)
b.text(-5.8,0.85,"steepest in the middle: 0.25\nends are almost flat: ≈ 0",fontsize=11,color=GREY)
fig.tight_layout(); save("s3_activation_slopes.png")
print("ok")
