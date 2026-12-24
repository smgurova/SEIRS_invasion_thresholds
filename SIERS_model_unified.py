"""Reproducible six-experiment deterministic SEIRS study (Common, 2019 A/B).
All densities normalized by K; original historical rates scaled consistently.
Run: python SMB_unified.py. Results: CSV and PNG in results/.
"""
from pathlib import Path
from dataclasses import dataclass,replace
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
base=Path(__file__).parent; out=base/'results';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelweight':'bold','figure.dpi':140,'lines.linewidth':1.7})
@dataclass
class P:
    name:str;rc:float;sig:float;gam:float;zeta:float;q:tuple;mu:tuple;beta:float;x0:tuple
profiles=[P('Common',.5,.25,.15,.02,(.5,.4,.8,.3),(.05,.04,.08,.04,.3),.8,(.57,.02,.01,0,.3))]
for _,v in pd.read_csv(base/'historical_inputs_2019.csv').iterrows():
    profiles.append(P(v.profile,v.rc,v.sigma,v.gamma,v.zeta_primary,tuple(v.K*v[f'q{j}'] for j in range(1,5)),tuple(round(v[f'm{j}']+v[f'd{j}']+(v.c if j==3 else 0),15) for j in range(1,6)),v.K*v.beta,tuple(v[k]/v.K for k in ['S0','E0','I0','R0','P0'])))
def write(rows,name):
    x=pd.DataFrame(rows);x.to_csv(out/(name+'.csv'),index=False);return x
def save(fig,name):
    fig.tight_layout(pad=.8);fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def constants(p):
    L=1-p.mu[0]/p.rc;u=p.mu[4]/p.q[0];d=p.rc/p.q[0];a=p.sig+p.mu[1];b=p.gam+p.mu[2]
    return L,u,d,a,b
def field(x,p,t,h,beta):
    s,e,i,r,P=x;q=np.array(p.q);m=p.mu;n=s+e+i+r;Q=q@x[:4];F=P*q*x[:4]/(1+h*Q)
    return np.array([p.rc*s*(1-n)-beta*s*i-m[0]*s+p.zeta*r-F[0],beta*s*i-(p.sig+m[1])*e-F[1],p.sig*e-(p.gam+m[2])*i-F[2],p.gam*i-(p.zeta+m[3])*r-F[3],t*F.sum()-m[4]*P])
def eq(p,t,h,beta,check=False):
    L,u,d,a0,b0=constants(p);q=p.q;m=p.mu;g=h*q[0];tp=u/L+m[4]*h
    s=L if t<=tp else u/(t-m[4]*h)
    P=0. if t<=tp else d*(L-s)*(1+g*s)
    k=P/(1+g*s);a=a0+q[1]*k;b=b0+q[2]*k
    bc=a*b/(p.sig*s);I=np.array([[-a,beta*s],[p.sig,-b]])
    c=q[0]*s/(1+g*s);cp=q[0]/(1+g*s)**2
    J=np.array([[p.rc*(L-2*s)-P*cp,-c],[t*P*cp,t*c-m[4]]])
    li=np.linalg.eigvals(I).real.max();le=np.linalg.eigvals(J).real.max();full=max(li,le,-(p.zeta+m[3]+q[3]*k))
    err=res=np.nan
    if check:
        x=np.array([s,0.,0.,0.,P]);res=max(abs(field(x,p,t,h,beta)))
        JJ=np.column_stack([field(x.astype(complex)+1j*1e-25*v,p,t,h,beta).imag/1e-25 for v in np.eye(5)])
        err=abs(full-np.linalg.eigvals(JJ).real.max());assert res<1e-11 and err<1e-10
    return dict(theta=t,h=h,beta=beta,s=s,p=P,theta_P=tp,beta_c=bc,R=beta/bc,lambda_I=li,alpha_E=le,alpha_full=full,eigen_error=err,residual=res)
def inverse(p,beta):
    L,u,d,a,b=constants(p);q=p.q;A=a+q[1]*d*L;D=b+q[2]*d*L;U=q[1]*d*u;W=q[2]*d*u;H=A*W+D*U+p.sig*u*beta
    return (H+np.sqrt(H*H-4*A*D*U*W))/(2*A*D)
def bpred(p):return eq(p,0,0,p.beta)['beta_c']
def bmax(p):return eq(p,1,0,p.beta)['beta_c']
def cases(p):
    return [('native',p.beta),('2beta_P',2*bpred(p))] + ([('A_beta4',4.)] if p.name=='A' else [])
# Full input table, using the original baseline starts for nonlinear trajectories.
write([dict(profile=p.name,rc=p.rc,sigma=p.sig,gamma=p.gam,zeta=p.zeta,beta=p.beta,**{f'q{j+1}':v for j,v in enumerate(p.q)},**{f'mu{j+1}':v for j,v in enumerate(p.mu)},**{f'{k}0':v for k,v in zip('seirp',p.x0)}) for p in profiles],'inputs_normalized')
# Experiment 1, baseline equilibrium and spectra, same theta=1 and h=0/.25
rows=[];summary=[];fig,ax=plt.subplots(2,3,figsize=(10,5.1),sharex=True)
for j,p in enumerate(profiles):
    for h in [0,.25]:
        vals=[eq(p,t,h,p.beta,True) for t in np.linspace(0,1,501)]
        rows.extend(dict(profile=p.name,**v) for v in vals);summary.append(dict(profile=p.name,**vals[-1]))
        ax[0,j].plot([v['theta'] for v in vals],[v['R'] for v in vals],label=f'h={h:g}');ax[1,j].plot([v['theta'] for v in vals],[v['lambda_I'] for v in vals])
    ax[0,j].set(title=p.name,yscale='log',ylabel='Reproduction number');ax[0,j].axhline(1,color='k',ls=':');ax[1,j].axhline(0,color='k',ls=':');ax[1,j].set(xlabel='Conversion',ylabel='Infection eigenvalue')
ax[0,0].legend(fontsize=8);save(fig,'F1_baseline');E1=write(rows,'E1_grid');S1=write(summary,'E1_summary')
# Experiment 2: inverse on attainable grid; original and equal relative pressure included.
rows=[];summary=[];fig,ax=plt.subplots(1,3,figsize=(10,3.2))
for j,p in enumerate(profiles):
    L,u,*_=constants(p);lo,hi=bpred(p),bmax(p);tp=u/L
    vals=[]
    for beta in np.linspace(lo,hi,103):
        an=inverse(p,beta)
        root=tp if abs(beta-lo)<1e-12 else 1. if abs(beta-hi)<1e-12 else brentq(lambda t:eq(p,t,0,beta)['beta_c']-beta,tp,1,xtol=1e-14)
        vals.append(dict(profile=p.name,beta=beta,rho=beta/lo,analytic=an,numeric=root,error=abs(an-root)))
    rows.extend(vals);ax[j].plot([v['rho'] for v in vals],[v['analytic'] for v in vals],label='analytic');ax[j].plot([v['rho'] for v in vals[::10]],[v['numeric'] for v in vals[::10]],'o',ms=3,mfc='white',label='root')
    for case,beta in cases(p):
        z=inverse(p,beta);summary.append(dict(profile=p.name,case=case,beta=beta,beta_P=lo,beta_max=hi,theta_P=tp,theta_formal=z,width=max(0,1-z),max_grid_error=max(v['error'] for v in vals),feasible=z<1))
    ax[j].set(title=p.name,xlabel='Transmission / predator-free threshold',ylabel='Conversion threshold');ax[j].axhline(1,color='k',ls=':')
ax[0].legend(fontsize=8);save(fig,'F2_inverse');E2=write(rows,'E2_grid');S2=write(summary,'E2_summary')
# Experiment 3 exact translation: compare independently computed shifted states
rows=[];summary=[];fig,ax=plt.subplots(1,3,figsize=(10,3.1))
for j,p in enumerate(profiles):
    for h in [0,.25,.5,.75,1,1.5,2,2.5,3]:
        vals=[]
        for t in np.linspace(0,1,251):
            v=eq(p,t,h,p.beta,True);ref=eq(p,t-p.mu[4]*h,0,p.beta)
            vals.append(dict(profile=p.name,**v,shift_error=abs(v['beta_c']-ref['beta_c'])))
        rows.extend(vals)
        if h in [0,.25,.5,1,2]:ax[j].plot([v['theta'] for v in vals],[v['beta_c']/bpred(p) for v in vals],label=f'h={h:g}')
        for case,beta in cases(p):
            theta=inverse(p,beta)+p.mu[4]*h;summary.append(dict(profile=p.name,case=case,beta=beta,h=h,theta_P=vals[-1]['theta_P'],theta_formal=theta,width=max(0,1-theta),max_shift_error=max(v['shift_error'] for v in vals)))
    ax[j].axhline(p.beta/bpred(p),ls=':',color='k');ax[j].set(title=p.name,xlabel='Conversion',ylabel='Critical transmission / baseline',yscale='log')
ax[0].legend(fontsize=7);save(fig,'F3_translation');E3=write(rows,'E3_grid');S3=write(summary,'E3_summary')
# Experiment 4: map native cases; additional A reduced transmission, equal relative pressure.
rows=[];summary=[];fig,ax=plt.subplots(2,3,figsize=(10,5.5),sharex=True)
colors=['#e3e3e3','#e6a14a','#3175a1','#b94465']; cmap=ListedColormap(colors); norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
for j,p in enumerate(profiles):
    L,u,*_=constants(p);hp=(1-u/L)/p.mu[4]
    for case,beta in cases(p):
        z=inverse(p,beta);hi=(1-z)/p.mu[4]; hs=np.linspace(0,hp*1.1,129);ts=np.linspace(0,1,201);Z=np.empty((len(hs),len(ts)));mismatch=0;ecostable=coexist=0
        for a,h in enumerate(hs):
            for b,t in enumerate(ts):
                v=eq(p,t,h,beta);co=v['p']>1e-10;stable=v['alpha_E']<-1e-10;dec=v['lambda_I']<-1e-10
                reg=0 if not co else (3 if not stable else (2 if dec else 1));Z[a,b]=reg;coexist+=co;ecostable+=co and stable
                if co and abs(v['lambda_I'])>1e-8: mismatch+=bool(dec!=(t>z+p.mu[4]*h))
                rows.append(dict(profile=p.name,case=case,theta=t,h=h,regime=reg,**{k:v[k] for k in ['R','lambda_I','alpha_E','alpha_full','p']}))
        summary.append(dict(profile=p.name,case=case,beta=beta,h_P=hp,h_I_formal=hi,h_I_admissible=max(0,hi),width_0=max(0,1-z),width_025=max(0,1-z-.25*p.mu[4]),width_05=max(0,1-z-.5*p.mu[4]),coexist_count=coexist,eco_stable_count=ecostable,mismatch=mismatch))
        if case in ('native','2beta_P'):
            a=ax[0 if case=='native' else 1,j];a.pcolormesh(ts,hs,Z,cmap=cmap,norm=norm,shading='auto');a.plot(u/L+p.mu[4]*hs,hs,'k--',lw=1);a.plot(z+p.mu[4]*hs,hs,'k-',lw=1);a.set(xlim=(0,1),ylim=(0,hp*1.1),xlabel='Conversion',ylabel='Handling time',title=f'{p.name}: {case}')
save(fig,'F4_regimes');E4=write(rows,'E4_grid');S4=write(summary,'E4_summary')
# Experiment 5: small perturbation aligned with infected eigenvector; full original/synthetic initial values.
rows=[];summary=[];fig,ax=plt.subplots(2,3,figsize=(10,5.2))
for j,p in enumerate(profiles):
    for h in [0,.25]:
        v=eq(p,1,h,p.beta);k=v['p']/(1+h*p.q[0]*v['s']);b=p.gam+p.mu[2]+p.q[2]*k
        ratio=(v['lambda_I']+b)/p.sig;eps=1e-8;i=eps/(1+ratio);e=eps-i
        x0=np.array([v['s'],e,i,0,v['p']]);tt=np.linspace(0,2,81)
        sol=solve_ivp(lambda t,x:field(x,p,1,h,p.beta),(0,2),x0,t_eval=tt,rtol=1e-10,atol=1e-15,method='DOP853');assert sol.success
        y=sol.y[1]+sol.y[2];slope=np.polyfit(tt,np.log(y),1)[0]
        ax[0,j].plot(tt,y/eps,label=f'h={h:g}');ax[0,j].plot(tt,np.exp(v['lambda_I']*tt),'k:',lw=.8)
        T=np.linspace(0,150,601);sol2=solve_ivp(lambda t,x:field(x,p,1,h,p.beta),(0,150),p.x0,t_eval=T,rtol=1e-10,atol=1e-12,method='LSODA');assert sol2.success and sol2.y.min()>-1e-8
        X=sol2.y;prev=np.maximum(X[2],0)/X[:4].sum(axis=0);ax[1,j].plot(T,prev,label=f'h={h:g}')
        for t,x in zip(T,X.T):rows.append(dict(profile=p.name,h=h,trajectory='finite',t=t,s=x[0],e=x[1],i=x[2],r=x[3],p=x[4]))
        for t,yy in zip(tt,y):rows.append(dict(profile=p.name,h=h,trajectory='rare',t=t,rare_EplusI=yy))
        summary.append(dict(profile=p.name,h=h,lambda_I=v['lambda_I'],fitted_growth=slope,abs_error=abs(slope-v['lambda_I']),peak_I_prevalence=prev.max(),final_EplusI=max(0,X[1,-1]+X[2,-1]),final_predator=X[4,-1],min_density=X.min()))
    ax[0,j].set(title=p.name,xlabel='Time',ylabel='Rare (E+I) ratio',yscale='log');ax[0,j].axhline(1,color='gray',ls=':');ax[1,j].set(xlabel='Time',ylabel='Infectious prevalence')
ax[0,0].legend(fontsize=8);ax[1,0].legend(fontsize=8);save(fig,'F5_dynamics');E5=write(rows,'E5_trajectories');S5=write(summary,'E5_summary')
# Experiment 6 selective removal sensitivity, only q2/q3 vary, ecology unchanged.
rows=[];summary=[];fig,ax=plt.subplots(1,3,figsize=(10,3.2))
for j,p in enumerate(profiles):
    for f in np.linspace(.1,2,191):
        pp=replace(p,q=(p.q[0],f*p.q[1],f*p.q[2],p.q[3]));v=eq(pp,1,.25,p.beta)
        rows.append(dict(profile=p.name,factor=f,**v))
    vals=[v for v in rows if v['profile']==p.name]
    ax[j].plot([v['factor'] for v in vals],[v['R'] for v in vals]);ax[j].axhline(1,color='k',ls=':');ax[j].axvline(1,color='gray',ls='--');ax[j].set(title=p.name,xlabel='Exposed/infected capture multiplier',ylabel='Reproduction number',yscale='log')
    for f in [.5,1,1.5,2]:
        pp=replace(p,q=(p.q[0],f*p.q[1],f*p.q[2],p.q[3]));summary.append(dict(profile=p.name,factor=f,**eq(pp,1,.25,p.beta)))
    assert np.all(np.diff([v['R'] for v in vals])<0)
save(fig,'F6_selectivity');E6=write(rows,'E6_grid');S6=write(summary,'E6_summary')
crit=[]
for p in profiles:
    v=eq(p,1,.25,p.beta);k=v['p']/(1+.25*p.q[0]*v['s']);a=p.sig+p.mu[1];b=p.gam+p.mu[2];A=p.q[1]*k;B=p.q[2]*k;C=p.sig*p.beta*v['s'];f=(-(a*B+b*A)+np.sqrt((a*B+b*A)**2+4*A*B*(C-a*b)))/(2*A*B)
    crit.append(dict(profile=p.name,f_critical=f))
write(crit,'E6_critical')
assert E4.shape[0]==7*129*201 and S4.mismatch.sum()==0
assert S2.max_grid_error.max()<1e-10 and S3.max_shift_error.max()<1e-10
for i,x in enumerate([S1,S2,S3,S4,S5,S6],1):print(f'E{i}\n',x.to_string(index=False))
print('checks',max(E1.eigen_error.max(),E3.eigen_error.max()),max(E1.residual.max(),E3.residual.max()))
