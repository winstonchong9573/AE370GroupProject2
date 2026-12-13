"""Reproduce all report tables and figures: python run_studies.py."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from string_model import StringModel,integrate,rounded_pluck,exact_frequencies

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
FIG=ROOT/'report'/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'figure.figsize':(6.6,4.0),
                     'axes.grid':True,'grid.alpha':0.25,'savefig.bbox':'tight'})

def table(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def save(name):
    plt.tight_layout();plt.savefig(FIG/(name+'.pdf'));plt.savefig(FIG/(name+'.png'),dpi=160);plt.close()

def rate(errors):
    return [None]+list(np.log2(np.array(errors[:-1])/errors[1:]))

def manufactured(model):
    # Smooth variable B; exact solution h sin(kx) cos(omega t).
    k=2*np.pi/model.L; omega=4300.; h=.002
    def exact(x,t):return h*np.sin(k*x)*np.cos(omega*t)
    def force(x,t):
        z=(x/model.L-model.center)/model.width
        g=np.exp(-z*z/2);scale=model.width*model.L
        B=model.B0*(1+model.alpha*g)
        Bp=-model.B0*model.alpha*g*z/scale
        Bpp=model.B0*model.alpha*g*(z*z-1)/scale**2
        phi=np.sin(k*x); phip=k*np.cos(k*x)
        # mu*u_tt - T*u_xx + (B*u_xx)_xx
        return h*np.cos(omega*t)*((-model.mu*omega**2+model.T*k*k+B*k**4-Bpp*k*k)*phi-2*Bp*k*k*phip)
    return exact,force

def verification():
    spatial=[]
    for N in [20,40,80,160]:
        m=StringModel(N=N,alpha=2,center=.43,width=.12)
        exact,force=manufactured(m);u=exact(m.x[1:-1],0)
        t,_,y=integrate(m,u,np.zeros_like(u),.0023,m.stable_dt(.45),force)
        e=np.sqrt(m.dx*np.sum((y[0]-exact(m.x[1:-1],t[-1]))**2))/.002
        spatial.append(dict(N=N,dx=m.dx,dt=t[1],relative_L2=e))
    for row,p in zip(spatial,rate([r['relative_L2'] for r in spatial])):row['order']=p
    table('space_convergence',spatial)
    temporal=[];m=StringModel(N=24)
    modes=np.array([3,9]);S=np.sin(np.outer(m.x[1:-1]/m.L,modes*np.pi))
    s=4/m.dx**2*np.sin(modes*np.pi/(2*m.N))**2
    omega=np.sqrt((m.T*s+m.B0*s*s)/m.mu)
    coeff=np.array([.002,.001]);tf=.0043
    u=S@coeff;v=np.zeros_like(u)
    uex=S@(coeff*np.cos(omega*tf));vex=S@(-coeff*omega*np.sin(omega*tf))
    for factor in [1,2,4,8]:
        t,_,y=integrate(m,u,v,tf,m.stable_dt(.85)/factor)
        e=np.sqrt((np.linalg.norm(y[0]-uex)**2+np.linalg.norm((y[1]-vex)/omega.max())**2)/np.linalg.norm(u)**2)
        temporal.append(dict(dt=t[1],steps=len(t)-1,state_error=e))
    for a,b in zip(temporal[1:],temporal[:-1]):a['order']=np.log(b['state_error']/a['state_error'])/np.log(b['dt']/a['dt'])
    temporal[0]['order']=None;table('time_convergence',temporal)
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    dx=np.array([r['dx'] for r in spatial]);e=np.array([r['relative_L2'] for r in spatial])
    ax[0].loglog(dx,e,'o-',label='Variable-B manufactured solution');ax[0].loglog(dx,e[-1]*(dx/dx[-1])**2,'--',label='Slope 2')
    dt=np.array([r['dt'] for r in temporal]);e=np.array([r['state_error'] for r in temporal])
    ax[1].loglog(dt,e,'o-',label='Exact semi-discrete solution');ax[1].loglog(dt,e[-1]*(dt/dt[-1])**4,'--',label='Slope 4')
    for a in ax:a.legend(fontsize=8);a.set_ylabel('Scaled error')
    ax[0].set_xlabel('Grid spacing (m)');ax[1].set_xlabel('Time step (s)');save('convergence')
    print('Verification:',spatial[-1],temporal[-1],flush=True)
    assert 1.8 < spatial[-1]['order'] < 2.2
    assert 3.8 < temporal[-1]['order'] < 4.2
    return spatial,temporal

def studies():
    n=np.arange(1,9);rows=[]
    for fret in [0,5,12]:
        L=.65*2**(-fret/12)
        ideal=StringModel(N=160,L=L,B0=0).modes()[0]
        for B in [0,5e-5,2e-4,8e-4]:
            m=StringModel(N=160,L=L,B0=B);f,_=m.modes()
            ideal_exact=exact_frequencies(StringModel(L=L,B0=0))
            for j in range(8):rows.append(dict(fret=fret,B=B,mode=j+1,frequency=f[j],exact=exact_frequencies(m)[j],increase_pct=100*(f[j]/ideal[j]-1),exact_increase_pct=100*(exact_frequencies(m)[j]/ideal_exact[j]-1)))
    table('uniform_sweep',rows)
    plt.figure()
    for B in [5e-5,2e-4,8e-4]:
        r=[r for r in rows if r['fret']==0 and r['B']==B]
        plt.plot(n,[a['increase_pct'] for a in r],'o-',label=f'EI = {B:g} N m²')
    plt.xlabel('Mode number');plt.ylabel('Increase over ideal string (%)');plt.legend();save('uniform_stiffness')
    loc=[]
    for center in [.2,.35,.5,.65,.8]:
        for alpha in [0,1,3,7]:
            m=StringModel(alpha=alpha,center=center);f,_=m.modes()
            base=StringModel().modes()[0]
            for j in range(8):loc.append(dict(center=center,alpha=alpha,mode=j+1,frequency=f[j],shift_pct=100*(f[j]/base[j]-1)))
    table('localized_sweep',loc)
    plt.figure()
    for center in [.2,.35,.5]:
        r=[r for r in loc if r['center']==center and r['alpha']==7]
        plt.plot(n,[a['shift_pct'] for a in r],'o-',label=f'Patch center = {center:.2f} L')
    plt.xlabel('Mode number');plt.ylabel('Shift from uniform stiff string (%)');plt.legend();save('localized_stiffness')
    refinement=[]
    for N in [80,160,320,640]:
        m=StringModel(N=N,alpha=7,center=.35);f,_=m.modes()
        base=StringModel(N=N).modes()[0]
        refinement.append(dict(N=N,dt_bound=m.stable_dt(),**{f'f{j+1}':v for j,v in enumerate(f)},**{f'shift{j+1}':100*(v/base[j]-1) for j,v in enumerate(f)}))
    table('grid_selection',refinement)
    print('Sweeps complete',flush=True)
    return rows,loc,refinement

def transient():
    m=StringModel(alpha=7,center=.35);freq,Q=m.modes()
    # Numerical modal projection separates peaks without relying on an analytical
    # frequency formula. Only first eight projections + one sensor are stored.
    u=rounded_pluck(m);v=np.zeros_like(u)
    observe=lambda y:np.r_[Q.T@y[0],y[0][round(.37*m.N)-1],m.energy(y)]
    t,history,y=integrate(m,u,v,.08,observe=observe)
    rows=[]
    for j in range(8):
        signal=history[:,j]
        ids=np.where((signal[:-1]<0)&(signal[1:]>=0))[0]
        crossing=t[ids]-signal[ids]*(t[1]-t[0])/(signal[ids+1]-signal[ids])
        f=1/np.mean(np.diff(crossing))
        rows.append(dict(mode=j+1,eigenfrequency=freq[j],transient_frequency=f,relative_difference=abs(f/freq[j]-1)))
    table('transient_frequencies',rows)
    energy=history[:,-1]
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    ax[0].plot(t,history[:,-2]*1000);ax[0].set_xlim(0,.012);ax[0].set_xlabel('Time (s)');ax[0].set_ylabel('Sensor displacement (mm)')
    ax[1].plot(t,energy/energy[0]-1);ax[1].set_xlabel('Time (s)');ax[1].set_ylabel('Relative discrete energy change');save('transient')
    # Direct FFT of equally spaced sensor samples, with the mean removed.
    signal=history[:,-2]
    spectrum=abs(np.fft.rfft(signal-signal.mean()));freqs=np.fft.rfftfreq(len(t),t[1])
    plt.figure()
    plt.plot(freqs,spectrum/spectrum.max())
    for f in freq:plt.axvline(f,color='gray',alpha=.4,lw=.8)
    plt.xlim(0,1.1*freq[-1]);plt.xlabel('Frequency (Hz)');plt.ylabel('Normalized FFT amplitude');save('spectrum')
    # Accuracy of time-marched low modes at half dt, independently of grid.
    t2,h2,_=integrate(m,u,v,.08,(t[1]-t[0])/2,observe=lambda y:Q.T@y[0])
    drift=np.max(np.abs(energy/energy[0]-1))
    low_difference=np.sqrt(np.sum((h2[::2]-history[:,:8])**2)/np.sum(h2[::2]**2))
    summary=dict(N=m.N,dt=t[1],steps=len(t)-1,energy_max_relative_change=drift,
                 low_mode_history_halved_dt_difference=low_difference,
                 max_frequency_relative_difference=max(r['relative_difference'] for r in rows))
    (OUT/'transient_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    assert summary['max_frequency_relative_difference']<1e-4
    assert low_difference<1e-4
    assert drift<1e-4
    print('Transient:',summary,flush=True)
    return summary

if __name__=='__main__':
    verification();studies();transient()
    print('All studies and accuracy checks passed.',flush=True)
