"""Pinned tensioned string: second-order MOL and hand-written classical RK4.

B(x)=EI(x). The variable-coefficient equation uses -(B u_xx)_xx,
not -B u_xxxx. Only interior displacements/velocities are unknowns.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import diags
from scipy.linalg import eigh


@dataclass
class StringModel:
    N: int = 160
    L: float = 0.65
    T: float = 70.0
    mu: float = 0.0005
    B0: float = 2e-4
    alpha: float = 0.0
    center: float = 0.5
    width: float = 0.08

    def __post_init__(self):
        if self.N < 4 or min(self.L, self.T, self.mu, self.width) <= 0:
            raise ValueError('Invalid grid or physical parameters')
        if self.B0 < 0 or self.alpha < -1:
            raise ValueError('Bending stiffness must be nonnegative')
        self.dx = self.L / self.N
        self.x = np.linspace(0, self.L, self.N+1)
        z = (self.x[1:-1]/self.L-self.center)/self.width
        self.B = self.B0*(1+self.alpha*np.exp(-0.5*z*z))
        self.D = diags([np.ones(self.N-2), -2*np.ones(self.N-1),
                        np.ones(self.N-2)], [-1,0,1], format='csr')/self.dx**2
        self.K = (-self.T*self.D + self.D@diags(self.B)@self.D).tocsr()
        # Absolute row sums bound eigenvalues: each D contributes <= 4/dx^2.
        self.omega_bound = np.sqrt((4*self.T/self.dx**2 +
                                   16*np.max(self.B)/self.dx**4)/self.mu)

    def stable_dt(self, safety=0.7):
        if not 0 < safety < 1:
            raise ValueError('Use a safety factor strictly between zero and one')
        return safety*2*np.sqrt(2)/self.omega_bound

    def rhs(self, t, y, force=None):
        u, v = y
        a = -(self.K@u)/self.mu
        if force is not None:
            a = a + force(self.x[1:-1], t)/self.mu
        return np.array([v, a])

    def modes(self, count=8):
        lam, q = eigh(self.K.toarray()/self.mu,
                      subset_by_index=[0, count-1])
        return np.sqrt(lam)/(2*np.pi), q

    def energy(self, y):
        u,v = y
        return self.dx/2*(self.mu*np.dot(v,v)+np.dot(u,self.K@u))


def rk4_step(rhs, t, y, dt):
    """Classical four-stage RK4; no library time integrator is used."""
    k1 = rhs(t,y)
    k2 = rhs(t+dt/2,y+dt*k1/2)
    k3 = rhs(t+dt/2,y+dt*k2/2)
    k4 = rhs(t+dt,y+dt*k3)
    return y+dt*(k1+2*k2+2*k3+k4)/6


def integrate(model, u0, v0, tf, dt=None, force=None, observe=None):
    """Return times, observations, final state; default observations are energy.

    A callback avoids storing a large displacement array at every time step.
    The requested step is rounded down so that the final time is hit exactly.
    """
    dt = model.stable_dt() if dt is None else dt
    if tf <= 0 or dt <= 0 or dt*model.omega_bound > 2*np.sqrt(2):
        raise ValueError('Invalid duration or RK4 step exceeds stability bound')
    steps = int(np.ceil(tf/dt)); dt = tf/steps
    times = np.linspace(0,tf,steps+1)
    y = np.array([u0,v0],dtype=float)
    if y.shape != (2,model.N-1):
        raise ValueError('Initial arrays must contain the N-1 interior values')
    if observe is None:
        observe = model.energy
    out = [observe(y)]
    rhs = lambda t,y: model.rhs(t,y,force)
    for t in times[:-1]:
        y = rk4_step(rhs,t,y,dt)
        out.append(observe(y))
    return times,np.asarray(out),y


def pluck(model, h=0.005, fraction=0.3):
    if not 0 < fraction < 1:
        raise ValueError('Pluck position must be interior')
    s = model.x[1:-1]/model.L
    return h*np.minimum(s/fraction,(1-s)/(1-fraction))


def exact_frequencies(model, count=8):
    if model.alpha != 0:
        raise ValueError('This formula is only valid for uniform stiffness')
    k = np.arange(1,count+1)*np.pi/model.L
    return np.sqrt((model.T*k*k+model.B0*k**4)/model.mu)/(2*np.pi)


def rounded_pluck(model, h=0.005, fraction=0.3, modes=16):
    """Finite sine expansion of the original triangle; finite bending energy.

    h is the height of the parent triangular profile. Truncation slightly rounds
    its corner and changes the actual peak. All pinned compatibility holds.
    """
    n=np.arange(1,modes+1)
    a=2*h*np.sin(n*np.pi*fraction)/(np.pi**2*n*n*fraction*(1-fraction))
    return np.sin(np.outer(model.x[1:-1]/model.L,n*np.pi))@a
