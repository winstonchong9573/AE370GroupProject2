import unittest
import numpy as np
from string_model import StringModel, rounded_pluck, integrate

class ModelChecks(unittest.TestCase):
    def test_uniform_discrete_spectrum_and_ideal_limit(self):
        for B in [0,2e-4]:
            m=StringModel(N=40,B0=B)
            n=np.arange(1,9)
            s=4/m.dx**2*np.sin(n*np.pi/(2*m.N))**2
            expected=np.sqrt((m.T*s+B*s*s)/m.mu)/(2*np.pi)
            np.testing.assert_allclose(m.modes()[0],expected,rtol=2e-11)

    def test_pinned_bending_boundary_row(self):
        m=StringModel(N=8,T=1,B0=1)
        bending=(m.K+m.T*m.D).toarray()*m.dx**4
        np.testing.assert_allclose(bending[0,:3],[5,-4,1])
        np.testing.assert_allclose(bending[-1,-3:],[1,-4,5])

    def test_variable_stiffness_energy_identity(self):
        m=StringModel(N=32,alpha=7,center=.35)
        rng=np.random.default_rng(370)
        u,v=rng.normal(size=(2,m.N-1))
        a=m.rhs(0,np.array([u,v]))[1]
        residual=m.mu*np.dot(v,a)+np.dot(v,m.K@u)
        self.assertLess(abs(residual)/(abs(np.dot(v,m.K@u))+1),1e-13)

    def test_mirrored_patches_and_positive_shifts(self):
        a=StringModel(N=80,alpha=7,center=.2).modes()[0]
        b=StringModel(N=80,alpha=7,center=.8).modes()[0]
        base=StringModel(N=80).modes()[0]
        np.testing.assert_allclose(a,b,rtol=1e-10)
        self.assertTrue(np.all(a>=base))

    def test_unstable_step_rejected(self):
        m=StringModel();u=rounded_pluck(m)
        with self.assertRaises(ValueError):
            integrate(m,u,np.zeros_like(u),.01,3/m.omega_bound)

if __name__=='__main__':unittest.main()
