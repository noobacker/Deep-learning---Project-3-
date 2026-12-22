"""Finite-difference and partition checks; run with python -m unittest discover -s tests."""
import unittest
import numpy as np
from run_experiments import contrastive, forward, backward, init_weights, split_data, subset_order, get_subset, augment

class Tests(unittest.TestCase):
    def test_nt_xent_gradient(self):
        z=np.random.default_rng(5).normal(size=(8,4))
        _, g=contrastive(z)
        for i,j in [(0,0),(2,1),(5,3),(7,2)]:
            d=np.zeros_like(z); d[i,j]=1e-5
            numeric=(contrastive(z+d)[0]-contrastive(z-d)[0])/2e-5
            self.assertAlmostEqual(numeric,g[i,j],places=5)
    def test_encoder_gradient(self):
        rng=np.random.default_rng(2)
        p={k:v.astype(float) for k,v in init_weights(rng,(4,5,3)).items()}
        x=rng.normal(size=(4,4)); out, c=forward(x,p,2)
        _, g=backward(np.ones_like(out),p,c)
        d=1e-5
        for k,i in [("W0",(1,1)),("W1",(2,0)),("b0",(1,)),("b1",(2,))]:
            p[k][i]+=d; a=forward(x,p,2)[0].sum()
            p[k][i]-=2*d; b=forward(x,p,2)[0].sum()
            p[k][i]+=d
            self.assertAlmostEqual((a-b)/(2*d),g[k][i],places=5)
    def test_split_and_subsets(self):
        x,y,tr,va,te=split_data()
        self.assertEqual(len(set(tr)|set(va)|set(te)),len(y))
        self.assertFalse(set(tr)&set(te));self.assertFalse(set(va)&set(te));self.assertFalse(set(tr)&set(va))
        o=subset_order(y,tr,11)
        self.assertTrue(set(get_subset(o,.1))<=set(get_subset(o,.25))<=set(get_subset(o,1)))
    def test_augmentation(self):
        x,*_=split_data()
        for p in ("noise","shift_noise","shift_noise_mask"):
            a=augment(x[:8],p,np.random.default_rng(3))
            self.assertEqual(a.shape,(8,64))
            self.assertTrue((a>=0).all() and (a<=1).all())

if __name__=="__main__": unittest.main()
