import unittest
import numpy as np
from autoencoder import DenseAutoencoder
from run_demo import donor_split, log_normalize


class AutoencoderTests(unittest.TestCase):
    def test_donor_partition_is_disjoint(self):
        donors=np.repeat(np.arange(12),10);tr,va,te=donor_split(donors)
        groups=[set(donors[i]) for i in (tr,va,te)]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        self.assertTrue(np.all(tr.astype(int)+va.astype(int)+te.astype(int)==1))

    def test_backprop_matches_finite_difference(self):
        model=DenseAutoencoder(6,hidden=4,latent=2,seed=8);x=np.random.default_rng(1).normal(size=(5,6))
        dw,db=model.gradients(x);eps=1e-5
        for i in range(4):
            original=model.weights[i][0,0];model.weights[i][0,0]=original+eps;plus=model.loss(x);model.weights[i][0,0]=original-eps;minus=model.loss(x);model.weights[i][0,0]=original
            self.assertAlmostEqual(dw[i][0,0],(plus-minus)/(2*eps),places=5)

    def test_loss_decreases_and_shape_is_preserved(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(80,3))@rng.normal(size=(3,6))*.2
        model=DenseAutoencoder(6,hidden=4,latent=2,seed=42);before=model.loss(x[60:])
        model.fit(x[:60],x[60:],epochs=60,lr=.005,patience=15)
        self.assertLess(model.loss(x[60:]),before);self.assertEqual(model.encode(x).shape,(80,2));self.assertEqual(model.reconstruct(x).shape,x.shape)

    def test_zero_library_rejected(self):
        with self.assertRaises(ValueError):log_normalize([[0,0],[1,2]])


if __name__=='__main__':unittest.main()
