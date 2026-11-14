"""Meaningful boundary and montage checks for the temporal feature interface."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from temporal_neural import ROOT,WINDOW,windows,features,TemporalNet

class TemporalChecks(unittest.TestCase):
    def test_causal_window_boundaries(self):
        a=np.arange(50*46,dtype='float32').reshape(50,46)
        v=windows(a)
        self.assertEqual(v.shape,(50,46,WINDOW))
        np.testing.assert_array_equal(v[0],np.repeat(a[:1].T,WINDOW,axis=1))
        np.testing.assert_array_equal(v[31],a[1:32].T)
        np.testing.assert_array_equal(v[:,:,-1],a)
        # Any altered future row cannot influence an earlier window.
        b=a.copy();b[32:]+=1000
        np.testing.assert_array_equal(v[:32],windows(b)[:32])
    def test_grouped_montage(self):
        raw=np.load(ROOT/'reports/supervised/cache/enriched_v1_0_0.npy')
        actual=features(0)
        self.assertEqual(actual.shape,(len(raw),46))
        np.testing.assert_allclose(actual[:,:10],raw[:,:120].reshape(-1,12,10)[:,:8].mean(axis=1))
        np.testing.assert_array_equal(actual[:,-6:],raw[:,-6:])
    def test_network_shape_and_receptive_field(self):
        torch.set_num_threads(2)
        net=TemporalNet().eval()
        output=net(torch.zeros((3,46,31)))
        self.assertEqual(tuple(output.shape),(3,))
        self.assertEqual(1+sum(2*d for d in [1,2,4,8]),WINDOW)
        self.assertTrue(torch.isfinite(output).all())

if __name__=='__main__':unittest.main()
