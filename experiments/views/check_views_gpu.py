"""Optional geometry checks for virtual_views.py. Run directly with its CUDA environment."""
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.views.virtual_views import cameras, lift, consensus, SIZE, F
from gaussalign.geometry import Sim3


def main():
    rng = np.random.default_rng(63)
    poses = cameras(np.array([2., 13., 5.]), 5.)
    assert len(poses) == 42
    for R,t in poses:
        assert np.isclose(np.linalg.det(R),1.)
        uv = rng.uniform(0,SIZE-1,(128,2))
        z = rng.uniform(0.05,10,len(uv))
        cam = (lift(uv,z,R,t)-t)@R
        assert np.allclose(cam[:,2],z)
        assert np.allclose(cam[:,:2]*F/cam[:,2:]+SIZE/2-0.5,uv)
    X = rng.normal(size=(400,3))
    gt = Sim3(1.45,Rotation.from_rotvec([0.7,1.,-1.5]).as_matrix(),np.array([.7,-.6,1.3]))
    Y = gt.apply(X)
    Y[150:] = rng.normal(size=(250,3))
    for bounded in [False,True]:
        pose, count = consensus(X,Y,3.,50,bounded)
        assert count==150 and np.allclose(pose.matrix(),gt.matrix())
    print('Verified 42 projections and two similarity fits with 250/400 outliers.')


if __name__=='__main__':
    main()
