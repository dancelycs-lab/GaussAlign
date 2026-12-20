// Lightweight I/O adapter for the public DualReg solver. Input is observable XYZ
// plus match indices and normals. This entry point never accepts a test pose.
#include <iostream>
#include <iomanip>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include "Eva.h"
bool add_overlap=false, low_inlieratio=false, no_logs=true;

int main() {
    int n,m,k;
    unsigned int seed;
    if (!(std::cin >> n >> m >> k >> seed) || k<3 || n<24 || m<24) return 1;
    std::srand(seed);
    PointCloudPtr a(new PointCloud),b(new PointCloud);
    a->resize(n); b->resize(m);
    for(auto cloud : {a,b})
        for(auto &p : *cloud)
            if (!(std::cin >> p.x >> p.y >> p.z)) return 2;
    Matf6D points(6,k), normals(6,k);
    for(int q=0;q<k;++q) {
        int i,j;
        if(!(std::cin>>i>>j) || i<0 || i>=n || j<0 || j>=m) return 3;
        points.col(q).head<3>()=(*a)[i].getVector3fMap();
        points.col(q).tail<3>()=(*b)[j].getVector3fMap();
        for(int d=0;d<6;d++) if(!(std::cin>>normals(d,q))) return 4;
    }
    float ra=computeCloudResolution(a),rb=computeCloudResolution(b);
    float h=std::max(ra,rb);
    Mati1D chosen;
    ransacOnePoint(points,normals,3*h,chosen,.1f,.2f);
    if(chosen.size()<3) return 5;
    Matf6D pairs=points(Eigen::all,chosen);
    std::vector<double> probs(chosen.size(),.5);
    auto pose=ransacThreePoint(pairs,chosen,probs,3,.1f);
    auto good=dist3d(pose,pairs,.1f);
    if(good.size()<3 || !pose.allFinite()) return 6;
    Matf6D anchors=pairs(Eigen::all,good);
    Mati1D indices=chosen(Eigen::all,good);
    Matf3D x=anchors.topRows(3),y=anchors.bottomRows(3);
    PointCloudPtr da(new PointCloud),db(new PointCloud);
    voxelDownsample(a,da,5*h);
    voxelDownsample(b,db,5*h);
    auto sa=radiusSearchPoints(x,da,50*h),sb=radiusSearchPoints(y,db,50*h);
    float p=.95;
    float xi=computeThresholdFromProbs(indices,good,probs,pose,x,y,p);
    postRefinement(x,y,pose,xi,200,.001f,indices,sa,sb,.05f);
    if(!pose.allFinite()) return 7;
    std::cout << std::setprecision(10) << pose << std::endl;
}
