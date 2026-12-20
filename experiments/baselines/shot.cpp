// PCL SHOT352 on XYZ only. Read one binary float32 XYZ array from stdin.
#include <pcl/features/normal_3d.h>
#include <pcl/features/shot.h>
#include <pcl/console/print.h>
#include <algorithm>
#include <cmath>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const int n = std::stoi(argv[1]);
    const double radius = std::stod(argv[2]);
    if (n < 24 || !(radius > 0)) return 1;
    using P = pcl::PointXYZ;
    auto cloud = pcl::make_shared<pcl::PointCloud<P>>();
    cloud->resize(n);
    Eigen::Vector3f mean = Eigen::Vector3f::Zero();
    for (auto& p : *cloud) {
        float xyz[3];
        if (!std::cin.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) return 2;
        p = P(xyz[0],xyz[1],xyz[2]);
        mean += p.getVector3fMap();
    }
    mean /= n;
    auto normals = pcl::make_shared<pcl::PointCloud<pcl::Normal>>();
    pcl::NormalEstimation<P,pcl::Normal> normal_estimator;
    normal_estimator.setInputCloud(cloud);
    normal_estimator.setKSearch(24);
    normal_estimator.setViewPoint(mean.x(),mean.y(),mean.z());
    normal_estimator.compute(*normals);
    pcl::SHOTEstimation<P,pcl::Normal,pcl::SHOT352> estimator;
    estimator.setInputCloud(cloud);
    estimator.setInputNormals(normals);
    estimator.setRadiusSearch(radius);
    pcl::PointCloud<pcl::SHOT352> descriptors;
    estimator.compute(descriptors);
    if (descriptors.size() != cloud->size()) return 3;
    for (const auto& d : descriptors)
        std::cout.write(reinterpret_cast<const char*>(d.descriptor),352*sizeof(float));
    return !std::cout;
}
