#pragma once
#include <vector>
// xyz: n points, 3 floats each. q: query point indices. Out: q.size() x k indices (-1 = none) and squared distances, nearest first. 0 = ok.
int brute_knn(const float *xyz, int n, const std::vector<int> &q, int k, std::vector<int> &ind, std::vector<float> &d2);
