// Dump all leaves of an OctoMap .bt as CSV: x,y,z,size,occupied  (cross-check tool for make_esdf.py)
// build: g++ -O2 -o dump_bt_leaves dump_bt_leaves.cpp -I/usr/include -loctomap -loctomath
#include <octomap/octomap.h>
#include <cstdio>
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s file.bt\n", argv[0]); return 1; }
  octomap::OcTree tree(0.1);
  if (!tree.readBinary(argv[1])) { fprintf(stderr, "read failed\n"); return 1; }
  fprintf(stderr, "res %f depth %u leaves %zu\n", tree.getResolution(), tree.getTreeDepth(), tree.getNumLeafNodes());
  for (auto it = tree.begin_leafs(); it != tree.end_leafs(); ++it)
    printf("%.6f,%.6f,%.6f,%.6f,%d\n", it.getX(), it.getY(), it.getZ(), it.getSize(),
           tree.isNodeOccupied(*it) ? 1 : 0);
  return 0;
}
