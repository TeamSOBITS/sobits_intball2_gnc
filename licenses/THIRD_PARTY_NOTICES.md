# Third-Party Notices

This repository incorporates or adapts third-party software components under their respective open-source licenses. Full license texts are stored in this `licenses/` directory.

## 1. GCOPTER (`sdlp.hpp` and related MINCO/SFC components)

- **Vendored file**: `gnc_cpp/include/sobits_intball2_gnc_cpp/guidance/common/sdlp.hpp`
- **Upstream project**: [ZJU-FAST-Lab/GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER)
- **License**: Permissive header notice (below) and MIT License (`licenses/GCOPTER-MIT.txt`)
- **Local modifications**: Isolated into `namespace gnc_sdlp` (with include guard `SOBITS_INTBALL2_GNC_CPP_COMMON_SDLP_HPP`) to prevent LTO ODR conflicts with upstream `sdlp`, and updated `gnc_sdlp::rand_permutation` RNG state to `thread_local` for thread safety in `sobits_intball2_gnc_cpp`.

### Preserved Upstream Notices (`sdlp.hpp`)

```text
Copyright (c) 1990 Michael E. Hohmeyer,
      hohmeyer@icemcfd.com
Permission is granted to modify and re-distribute this code in any manner
as long as this notice is preserved.  All standard disclaimers apply.

R. Seidel's algorithm for solving LPs (linear programs.)
```

```text
Copyright (c) 2021 Zhepei Wang,
      wangzhepei@live.com
1. Bug fix in "move_to_front" function that "prev[m]" is illegally accessed
   while "prev" originally has only m ints. It is fixed by allocating a
   "prev" with m + 1 ints.
2. Add Eigen interface.
3. Resursive template.
Permission is granted to modify and re-distribute this code in any manner
as long as this notice is preserved.  All standard disclaimers apply.

Ref: Seidel, R. (1991), "Small-dimensional linear programming and convex
     hulls made easy", Discrete & Computational Geometry 6 (1): 423-434,
     doi:10.1007/BF02574699
```

For the GCOPTER MIT License text (Copyright (c) 2021 Zhepei Wang and Fei Gao), see `licenses/GCOPTER-MIT.txt`.
