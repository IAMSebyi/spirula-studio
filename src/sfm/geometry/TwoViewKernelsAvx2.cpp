// The AVX2 build of the two-view kernels. CMake compiles only this file for AVX2;
// without the flag the table stays empty and the baseline set runs.
#include "sfm/geometry/TwoViewKernels.h"

#if defined(__AVX2__)
#include "sfm/geometry/TwoViewKernelsBody.h"
#endif

namespace sfm {

#if defined(__AVX2__)
const TwoViewKernels kTwoViewAvx2 = kBodies;
#else
const TwoViewKernels kTwoViewAvx2 = {};
#endif

}  // namespace sfm
