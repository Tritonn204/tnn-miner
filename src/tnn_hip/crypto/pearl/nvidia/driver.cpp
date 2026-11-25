// Isolate CUDA host declarations from HIP's incompatible global dim3 type.
// CUEW owns/loads the function pointer; this adds no CUDA runtime linkage.
#include <contrib/cuew/include/cuew.h>

namespace tnn::pearl {

bool cuda_dynamic_shared(void* function, int bytes) {
    return cuFuncSetAttribute_oro && cuFuncSetAttribute_oro(
        reinterpret_cast<CUfunction>(function),
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes) == CUDA_SUCCESS;
}

} // namespace tnn::pearl
