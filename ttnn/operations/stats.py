import tt_lib as ttl
import ttnn
import torch

def _get_stats_indices(input_shape, dim):
    if dim is None:
        return list(range(len(input_shape)))
    if isinstance(dim, int):
        return [dim]
    return dim

def var(input_tensor: ttnn.Tensor, dim=None, keepdim=True, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """
    Computes the variance of the input_tensor along the specified dimension(s).
    Optimized for Wide Tensors using multicore FP32 accumulation.
    """
    # Ensure input is in FP32 for high precision if requested or required by wide tensors
    if input_tensor.dtype != ttnn.float32:
        input_tensor = ttnn.to_dtype(input_tensor, ttnn.float32)

    # E[X]
    mean_x = ttnn.mean(input_tensor, dim=dim, keepdim=keepdim, memory_config=memory_config)
    
    # X^2
    input_sq = ttnn.sqr(input_tensor, memory_config=memory_config)
    
    # E[X^2]
    mean_sq = ttnn.mean(input_sq, dim=dim, keepdim=keepdim, memory_config=memory_config)
    
    # (E[X])^2
    mean_x_sq = ttnn.sqr(mean_x, memory_config=memory_config)
    
    # Var = E[X^2] - (E[X])^2
    variance = ttnn.sub(mean_sq, mean_x_sq, memory_config=memory_config)
    
    return variance

def std(input_tensor: ttnn.Tensor, dim=None, keepdim=True, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """
    Computes the standard deviation of the input_tensor.
    """
    variance = var(input_tensor, dim=dim, keepdim=keepdim, memory_config=memory_config)
    return ttnn.sqrt(variance, memory_config=memory_config)
