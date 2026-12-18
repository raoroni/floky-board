import pytest
import torch
import ttnn
from models.utility_functions import comp_pcc

@pytest.mark.parametrize("shape", [
    (1, 1, 32, 1024),   # Wide tensor
    (1, 1, 64, 4096),   # Very wide tensor
    (1, 1, 128, 8192),  # Stress test wide
])
@pytest.mark.parametrize("dim", [-1])
def test_var_std_wide_tensor(device, shape, dim):
    torch.manual_seed(42)
    
    # Input tensor in FP32
    input_data = torch.randn(shape, dtype=torch.float32)
    
    # Reference calculation
    ref_var = torch.var(input_data, dim=dim, keepdim=True, unbiased=False)
    ref_std = torch.std(input_data, dim=dim, keepdim=True, unbiased=False)
    
    # TTNN calculation
    tt_input = ttnn.from_torch(input_data, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
    
    tt_var = ttnn.var(tt_input, dim=dim, keepdim=True)
    tt_std = ttnn.std(tt_input, dim=dim, keepdim=True)
    
    output_var = ttnn.to_torch(tt_var)
    output_std = ttnn.to_torch(tt_std)
    
    # Verification
    pcc_var = comp_pcc(ref_var, output_var, 0.99)
    pcc_std = comp_pcc(ref_std, output_std, 0.99)
    
    assert pcc_var[0], f"Var PCC failed: {pcc_var[1]}"
    assert pcc_std[0], f"Std PCC failed: {pcc_std[1]}"

@pytest.mark.parametrize("shape", [(1, 1, 32, 2048)])
def test_multicore_sharded_var(device, shape):
    # Test specifically with sharded memory config for wide tensors
    input_data = torch.randn(shape, dtype=torch.float32)
    
    # Define sharding (Width Sharding)
    compute_grid_size = device.compute_with_storage_grid_size()
    num_cores = compute_grid_size.x * compute_grid_size.y
    
    sharded_config = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(y=compute_grid_size.y, x=compute_grid_size.x),
        strategy=ttnn.ShardStrategy.WIDTH
    )
    
    tt_input = ttnn.from_torch(
        input_data, 
        device=device, 
        layout=ttnn.TILE_LAYOUT, 
        dtype=ttnn.float32, 
        memory_config=sharded_config
    )
    
    tt_var = ttnn.var(tt_input, dim=-1, keepdim=True)
    output_var = ttnn.to_torch(tt_var)
    
    ref_var = torch.var(input_data, dim=-1, keepdim=True, unbiased=False)
    pcc_var = comp_pcc(ref_var, output_var, 0.99)
    
    assert pcc_var[0], f"Sharded Var PCC failed: {pcc_var[1]}"
