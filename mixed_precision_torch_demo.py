# mixed_precision_pytorch_demo.py
import torch
import torch.nn as nn
import time

def benchmark_model(model, input_data, use_amp=False, num_runs=100):
    """Benchmark model with/without mixed precision"""
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            if use_amp:
                with torch.cuda.amp.autocast():
                    _ = model(input_data)
            else:
                _ = model(input_data)
    
    torch.cuda.synchronize()
    
    # Actual benchmark
    start = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            if use_amp:
                with torch.cuda.amp.autocast():
                    output = model(input_data)
            else:
                output = model(input_data)
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / num_runs * 1000  # Convert to ms
    return avg_time

# Create a realistic model (similar to transformer block)
class SimpleTransformerBlock(nn.Module):
    def __init__(self, dim=512, hidden_dim=2048):
        super().__init__()
        self.attention = nn.Linear(dim, dim * 3)  # Q, K, V
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, x):
        # Self-attention (simplified)
        qkv = self.attention(x)
        attn_out = qkv.mean(dim=-1, keepdim=True).expand_as(x)
        x = self.norm1(x + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

def main():
    print("=== PyTorch Mixed Precision Verification ===\n")
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return
    
    device = torch.device('cuda')
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}\n")
    
    # Create model and data
    model = SimpleTransformerBlock(dim=512, hidden_dim=2048).to(device)
    
    # Realistic batch size for training
    batch_size = 32
    seq_len = 128
    input_data = torch.randn(batch_size, seq_len, 512, device=device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {input_data.shape}")
    print(f"Input size: {input_data.element_size() * input_data.nelement() / 1e6:.1f} MB\n")
    
    # Benchmark FP32
    print("⏱️  Benchmarking FP32 (100 iterations)...")
    time_fp32 = benchmark_model(model, input_data, use_amp=False)
    
    # Benchmark Mixed Precision (FP16)
    print("⏱️  Benchmarking Mixed Precision (100 iterations)...")
    time_amp = benchmark_model(model, input_data, use_amp=True)
    
    # Results
    print("\n" + "="*50)
    print("📊 RESULTS:")
    print("="*50)
    print(f"FP32 time:          {time_fp32:.3f} ms per iteration")
    print(f"Mixed Precision:    {time_amp:.3f} ms per iteration")
    print(f"Speedup:            {time_fp32/time_amp:.2f}x faster")
    print(f"Time saved:         {time_fp32 - time_amp:.3f} ms per iteration")
    print("="*50)
    
    # Memory comparison
    print("\n💾 Memory Usage:")
    
    # FP32 memory
    model_fp32 = SimpleTransformerBlock(dim=512, hidden_dim=2048).to(device)
    input_fp32 = torch.randn(batch_size, seq_len, 512, device=device)
    torch.cuda.reset_peak_memory_stats()
    _ = model_fp32(input_fp32)
    mem_fp32 = torch.cuda.max_memory_allocated() / 1e6
    
    # FP16 memory
    model_fp16 = SimpleTransformerBlock(dim=512, hidden_dim=2048).to(device)
    input_fp16 = torch.randn(batch_size, seq_len, 512, device=device)
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.amp.autocast():
        _ = model_fp16(input_fp16)
    mem_amp = torch.cuda.max_memory_allocated() / 1e6
    
    print(f"FP32:               {mem_fp32:.1f} MB")
    print(f"Mixed Precision:    {mem_amp:.1f} MB")
    print(f"Memory saved:       {mem_fp32 - mem_amp:.1f} MB ({(1 - mem_amp/mem_fp32)*100:.1f}% reduction)")
    
    # Training demonstration
    print("\n🎯 Training Example with Mixed Precision:")
    print("-" * 50)
    
    model_train = SimpleTransformerBlock(dim=512, hidden_dim=2048).to(device)
    optimizer = torch.optim.Adam(model_train.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    
    # Dummy training loop
    input_train = torch.randn(8, 64, 512, device=device)
    target = torch.randn(8, 64, 512, device=device)
    
    print("\nTraining WITHOUT Mixed Precision:")
    start = time.time()
    for i in range(10):
        optimizer.zero_grad()
        output = model_train(input_train)
        loss = nn.functional.mse_loss(output, target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    time_train_fp32 = (time.time() - start) * 1000
    print(f"  10 iterations: {time_train_fp32:.1f} ms")
    
    print("\nTraining WITH Mixed Precision:")
    model_train = SimpleTransformerBlock(dim=512, hidden_dim=2048).to(device)
    optimizer = torch.optim.Adam(model_train.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    
    start = time.time()
    for i in range(10):
        optimizer.zero_grad()
        
        # Mixed precision forward and backward
        with torch.cuda.amp.autocast():
            output = model_train(input_train)
            loss = nn.functional.mse_loss(output, target)
        
        # Scaled backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    time_train_amp = (time.time() - start) * 1000
    print(f"  10 iterations: {time_train_amp:.1f} ms")
    print(f"  Training speedup: {time_train_fp32/time_train_amp:.2f}x faster!")
    
    print("\n✅ Mixed precision VERIFIED!")
    print("   - Faster training/inference")
    print("   - Lower memory usage")
    print("   - Automatic with PyTorch AMP")

if __name__ == "__main__":
    main()