import torch
import time
import argparse

def occupy_gpu_memory(device_idx=6, target_memory_gb=20):
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available():
        print("No GPU available!")
        return

    # 检查设备是否可用
    if not torch.cuda.is_available() or torch.cuda.device_count() <= device_idx:
        print(f"CUDA device {device_idx} not available!")
        return
    
    print(f"Using GPU: {torch.cuda.get_device_name(device_idx)}")
    print(f"Total memory: {torch.cuda.get_device_properties(device_idx).total_memory / 1024**3:.2f} GB")

    tensor_list = []
    total_memory = torch.cuda.get_device_properties(device_idx).total_memory
    target_memory = target_memory_gb * 1024 * 1024 * 1024

    try:
        while True:
            chunk_size = 500 * 1024 * 1024
            current_allocated = torch.cuda.memory_allocated(device_idx)

            if current_allocated + chunk_size > target_memory:
                print(f"Holding at {current_allocated / 1024**3:.2f} GB, waiting for more memory...")
                time.sleep(1)
                continue

            try:
                tensor = torch.zeros(chunk_size // 4, dtype=torch.float32, device=device)
                tensor_list.append(tensor)
            except torch.cuda.OutOfMemoryError:
                print(f"OOM caught, holding at {current_allocated / 1024**3:.2f} GB")
                time.sleep(1)
                continue

            allocated = torch.cuda.memory_allocated(device_idx) / 1024**3
            reserved = torch.cuda.memory_reserved(device_idx) / 1024**3
            print(f"Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nReleasing GPU memory...")
        del tensor_list
        torch.cuda.empty_cache()
        print("GPU memory released.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Occupy GPU memory')
    parser.add_argument('-d', '--device', type=int, default=6, help='CUDA device ID (default: 6)')
    parser.add_argument('-m', '--memory', type=float, default=10, help='Target memory in GB (default: 10)')
    args = parser.parse_args()
    
    occupy_gpu_memory(device_idx=args.device, target_memory_gb=args.memory)
