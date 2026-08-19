import torch
import time

def occupy_gpu_memory():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available():
        print("No GPU available!")
        return

    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    tensor_list = []
    total_memory = torch.cuda.get_device_properties(0).total_memory
    target_memory = 18 * 1024 * 1024 * 1024

    try:
        while True:
            chunk_size = 500 * 1024 * 1024
            current_allocated = torch.cuda.memory_allocated(0)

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

            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3
            print(f"Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nReleasing GPU memory...")
        del tensor_list
        torch.cuda.empty_cache()
        print("GPU memory released.")

if __name__ == "__main__":
    occupy_gpu_memory()
