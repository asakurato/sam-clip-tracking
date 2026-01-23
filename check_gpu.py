import torch
import sys
import os

print(f"Python Version: {sys.version}")
print(f"Python Path: {sys.executable}")
print(f"PyTorch Version: {torch.__version__}")

# Check for build info
try:
    print(f"PyTorch CUDA version: {torch.version.cuda}")
    print(f"PyTorch HIP version: {getattr(torch.version, 'hip', 'None')}")
except:
    pass

print(f"CUDA/ROCm Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Properties: {torch.cuda.get_device_properties(i)}")
else:
    print("CUDA/ROCm not detected by PyTorch.")

# Check for DirectML
try:
    import torch_directml
    print("torch-directml: Found")
except ImportError:
    print("torch-directml: Not found")

# Check Environment Variables
print("\nEnvironment Variables:")
for key in ['HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION']:
    print(f"{key}: {os.environ.get(key, 'Not Set')}")
