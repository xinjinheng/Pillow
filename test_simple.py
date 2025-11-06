import sys
print(f"Python version: {sys.version}")

# Add src to path
sys.path.insert(0, 'src')

print("Trying to import PIL...")
try:
    import PIL
    print(f"✓ PIL imported successfully, version: {PIL.__version__}")
except Exception as e:
    print(f"✗ Failed to import PIL: {e}")
    import traceback
    traceback.print_exc()

print("Trying to import MultiSpectral...")
try:
    from PIL import MultiSpectral
    print("✓ MultiSpectral imported successfully")
except Exception as e:
    print(f"✗ Failed to import MultiSpectral: {e}")
    import traceback
    traceback.print_exc()
