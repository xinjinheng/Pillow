import PIL
print(f"Pillow version: {PIL.__version__}")

# Test importing all new modules
try:
    from PIL import MultiSpectral
    print("✓ MultiSpectral imported successfully")
except Exception as e:
    print(f"✗ Failed to import MultiSpectral: {e}")

try:
    from PIL import ContentCompliance
    print("✓ ContentCompliance imported successfully")
except Exception as e:
    print(f"✗ Failed to import ContentCompliance: {e}")

try:
    from PIL import CollaborativeEdit
    print("✓ CollaborativeEdit imported successfully")
except Exception as e:
    print(f"✗ Failed to import CollaborativeEdit: {e}")

try:
    from PIL import PhysicalLighting
    print("✓ PhysicalLighting imported successfully")
except Exception as e:
    print(f"✗ Failed to import PhysicalLighting: {e}")

try:
    from PIL import ImageRetrieval
    print("✓ ImageRetrieval imported successfully")
except Exception as e:
    print(f"✗ Failed to import ImageRetrieval: {e}")

print("All import tests completed!")
