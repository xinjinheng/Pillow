import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    import PIL
    print(f"✓ PIL imported successfully, version: {PIL.__version__}")
except Exception as e:
    print(f"✗ Failed to import PIL: {e}")
    import traceback
    traceback.print_exc()

try:
    from PIL import MultiSpectral
    print("✓ MultiSpectral imported successfully")
except Exception as e:
    print(f"✗ Failed to import MultiSpectral: {e}")
    import traceback
    traceback.print_exc()

try:
    from PIL import ContentCompliance
    print("✓ ContentCompliance imported successfully")
except Exception as e:
    print(f"✗ Failed to import ContentCompliance: {e}")
    import traceback
    traceback.print_exc()

try:
    from PIL import CollaborativeEdit
    print("✓ CollaborativeEdit imported successfully")
except Exception as e:
    print(f"✗ Failed to import CollaborativeEdit: {e}")
    import traceback
    traceback.print_exc()

try:
    from PIL import PhysicalLighting
    print("✓ PhysicalLighting imported successfully")
except Exception as e:
    print(f"✗ Failed to import PhysicalLighting: {e}")
    import traceback
    traceback.print_exc()

try:
    from PIL import ImageRetrieval
    print("✓ ImageRetrieval imported successfully")
except Exception as e:
    print(f"✗ Failed to import ImageRetrieval: {e}")
    import traceback
    traceback.print_exc()

print("All tests completed!")
