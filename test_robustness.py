from PIL import Image, ImageGrab, robustness
print('Import successful')
print(f'Robustness module: {robustness}')
print(f'Robustness manager: {robustness.robustness_manager}')
print('Testing robustness decorator...')

@robustness.with_robustness
def test_function():
    print('Test function executed successfully')

test_function()
print('Test completed successfully')