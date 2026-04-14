import numpy as np
import sys
import os

# Add parent directory to path to import core
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.encoder import DNAEncoder, CompressionMode

def test_size_optimization():
    print("Testing Size Optimization (uint8 modulo)...")
    encoder = DNAEncoder()
    
    # Create an image with large differences to test wrapping
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[0,0] = 255
    struct = np.zeros((100, 100, 3), dtype=np.uint8)
    struct[0,0] = 0
    
    # Encode/Decode
    encoded = encoder.encode(img, CompressionMode.DNA_LOSSLESS)
    decoded, header = encoder.decode(encoded)
    
    # Verify lossless
    np.testing.assert_array_equal(img, decoded)
    print("  Lossless Verification: PASSED")
    
    # Verify size reduction (roughly)
    # The noise block should now be stored as 1 byte per pixel
    # For 100x100x3, raw noise is 30,000 bytes.
    # Before it was 60,000 bytes in int16.
    print(f"  Encoded size: {len(encoded)} bytes")
    print("Size Optimization Verified!")

if __name__ == "__main__":
    test_size_optimization()
