import numpy as np
import sys
import os
import concurrent.futures
from core.encoder import DNAEncoder, CompressionMode

def stress_test():
    print("Running Thread-Safety Stress Test...")
    encoder = DNAEncoder()
    img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    
    # Pre-encode one to use as data
    encoded_data = encoder.encode(img, CompressionMode.DNA_LOSSLESS)
    
    def task(i):
        try:
            # Randomly encode or decode
            if i % 2 == 0:
                encoder.encode(img, CompressionMode.DNA_LOSSLESS)
            else:
                encoder.decode(encoded_data)
            return True
        except Exception as e:
            print(f"Task {i} failed: {e}")
            return False

    # Run 100 tasks with 20 threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(task, range(100)))
    
    if all(results):
        print("\nSTRESS TEST PASSED: All concurrent tasks completed without error!")
    else:
        print("\nSTRESS TEST FAILED: Some tasks encountered errors.")
        sys.exit(1)

if __name__ == "__main__":
    stress_test()
