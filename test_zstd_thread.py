import zstandard as zstd
import threading
import time

def test_concurrency():
    print("Testing ZstdDecompressor concurrency...")
    data = zstd.ZstdCompressor().compress(b"test data" * 1000)
    decompressor = zstd.ZstdDecompressor()
    
    errors = []
    
    def task():
        try:
            for _ in range(50):
                decompressor.decompress(data)
        except Exception as e:
            errors.append(str(e))
            
    threads = [threading.Thread(target=task) for _ in range(10)]
    for t in threads: t.start()
    for t in threads: t.join()
    
    if errors:
        print(f"FAILED: Found {len(errors)} errors.")
        print(f"Sample error: {errors[0]}")
    else:
        print("PASSED: No errors found.")

if __name__ == "__main__":
    test_concurrency()
