import zstandard as zstd
import threading
import time

def test_concurrency():
    print("Testing thread-local ZstdDecompressor concurrency...")
    payload = b"test data" * 1000
    data = zstd.ZstdCompressor().compress(payload)
    
    errors = []
    errors_lock = threading.Lock()
    
    def task():
        decompressor = zstd.ZstdDecompressor()
        try:
            for _ in range(50):
                if decompressor.decompress(data) != payload:
                    raise ValueError("Round-trip mismatch")
        except Exception as e:
            with errors_lock:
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
