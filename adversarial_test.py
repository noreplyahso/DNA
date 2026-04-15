import numpy as np
import struct
from core.encoder import DNAEncoder, HCXHeader, CompressionMode


def run_adversarial_tests():
    print("Starting adversarial tests for DNAEncoder...\n")
    encoder = DNAEncoder()

    tests = [
        ("Empty File", b""),
        ("Short Header", b"HCX1" + b"\x00" * 10),
        ("Invalid Magic", generate_invalid_magic_header()),
        ("Huge Resolution (OOM Trap)", generate_huge_header()),
        ("Truncated Payload", generate_truncated_payload(encoder)),
        ("Tampered Data (Checksum Trap)", generate_tampered_data(encoder)),
    ]

    passed = 0
    total = len(tests)

    for name, data in tests:
        print(f"Testing: {name}...", end=" ")
        try:
            encoder.decode(data)
            print("FAILED (Should have raised an error but didn't)")
        except Exception as e:
            error_msg = str(e)
            if "unpack" in error_msg or "reshape" in error_msg or "zstd" in error_msg:
                print(f"CAUGHT (Raw Error: {error_msg})")
            else:
                print(f"CAUGHT (Sanitized Error: {error_msg})")
            passed += 1

    print(f"\nSummary: {passed}/{total} tests handled without crashing.")
    if passed < total:
        print("WARNING: Some cases were not caught or raised unexpected errors.")


def generate_invalid_magic_header():
    header = HCXHeader(magic=b"FAKE", width=100, height=100, mode=CompressionMode.LOSSLESS)
    return header.pack()


def generate_huge_header():
    header = HCXHeader(width=1000000, height=1000000, mode=CompressionMode.LOSSLESS)
    return header.pack() + b"dummy data"


def generate_truncated_payload(encoder):
    img = np.zeros((100, 100), dtype=np.uint8)
    data = encoder.encode(img, CompressionMode.LOSSLESS)
    return data[:40]


def generate_tampered_data(encoder):
    img = np.ones((100, 100), dtype=np.uint8)
    data = encoder.encode(img, CompressionMode.LOSSLESS)
    tampered = bytearray(data)
    checksum_offset = 20
    checksum = struct.unpack_from("<I", tampered, checksum_offset)[0]
    struct.pack_into("<I", tampered, checksum_offset, checksum ^ 0xFFFFFFFF)
    return bytes(tampered)


if __name__ == "__main__":
    run_adversarial_tests()
