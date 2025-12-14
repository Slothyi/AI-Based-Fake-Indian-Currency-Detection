from note_verifier import NoteVerifier
import sys

nv = NoteVerifier()

if len(sys.argv) < 2:
    print("Usage: python test_verifier.py <image_path>")
    exit()

path = sys.argv[1]
res = nv.verify(path)

print("\n=== VERIFICATION RESULT ===")
print(res)
