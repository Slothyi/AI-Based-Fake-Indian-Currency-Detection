# app.py
import os
from pathlib import Path
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn


from note_verifier import NoteVerifier

BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "tmp_uploads"
TMP_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Currency Note Verifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate verifier once at startup
verifier = NoteVerifier()

@app.post("/verify")
async def verify_note(file: UploadFile = File(...)):
    # Save to temp file
    try:
        tmp_path = TMP_DIR / file.filename
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")
    finally:
        try:
            file.file.close()
        except Exception:
            pass

    # Run verification
    try:
        result = verifier.verify(str(tmp_path))
    except Exception as e:
        # Clean up file
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Verification failed: {e}")

    # Optionally remove temp file
    try:
        tmp_path.unlink(missing_ok=True)
    except Exception:
        pass

    return JSONResponse(result)


if __name__ == "__main__":
    # Launch with: python app.py  (or use gunicorn/uvicorn externally)
    uvicorn.run(app, host="0.0.0.0", port=8000)
