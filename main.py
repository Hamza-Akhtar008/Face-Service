from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from utils import get_descriptor, compare_descriptors

app = FastAPI(title="Face Recognition Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------
# Generate face descriptor
# ------------------------
@app.post("/embed")
async def embed_face(image: UploadFile = File(...)):
    image_bytes = await image.read()
    descriptor = get_descriptor(image_bytes)

    if descriptor is None:
        return {"descriptor": None, "message": "No face found"}

    return {"descriptor": descriptor}


# ------------------------
# Compare descriptors
# ------------------------
@app.post("/compare")
async def compare_faces(payload: dict):
    d1 = payload.get("d1")
    d2 = payload.get("d2")

    if not d1 or not d2:
        return {"match": False, "distance": None}

    result = compare_descriptors(d1, d2)
    return result


# Health Check (optional)
@app.get("/")
def home():
    return {"status": "Face service running"}
