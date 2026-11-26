"""Canonical PlantVillage label space and its hierarchy.

The 38 PlantVillage classes decompose into 14 crop species and a binary
healthy/diseased axis. The platform evaluates at all three levels because an
extension officer needs "tomato + late blight", not "class 30".
"""
from __future__ import annotations

CLASS_NAMES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Display names used in reports and the API.
PRETTY_NAMES: dict[str, str] = {
    "Apple___Apple_scab": "Apple — Apple scab",
    "Apple___Black_rot": "Apple — Black rot",
    "Apple___Cedar_apple_rust": "Apple — Cedar apple rust",
    "Apple___healthy": "Apple — healthy",
    "Blueberry___healthy": "Blueberry — healthy",
    "Cherry_(including_sour)___Powdery_mildew": "Cherry — Powdery mildew",
    "Cherry_(including_sour)___healthy": "Cherry — healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Maize — Cercospora leaf spot",
    "Corn_(maize)___Common_rust_": "Maize — Common rust",
    "Corn_(maize)___Northern_Leaf_Blight": "Maize — Northern leaf blight",
    "Corn_(maize)___healthy": "Maize — healthy",
    "Grape___Black_rot": "Grape — Black rot",
    "Grape___Esca_(Black_Measles)": "Grape — Esca (black measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape — Leaf blight",
    "Grape___healthy": "Grape — healthy",
    "Orange___Haunglongbing_(Citrus_greening)": "Orange — Citrus greening",
    "Peach___Bacterial_spot": "Peach — Bacterial spot",
    "Peach___healthy": "Peach — healthy",
    "Pepper,_bell___Bacterial_spot": "Bell pepper — Bacterial spot",
    "Pepper,_bell___healthy": "Bell pepper — healthy",
    "Potato___Early_blight": "Potato — Early blight",
    "Potato___Late_blight": "Potato — Late blight",
    "Potato___healthy": "Potato — healthy",
    "Raspberry___healthy": "Raspberry — healthy",
    "Soybean___healthy": "Soybean — healthy",
    "Squash___Powdery_mildew": "Squash — Powdery mildew",
    "Strawberry___Leaf_scorch": "Strawberry — Leaf scorch",
    "Strawberry___healthy": "Strawberry — healthy",
    "Tomato___Bacterial_spot": "Tomato — Bacterial spot",
    "Tomato___Early_blight": "Tomato — Early blight",
    "Tomato___Late_blight": "Tomato — Late blight",
    "Tomato___Leaf_Mold": "Tomato — Leaf mold",
    "Tomato___Septoria_leaf_spot": "Tomato — Septoria leaf spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato — Spider mites",
    "Tomato___Target_Spot": "Tomato — Target spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato — Yellow leaf curl virus",
    "Tomato___Tomato_mosaic_virus": "Tomato — Mosaic virus",
    "Tomato___healthy": "Tomato — healthy",
}

CROP_OF: dict[str, str] = {}
DISEASE_OF: dict[str, str] = {}
for _cls in CLASS_NAMES:
    _crop, _, _disease = _cls.partition("___")
    CROP_OF[_cls] = _crop
    DISEASE_OF[_cls] = "healthy" if _disease == "healthy" else _disease

CROP_TO_DISPLAY: dict[str, str] = {
    "Apple": "Apple",
    "Blueberry": "Blueberry",
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Maize",
    "Grape": "Grape",
    "Orange": "Orange",
    "Peach": "Peach",
    "Pepper,_bell": "Bell pepper",
    "Potato": "Potato",
    "Raspberry": "Raspberry",
    "Soybean": "Soybean",
    "Squash": "Squash",
    "Strawberry": "Strawberry",
    "Tomato": "Tomato",
}

CROP_NAMES: list[str] = sorted(CROP_TO_DISPLAY.keys())
CROP_INDEX: dict[str, int] = {c: i for i, c in enumerate(CROP_NAMES)}

# Normalised crop key used by the climate risk layer (matches DISEASE_PROFILE).
def normalise_crop(crop: str) -> str:
    return {
        "Corn_(maize)": "Maize",
        "Pepper,_bell": "Pepper",
        "Cherry_(including_sour)": "Cherry",
    }.get(crop, crop)


def is_diseased(cls: str) -> bool:
    return DISEASE_OF[cls] != "healthy"


def class_index(cls: str) -> int:
    return CLASS_NAMES.index(cls)


def crop_index(cls: str) -> int:
    return CROP_INDEX[CROP_OF[cls]]
