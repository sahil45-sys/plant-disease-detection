"""
Disease Prediction -> Display Disease Name and Suggested Treatment
--------------------------------------------------------------------
Maps a raw class label from the CNN (matching PlantVillage-style folder
names) to what gets displayed to the user: a readable name, the pathogen's
species, a severity tier, and a plain-language recommended action.

Add more entries here to match whatever classes your dataset/model uses —
the keys must exactly match the class folder names used in training.
"""

DISEASE_INFO = {
    "Tomato___Early_blight": {
        "name": "Early Blight",
        "species": "Alternaria solani",
        "severity": "moderate",
        "rec": "Remove affected lower leaves, improve airflow around the plant, "
               "and apply a copper-based fungicide on a 7-10 day cycle.",
    },
    "Tomato___Late_blight": {
        "name": "Late Blight",
        "species": "Phytophthora infestans",
        "severity": "severe",
        "rec": "Isolate the plant, remove infected tissue immediately, and apply "
               "a systemic fungicide. Late blight spreads fast in humid conditions.",
    },
    "Tomato___healthy": {
        "name": "Healthy Leaf",
        "species": "No pathogen detected",
        "severity": "healthy",
        "rec": "No action needed. Keep monitoring weekly, especially after rain.",
    },
    "Potato___Late_blight": {
        "name": "Late Blight",
        "species": "Phytophthora infestans",
        "severity": "severe",
        "rec": "Destroy infected foliage, avoid overhead watering, and apply a "
               "protectant fungicide before the next rain.",
    },
    "Potato___Early_blight": {
        "name": "Early Blight",
        "species": "Alternaria solani",
        "severity": "moderate",
        "rec": "Rotate crops next season, remove infected leaves, and treat with "
               "a chlorothalonil-based fungicide.",
    },
    "Potato___healthy": {
        "name": "Healthy Leaf",
        "species": "No pathogen detected",
        "severity": "healthy",
        "rec": "No action needed. Keep monitoring weekly.",
    },
    "Apple___Black_rot": {
        "name": "Black Rot",
        "species": "Botryosphaeria obtusa",
        "severity": "severe",
        "rec": "Prune out cankers and mummified fruit, and apply a fungicide "
               "during the growing season starting at bud break.",
    },
    "Apple___Apple_scab": {
        "name": "Apple Scab",
        "species": "Venturia inaequalis",
        "severity": "moderate",
        "rec": "Rake and destroy fallen leaves, and apply a fungicide spray "
               "program starting at green tip stage.",
    },
    "Apple___healthy": {
        "name": "Healthy Leaf",
        "species": "No pathogen detected",
        "severity": "healthy",
        "rec": "No action needed. Keep monitoring weekly.",
    },
    "Corn___Common_rust": {
        "name": "Common Rust",
        "species": "Puccinia sorghi",
        "severity": "moderate",
        "rec": "Plant rust-resistant hybrids next season and apply a foliar "
               "fungicide if pustules cover more than a few leaves.",
    },
    "Grape___Black_rot": {
        "name": "Black Rot",
        "species": "Guignardia bidwellii",
        "severity": "severe",
        "rec": "Remove mummified berries and infected leaves, and apply a "
               "fungicide starting right after bud break.",
    },
}


def get_disease_info(class_label: str) -> dict:
    """
    Looks up display info for a predicted class label. Falls back to a
    generic entry if the label isn't in the knowledge base yet, so the API
    never breaks on an unmapped class -- it just flags it for follow-up.
    """
    return DISEASE_INFO.get(class_label, {
        "name": class_label.replace("___", " - ").replace("_", " "),
        "species": "Unknown",
        "severity": "moderate",
        "rec": "This disease isn't in the local knowledge base yet. Add an "
               "entry for it in disease_info.py.",
    })
