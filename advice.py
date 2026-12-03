"""Basic treatment and prevention advice for the predicted disease.

This is general guidance only. For exact pesticide names and doses, farmers
should consult their local agriculture officer or Krishi Vigyan Kendra (KVK).
"""

HEALTHY_TEXT = (
    "The leaf looks healthy. Keep monitoring the crop regularly, water at the "
    "base of the plant, and keep the field clean."
)

GENERIC_TEXT = (
    "Remove and destroy badly infected leaves, avoid overhead watering, keep "
    "good spacing for air flow, and rotate crops. Ask your local agriculture "
    "officer for the right treatment for this disease."
)

# keyword (lowercase, found in the class name) -> advice
ADVICE = {
    "late blight": "Fungus-like disease that spreads fast in cool, wet weather. Remove infected plants, avoid wet leaves at night, and use a recommended fungicide early.",
    "early blight": "Fungal disease with brown rings on older leaves. Remove affected leaves, mulch the soil, rotate crops and use a recommended fungicide if it spreads.",
    "bacterial spot": "Bacterial disease that spreads by water splash. Use disease-free seed, avoid overhead irrigation, remove infected leaves and ask for a copper-based spray.",
    "leaf mold": "Occurs in high humidity. Improve ventilation, reduce leaf wetness and remove infected leaves.",
    "septoria": "Small spots with dark edges on leaves. Remove lower infected leaves, mulch, rotate crops and use a recommended fungicide.",
    "spider mites": "Tiny pests that suck sap. Spray water on the underside of leaves, encourage natural predators and use a recommended miticide if severe.",
    "target spot": "Fungal spots with ring patterns. Remove infected leaves, improve air flow and use a recommended fungicide.",
    "mosaic virus": "Viral disease with no cure. Remove and destroy infected plants, control insects, and disinfect tools and hands.",
    "yellow leaf curl": "Virus spread by whiteflies. Control whiteflies, remove infected plants and use resistant varieties.",
    "powdery mildew": "White powdery growth on leaves. Improve air flow, avoid excess nitrogen and use a recommended fungicide such as sulfur-based products.",
    "common rust": "Rust-coloured pustules on leaves. Plant resistant hybrids and apply a recommended fungicide if infection is early and heavy.",
    "northern leaf blight": "Long grey-green lesions on maize leaves. Use resistant varieties, rotate crops and manage crop residue.",
    "cercospora": "Grey leaf spot fungus. Rotate crops, manage crop residue and use a recommended fungicide if severe.",
    "gray leaf spot": "Grey leaf spot fungus. Rotate crops, manage crop residue and use a recommended fungicide if severe.",
    "apple scab": "Dark scabby spots on leaves and fruit. Rake and destroy fallen leaves, prune for air flow and use a recommended fungicide in spring.",
    "black rot": "Fungal disease causing dark spots and rotting fruit. Remove mummified fruit and infected parts, prune for air flow and use a recommended fungicide.",
    "cedar apple rust": "Orange-yellow spots on leaves. Remove nearby juniper or cedar hosts if possible and use a recommended fungicide in spring.",
    "leaf scorch": "Leaf edges turn brown. Remove infected leaves, avoid overhead watering and keep plants well spaced.",
    "esca": "Grapevine trunk disease. Prune and burn infected wood, and protect pruning wounds.",
    "leaf blight": "Brown patches on leaves. Remove infected leaves, avoid overhead watering and use a recommended fungicide.",
    "haunglongbing": "Citrus greening spread by psyllid insects, with no cure. Remove infected trees and control psyllids.",
    "citrus greening": "Citrus greening spread by psyllid insects, with no cure. Remove infected trees and control psyllids.",
}


def get_advice(class_name: str) -> str:
    name = class_name.lower().replace("_", " ")
    if "healthy" in name:
        return HEALTHY_TEXT
    for keyword, text in ADVICE.items():
        if keyword in name:
            return text
    return GENERIC_TEXT
