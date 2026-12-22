"""Source-level accuracy reproduced from the saved notebooks and Drive CSVs."""

INTERNAL = (
    ("SVM", 91.5, 50.5, 60.5),
    ("SVM augmenté", 92.0, 91.0, 89.0),
    ("CNN", 56.5, 70.5, 50.0),
    ("ResNet18", 66.0, 94.5, 50.0),
    ("ResNet18 augmenté", 88.0, 86.0, 83.5),
    ("AASIST V2", 95.5, 96.5, 90.0),
    ("Wav2Vec2", 90.5, 95.0, 92.5),
    ("Fusion hybride", 99.0, 100.0, 99.5),
)
EXTERNAL = (
    ("AASIST V2", 51.0, 50.9, None),
    ("Wav2Vec2", 49.6, 48.9, None),
    ("Fusion hybride", 49.0, 49.9, None),
    ("AASIST multi-domaines", 52.5, 51.8, None),
)
