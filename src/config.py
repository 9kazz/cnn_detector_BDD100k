CLASS_NAMES = (
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motor",
    "bike",
    "traffic light",
    "traffic sign",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}

ANCHOR_SIZES = (
    (24, 40),
    (64, 36),
    (160, 96),
)
