"""Label definitions shared by every milestone (segmentation, cost mapping, planning)."""

CLASS_NAMES: tuple[str, ...] = ("soil", "bedrock", "sand", "big_rock")
NUM_CLASSES: int = len(CLASS_NAMES)  # label values 0..3
IGNORE_INDEX: int = 255  # AI4Mars "no label / null"; also used for rover body and >30 m pixels

# ImageNet statistics (the pretrained encoder expects them; grey NAVCAM images are replicated to 3 channels).
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Fixed categorical colours (validated for colour-vision deficiency; same order everywhere).
CLASS_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
