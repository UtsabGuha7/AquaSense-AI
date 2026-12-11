from pathlib import Path
ROOT = Path(__file__).resolve().parent
SIZE = (224, 224)
CLASSES = {
    'trash': ['plastic', 'glass', 'metal', 'fishing_waste', 'no_trash'],
    'habitat': ['coral_reef', 'seagrass', 'rocky', 'sandy', 'muddy', 'open_water'],
}
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SEED = 42
