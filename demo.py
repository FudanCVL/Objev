"""Quick start: select the objects a referring expression describes among candidate boxes of one image."""
from urllib.request import urlopen

from PIL import Image

from objev import Objev

model = Objev.from_pretrained("Objev-4B").cuda().eval()
image = Image.open(urlopen("http://images.cocodataset.org/train2014/COCO_train2014_000000140667.jpg"))
# Candidates from any detector or segmenter, as [x, y, w, h] boxes in pixels.
boxes = [[114, 291, 125, 232], [211, 345, 64, 178], [358, 0, 264, 523], [358, 200, 66, 170], [0, 300, 53, 136]]
question = ("guy wearing staff shirt. Select every offered object that this describes or asks for; "
            "select none if no offered object does.")
probabilities = model.score([image], question, options=[{"box": b} for b in boxes])
print([round(p, 3) for p in probabilities])
print("selected:", [i for i, p in enumerate(probabilities) if p >= 0.5])
