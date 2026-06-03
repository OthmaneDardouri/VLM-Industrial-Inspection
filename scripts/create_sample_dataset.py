from pathlib import Path
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent.parent / 'data' / 'sample_images'
out.mkdir(parents=True, exist_ok=True)

samples = [
    ('crack_panel.png', 'crack'),
    ('corrosion_edge.png', 'corrosion'),
    ('missing_bolt.png', 'missing bolt'),
]

for name, label in samples:
    img = Image.new('RGB', (512, 512), color=(220, 220, 220))
    draw = ImageDraw.Draw(img)
    draw.rectangle((60, 60, 452, 452), outline=(80, 80, 80), width=6)
    if label == 'crack':
        draw.line((120, 170, 230, 220, 280, 260, 390, 340), fill=(30, 30, 30), width=7)
    elif label == 'corrosion':
        draw.ellipse((250, 170, 380, 300), fill=(160, 90, 40))
    elif label == 'missing bolt':
        draw.rectangle((210, 210, 300, 300), outline=(40, 40, 40), width=5)
        draw.line((210, 210, 300, 300), fill=(180, 30, 30), width=5)
        draw.line((300, 210, 210, 300), fill=(180, 30, 30), width=5)
    draw.text((80, 470), label, fill=(20, 20, 20))
    img.save(out / name)
