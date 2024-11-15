import os
import random
from PIL import Image, ImageDraw, ImageFont
import nltk
from nltk.corpus import words


import os
cwd = os.getcwd()
main_dir = os.path.join(cwd)
main_dir = os.path.abspath(main_dir)
import sys
sys.path.append(os.path.join(main_dir))

# Download NLTK words dataset if not already downloaded
nltk.download('words')

# Parameters
image_width, image_height = 256, 64
num_images = 100000
output_dir = r'data\external\DataSetForA5_4_2'

# Set up output directory
os.makedirs(output_dir, exist_ok=True)

# Load words
word_list = words.words()
random.shuffle(word_list)  # Shuffle to get random words

# Load a font (adjust path to a font file on your system, or use a built-in one if available)
try:
    font = ImageFont.truetype("arial.ttf", 30)  # Adjust font size as needed
except IOError:
    font = ImageFont.load_default()

# Generate images
for i in range(num_images):
    word = word_list[i % len(word_list)]  # Wrap around if not enough words

    # Create a blank white image
    image = Image.new('RGB', (image_width, image_height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    
    # Calculate text size and position
    bbox = draw.textbbox((0, 0), word, font=font)
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (image_width - text_width) // 2
    y = (image_height - text_height) // 2

    # Render text
    draw.text((x, y), word, font=font, fill=(0, 0, 0))

    # Save image
    image_path = os.path.join(output_dir, f"{i}_{word}.png")
    image.save(image_path)

    if i % 1000 == 0:
        print(f"Generated {i} images...")

print("Dataset generation complete.")