from PIL import Image, ImageDraw, ImageFont
import glob
import cv2
import numpy as np
import os

# Initialize some settings
image_folder = r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\1\figures\Linreg_regular'
output_gif_path = r"C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\1\figures\Linreg_regular\animated_presentation.gif"
duration_per_frame = 1000  # milliseconds

# Collect all image paths
image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))
image_paths.sort()  # Sort the images to maintain sequence

# Initialize an empty list to store the images
frames = []

# Loop through each image file to add text and append to frames
for image_path in image_paths:
    img = Image.open(image_path)

    # Reduce the frame size by 50%
    img = img.resize((int(img.width * 0.5), int(img.height * 0.5)))

    # Create a new draw object after resizing
    draw = ImageDraw.Draw(img)

    # Text to display at top-left and bottom-right corners
    top_left_text = os.path.basename(image_path)  # Use os.path.basename for cross-platform compatibility
    bottom_right_text = "Add your text here to be displayed on Images"

    # Font settings
    font_path = "C:/Windows/Fonts/arial.ttf"  # Replace with the correct path for your system
    font_size = 20
    font = ImageFont.truetype(font_path, font_size)

    # Draw top-left text
    draw.text((10, 10), top_left_text, font=font, fill=(255, 255, 255))

    # Calculate the width and height of the bottom-right text using textbbox
    bbox = draw.textbbox((0, 0), bottom_right_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Calculate x, y position of the bottom-right text
    x = img.width - text_width - 10  # 10 pixels from the right edge
    y = img.height - text_height - 10  # 10 pixels from the bottom edge

    # Draw bottom-right text
    draw.text((x, y), bottom_right_text, font=font, fill=(255, 255, 255))

    frames.append(img)

# Initialize video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('animated_presentation.mp4', fourcc, 20.0, (frames[0].width, frames[0].height))

# Loop through each image frame
for img_pil in frames:
    # Convert PIL image to numpy array (OpenCV format)
    img_np = np.array(img_pil)

    # Convert RGB to BGR (OpenCV uses BGR instead of RGB)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Write frame to video
    out.write(img_bgr)

# Release the VideoWriter
out.release()

# Save frames as an animated GIF
frames[0].save(output_gif_path,
               save_all=True,
               append_images=frames[1:],
               duration=duration_per_frame,
               loop=0,
               optimize=True)
