import os
import re
import tempfile
import textwrap
import cv2
import numpy as np
import torch
import easyocr
from PIL import Image, ImageDraw, ImageFont
from pyrogram import Client, filters
from transformers import MarianMTModel, MarianTokenizer
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# 1. Environment Variables (GitHub Secrets se aayenge)
API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
BOT_TOKEN = os.environ["BOT_TOKEN"]
AUTHORIZED_USERS = {
    int(uid.strip())
    for uid in os.environ.get("AUTHORIZED_USERS", "").split(",")
    if uid.strip()
}

# Custom font ka path
FONT_PATH = os.environ.get("CUSTOM_FONT_PATH", "fonts/myfont.ttf")

# 2. Startup par models ek baar load karein (fast processing ke liye)
print("Loading EasyOCR (CPU)...")
ocr_reader = easyocr.Reader(["en"], gpu=False)

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
print(f"Loading translation model: {MODEL_NAME}...")
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
mt_model = MarianMTModel.from_pretrained(MODEL_NAME)
mt_model.eval()


def en_to_hinglish(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        translated = mt_model.generate(**inputs, max_new_tokens=256)
    hindi_dev = tokenizer.decode(translated[0], skip_special_tokens=True)

    # Devanagari Hindi ko Roman Hinglish me badalna
    roman = transliterate(hindi_dev, sanscript.DEVANAGARI, sanscript.ITRANS)
    roman = roman.replace("~", "n").replace(".", "").strip()
    return roman


def load_font(size: int):
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    fallback = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if os.path.exists(fallback):
        return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def fit_text_in_box(draw: ImageDraw.ImageDraw, text: str, box_w: int, box_h: int):
    max_font = max(12, min(42, int(box_h * 0.45)))
    min_font = 10

    for size in range(max_font, min_font - 1, -2):
        font = load_font(size)
        avg_char_w = max(1, size * 0.52)
        chars_per_line = max(4, int(box_w / avg_char_w))
        wrapped = "\n".join(textwrap.wrap(text, width=chars_per_line, break_long_words=True))

        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=2, align="center")
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if tw <= box_w and th <= box_h:
            return font, wrapped, tw, th

    font = load_font(min_font)
    chars_per_line = max(4, int(box_w / max(1, min_font * 0.52)))
    wrapped = "\n".join(textwrap.wrap(text, width=chars_per_line, break_long_words=True))
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=2, align="center")
    return font, wrapped, (bbox[2] - bbox[0]), (bbox[3] - bbox[1])


def process_manga_panel(input_path: str, output_path: str) -> int:
    img = cv2.imread(input_path)
    if img is None:
        return 0

    # 1. OCR se text aur coordinates nikalna
    results = ocr_reader.readtext(img, detail=1, paragraph=True)
    if not results:
        return 0

    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    bubbles = []

    for item in results:
        bbox, eng_text = item[0], item[1]
        if len(eng_text.strip()) < 2:
            continue

        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

        hinglish_text = en_to_hinglish(eng_text)
        x_min, y_min = int(pts[:, 0].min()), int(pts[:, 1].min())
        x_max, y_max = int(pts[:, 0].max()), int(pts[:, 1].max())
        bubbles.append((x_min, y_min, x_max, y_max, hinglish_text))

    # 2. Purana English text image se mitana (inpainting)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.dilate(mask, kernel, iterations=1)
    cleaned = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    # 3. Custom font ke saath Hinglish text add karna
    pil_img = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    for (x_min, y_min, x_max, y_max, text) in bubbles:
        pad = 4
        bx1 = max(0, x_min - pad)
        by1 = max(0, y_min - pad)
        bx2 = min(pil_img.width, x_max + pad)
        by2 = min(pil_img.height, y_max + pad)
        box_w = max(20, bx2 - bx1)
        box_h = max(20, by2 - by1)

        font, wrapped, tw, th = fit_text_in_box(draw, text, box_w, box_h)
        tx = bx1 + (box_w - tw) / 2
        ty = by1 + (box_h - th) / 2

        draw.multiline_text(
            (tx, ty),
            wrapped,
            font=font,
            fill=(0, 0, 0),
            align="center",
            spacing=2,
            stroke_width=2,
            stroke_fill=(255, 255, 255),
        )

    pil_img.save(output_path, format="JPEG", quality=92, optimize=True)
    return len(bubbles)


def is_authorized(_, __, message) -> bool:
    return bool(message.from_user and message.from_user.id in AUTHORIZED_USERS)


auth_filter = filters.create(is_authorized)

app = Client(
    "manga_sub_bot",
    api_id=API_ID,
    api_hash=API_HASH,
    bot_token=BOT_TOKEN,
    in_memory=True,
)


@app.on_message(filters.command("start") & auth_filter)
async def start_cmd(client, message):
    await message.reply_text(
        "Manga Hinglish Sub Bot ready hai!\n"
        "English manga panel (photo ya image document) bhejo—main text hata kar tumhare custom font me Hinglish sub lagake bhejunga."
    )


@app.on_message((filters.photo | filters.document) & auth_filter)
async def sub_manga(client, message):
    if message.document and not (message.document.mime_type or "").startswith("image/"):
        return

    status = await message.reply_text("OCR, text removal aur Hinglish typesetting chal raha hai...")

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "input.png")
        out_path = os.path.join(tmpdir, "output_hinglish.jpg")
        await message.download(file_name=in_path)

        count = process_manga_panel(in_path, out_path)
        if count == 0:
            await status.edit_text("Is image me koi readable English text bubble nahi mila.")
            return

        await message.reply_photo(
            photo=out_path,
            caption=f"Done! {count} text bubbles replace kiye gaye.",
        )
        await status.delete()


if __name__ == "__main__":
    print("Bot starting in polling mode...")
    app.run()
