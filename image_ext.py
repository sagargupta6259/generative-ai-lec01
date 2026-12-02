
from pypdf import PdfReader
from PIL import Image
from pytesseract import pytesseract
from pathlib import Path
from pdf2image import convert_from_path


path = Path("/Users/sagarkumargupta/Desktop/Datascience /Generative ai/lec01/simple pdf/scanned.pdf")


output_folder = Path("output/image")
output_folder.mkdir(parents=True, exist_ok=True)


reader = PdfReader(path)

print("Number of pages:", len(reader.pages))

print(f"Extracting image from {path} and saving to {output_folder}")


images = convert_from_path(path)


output_file = Path("output.txt")

with open(output_file, "w", encoding="utf-8") as file:

    for page_num, image in enumerate(images):

        print(f"Processing page {page_num + 1}")


        image_path = output_folder / f"page_{page_num + 1}.png"
        image.save(image_path, "PNG")

       
        extracted_text = pytesseract.image_to_string(image)

     
        file.write(f"\n--- Page {page_num + 1} ---\n")
        file.write(extracted_text)

        print("Extraction completed successfully!")
        print(f"Text saved to: {output_file}")
