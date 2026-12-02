from pypdf import PdfReader
from PIL import Image

reader = PdfReader("/Users/sagarkumargupta/Desktop/Datascience /Generative ai/lec01/simple pdf/digital.pdf")

print(len(reader.pages))

for page in reader.pages:
    text = page.extract_text()
    print(text)