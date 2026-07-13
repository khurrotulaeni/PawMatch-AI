import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def generate_cat_info(breed):

    prompt = f"""
Anda adalah asisten yang menjelaskan informasi ras kucing.

Jelaskan ras kucing {breed} dalam Bahasa Indonesia.

Format jawaban HARUS berupa HTML.

Gunakan struktur berikut:

<h3>🐾 Deskripsi</h3>
<p>...</p>

<h3>😺 Karakteristik</h3>
<ul>
<li>...</li>
<li>...</li>
<li>...</li>
</ul>

<h3>🛁 Cara Perawatan</h3>
<ul>
<li>...</li>
<li>...</li>
<li>...</li>
</ul>

<h3>🍖 Makanan yang Disarankan</h3>
<p>...</p>

<h3>❤️ Kesehatan</h3>
<p>...</p>

<h3>✨ Fakta Unik</h3>
<ul>
<li>...</li>
<li>...</li>
</ul>

PENTING:
- Jangan gunakan Markdown.
- Jangan gunakan ```html.
- Hanya keluarkan HTML saja.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.5,
        max_tokens=700
    )

    return response.choices[0].message.content