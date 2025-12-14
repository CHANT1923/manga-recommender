from flask import Flask, render_template_string, request
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import re

app = Flask(__name__)

# 載入預訓練模型
model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

# 固定資料庫：10本知名漫畫（封面 + 購買連結）
database = [
    {"name": "航海王 ONE PIECE", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/023/67/0010236770.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010236770"},
    {"name": "火影忍者 NARUTO", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/013/86/0010138652.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010138652"},
    {"name": "進擊的巨人", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/049/70/0010497066.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010497066"},
    {"name": "死亡筆記本 DEATH NOTE", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/088/66/0010886660.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010886660"},
    {"name": "龍珠 DRAGON BALL", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/073/26/0010732641.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010732641"},
    {"name": "鋼之鍊金術師", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/026/07/0010260702.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010260702"},
    {"name": "BLEACH 死神", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/019/32/0010193224.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010193224"},
    {"name": "我的英雄學院", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/066/40/0010664014.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010664014"},
    {"name": "鬼滅之刃", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/077/46/0010774652.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010774652"},
    {"name": "東京喰種", "url": "https://im1.book.com.tw/image/getImage?i=https://www.books.com.tw/img/001/081/92/0010819253.jpg&w=348&h=348", "buy_link": "https://www.books.com.tw/products/0010819253"},
]

# 預計算資料庫特徵
def extract_features(img_url):
    try:
        response = requests.get(img_url, timeout=15)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
        img = img.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        features = model.predict(img_array, verbose=0)
        return features.flatten()
    except Exception as e:
        print(f"圖片載入失敗: {e}")
        return np.zeros(2048)

print("正在預計算資料庫特徵，請稍等...")
db_features = [extract_features(m["url"]) for m in database]
db_features = np.array(db_features)

# 餘弦相似度
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# 從博客來搜尋漫畫第一卷封面
def search_books(manga_name):
    query = requests.utils.quote(manga_name)
    search_url = f"https://search.books.com.tw/search/query/key/{query}/cat/BKA"
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(search_url, headers=headers, timeout=15)
        # 找第一本結果的商品頁
        match = re.search(r'/products/(\d{10})', resp.text)
        if match:
            pid = match.group(1)
            prod_url = f"https://www.books.com.tw/products/{pid}"
            # 抓商品頁的封面圖
            prod_resp = requests.get(prod_url, headers=headers, timeout=15)
            img_match = re.search(r'https://www.books.com.tw/img/001/.*?jpg', prod_resp.text)
            if img_match:
                img_url = "https://im1.book.com.tw/image/getImage?i=" + img_match.group(0) + "&w=348&h=348"
                return img_url, prod_url
    except:
        pass
    return None, None

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    input_name = ""
    input_cover = None
    input_buy_link = None

    if request.method == 'POST':
        input_name = request.form['manga_name'].strip()
        if input_name:
            # 搜尋輸入的漫畫
            cover_url, buy_link = search_books(input_name)
            if cover_url:
                input_cover = cover_url
                input_buy_link = buy_link
                
                # 提取輸入漫畫特徵
                query_feature = extract_features(cover_url)
                
                # 計算相似度
                similarities = []
                for i, feats in enumerate(db_features):
                    sim = cosine_similarity(query_feature, feats)
                    similarities.append((sim, i))
                
                similarities.sort(reverse=True)
                top5 = similarities[:5]
                
                for sim, idx in top5:
                    recommendations.append({
                        "name": database[idx]["name"],
                        "url": database[idx]["url"],
                        "buy_link": database[idx]["buy_link"],
                        "similarity": round(sim, 4)
                    })
            else:
                input_name += " （很抱歉，找不到這本漫畫的封面）"

    html_template = """
    <!DOCTYPE html>
    <html lang="zh-TW">
    <head>
        <meta charset="UTF-8">
        <title>博客來漫畫封面相似推薦</title>
        <style>
            body { font-family: Arial, sans-serif; background: #f0f8ff; padding: 20px; max-width: 1000px; margin: auto; }
            h1 { text-align: center; color: #333; }
            input[type=text] { padding: 12px; width: 400px; font-size: 18px; }
            button { padding: 12px 24px; font-size: 18px; background: #ff69b4; color: white; border: none; cursor: pointer; border-radius: 5px; }
            button:hover { background: #ff1493; }
            .gallery { display: flex; flex-wrap: wrap; justify-content: center; gap: 25px; margin-top: 30px; }
            .item { text-align: center; background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 220px; }
            .item img { width: 200px; height: 300px; object-fit: cover; border-radius: 8px; }
            .similarity { color: #666; font-size: 14px; margin-top: 8px; }
            a { text-decoration: none; color: inherit; }
            .input-section { text-align: center; margin: 40px 0; }
            .query-cover { text-align: center; margin: 30px 0; }
        </style>
    </head>
    <body>
        <h1>博客來漫畫封面相似度推薦系統</h1>
        <p style="text-align:center;">輸入任何漫畫名稱，我會自動找它的封面，然後推薦視覺風格最相似的漫畫！<br>點圖片直接去博客來購買～</p>
        
        <div class="input-section">
            <form method="post">
                <input type="text" name="manga_name" placeholder="例如：咒術迴戰、SPY×FAMILY、藍色監獄..." value="{{ input_name }}" required>
                <button type="submit">找相似漫畫！</button>
            </form>
        </div>
        
        {% if input_name and input_cover %}
        <div class="query-cover">
            <h2>你查詢的漫畫：{{ input_name }}</h2>
            <a href="{{ input_buy_link }}" target="_blank">
                <img src="{{ input_cover }}" style="width:240px; height:360px; object-fit:cover; border-radius:12px; box-shadow:0 6px 16px rgba(0,0,0,0.2);">
            </a>
            <p><a href="{{ input_buy_link }}" target="_blank">點我去博客來購買這本</a></p>
        </div>
        
        <h2 style="text-align:center;">推薦最相似的5本漫畫（相似度由高到低）</h2>
        <div class="gallery">
            {% for rec in recommendations %}
            <div class="item">
                <a href="{{ rec.buy_link }}" target="_blank">
                    <img src="{{ rec.url }}" alt="{{ rec.name }}">
                </a>
                <p><strong>{{ rec.name }}</strong></p>
                <p class="similarity">相似度: {{ rec.similarity }}</p>
            </div>
            {% endfor %}
        </div>
        {% endif %}
        
        <h3 style="text-align:center; margin-top:50px;">資料庫現有10本熱門漫畫（可直接點圖購買）</h3>
        <div class="gallery">
            {% for manga in database %}
            <div class="item">
                <a href="{{ manga.buy_link }}" target="_blank">
                    <img src="{{ manga.url }}" alt="{{ manga.name }}">
                </a>
                <p>{{ manga.name }}</p>
            </div>
            {% endfor %}
        </div>
    </body>
    </html>
    """
    return render_template_string(html_template, 
                                  input_name=input_name, 
                                  input_cover=input_cover, 
                                  input_buy_link=input_buy_link,
                                  recommendations=recommendations, 
                                  database=database)

if __name__ == '__main__':
    app.run(debug=True)