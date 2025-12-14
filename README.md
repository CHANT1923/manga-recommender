# manga-recommender
AI漫畫封面相似度推薦系統

## 功能介紹
- 使用者輸入任何漫畫名稱
- 系統自動從博客來抓取封面圖片
- 使用 ResNet50 深度學習模型提取視覺特徵
- 計算餘弦相似度，推薦視覺風格最相似的漫畫
- 點擊圖片直接跳轉博客來購買頁面

## 執行方式
1. 安裝套件：`pip install flask tensorflow numpy pillow requests`
2. 執行：`python app.py`
3. 瀏覽器打開 http://127.0.0.1:5000

## 網站截圖
https://images.plurk.com/1jidexyh5900ZOml1IP1fC.png
