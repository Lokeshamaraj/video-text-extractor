import json

with open("output/ocr_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    print(f"\n--- {item['timestamp']}s ---")
    print(item["text"])