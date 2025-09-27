import argparse
import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

def collect_image_paths(input_path: str):
	input_path = Path(input_path)
	if input_path.is_dir():
		exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
		return [p for p in input_path.rglob("*") if p.suffix.lower() in exts]
	elif input_path.is_file():
		return [input_path]
	else:
		return []

def draw_box(image, box, label, color=(0, 200, 255)):
	x1, y1, x2, y2 = [int(v) for v in box]
	cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
	(text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
	y = max(y1 - 10, text_h + 5)
	cv2.rectangle(image, (x1, y - text_h - 6), (x1 + text_w + 6, y + baseline), color, -1)
	cv2.putText(image, label, (x1 + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

def main():
	parser = argparse.ArgumentParser(description="Обнаружение кошек на изображениях (YOLOv8 COCO).")
	parser.add_argument("--input", "-i", help="Путь к изображению или папке с изображениями")
	parser.add_argument("--out-dir", "-o", default="output_cats", help="Директория для сохранения разметки")
	parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности для детекции")
	parser.add_argument("--model", default="yolov8n.pt", help="Имя/путь модели YOLOv8 (COCO)")
	args = parser.parse_args()

	if not args.input:
		print("[ERROR] Укажите --input для запуска программы")
		parser.print_help()
		return

	# Загружаем модель
	model = YOLO(args.model)  # скачает автоматически при первом запуске
	
	# Собираем пути к изображениям
	image_paths = collect_image_paths(args.input)
	if not image_paths:
		print("[INFO] Изображений не найдено.")
		return

	os.makedirs(args.out_dir, exist_ok=True)
	total_images = 0
	total_cats = 0

	for img_path in image_paths:
		img = cv2.imread(str(img_path))
		if img is None:
			print(f"[WARN] Не удалось прочитать: {img_path}")
			continue

		results = model.predict(source=img, conf=args.conf, verbose=False)
		r = results[0]
		names = r.names  # словарь id->имя класса
		boxes = r.boxes

		cat_count = 0
		if boxes is not None and boxes.xyxy is not None:
			xyxy = boxes.xyxy.cpu().numpy()
			cls_ids = boxes.cls.cpu().numpy().astype(int)
			confs = boxes.conf.cpu().numpy()

			for box, cls_id, conf in zip(xyxy, cls_ids, confs):
				name = names.get(int(cls_id), str(cls_id))
				if name == "cat":
					cat_count += 1
					label = f"cat {conf:.2f}"
					draw_box(img, box, label, color=(0, 220, 0))

		out_path = Path(args.out_dir) / (Path(img_path).stem + "_cats.jpg")
		cv2.imwrite(str(out_path), img)
		print(f"[INFO] {img_path} -> найдено кошек: {cat_count} (сохранено: {out_path})")

		total_images += 1
		total_cats += cat_count

	print(f"[DONE] Обработано изображений: {total_images}, всего кошек: {total_cats}")

if __name__ == "__main__":
	main()