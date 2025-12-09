# Использование синтетических данных (для тестирования)
python model/train.py --data_dir dummy_data --use_synthetic --epochs 1 --batch_size 8

# Обучение на реальных данных
python model/train.py --data_dir ../dataset/train --save_path ../dataset/model.pt --epochs 10 --batch_size 16

# Базовое тестирование
python model/test.py --model_path ../dataset/model.pt

# Тестирование с визуализацией
python model/test.py --model_path ../dataset/model.pt --visualize --save_audio --num_tests 5

# Тестирование с конкретным текстом
python model/test.py --model_path ../dataset/model.pt --text "привет мир" --visualize

# Обучение на CPU
python model/train.py --data_dir ../dataset/train --device cpu --epochs 5

# Обучение с большим словарем
python model/train.py --data_dir ../dataset/train --vocab_size 200 --n_mels 128

# Продолжение обучения с чекпоинта
python model/train.py --data_dir ../dataset/train --resume checkpoints/best_model.pt --epochs 10

# Конвертация датасета
python model/convert_dataset.py --input_dir dataset/train --output_dir tts_converted --config dataset/train/vits_config.json

# Обучение модели
python model/train.py --train_dir "tts_converted/train" --val_dir "tts_converted/val" --vocab_path "tts_converted/vocab.json" --epochs 50 --batch_size 8 --save_path "model.pt"