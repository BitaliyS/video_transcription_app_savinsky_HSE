import os
import tempfile
import json
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
import google.generativeai as genai
import moviepy.editor as mp
from werkzeug.utils import secure_filename

# Загружаем переменные окружения из .env файла
def load_env_file():
    env_file = '.env'
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key] = value

load_env_file()

app = Flask(__name__)
CORS(app)

# Настройка Gemini AI
genai.configure(api_key=os.getenv('GEMINI_API_KEY', 'YOUR_GEMINI_API_KEY_HERE'))

# Настройки для загрузки файлов
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'wmv', 'mkv', 'webm', 'mp3', 'wav', 'm4a', 'aac', 'flac', 'ogg'}
MAX_FILE_SIZE = 600 * 1024 * 1024  # 600MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Создаем папку для загрузок если её нет
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_audio_from_video(video_path):
    """Извлекает аудио из видео файла"""
    try:
        # Создаем временный файл для аудио
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
            temp_audio_path = temp_audio.name
        
        # Извлекаем аудио используя moviepy
        video = mp.VideoFileClip(video_path)
        audio = video.audio
        
        # Получаем длительность видео
        duration = video.duration
        print(f"Длительность видео: {duration:.2f} секунд ({duration/60:.2f} минут)")
        
        # Если видео очень длинное (>60 минут), сжимаем аудио
        if duration > 3600:  # больше часа
            print("Видео длиннее часа, применяем сжатие аудио...")
            audio.write_audiofile(temp_audio_path, verbose=False, logger=None, 
                                bitrate="64k", ffmpeg_params=["-ac", "1"])  # моно, низкий битрейт
        else:
            audio.write_audiofile(temp_audio_path, verbose=False, logger=None)
        
        # Закрываем клипы
        audio.close()
        video.close()
        
        return temp_audio_path
    except Exception as e:
        raise Exception(f"Ошибка при извлечении аудио: {str(e)}")

def prepare_audio_file(file_path):
    """Подготавливает аудио файл для транскрибации"""
    try:
        # Проверяем, является ли файл аудио
        audio_extensions = {'mp3', 'wav', 'm4a', 'aac', 'flac', 'ogg'}
        file_ext = file_path.lower().split('.')[-1]
        
        if file_ext in audio_extensions:
            # Если это аудио файл, конвертируем в WAV для лучшей совместимости
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                temp_audio_path = temp_audio.name
            
            # Конвертируем аудио в WAV используя moviepy
            audio = mp.AudioFileClip(file_path)
            duration = audio.duration
            print(f"Длительность аудио: {duration:.2f} секунд ({duration/60:.2f} минут)")
            
            # Если аудио очень длинное (>60 минут), сжимаем
            if duration > 3600:  # больше часа
                print("Аудио длиннее часа, применяем сжатие...")
                audio.write_audiofile(temp_audio_path, verbose=False, logger=None, 
                                    bitrate="64k", ffmpeg_params=["-ac", "1"])  # моно, низкий битрейт
            else:
                audio.write_audiofile(temp_audio_path, verbose=False, logger=None)
            
            audio.close()
            return temp_audio_path
        else:
            # Если это видео файл, извлекаем аудио
            return extract_audio_from_video(file_path)
            
    except Exception as e:
        raise Exception(f"Ошибка при подготовке аудио: {str(e)}")

def transcribe_audio_with_gemini(audio_path):
    """Транскрибирует аудио используя Gemini AI"""
    try:
        # Проверяем размер аудио файла
        file_size = os.path.getsize(audio_path)
        print(f"Размер аудио файла: {file_size / 1024 / 1024:.2f} MB")
        
        # Инициализируем модель Gemini
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Загружаем аудио файл используя новый API
        print("Загружаем аудио файл в Gemini...")
        audio_file = genai.upload_file(audio_path, display_name="audio_for_transcription")
        
        # Ждем пока файл будет обработан
        import time
        print("Ожидаем обработки файла...")
        while audio_file.state.name == "PROCESSING":
            time.sleep(2)
            audio_file = genai.get_file(audio_file.name)
            print(f"Статус файла: {audio_file.state.name}")
        
        if audio_file.state.name == "FAILED":
            raise Exception("Не удалось загрузить аудио файл")
        
        print("Файл успешно обработан, начинаем транскрибацию...")
        
        # Улучшенный промпт для транскрибации
        prompt = """
        Пожалуйста, транскрибируйте этот аудиофайл ПОЛНОСТЬЮ от начала до конца и разделите текст по ролям говорящих.
        
        ВАЖНО: Транскрибируйте ВЕСЬ аудиофайл, включая конец записи. Не останавливайтесь на середине.
        
        Требования:
        1. Определите всех говорящих в аудио
        2. Для каждого говорящего создайте отдельную роль (например: "Спикер 1:", "Спикер 2:", "Ведущий:", "Гость:" и т.д.)
        3. Транскрибируйте весь текст точно от начала до конца
        4. Сохраните временные метки каждые 30-60 секунд
        5. Если есть фоновые звуки или музыка, отметьте их как [фоновая музыка] или [звуки]
        6. В конце добавьте [КОНЕЦ ЗАПИСИ] чтобы подтвердить полную транскрибацию
        7. Каждый новый спикер начинается с новой строки
        
        Формат вывода:
        [Время] Роль: Текст
        
        Пример:
        [00:00] Ведущий: Добро пожаловать на нашу программу
        [00:15] Гость: Спасибо за приглашение
        [35:30] Ведущий: На этом мы завершаем программу
        [КОНЕЦ ЗАПИСИ]
        """
        
        # Отправляем запрос к Gemini
        print("Отправляем запрос на транскрибацию...")
        response = model.generate_content([prompt, audio_file])
        
        # Подсчитываем статистику ответа
        char_count = len(response.text)
        word_count = len(response.text.split())
        print(f"Получен ответ длиной: {char_count} символов, {word_count} слов")
        
        # Проверяем лимиты (Gemini 2.5 Flash может выводить до ~1M токенов ≈ 750K слов)
        if word_count > 700000:
            print("⚠️  ВНИМАНИЕ: Ответ очень длинный, возможно превышение лимитов модели")
        elif word_count > 100000:
            print("ℹ️  Информация: Длинный ответ, но в пределах лимитов модели")
        
        # Удаляем временный аудио файл
        os.unlink(audio_path)
        
        return response.text
        
    except Exception as e:
        # Удаляем временный аудио файл в случае ошибки
        if os.path.exists(audio_path):
            os.unlink(audio_path)
        print(f"Ошибка при транскрибации: {str(e)}")
        raise Exception(f"Ошибка при транскрибации: {str(e)}")

@app.route('/')
def index():
    """Главная страница"""
    return send_from_directory('.', 'index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe_video():
    """Обработка загрузки и транскрибации видео"""
    try:
        # Проверяем наличие файла
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'Файл не найден'})
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Файл не выбран'})
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Неподдерживаемый формат файла'})
        
        # Сохраняем файл
        filename = secure_filename(file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(video_path)
        
        try:
            # Подготавливаем аудио (извлекаем из видео или конвертируем аудио)
            audio_path = prepare_audio_file(video_path)
            
            # Транскрибируем аудио
            transcription = transcribe_audio_with_gemini(audio_path)
            
            # Удаляем временный видео файл
            os.unlink(video_path)
            
            return jsonify({
                'success': True,
                'transcription': transcription,
                'filename': filename
            })
            
        except Exception as e:
            # Удаляем файлы в случае ошибки
            if os.path.exists(video_path):
                os.unlink(video_path)
            raise e
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health_check():
    """Проверка состояния сервиса"""
    return jsonify({'status': 'healthy', 'message': 'Сервис работает'})

if __name__ == '__main__':
    # Проверяем наличие API ключа
    if os.getenv('GEMINI_API_KEY') == 'YOUR_GEMINI_API_KEY_HERE':
        print("⚠️  ВНИМАНИЕ: Необходимо установить GEMINI_API_KEY в переменных окружения!")
        print("   Получите API ключ на: https://aistudio.google.com/app/apikey")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
