# -*- encoding: utf-8 -*-
"""
FunASR OBS 插件 - 实时语音识别（仅日志输出）

功能：
- 从默认麦克风捕获音频
- 使用 FunASR 进行实时语音识别
- 将识别结果输出到 OBS 日志

环境要求：
- Windows 11
- Python 3.11
- OBS Studio (配置 Python 路径)

依赖安装：
pip install pyaudio numpy funasr modelscope torch
"""

import obspython as obs
import sys
import os
import threading
import queue
import time
import numpy as np
from datetime import datetime

g_settings = None
g_is_running = False
g_audio_thread = None
g_asr_thread = None
g_audio_queue = None
g_model = None
g_vad_model = None
g_chunk_duration_ms = 100
g_sample_rate = 16000
g_channels = 1
g_sample_width = 2
g_enabled = False
g_model_name = "paraformer-zh"
g_vad_model_name = "fsmn-vad"


def script_description():
    return """
    <center><h2>FunASR 实时语音识别插件</h2></center>
    <p>从默认麦克风捕获音频，使用 FunASR 进行实时语音识别，将结果输出到 OBS 日志。</p>
    <p><b>依赖安装：</b></p>
    <code>pip install pyaudio numpy funasr modelscope torch</code>
    <p><b>首次使用：</b>模型会自动从 ModelScope 下载</p>
    """


def script_defaults(settings):
    obs.obs_data_set_default_bool(settings, "enabled", False)
    obs.obs_data_set_default_string(settings, "model_name", "paraformer-zh")
    obs.obs_data_set_default_string(settings, "vad_model_name", "fsmn-vad")
    obs.obs_data_set_default_int(settings, "chunk_duration_ms", 100)
    obs.obs_data_set_default_int(settings, "silence_threshold_ms", 500)


def script_properties():
    props = obs.obs_properties_create()
    
    obs.obs_properties_add_bool(props, "enabled", "启用实时识别")
    
    model_list = obs.obs_properties_add_list(
        props, "model_name", "ASR 模型", 
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(model_list, "中文通用 (paraformer-zh)", "paraformer-zh")
    obs.obs_property_list_add_string(model_list, "SenseVoice 多语言", "sensevoice-small")
    
    vad_list = obs.obs_properties_add_list(
        props, "vad_model_name", "VAD 模型",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(vad_list, "FSMN-VAD", "fsmn-vad")
    obs.obs_property_list_add_string(vad_list, "无 VAD (连续识别)", "none")
    
    obs.obs_properties_add_int(props, "chunk_duration_ms", "音频块时长 (毫秒)", 50, 500, 10)
    obs.obs_properties_add_int(props, "silence_threshold_ms", "静音检测阈值 (毫秒)", 200, 2000, 100)
    
    return props


def script_update(settings):
    global g_settings, g_enabled, g_model_name, g_vad_model_name, g_chunk_duration_ms
    
    g_settings = settings
    g_enabled = obs.obs_data_get_bool(settings, "enabled")
    g_model_name = obs.obs_data_get_string(settings, "model_name")
    g_vad_model_name = obs.obs_data_get_string(settings, "vad_model_name")
    g_chunk_duration_ms = obs.obs_data_get_int(settings, "chunk_duration_ms")
    
    log_info(f"设置已更新: enabled={g_enabled}, model={g_model_name}, vad={g_vad_model_name}")
    
    if g_enabled and not g_is_running:
        start_recognition()
    elif not g_enabled and g_is_running:
        stop_recognition()


def script_load(settings):
    log_info("FunASR 插件已加载")
    script_update(settings)


def script_unload():
    global g_enabled
    g_enabled = False
    stop_recognition()
    log_info("FunASR 插件已卸载")


def log_info(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    obs.script_log(obs.LOG_INFO, f"[FunASR] [{timestamp}] {message}")


def log_warning(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    obs.script_log(obs.LOG_WARNING, f"[FunASR] [{timestamp}] {message}")


def log_error(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    obs.script_log(obs.LOG_ERROR, f"[FunASR] [{timestamp}] {message}")


def load_models():
    global g_model, g_vad_model
    
    try:
        from funasr import AutoModel
        
        log_info(f"正在加载 ASR 模型: {g_model_name}")
        
        if g_model_name == "sensevoice-small":
            model_dir = "iic/SenseVoiceSmall"
        else:
            model_dir = "paraformer-zh"
        
        vad_mode = g_vad_model_name if g_vad_model_name != "none" else None
        
        g_model = AutoModel(
            model=model_dir,
            model_revision="v2.0.4",
            vad_model=vad_mode,
            vad_model_revision="v2.0.4",
            ncpu=4,
            device="cpu"
        )
        
        log_info(f"ASR 模型加载成功: {g_model_name}")
        
        if vad_mode:
            log_info(f"VAD 已启用: {g_vad_model_name}")
        else:
            log_info("VAD 已禁用，将使用连续识别模式")
        
        return True
        
    except ImportError as e:
        log_error(f"导入错误: {e}")
        log_error("请确保已安装依赖: pip install pyaudio numpy funasr modelscope torch")
        return False
    except Exception as e:
        log_error(f"模型加载失败: {e}")
        import traceback
        log_error(traceback.format_exc())
        return False


class AudioCaptureThread(threading.Thread):
    def __init__(self, audio_queue, chunk_size, sample_rate, channels, sample_width):
        super().__init__()
        self.audio_queue = audio_queue
        self.chunk_size = chunk_size
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self.running = True
        self.daemon = True
        
    def run(self):
        try:
            import pyaudio
            p = pyaudio.PyAudio()
            
            default_device = p.get_default_input_device_info()
            log_info(f"使用默认麦克风: {default_device['name']}")
            
            stream = p.open(
                format=p.get_format_from_width(self.sample_width),
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            log_info("音频捕获线程已启动")
            
            while self.running:
                try:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    self.audio_queue.put(data)
                except Exception as e:
                    log_warning(f"音频读取警告: {e}")
                    time.sleep(0.01)
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            log_info("音频捕获线程已停止")
            
        except ImportError:
            log_error("pyaudio 未安装，请运行: pip install pyaudio")
        except Exception as e:
            log_error(f"音频捕获错误: {e}")
            import traceback
            log_error(traceback.format_exc())
    
    def stop(self):
        self.running = False


class ASRProcessorThread(threading.Thread):
    def __init__(self, audio_queue, sample_rate, silence_threshold_ms=500, use_vad=True):
        super().__init__()
        self.audio_queue = audio_queue
        self.sample_rate = sample_rate
        self.silence_threshold_ms = silence_threshold_ms
        self.use_vad = use_vad
        self.running = True
        self.daemon = True
        
        self.audio_buffer = bytearray()
        self.speech_started = False
        self.silence_frames = 0
        
        self.chunk_ms = g_chunk_duration_ms
        self.chunk_samples = int(self.sample_rate * self.chunk_ms / 1000)
        self.silence_threshold_frames = int(silence_threshold_ms / self.chunk_ms)
        
    def run(self):
        global g_model
        
        log_info("ASR 处理线程已启动")
        
        while self.running:
            try:
                data = self.audio_queue.get(timeout=0.1)
                self.process_audio_chunk(data)
            except queue.Empty:
                continue
            except Exception as e:
                log_error(f"ASR 处理错误: {e}")
                import traceback
                log_error(traceback.format_exc())
        
        if len(self.audio_buffer) > 0:
            self.do_recognition()
        
        log_info("ASR 处理线程已停止")
    
    def process_audio_chunk(self, data):
        self.audio_buffer.extend(data)
        
        max_buffer_seconds = 5
        max_buffer_bytes = int(max_buffer_seconds * self.sample_rate * self.sample_width)
        
        if len(self.audio_buffer) >= max_buffer_bytes:
            self.do_recognition()
    
    def do_recognition(self):
        global g_model
        
        if len(self.audio_buffer) == 0:
            return
        
        try:
            audio_bytes = bytes(self.audio_buffer)
            
            audio_duration = len(audio_bytes) / self.sample_rate / self.sample_width
            if audio_duration < 0.3:
                self.audio_buffer = bytearray()
                return
            
            log_info(f"正在识别音频 (时长: {audio_duration:.2f}秒)")
            
            results = g_model.generate(
                input=audio_bytes,
                batch_size_s=300,
            )
            
            if results and len(results) > 0:
                text = results[0].get("text", "")
                if text:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log_info(f"识别结果: {text}")
                    print(f"[ASR] [{timestamp}] {text}")
                else:
                    log_info("识别结果为空 (可能是静音或噪音)")
            else:
                log_info("无识别结果")
                
        except Exception as e:
            log_error(f"识别错误: {e}")
            import traceback
            log_error(traceback.format_exc())
        finally:
            self.audio_buffer = bytearray()
    
    def stop(self):
        self.running = False


def start_recognition():
    global g_is_running, g_audio_thread, g_asr_thread, g_audio_queue
    
    if g_is_running:
        return
    
    log_info("正在启动实时识别...")
    
    if not load_models():
        log_error("模型加载失败，无法启动识别")
        return
    
    g_audio_queue = queue.Queue(maxsize=100)
    
    chunk_size = int(g_sample_rate * g_chunk_duration_ms / 1000)
    
    g_audio_thread = AudioCaptureThread(
        g_audio_queue,
        chunk_size=chunk_size,
        sample_rate=g_sample_rate,
        channels=g_channels,
        sample_width=g_sample_width
    )
    
    silence_threshold = obs.obs_data_get_int(g_settings, "silence_threshold_ms") if g_settings else 500
    use_vad = (g_vad_model_name != "none")
    
    g_asr_thread = ASRProcessorThread(
        g_audio_queue,
        sample_rate=g_sample_rate,
        silence_threshold_ms=silence_threshold,
        use_vad=use_vad
    )
    
    g_audio_thread.start()
    g_asr_thread.start()
    
    g_is_running = True
    log_info("实时识别已启动")


def stop_recognition():
    global g_is_running, g_audio_thread, g_asr_thread, g_audio_queue, g_model, g_vad_model
    
    if not g_is_running:
        return
    
    log_info("正在停止实时识别...")
    
    if g_audio_thread is not None:
        g_audio_thread.stop()
        g_audio_thread.join(timeout=2.0)
    
    if g_asr_thread is not None:
        g_asr_thread.stop()
        g_asr_thread.join(timeout=2.0)
    
    g_audio_queue = None
    g_audio_thread = None
    g_asr_thread = None
    g_model = None
    g_vad_model = None
    g_is_running = False
    
    log_info("实时识别已停止")
