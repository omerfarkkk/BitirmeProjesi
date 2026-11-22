"""Kullanıcı Arayüzü Modülü (FG-7). Tamamen yerel çalışır; yüklenen ses hiçbir yere gönderilmez (FOG-4).

  python app.py      ->  http://127.0.0.1:7860
"""
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C
from src.classify import Classifier
from src.features import logmel

NAMES = {"silah": "Silah sesi", "cam": "Cam kırılması", "ciglik": "Çığlık", "normal": "Normal ortam sesi"}
_models = {}


def get_model(kind):
    if kind not in _models:
        _models[kind] = Classifier(kind)
    return _models[kind]


def run(audio_path, model_choice):
    if audio_path is None:
        return None, None, "Lütfen bir WAV dosyası yükleyin."
    kind = "cnn" if model_choice.startswith("CNN") else "svm"
    r = get_model(kind).predict(audio_path)
    S = logmel(r["waveform"])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
              extent=[0, C.CLIP_SECONDS, 0, C.N_MELS])
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("Mel bandı"); ax.set_title("Log-Mel spektrogram (işlenen 2 sn)")
    fig.tight_layout()
    label = r["label"]
    danger = label != "normal"
    msg = (f"### {'⚠️ ' if danger else ''}{NAMES[label]}\n"
           f"Güven: **%{100 * r['probs'][label]:.1f}** · Model: {kind.upper()} · Süre: {1000 * r['seconds']:.0f} ms")
    return {NAMES[c]: p for c, p in r["probs"].items()}, fig, msg


with gr.Blocks(title="Tehlikeli Ses Sınıflandırma") as demo:
    gr.Markdown("# Ortam Seslerinden Tehlikeli Olay Sınıflandırma\n"
                "Bir WAV dosyası yükleyin ve **Sınıflandır**'a basın. Dosya bilgisayarınızdan çıkmaz.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(type="filepath", label="Ses dosyası (WAV)", sources=["upload"])
            model = gr.Radio(["CNN (Log-Mel)", "SVM (MFCC)"], value="CNN (Log-Mel)", label="Model")
            btn = gr.Button("Sınıflandır", variant="primary")
        with gr.Column():
            result = gr.Markdown()
            probs = gr.Label(num_top_classes=4, label="Sınıf olasılıkları")
    spec = gr.Plot(label="Spektrogram")
    btn.click(run, [audio, model], [probs, spec, result])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
