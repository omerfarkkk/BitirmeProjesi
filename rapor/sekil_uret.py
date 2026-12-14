"""Güz final raporunun bu klasörde üretilen şekilleri: sistem mimarisi, Gantt şeması,
SVM-CNN dolgu karşılaştırması. Girdiler rapor/kaynak/ altındaki deney çıktıları.

  python rapor/sekil_uret.py      # -> rapor/sekiller/
"""
import subprocess
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "sekiller"
SRC = HERE / "kaynak"
OUT.mkdir(exist_ok=True)


def mimari():
    dot = r'''
digraph G {
  graph [rankdir=TB, fontname="DejaVu Sans", fontsize=11, nodesep=0.35, ranksep=0.3, pad=0.15, newrank=true];
  node  [shape=box, style="rounded,filled", fontname="DejaVu Sans", fontsize=10, fillcolor="#eef3fb", color="#4a6fa5"];
  edge  [color="#555555", arrowsize=0.7, fontname="DejaVu Sans", fontsize=8];

  subgraph cluster_egitim {
    label="Eğitim ve deney hattı"; style="rounded,dashed"; color="#888888"; fontsize=11;
    veri   [label="Veri setleri\nESC-50 · UrbanSound8K\nFSD50K", shape=cylinder, fillcolor="#f4f4f4"];
    vy     [label="1. Veri Yönetimi\n4 sınıfa eşleme\nkayıt bazlı 5 kat\nmetadata.csv"];
    on     [label="2. Ön İşleme\n16 kHz mono · normalize\n2 sn (tekrar dolgusu)"];
    gur    [label="3. Gürültü Ekleme\n20 / 10 dB SNR\n(yalnızca test)", fillcolor="#fdf1e6", color="#c07a2c"];
    oz     [label="4. Öznitelik Çıkarma\nMFCC 160-B · log-Mel 64×101\ndiske önbellek"];
    egit   [label="5. Model Eğitimi\nSVM (MFCC) · CNN (log-Mel)\ndoğrulama katında seçim"];
    deg    [label="6. Değerlendirme\nmetrikler · karışıklık matrisi\nSNR–F1 · BK kontrolü"];
    veri -> vy -> on -> oz -> egit -> deg;
    on -> gur [style=dashed, label=" test katı"];
    gur -> oz [style=dashed];
    {rank=same; on; gur}
  }
  model [label="Kayıtlı model\n(svm_final / cnn_final)", shape=note, fillcolor="#fffbe6", color="#b59b00"];
  egit -> model;

  subgraph cluster_kullanim {
    label="Kullanım hattı (prototip)"; style="rounded,dashed"; color="#888888"; fontsize=11;
    kul  [label="Kullanıcı\nWAV dosyası", shape=ellipse, fillcolor="#f4f4f4"];
    ui   [label="8. Kullanıcı Arayüzü\n(Gradio, yerel)"];
    sin  [label="7. Sınıflandırma\naynı ön işleme ve\nöznitelik kodu"];
    sonuc[label="Sınıf · güven skoru\nolasılıklar · spektrogram", shape=box, fillcolor="#e9f6ec", color="#3c8d50"];
    kul -> ui -> sin -> sonuc;
  }
  model -> sin [label=" yükle"];
  {rank=same; veri; kul}
  {rank=same; egit; model}
}'''
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", "-o", str(OUT / "sekil_sistem_mimarisi.png")],
                   input=dot.encode(), check=True)


def gantt():
    # Ara rapordaki iş paketleri; İP-1 ve İP-2'nin bitmiş kısmı "tamamlandı" olarak gösterilir.
    today = date(2026, 12, 15)
    rows = [
        ("İP-1 Literatür ve gereksinim analizi", date(2026, 10, 1), date(2026, 11, 15), "done"),
        ("İP-2 Veri hazırlama ve ön işleme", date(2026, 11, 1), date(2027, 1, 15), "partial"),
        ("  2a Etiket dinleme kontrolü (cam, çığlık)", date(2026, 12, 15), date(2027, 1, 15), "plan"),
        ("  2b Güz final raporu ve sunumu", date(2026, 12, 15), date(2027, 1, 15), "plan"),
        ("İP-3 SVM ve CNN modellerinin geliştirilmesi", date(2027, 2, 1), date(2027, 3, 10), "plan"),
        ("  3a SVM hiperparametre aramasının genişletilmesi", date(2027, 2, 1), date(2027, 2, 20), "plan"),
        ("  3b CNN eğitim kararlılığı ve yanlış alarm", date(2027, 2, 1), date(2027, 3, 10), "plan"),
        ("İP-4 Gürültü testleri ve dayanıklılık", date(2027, 3, 11), date(2027, 3, 31), "plan"),
        ("İP-5 Prototip geliştirme ve raporlama", date(2027, 3, 20), date(2027, 4, 15), "plan"),
        ("  5a Prototip testleri (BK-9 – BK-12)", date(2027, 3, 25), date(2027, 4, 10), "plan"),
        ("  5b Bitirme II raporu", date(2027, 3, 20), date(2027, 4, 15), "plan"),
    ]
    colors = {"done": "#7a9cc6", "partial": "#7a9cc6", "plan": "#f0a35e"}
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for i, (name, s, e, st) in enumerate(rows):
        y = len(rows) - 1 - i
        sub = name.startswith("  ")
        h = 0.45 if sub else 0.7
        if st == "partial":
            ax.barh(y, (today - s).days, left=mdates.date2num(s), height=h, color=colors["done"])
            ax.barh(y, (e - today).days, left=mdates.date2num(today), height=h, color=colors["plan"])
        else:
            ax.barh(y, (e - s).days, left=mdates.date2num(s), height=h, color=colors[st],
                    alpha=0.75 if sub else 1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
    for t in ax.get_yticklabels():
        if not t.get_text().startswith("  "):
            t.set_fontweight("bold")
    ax.axvline(mdates.date2num(today), color="#c0392b", lw=1.2, ls="--")
    ax.text(mdates.date2num(today) + 2, len(rows) - 4.5, "rapor tarihi", color="#c0392b", fontsize=8, va="center")
    # Bağımlılıklar: İP-3 -> İP-4 -> İP-5 (prototip nihai modeli bekler)
    for (a, b) in [(4, 7), (7, 8)]:
        ya, yb = len(rows) - 1 - a, len(rows) - 1 - b
        xa = mdates.date2num(rows[a][2]); xb = mdates.date2num(rows[b][1])
        ax.annotate("", xy=(xb, yb + 0.3), xytext=(xa, ya - 0.3),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    AY = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{AY[mdates.num2date(x).month - 1]} {mdates.num2date(x).year}"))
    plt.setp(ax.get_xticklabels(), fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors["done"], label="Tamamlanan"), Patch(color=colors["plan"], label="Planlanan")],
              fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "sekil_gantt.png", dpi=200)
    plt.close(fig)


def dolgu_svm_cnn():
    order = ["zero", "repeat", "zero->repeat"]
    names = {"zero": "Sessizlik dolgusu", "repeat": "Tekrar dolgusu", "zero->repeat": "Sessizlikle eğit,\ntekrarla test"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, (model, f) in zip(axes, [("SVM (MFCC)", "svm_dolgu_per_fold.csv"), ("CNN (log-Mel)", "cnn_dolgu_per_fold.csv")]):
        d = pd.read_csv(SRC / f)
        for j, (col, lab) in enumerate([("dogruluk_dolgulu", "Dolgulu klipler"), ("dogruluk_dolgusuz", "Dolgusuz klipler")]):
            g = d.groupby("kosul")[col]
            m, s = g.mean().loc[order] * 100, g.std().loc[order] * 100
            x = np.arange(len(order)) + (j - 0.5) * 0.36
            ax.bar(x, m, 0.36, yerr=s, capsize=2, label=lab, color=["#4a6fa5", "#a5b8d6"][j])
            for xi, mi in zip(x, m):
                ax.text(xi, 52, f"{mi:.1f}", ha="center", va="bottom", fontsize=7,
                        color="white" if j == 0 else "#1d2b45")
        ax.set_xticks(range(len(order)), [names[o] for o in order], fontsize=8)
        ax.set_title(model, fontsize=10)
        ax.set_ylim(50, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test doğruluğu (%)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "sekil_dolgu_svm_cnn.png", dpi=200)
    plt.close(fig)


def gurultu():
    """Temiz / 20 dB / 10 dB: makro F1 ve tehlike duyarlılığı - yanlış alarm (std: örneklem, ddof=1)."""
    d = pd.read_csv(SRC / "gurultu_per_fold.csv")
    d["tehlike_duyarlilik"] = d[["recall_silah", "recall_cam", "recall_ciglik"]].mean(axis=1)
    order = ["temiz", "20dB", "10dB"]
    labels = ["Temiz", "20 dB", "10 dB"]
    style = {"svm": ("SVM (MFCC)", "#a5b8d6", "s"), "cnn": ("CNN (log-Mel)", "#2f5597", "o")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for m in ["cnn", "svm"]:
        name, col, mk = style[m]
        g = d[d.model == m].groupby("condition")
        for ax, key, ls, lab in [(a1, "macro_f1", "-", name),
                                 (a2, "tehlike_duyarlilik", "-", f"{name}: tehlike duyarlılığı"),
                                 (a2, "normal_false_alarm", "--", f"{name}: yanlış alarm")]:
            mean = g[key].mean().loc[order] * 100
            std = g[key].std().loc[order] * 100
            ax.errorbar(labels, mean, yerr=std, color=col, marker=mk, ls=ls, capsize=3, label=lab)
            if ax is a1:
                for x, v in zip(labels, mean):
                    ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(8, 4), fontsize=7, color=col)
    a1.set_ylabel("Makro F1 (%)"); a1.set_ylim(40, 95); a1.grid(alpha=0.3); a1.legend(fontsize=8)
    a1.set_title("Makro F1", fontsize=10)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#555555", ls="-", label="Tehlike duyarlılığı (ort.)"),
         Line2D([], [], color="#555555", ls="--", label="Yanlış alarm (normal→tehlike)"),
         Line2D([], [], color=style["cnn"][1], marker="o", ls="", label="CNN"),
         Line2D([], [], color=style["svm"][1], marker="s", ls="", label="SVM")]
    a2.set_ylabel("%"); a2.set_ylim(0, 100); a2.grid(alpha=0.3); a2.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    a2.set_title("Tehlike duyarlılığı ve yanlış alarm", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "sekil_gurultu_snr_f1.png", dpi=200)
    plt.close(fig)

    # CNN karışıklık matrisleri yan yana (değerlendirme modülünün ürettiği görüntüler)
    from PIL import Image
    ims = [Image.open(SRC / f) for f in ["cm_cnn_temiz.png", "cm_cnn_10dB.png"]]
    w, h = sum(i.width for i in ims), max(i.height for i in ims)
    out = Image.new("RGB", (w, h), "white")
    x = 0
    for i in ims:
        out.paste(i.convert("RGB"), (x, 0)); x += i.width
    out.save(OUT / "sekil_cm_cnn_temiz_10db.png")


if __name__ == "__main__":
    mimari()
    gantt()
    dolgu_svm_cnn()
    gurultu()
    print("sekiller ->", OUT)
