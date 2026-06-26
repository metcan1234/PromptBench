# 🎯 PromptBench — LLM Prompt Değerlendirme Platformu

**PromptBench**, LLM prompt'larınızı otomatik olarak değerlendirmek, karşılaştırmak ve optimize etmek için geliştirilmiş production-quality bir sistemdir. Python backend + Streamlit frontend ile çalışır.

---

## ✨ Özellikler

### 🆕 Yeni Değerlendirme
- **5 farklı görev türü**: summarization, sentiment, qa, translation, code_generation
- Her görev için **5-6 test senaryosu** (Türkçe ve İngilizce)
- Özelleştirilebilir prompt şablonları (`{input}` placeholder)
- **4 temel metrik**: ROUGE-L, LLM Judge Skoru, Gecikme Süresi, Token Kullanımı
- Canlı ilerleme çubuğu ve test bazında detay raporu
- Görsel analiz: Bar chart, gecikme grafiği, token dağılımı

### 📊 Karşılaştırma
- Aynı anda **6 koşuya kadar** radar karşılaştırması
- Metrik bazında bar chart karşılaştırması
- Özet karşılaştırma tablosu

### 📜 Geçmiş
- Tüm değerlendirme kayıtları filtrelenebilir tablo
- Her koşunun detaylı test bazında incelemesi

### 📤 Dışa Aktar
- **CSV** formatında dışa aktarma
- **JSON** formatında dışa aktarma

### ⚙️ Yapılandırma
- Model seçimi: Claude Sonnet 4, Claude 3.5 Sonnet, Claude 3 Haiku
- Maksimum token ayarı (256-4096)
- Sidebar üzerinden kolay yönetim

---

## 📦 Kurulum

```bash
# 1. Repoyu klonlayın
git clone https://github.com/metcan1234/PromptBench.git
cd PromptBench

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. .env dosyasını düzenleyin
# ANTHROPIC_API_KEY=your-api-key-here
```

## 🚀 Çalıştırma

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresini açın.

## 🧪 Testler

```bash
python -m pytest tests/ -v
```

## 🏗️ Proje Yapısı

```
promptbench/
├── app.py                          # Streamlit arayüzü (3 sekme)
├── .env                            # API anahtarı (gitignore)
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Streamlit tema & sunucu ayarları
├── pyproject.toml                  # Python paket yapılandırması
├── requirements.txt                # Bağımlılıklar
├── README.md                       # Bu dosya
├── tasks/
│   └── examples.json               # 5 görev, toplam 27 test senaryosu
├── src/
│   ├── __init__.py
│   ├── config.py                   # Sabitler & environment
│   ├── llm_client.py               # Anthropic API wrapper
│   ├── metrics.py                  # ROUGE-L & LLM Judge
│   ├── storage.py                  # SQLite veritabanı
│   └── runner.py                   # Değerlendirme motoru
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py
│   └── test_runner.py
└── .github/
    └── workflows/
        └── ci.yml                  # GitHub Actions CI
```

## 🛠️ Teknolojiler

| Teknoloji | Kullanım |
|-----------|----------|
| **Python** 3.10+ | Ana dil |
| **Streamlit** | Frontend UI |
| **Anthropic SDK** | Claude API entegrasyonu |
| **ROUGE Score** | Metin benzerlik metriği |
| **Plotly** | Görselleştirme (radar, bar, scatter) |
| **Pandas** | Veri işleme |
| **SQLite** | Yerel veritabanı |
| **python-dotenv** | Ortam değişkenleri |
| **GitHub Actions** | CI/CD |

## 📈 Metrikler

### ROUGE-L
İstatistiksel metin benzerlik metriği. Çıktı ile beklenen metin arasındaki **en uzun ortak alt dizi (LCS)** oranını hesaplar.

### LLM Judge
Claude modelinin, çıktıyı **sadakat (faithfulness)** ve **kısalık (conciseness)** kriterlerine göre 1-10 arasında puanlaması.

### Gecikme Süresi
Her API çağrısının milisaniye cinsinden süresi.

### Token Kullanımı
Giriş ve çıkış token sayıları (Anthropic API üzerinden).

## 🤝 Katkıda Bulunma

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/yeni-ozellik`)
3. Değişikliklerinizi commit edin (`git commit -am 'Yeni özellik eklendi'`)
4. Branch'inizi push edin (`git push origin feature/yeni-ozellik`)
5. Pull Request açın

## 📄 Lisans

MIT License

---

<p align="center">
  <strong>🎯 PromptBench</strong> — LLM'lerinizi test edin, karşılaştırın, kazanın.
</p>