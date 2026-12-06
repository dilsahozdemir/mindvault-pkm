# MindVault PKM — Yapay Zeka Destekli Kişisel Not Asistanı (RAG-based PKM)

Yerel diskte çalışan (local-first), **FastAPI + LangChain + ChromaDB** tabanlı, modern arayüzlü kişisel bilgi yönetimi (PKM) ve ders çalışma asistanı.

## Özellikler

### Klasik Dosya Yönetimi & İndeksleme Motoru
- **Otomatik Tarama & Sürükle-Bırak Yükleme:** `notes/` klasöründeki `.txt`, `.md` ve `.pdf` dosyalarını otomatik tarar veya web arayüzünden sürükle-bırak ile yükler.
- **Akıllı Parçalama (Chunking) & Kalıcı Vektör DB:** Belgeleri 1000 karakterlik (200 karakter örtüşmeli) anlamlı parçalara böler, dosya adı ve sayfa/bölüm metadata'sı ile yerel `chroma_db/` klasörüne kaydeder.
- **Dosya Yönetimi:** Sol panelden dosyaları önizleme, silme ve tek tıkla yeniden indeksleme (Re-index).

### Generative AI Çalışma Araçları
- **RAG Sohbet (Kaynaklı Soru-Cevap):** Yalnızca yüklenen notlarınıza dayanarak yanıt üretir ve her yanıtın altında alıntı yapılan dosya ve bölüm/sayfa bilgisini gösterir.
- **Tek Tıkla Özetleme:** Seçilen tek bir notu veya tüm notları ana kavramları vurgulayan yapılandırılmış maddeler halinde özetler.
- **Etkileşimli Flashcard (Çalışma Kartları):** 3D dönen kart animasyonu ile kavram–açıklama çalışma kartları üretir.
- **Çoktan Seçmeli Quiz:** Notlarınızdan otomatik test soruları üretir, anında doğrulama, skor takibi ve açıklama sunar.
- **Esnek API Desteği (veya Anahtarsız Çevrimdışı Mod):** Varsayılan olarak Gemini (`gemini-3.5-flash-lite` & `gemini-embedding-001`) kullanır; OpenAI (`gpt-4o-mini` & `text-embedding-3-small`) ve hiçbir API anahtarı gerektirmeyen **Çevrimdışı (Anahtarsız)** yerel mod da dahildir. API anahtarını `.env` dosyasından veya doğrudan arayüzdeki Ayarlar modalından girebilirsiniz.

## Kurulum ve Çalıştırma

1. Sanal ortam oluşturun ve bağımlılıkları yükleyin:
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. (İsteğe bağlı) `.env.example` dosyasını `.env` olarak kopyalayıp API anahtarınızı ekleyin (veya uygulamayı başlattıktan sonra arayüzdeki Ayarlar butonundan girin).

3. Sunucuyu başlatın:
```bash
uvicorn backend.main:app --reload --port 8000
```

4. Tarayıcınızda `http://127.0.0.1:8000` adresini açın.
