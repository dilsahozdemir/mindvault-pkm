# MindVault PKM — Yapay Zeka Destekli Kişisel Not Asistanı (RAG-based PKM)

Yerel diskte çalışan (local-first), **FastAPI + LangChain + ChromaDB** tabanlı, modern arayüzlü kişisel bilgi yönetimi (PKM) ve ders çalışma asistanı.

## Özellikler

### Klasik Dosya Yönetimi, Kullanıcı İzolasyonu & Yönetici Veri Yapısı
- **Kullanıcıya Özel Çalışma Alanı:** Her kullanıcı kendi hesabıyla giriş yapar; yüklenen `.pdf`, `.md`, `.txt` dosyaları ve ChromaDB vektör koleksiyonları yalnızca o kullanıcıya özel tutulur.
- **SQLite Yönetici Veri Yapısı (`data/mindvault.db`):** İlk kayıt olan kullanıcı (veya `.env`'deki `ADMIN_USERNAME`) Yönetici (Admin) rolü alır ve **Yönetici Paneli** sekmesinden tüm kullanıcıları, yüklenen dosyaları ve sistem aktivite kayıtlarını görüntüleyip yönetebilir.
- **Otomatik Tarama & Sürükle-Bırak Yükleme:** Kullanıcı klasörüne yüklenen `.txt`, `.md` ve `.pdf` dosyalarını otomatik işler ve parça sayısını günceller.
- **Akıllı Parçalama (Chunking) & Kalıcı Vektör DB:** Belgeleri 1000 karakterlik (200 karakter örtüşmeli) anlamlı parçalara böler, dosya adı ve sayfa/bölüm metadata'sı ile yerel `chroma_db/` klasörüne kaydeder.

### Generative AI Çalışma Araçları
- **RAG Sohbet (Kaynaklı Soru-Cevap):** Yalnızca kullanıcının kendi notlarına dayanarak yanıt üretir ve her yanıtın altında alıntı yapılan dosya ve bölüm/sayfa bilgisini gösterir.
- **Map-Reduce Tam Belge Özetleme:** Uzun PDF dosyalarının dahi tüm sayfalarını baştan sona tarayarak ana kavramları vurgulayan yapılandırılmış özet üretir.
- **Dengeli Flashcard & Quiz Stüdyosu:** Tüm sayfalara dengeli dağılan 20'ye kadar 3D Flashcard ve 15'e kadar çoktan seçmeli Quiz sorusu üretir.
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
