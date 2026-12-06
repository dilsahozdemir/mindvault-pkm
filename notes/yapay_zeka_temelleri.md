# Yapay Zeka Temelleri ve Makine Öğrenmesi

## 1. Yapay Zeka (AI) Nedir?
Yapay Zeka (Artificial Intelligence), insan zekasını gerektiren görevleri (öğrenme, akıl yürütme, problem çözme, algılama ve dil anlama) yerine getirebilen bilgisayar sistemlerinin tasarlanmasıdır. John McCarthy 1956 yılında Dartmouth Konferansı'nda "Artificial Intelligence" terimini ilk kez kullanmıştır.

### Yapay Zeka Türleri
- **Dar Yapay Zeka (Narrow AI / Weak AI):** Belirli bir görevi yerine getirmek üzere tasarlanmış sistemlerdir (örneğin satranç motorları, sesli asistanlar, görüntü sınıflandırıcılar). Günümüzdeki tüm pratik yapay zeka uygulamaları bu gruba girer.
- **Genel Yapay Zeka (AGI - Artificial General Intelligence):** İnsan düzeyinde bilişsel esnekliğe sahip, her türlü entelektüel görevi öğrenebilen teorik sistemlerdir.
- **Süper Yapay Zeka (ASI):** İnsan zekasını tüm alanlarda geride bırakan varsayımsal zeka seviyesidir.

## 2. Makine Öğrenmesi (Machine Learning) Paradigmaları
Makine öğrenmesi, sistemlerin açıkça programlanmadan veriden örüntüler çıkararak kendini geliştirmesini sağlayan yapay zeka alt dalıdır.

### Denetimli Öğrenme (Supervised Learning)
Etiketli veri kümeleri (girdi-çıktı çiftleri) kullanılarak model eğitilir.
- **Sınıflandırma (Classification):** Ayrık kategorilere ayırma (ör. spam tespiti, hastalık teşhisi). Yaygın algoritmalar: Lojistik Regresyon, Destek Vektör Makineleri (SVM), Karar Ağaçları, Rastgele Orman (Random Forest).
- **Regresyon (Regression):** Sürekli sayısal değer tahmin etme (ör. ev fiyatı tahmini, sıcaklık öngörüsü). Yaygın algoritmalar: Doğrusal Regresyon, Ridge/Lasso Regresyon.

### Denetimsiz Öğrenme (Unsupervised Learning)
Etiketlenmemiş verilerdeki gizli yapıları ve kümeleri keşfetmek için kullanılır.
- **Kümeleme (Clustering):** Benzer veri noktalarını gruplama (ör. K-Means, DBSCAN, Hiyerarşik Kümeleme).
- **Boyut İndirgeme (Dimensionality Reduction):** Veri kaybını en aza indirerek özellik sayısını azaltma (ör. PCA - Temel Bileşenler Analizi, t-SNE).

### Pekiştirmeli Öğrenme (Reinforcement Learning)
Bir ajanın (agent) belirli bir ortamda (environment) deneme-yanılma yoluyla eylemler seçerek toplam ödülü (reward) maksimize etmeyi öğrendiği paradigmadır. Q-Learning ve Deep Q-Networks (DQN) temel algoritmalardandır.

## 3. Derin Öğrenme (Deep Learning) ve Sinir Ağları
Derin öğrenme, birden fazla gizli katmana (hidden layers) sahip Yapay Sinir Ağları (ANN) kullanarak veriden hiyerarşik temsiller öğrenir.
- **Aktivasyon Fonksiyonları:** Ağın doğrusal olmayan ilişkileri öğrenmesini sağlar (ReLU, Sigmoid, Tanh, Softmax).
- **Geri Yayılım (Backpropagation):** Kayıp fonksiyonunun (loss function) türevini zincir kuralı ile hesaplayarak ağırlıkları Gradyan İnişi (Gradient Descent) ile günceller.
- **CNN (Evrişimli Sinir Ağları):** Görüntü ve video işleme görevlerinde uzamsal özellikleri yakalamada etkilidir.
- **Transformer Mimarisi:** "Attention Is All You Need" (2017) makalesiyle tanıtılan Self-Attention mekanizması sayesinde Büyük Dil Modellerinin (LLM) temelini oluşturur.

## 4. Büyük Dil Modelleri (LLM) ve RAG Mimarisi
Büyük Dil Modelleri, milyarlarca parametre ile geniş metin derlemleri üzerinde eğitilir. Ancak **halüsinasyon** (uydurma bilgi üretme) ve **güncel bilgi eksikliği** gibi sınırlamalara sahiptir.

**Retrieval-Augmented Generation (RAG):**
1. Kullanıcı sorusu bir embedding modeli ile vektöre dönüştürülür.
2. Vektör veritabanında (ör. ChromaDB, FAISS) anlamsal olarak en yakın doküman parçaları (chunks) bulunur.
3. Bulunan bağlam (context) ile soru birleştirilerek LLM'e verilir; böylece model yalnızca güvenilir kaynaklara dayalı, kaynaklı (cited) yanıtlar üretir.
