# secure-clinical-llm: tahlil raporlarını yapay zekâyla açıklamak, hasta verisi hastaneden çıkmadan

[![tests](https://github.com/yagmurtncr/secure-clinical-llm/actions/workflows/tests.yml/badge.svg)](https://github.com/yagmurtncr/secure-clinical-llm/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

[English](README.md) · **Türkçe**

## Bu nedir?

Tahlil raporlarını okumak zordur; bir dil modeli bunları sade bir dille açıklayabilir. Ama hastaneler hasta verisini bir bulut servisine gönderemez ve iyi bir model için yeterince büyük tek bir GPU'ya da nadiren sahiptir. Bu proje güçlü bir açık modeli **hastanenin içinde, sıradan makinelere bölerek** çalıştırıyor; isimleri ve kimlik numaralarını model hiçbir şey görmeden **önce** siliyor ve her cevabı klinisyene ulaşmadan önce raporla karşılaştırarak denetliyor.

- **Kimlik sızmıyor:** ince ayarlı klinik isim dedektörüyle, daha önce görülmemiş **1.000 test belgesinin hiçbirinde** hasta kimliği sızmadı.
- **Uydurma yüksek / düşük iddiası yok:** değerler kodla işaretlendiği için yanlış "yüksek/düşük" ifadeleri **%36'dan %0'a** indi.
- **Bölünse de aynı cevap:** 3 makineye bölünmüş model, tam modelle birebir aynı çıktıyı üretiyor; şifreli bağlantılar küçük bir CPU testinde belirteç başına yalnızca yaklaşık 17 ms ekliyor.

![Bir tahlil raporu güvenle nasıl açıklanır](docs/images/how_it_works_tr.svg)

> Hastaneler hasta verisini bulut tabanlı bir dil modeline gönderemez ve 7-8 milyar parametreli bir model için yeterli tek bir GPU'ya nadiren sahiptir. Bu proje güçlü bir açık modeli (varsayılan: Qwen2.5-7B-Instruct) sıradan makinelerde çalıştırır, kimlik bilgilerini güvenilir bir ağ geçidinde tutar ve bunun maliyetini ölçer. Aşağıdaki her iddia bir test ya da yeniden üretilebilir bir deneyle destekleniyor; tasarımın korumayı bıraktığı yerleri gösterenler dahil.

## Tasarım kararları

| Karar | Neden |
|---|---|
| **Ağ geçidi gömme katmanını ve çıktı başlığını tutar; düğümler yalnızca orta katmanları** | Hiçbir düğüm belirteç kimliklerini ya da çıktıyı görmez. Bu tek başına gizlilik sağlamaz: deney 3, gizli durumların neredeyse tamamen geri okunabildiğini gösteriyor. |
| **Her düğüm yalnızca kendi ağırlıklarını yükler** | 3 düğümlü kurulumda makine başına ağırlıkların ~1/3'ü gerekir. |
| **Oturuma göre düğüm başına KV önbelleği** | Kod çözme artımlıdır; her adımda tüm istem yeniden çalıştırılmaz. |
| **Kimlik doğrulamalı X25519 el sıkışması + sayaçlı AES-256-GCM** | Her kanal için taze anahtar, kurcalama tespiti, tekrar saldırısına karşı koruma; küme sırrı olmayan makineler reddedilir. |
| **Kimlik bilgileri gömmeden *önce* maskelenir, kod çözmeden *sonra* geri konur** | Gizli durumlar geri çevrilebildiği için (aşağıda ölçüldü) kimlikler modele hiç girmemeli. `[AD_1]` gibi yer tutucular üretimden sağ çıkar ve ağ geçidinde geri eşlenir. |
| **Tahlil işaretleri kodla hesaplanır ve modele verilir** | Model açıklar; aralık hesabı yapmaz. Etkisi aşağıdaki ablasyonda ölçüldü. |
| **Yapılandırılmış cevaplar: model açıklar, kod gösterir** | Hastaya gösterilen değer, aralık ve yüksek/düşük durumu tahlil ayrıştırıcısından gelir; uydurulamaz. Denetleyicinin işaretlediği cümleler çıkarılır. |
| **Her cevapta dayanak denetimi** | Raporda olmayan sayıları ve referans aralığıyla çelişen yüksek/düşük ifadelerini işaretler. |
| **Kapalı kalan gizlilik kapısı** | Maskelenmiş metinde hâlâ kimlik gibi görünen bir şey varsa gönderimi reddeder. |

Tam tehdit modeli ve bu tasarımın neye karşı **korumadığı** (İngilizce): [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Öne çıkan sonuçlar

Tüm sayılar [`eval/`](eval/) içindeki betiklerle yeniden üretilebilir; ham çıktılar [`results/`](results/) klasöründe.

### Kimlik maskelemenin garantiye dönüşmesi

![En az bir hasta kimliği sızdıran belgeler](docs/images/leak_tr.svg)

Bir düğüme giren her şey geri okunabildiği için gizlilikte asıl soru şu: **bir kimlik düğümlere maskelenmeden ne sıklıkla ulaşıyor?** Temel Türkçe NER modeli, eğitim şablonlarından 2.000 belgeyle CPU'da ince ayarlandı (1 dönem, 15 dakika). Görülmemiş şablon ve isimlerle 1.000 belgede ince ayarlı klinik NER, isimlerin tamamını yakaladı ve hiçbir belge kimlik sızdırmadı (%95 güven aralığı [0, 0,38]).

### Kodla hesaplanan işaretler uydurmayı azaltıyor mu?

![Cevaplarda yanlış yüksek / düşük iddiaları](docs/images/flags_tr.svg)

| | Kodla hesaplanan işaretlerle | İşaretsiz (model aralıkları kendisi okur) |
|---|---|---|
| Yanlış yüksek / düşük / normal iddiaları | **0 / 130** | 8 / 22 = %36 |
| Cevap başına denetlenebilir durum iddiası | **2,6** | 0,44 |
| Raporda olmayan bir sayı içeren cevaplar | %6 | %18 |

### Bölünmüş çıkarım birebir aynı

Bölünmüş hat, Llama ve Qwen2 mimarileri için 1-3 parçayla tam modele karşı test edildi: logit'ler 1e-5 hassasiyetle eşleşiyor, açgözlü çıktılar belirteç belirteç aynı; hem tek süreçte hem şifreli HTTP üzerinden.

### Kimlik tespiti (sentetik test setleri)

| Set | Düzenli ifadeler + doğrulayıcılar | + Türkçe BERT NER |
|---|---|---|
| Standart, mikro F1 | 0,975 | **0,997** |
| Zorlayıcı set, düzeltmelerden sonra, mikro F1 | 0,870 | **0,987** |

*Not:* her iki set de sentetiktir ve dedektörün yazarı tarafından üretilmiştir; gerçek hastane raporlarındaki başarım değil, bir üst sınır ve gerileme testi olarak okunmalı.

### Meraklı bir düğüm ne görür?

Basit bir doğrusal saldırgan, herhangi bir düğümden ve herhangi bir derinlikte raporun **~%97'sini** geri okuyabiliyor. Modeli bölmek bir gizlilik mekanizması değil, bir dağıtım tercihidir (küçük GPU'ları birleştirmek, hiçbir düğümün belirteç ya da cevap tutmaması). Bu yüzden tasarım kimlikleri gömmeden **önce** maskeler ve düğümleri hastane içindeki güvenilir altyapı sayar.

Diğer deneyler (şifreleme maliyeti, dayanak denetleyicisinin güvenilirliği, yapılandırılmış cevaplar, gizli durumlara gürültü eklemenin etkisi) ve tüm tablolar için [İngilizce README](README.md#results).

## Hızlı başlangıç

Kurulum komutları, depo yapısı ve sınırlamalar için [İngilizce README](README.md#quick-start).

## Lisans

MIT.
